package model

import (
	"context"
	"errors"
	"net/url"
	"strings"
	"sync"
)

func (resolver *huggingFaceResolver) collectRepository(ctx context.Context, profile *Profile, role RepositoryRole, id, revision string) *ResolutionError {
	repository, files, resolutionErr := resolver.resolveRepository(ctx, role, id, revision)
	if resolutionErr != nil {
		return resolutionErr
	}
	profile.Repositories = append(profile.Repositories, repository)

	if role == RepositoryPrimary {
		artifacts, dispositions, readErr := resolver.resolveSafetensors(ctx, repository, files)
		if readErr != nil {
			return readErr
		}
		profile.Artifacts = append(profile.Artifacts, artifacts...)
		profile.Dispositions = append(profile.Dispositions, dispositions...)
	}

	groups, dispositions := groupGGUFFiles(repository, files)
	profile.Dispositions = append(profile.Dispositions, dispositions...)
	// Public repositories can advertise many quants. Limit parallel range
	// reads, and keep restricted requests serial so auth failures stop early.
	parallel := 1
	if repository.Access == AccessPublic {
		parallel = 4
	}
	type result struct {
		artifact    Artifact
		disposition *Disposition
		failure     *ResolutionError
	}
	for offset := 0; offset < len(groups); offset += parallel {
		batch := groups[offset:min(offset+parallel, len(groups))]
		results := make([]result, len(batch))
		var readers sync.WaitGroup
		for i, group := range batch {
			readers.Go(func() {
				artifact, disposition, failure := resolver.resolveGGUF(ctx, repository, group)
				results[i] = result{artifact, disposition, failure}
			})
		}
		readers.Wait()
		for _, resolved := range results {
			switch {
			case resolved.failure != nil:
				return resolved.failure
			case resolved.disposition != nil:
				profile.Dispositions = append(profile.Dispositions, *resolved.disposition)
			default:
				profile.Artifacts = append(profile.Artifacts, resolved.artifact)
			}
		}
	}
	return nil
}

func (resolver *huggingFaceResolver) resolveSafetensors(ctx context.Context, repository Repository, files []repoFile) ([]Artifact, []Disposition, *ResolutionError) {
	var configFile, indexFile repoFile
	var single bool
	for _, file := range files {
		switch file.Path {
		case "config.json":
			configFile = file
		case safetensorsIndexPath:
			indexFile = file
		case safetensorsSinglePath:
			single = true
		}
	}

	var index *safetensorsIndex
	var indexReason ReasonCode
	if indexFile.Path != "" {
		payload, readErr := resolver.readJSONMetadata(ctx, repository, indexFile)
		if fatalMetadataFailure(readErr) {
			return nil, nil, readErr
		}
		if readErr != nil {
			indexReason = metadataFailureReason(readErr)
		} else if parsed, err := parseSafetensorsIndex(payload); err != nil {
			indexReason = ReasonInvalidMetadata
		} else {
			index = &parsed
		}
	}

	metadata := ModelMetadata{Architectures: []string{}}
	configReason := ReasonMetadataMissing
	if (single || index != nil) && configFile.Path != "" {
		payload, readErr := resolver.readJSONMetadata(ctx, repository, configFile)
		if fatalMetadataFailure(readErr) {
			return nil, nil, readErr
		}
		if readErr != nil {
			configReason = metadataFailureReason(readErr)
		} else if parsed, parseErr := parseConfigJSON(payload); parseErr != nil {
			configReason = metadataFailureReason(parseErr)
		} else {
			configReason = ""
			metadata = parsed
		}
	}

	artifacts, dispositions := enumerateSafetensors(repository, files, index, metadata)
	for i, disposition := range dispositions {
		if disposition.SourceID == safetensorsIndexArtifactID() && indexReason != "" {
			dispositions[i].Reasons = []Reason{safetensorsReason(indexReason, "files")}
			if indexReason == ReasonInvalidMetadata {
				dispositions[i].Status = DispositionRejected
			}
		}
	}
	if configReason != "" {
		for _, artifact := range artifacts {
			dispositions = append(dispositions, safetensorsDisposition(artifact.ID, DispositionUnknown, configReason, "model"))
		}
		artifacts = nil
	}
	return artifacts, dispositions, nil
}

func (resolver *huggingFaceResolver) readJSONMetadata(ctx context.Context, repository Repository, file repoFile) ([]byte, *ResolutionError) {
	if file.Size == 0 {
		return nil, newHubResolutionError(FailureInvalidResponse, 0, 0)
	}
	if file.Size > uint64(maxMetadataFileBytes) {
		return nil, newHubResolutionError(FailureMetadataTooLarge, 0, 0)
	}
	endpoint, buildErr := buildHuggingFaceResolveURL(resolver.origin, repository.ID, repository.CommitSHA, file.Path)
	if buildErr != nil {
		return nil, buildErr
	}
	client := resolver.metadataClient(repository)
	if client.token != "" {
		// Git-backed metadata can be read directly at the pinned raw endpoint.
		// The Hub's resolve-cache redirect would require following an authenticated redirect.
		resolvePrefix := "/" + escapedRepositoryID(repository.ID) + "/resolve/"
		remainder := strings.TrimPrefix(endpoint, resolver.origin+resolvePrefix)
		endpoint = resolver.origin + "/" + escapedRepositoryID(repository.ID) + "/raw/" + remainder
	} else {
		client.allowRedirect = func(next *url.URL) bool {
			cachePath := "/api/resolve-cache/models/" + repository.ID + "/" + repository.CommitSHA + "/" + file.Path
			return next.Host == resolver.originURL.Host && next.Path == cachePath
		}
	}
	payload, resolutionErr := client.getBytes(ctx, endpoint, int64(file.Size))
	if resolutionErr != nil {
		return nil, resolutionErr
	}
	if uint64(len(payload)) != file.Size {
		return nil, newHubResolutionError(FailureInvalidResponse, 0, 0)
	}
	return payload, nil
}

func (resolver *huggingFaceResolver) metadataClient(repository Repository) hubHTTP {
	client := resolver.http
	if repository.Access == AccessPublic {
		client.token = ""
	}
	return client
}

func (resolver *huggingFaceResolver) resolveGGUF(ctx context.Context, repository Repository, group ggufGroup) (Artifact, *Disposition, *ResolutionError) {
	parts := make([]parsedGGUFPart, 0, len(group.files))
	for _, file := range group.files {
		part, reason, resolutionErr := resolver.readGGUFPart(ctx, repository, file)
		if resolutionErr != nil {
			return Artifact{}, nil, resolutionErr
		}
		if reason != "" {
			disposition := ggufDisposition(repository.Role, group.id, reason, "gguf")
			disposition.Status = DispositionUnknown
			return Artifact{}, &disposition, nil
		}
		parts = append(parts, part)
	}
	artifact, err := mergeGGUFParts(repository, group, parts)
	if err != nil {
		disposition := ggufDisposition(repository.Role, group.id, ReasonMetadataConflict, "gguf")
		disposition.Status = DispositionUnknown
		return Artifact{}, &disposition, nil
	}
	return artifact, nil, nil
}

func (resolver *huggingFaceResolver) readGGUFPart(ctx context.Context, repository Repository, file repoFile) (parsedGGUFPart, ReasonCode, *ResolutionError) {
	// Even a file that lies about its metadata length must never be read in full.
	const fixedHeader = 24
	const firstRead = 4096
	const readAheadLimit = 1 << 20
	if file.Size <= fixedHeader+1 {
		return parsedGGUFPart{}, ReasonInvalidMetadata, nil
	}
	endpoint, buildErr := buildHuggingFaceResolveURL(resolver.origin, repository.ID, repository.CommitSHA, file.Path)
	if buildErr != nil {
		return parsedGGUFPart{}, ReasonUnsafePath, nil
	}
	client := resolver.metadataClient(repository)
	if resolver.origin == huggingFaceOrigin {
		client.allowRedirect = allowPublicGGUFCDN
	}

	prefix := []byte{}
	limit := min(file.Size-2, uint64(maxGGUFMetadataBytes))
	nextLength := min(limit, max(fixedHeader, min(uint64(firstRead), file.Size/8)))
	for {
		if ctx.Err() != nil {
			return parsedGGUFPart{}, "", newHubResolutionError(client.failureForError(ctx, ctx.Err(), FailureRequestFailed), 0, 0)
		}
		payload, readErr := client.getRange(ctx, endpoint, uint64(len(prefix)), nextLength-1, file.Size)
		if fatalMetadataFailure(readErr) {
			return parsedGGUFPart{}, "", readErr
		}
		if readErr != nil {
			return parsedGGUFPart{}, metadataFailureReason(readErr), nil
		}
		prefix = append(prefix, payload...)
		part, err := parseGGUFPart(file.Path, prefix)
		if err == nil {
			if part.maxOffset >= file.Size-uint64(part.headerLength) {
				return parsedGGUFPart{}, ReasonInvalidMetadata, nil
			}
			return part, "", nil
		}
		var more *needMore
		if errors.Is(err, errGGUFMetadataTooLarge) {
			return parsedGGUFPart{}, ReasonMetadataTooLarge, nil
		}
		if !errors.As(err, &more) || uint64(more.required) >= file.Size {
			return parsedGGUFPart{}, ReasonInvalidMetadata, nil
		}
		if uint64(more.required) > limit {
			return parsedGGUFPart{}, ReasonMetadataTooLarge, nil
		}
		// Grow reads while limiting read-ahead beyond the next parser offset.
		readAhead := min(nextLength, readAheadLimit)
		nextLength = min(limit, max(nextLength+readAhead, uint64(more.required)))
	}
}

func allowPublicGGUFCDN(next *url.URL) bool {
	switch next.Host {
	case "us.aws.cdn.hf.co", "cdn-lfs.huggingface.co", "cdn-lfs.hf.co", "cdn-lfs-us-1.hf.co", "cas-bridge.xethub.hf.co":
		return true
	default:
		return false
	}
}

func fatalMetadataFailure(err *ResolutionError) bool {
	return err != nil && (err.Code == FailureAuthentication || err.Code == FailureRateLimited || err.Code == FailureTimeout)
}

func metadataFailureReason(err *ResolutionError) ReasonCode {
	switch err.Code {
	case FailureNotFound:
		return ReasonMetadataMissing
	case FailureInvalidResponse:
		return ReasonInvalidMetadata
	case FailureMetadataTooLarge:
		return ReasonMetadataTooLarge
	default:
		return ReasonMetadataUnavailable
	}
}
