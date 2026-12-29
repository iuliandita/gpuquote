package model

import (
	"bytes"
	"context"
	"encoding/json"
	"io"
	"mime"
	"net/http"
	"net/url"
	"sort"
	"strconv"
	"strings"
	"time"
	"unicode/utf8"
)

const (
	huggingFaceOrigin     = "https://huggingface.co"
	maxHuggingFacePages   = 1000
	maxHuggingFaceEntries = 100000
	maxLinkHeaderBytes    = 16 << 10
)

type Resolver interface {
	Resolve(context.Context, ResolveRequest) (Profile, error)
}

type ResolveRequest struct {
	RepositoryID     string
	Revision         string
	GGUFRepositoryID string
	GGUFRevision     string
}

type repoFile struct {
	Path string
	Size uint64
}

type huggingFaceResolver struct {
	origin      string
	originURL   *url.URL
	http        hubHTTP
	clock       func() time.Time
	validOrigin bool
}

type huggingFaceModelInfo struct {
	id     string
	sha    string
	access AccessState
}

type huggingFaceTreeEntry struct {
	typeName string
	path     string
	size     uint64
}

func NewHuggingFaceResolver(token string, client *http.Client, now func() time.Time) Resolver {
	return newHuggingFaceResolver(huggingFaceOrigin, token, client, now)
}

func newHuggingFaceResolver(origin, token string, client *http.Client, now func() time.Time) Resolver {
	canonicalOrigin, originURL, validOrigin := canonicalHuggingFaceOrigin(origin)
	return &huggingFaceResolver{
		origin:      canonicalOrigin,
		originURL:   originURL,
		http:        hubHTTP{client: client, token: token},
		clock:       now,
		validOrigin: validOrigin,
	}
}

func (resolver *huggingFaceResolver) Resolve(ctx context.Context, request ResolveRequest) (Profile, error) {
	primaryRevision, ggufRevision, validationErr := resolver.validateRequest(ctx, request)
	if validationErr != nil {
		return Profile{}, validationErr
	}

	clock := time.Now
	if resolver.clock != nil {
		clock = resolver.clock
	}
	collectedAt := clock().UTC()
	if collectedAt.IsZero() {
		return Profile{}, newHubResolutionError(FailureInvalidResponse, 0, 0)
	}

	operation := *resolver
	operation.http.now = func() time.Time { return collectedAt }
	profile := Profile{
		SchemaVersion: CurrentSchemaVersion,
		Repositories:  []Repository{},
		Artifacts:     []Artifact{},
		Dispositions:  []Disposition{},
		CollectedAt:   collectedAt,
	}
	if err := operation.collectRepository(ctx, &profile, RepositoryPrimary, request.RepositoryID, primaryRevision); err != nil {
		return Profile{}, err
	}
	if request.GGUFRepositoryID != "" {
		if err := operation.collectRepository(ctx, &profile, RepositoryExplicitGGUF, request.GGUFRepositoryID, ggufRevision); err != nil {
			return Profile{}, err
		}
	}
	if ctx.Err() != nil {
		return Profile{}, newHubResolutionError(operation.http.failureForError(ctx, ctx.Err(), FailureRequestFailed), 0, 0)
	}
	profile.Artifacts = SortArtifacts(profile.Artifacts)
	profile.Dispositions = SortDispositions(profile.Dispositions)
	if err := profile.Validate(); err != nil {
		return Profile{}, newHubResolutionError(FailureInvalidResponse, 0, 0)
	}
	return profile, nil
}

func (resolver *huggingFaceResolver) validateRequest(
	ctx context.Context,
	request ResolveRequest,
) (string, string, *ResolutionError) {
	if resolver == nil || !resolver.validOrigin || ctx == nil || ValidateRepositoryID(request.RepositoryID) != nil {
		return "", "", newHubResolutionError(FailureInvalidRequest, 0, 0)
	}
	primaryRevision := request.Revision
	if primaryRevision == "" {
		primaryRevision = "main"
	}
	if ValidateRevision(primaryRevision) != nil {
		return "", "", newHubResolutionError(FailureInvalidRequest, 0, 0)
	}

	if request.GGUFRepositoryID == "" {
		if request.GGUFRevision != "" {
			return "", "", newHubResolutionError(FailureInvalidRequest, 0, 0)
		}
		return primaryRevision, "", nil
	}
	if strings.EqualFold(request.GGUFRepositoryID, request.RepositoryID) || ValidateRepositoryID(request.GGUFRepositoryID) != nil {
		return "", "", newHubResolutionError(FailureInvalidRequest, 0, 0)
	}
	ggufRevision := request.GGUFRevision
	if ggufRevision == "" {
		ggufRevision = "main"
	}
	if ValidateRevision(ggufRevision) != nil {
		return "", "", newHubResolutionError(FailureInvalidRequest, 0, 0)
	}
	return primaryRevision, ggufRevision, nil
}

func (resolver *huggingFaceResolver) resolveRepository(
	ctx context.Context,
	role RepositoryRole,
	repositoryID string,
	revision string,
) (Repository, []repoFile, *ResolutionError) {
	if resolver == nil || !resolver.validOrigin || ctx == nil || !isKnownRepositoryRole(role) ||
		ValidateRepositoryID(repositoryID) != nil || ValidateRevision(revision) != nil {
		return Repository{}, nil, newHubResolutionError(FailureInvalidRequest, 0, 0)
	}

	modelInfoURL, buildErr := buildHuggingFaceModelInfoURL(resolver.origin, repositoryID, revision)
	if buildErr != nil {
		return Repository{}, nil, buildErr
	}
	payload, resolutionErr := resolver.http.getBytes(ctx, modelInfoURL, maxJSONBytes)
	if resolutionErr != nil {
		return Repository{}, nil, resolutionErr
	}
	info, parseErr := parseHuggingFaceModelInfo(payload, repositoryID)
	if parseErr != nil {
		return Repository{}, nil, parseErr
	}
	if ValidateCommitSHA(revision) == nil && revision != info.sha {
		return Repository{}, nil, newHubResolutionError(FailureRevisionInconsistent, 0, 0)
	}

	if info.access != AccessPublic && resolver.http.token == "" {
		return Repository{}, nil, newHubResolutionError(FailureAuthentication, 0, 0)
	}

	treeURL, treePath, treeBuildErr := buildHuggingFaceTreeURL(resolver.origin, repositoryID, info.sha)
	if treeBuildErr != nil {
		return Repository{}, nil, treeBuildErr
	}
	files, treeErr := resolver.listRepositoryTree(ctx, treeURL, treePath)
	if treeErr != nil {
		return Repository{}, nil, treeErr
	}
	sourceURL, sourceErr := buildHuggingFaceRepositoryURL(resolver.origin, repositoryID, info.sha)
	if sourceErr != nil {
		return Repository{}, nil, sourceErr
	}
	repository := Repository{
		Role:      role,
		ID:        repositoryID,
		CommitSHA: info.sha,
		Access:    info.access,
		SourceURL: sourceURL,
	}
	if err := repository.Validate(); err != nil {
		return Repository{}, nil, newHubResolutionError(FailureInvalidResponse, 0, 0)
	}
	return repository, files, nil
}

func (resolver *huggingFaceResolver) listRepositoryTree(
	ctx context.Context,
	firstURL string,
	expectedEscapedPath string,
) ([]repoFile, *ResolutionError) {
	currentURL := firstURL
	currentCanonical, validationErr := validateHuggingFaceTreePageURL(
		currentURL,
		resolver.originURL,
		expectedEscapedPath,
	)
	if validationErr != nil {
		return nil, validationErr
	}
	visited := map[string]struct{}{currentCanonical: {}}
	paths := make(map[string]struct{})
	files := []repoFile{}
	totalEntries := 0

	for page := 1; page <= maxHuggingFacePages; page++ {
		payload, header, resolutionErr := resolver.getTreePage(ctx, currentURL)
		if resolutionErr != nil {
			return nil, resolutionErr
		}
		entries, parseErr := parseHuggingFaceTreePage(payload)
		if parseErr != nil {
			return nil, parseErr
		}
		for _, entry := range entries {
			totalEntries++
			if totalEntries > maxHuggingFaceEntries {
				return nil, newHubResolutionError(FailureMetadataTooLarge, 0, 0)
			}
			if _, duplicate := paths[entry.path]; duplicate {
				return nil, newHubResolutionError(FailureInvalidResponse, 0, 0)
			}
			paths[entry.path] = struct{}{}
			if entry.typeName == "file" && retainHuggingFaceFile(entry.path) {
				files = append(files, repoFile{Path: entry.path, Size: entry.size})
			}
		}

		nextURL, linkErr := nextHuggingFaceTreePage(header)
		if linkErr != nil {
			return nil, linkErr
		}
		if nextURL == "" {
			sort.Slice(files, func(left, right int) bool {
				return files[left].Path < files[right].Path
			})
			return files, nil
		}
		if page == maxHuggingFacePages {
			return nil, newHubResolutionError(FailureMetadataTooLarge, 0, 0)
		}
		nextCanonical, nextErr := validateHuggingFaceTreePageURL(
			nextURL,
			resolver.originURL,
			expectedEscapedPath,
		)
		if nextErr != nil {
			return nil, nextErr
		}
		if _, cycle := visited[nextCanonical]; cycle {
			return nil, newHubResolutionError(FailureInvalidResponse, 0, 0)
		}
		visited[nextCanonical] = struct{}{}
		currentURL = nextURL
	}
	return nil, newHubResolutionError(FailureMetadataTooLarge, 0, 0)
}

func (resolver *huggingFaceResolver) getTreePage(
	ctx context.Context,
	endpoint string,
) ([]byte, http.Header, *ResolutionError) {
	response, resolutionErr := resolver.http.doGET(ctx, endpoint, nil)
	if resolutionErr != nil {
		return nil, nil, resolutionErr
	}
	if response.StatusCode != http.StatusOK {
		statusErr := resolver.http.errorForStatus(response)
		closeHubResponse(response)
		if response.StatusCode >= http.StatusOK && response.StatusCode < http.StatusMultipleChoices {
			statusErr = newHubResolutionError(FailureInvalidResponse, 0, 0)
		}
		return nil, nil, statusErr
	}
	header := response.Header.Clone()
	payload, readErr, closeErr := readAndCloseHubBody(response, maxJSONBytes+1)
	if readErr != nil {
		return nil, nil, newHubResolutionError(resolver.http.failureForError(ctx, readErr, FailureInvalidResponse), 0, 0)
	}
	if int64(len(payload)) > maxJSONBytes {
		return nil, nil, newHubResolutionError(FailureMetadataTooLarge, 0, 0)
	}
	if closeErr != nil {
		return nil, nil, newHubResolutionError(resolver.http.failureForError(ctx, closeErr, FailureInvalidResponse), 0, 0)
	}
	return payload, header, nil
}

func parseHuggingFaceModelInfo(payload []byte, expectedID string) (huggingFaceModelInfo, *ResolutionError) {
	if len(payload) == 0 || int64(len(payload)) > maxJSONBytes || !utf8.Valid(payload) {
		return huggingFaceModelInfo{}, newHubResolutionError(FailureInvalidResponse, 0, 0)
	}
	decoder := json.NewDecoder(bytes.NewReader(payload))
	decoder.UseNumber()
	opening, err := decoder.Token()
	if err != nil || opening != json.Delim('{') {
		return huggingFaceModelInfo{}, newHubResolutionError(FailureInvalidResponse, 0, 0)
	}

	info := huggingFaceModelInfo{access: AccessPublic}
	seen := make(map[string]struct{}, 4)
	private := false
	gated := false
	for decoder.More() {
		keyToken, tokenErr := decoder.Token()
		key, ok := keyToken.(string)
		if tokenErr != nil || !ok {
			return huggingFaceModelInfo{}, newHubResolutionError(FailureInvalidResponse, 0, 0)
		}
		critical := key == "id" || key == "sha" || key == "private" || key == "gated"
		if critical {
			if _, duplicate := seen[key]; duplicate {
				return huggingFaceModelInfo{}, newHubResolutionError(FailureInvalidResponse, 0, 0)
			}
			seen[key] = struct{}{}
		}
		switch key {
		case "id":
			value, decodeErr := decodeHuggingFaceString(decoder, maxRepositoryIDBytes)
			if decodeErr != nil {
				return huggingFaceModelInfo{}, decodeErr
			}
			info.id = value
		case "sha":
			value, decodeErr := decodeHuggingFaceString(decoder, 40)
			if decodeErr != nil {
				return huggingFaceModelInfo{}, decodeErr
			}
			info.sha = value
		case "private":
			value, decodeErr := decodeHuggingFaceBool(decoder)
			if decodeErr != nil {
				return huggingFaceModelInfo{}, decodeErr
			}
			private = value
		case "gated":
			value, decodeErr := decodeHuggingFaceGated(decoder)
			if decodeErr != nil {
				return huggingFaceModelInfo{}, decodeErr
			}
			gated = value
		default:
			if skipErr := skipHuggingFaceValue(decoder); skipErr != nil {
				return huggingFaceModelInfo{}, skipErr
			}
		}
	}
	closing, err := decoder.Token()
	if err != nil || closing != json.Delim('}') {
		return huggingFaceModelInfo{}, newHubResolutionError(FailureInvalidResponse, 0, 0)
	}
	if _, err := decoder.Token(); err != io.EOF {
		return huggingFaceModelInfo{}, newHubResolutionError(FailureInvalidResponse, 0, 0)
	}
	if info.id != expectedID || ValidateRepositoryID(info.id) != nil || ValidateCommitSHA(info.sha) != nil {
		return huggingFaceModelInfo{}, newHubResolutionError(FailureInvalidResponse, 0, 0)
	}
	switch {
	case private:
		info.access = AccessPrivate
	case gated:
		info.access = AccessGated
	default:
		info.access = AccessPublic
	}
	return info, nil
}

func parseHuggingFaceTreePage(payload []byte) ([]huggingFaceTreeEntry, *ResolutionError) {
	if len(payload) == 0 || int64(len(payload)) > maxJSONBytes || !utf8.Valid(payload) {
		return nil, newHubResolutionError(FailureInvalidResponse, 0, 0)
	}
	decoder := json.NewDecoder(bytes.NewReader(payload))
	decoder.UseNumber()
	opening, err := decoder.Token()
	if err != nil || opening != json.Delim('[') {
		return nil, newHubResolutionError(FailureInvalidResponse, 0, 0)
	}
	entries := []huggingFaceTreeEntry{}
	for decoder.More() {
		entry, entryErr := decodeHuggingFaceTreeEntry(decoder)
		if entryErr != nil {
			return nil, entryErr
		}
		entries = append(entries, entry)
	}
	closing, err := decoder.Token()
	if err != nil || closing != json.Delim(']') {
		return nil, newHubResolutionError(FailureInvalidResponse, 0, 0)
	}
	if _, err := decoder.Token(); err != io.EOF {
		return nil, newHubResolutionError(FailureInvalidResponse, 0, 0)
	}
	return entries, nil
}

func decodeHuggingFaceTreeEntry(decoder *json.Decoder) (huggingFaceTreeEntry, *ResolutionError) {
	opening, err := decoder.Token()
	if err != nil || opening != json.Delim('{') {
		return huggingFaceTreeEntry{}, newHubResolutionError(FailureInvalidResponse, 0, 0)
	}
	entry := huggingFaceTreeEntry{}
	seen := make(map[string]struct{}, 3)
	for decoder.More() {
		keyToken, tokenErr := decoder.Token()
		key, ok := keyToken.(string)
		if tokenErr != nil || !ok {
			return huggingFaceTreeEntry{}, newHubResolutionError(FailureInvalidResponse, 0, 0)
		}
		critical := key == "type" || key == "path" || key == "size"
		if critical {
			if _, duplicate := seen[key]; duplicate {
				return huggingFaceTreeEntry{}, newHubResolutionError(FailureInvalidResponse, 0, 0)
			}
			seen[key] = struct{}{}
		}
		switch key {
		case "type":
			value, decodeErr := decodeHuggingFaceString(decoder, 16)
			if decodeErr != nil {
				return huggingFaceTreeEntry{}, decodeErr
			}
			entry.typeName = value
		case "path":
			value, decodeErr := decodeHuggingFaceString(decoder, maxRepositoryPathBytes)
			if decodeErr != nil {
				return huggingFaceTreeEntry{}, decodeErr
			}
			entry.path = value
		case "size":
			value, decodeErr := decodeHuggingFaceTreeSize(decoder)
			if decodeErr != nil {
				return huggingFaceTreeEntry{}, decodeErr
			}
			entry.size = value
		default:
			if skipErr := skipHuggingFaceValue(decoder); skipErr != nil {
				return huggingFaceTreeEntry{}, skipErr
			}
		}
	}
	closing, err := decoder.Token()
	if err != nil || closing != json.Delim('}') {
		return huggingFaceTreeEntry{}, newHubResolutionError(FailureInvalidResponse, 0, 0)
	}
	_, hasType := seen["type"]
	_, hasPath := seen["path"]
	_, hasSize := seen["size"]
	if !hasType || !hasPath || (entry.typeName != "file" && entry.typeName != "directory") ||
		entry.typeName == "file" && !hasSize || ValidateRepositoryPath(entry.path) != nil {
		return huggingFaceTreeEntry{}, newHubResolutionError(FailureInvalidResponse, 0, 0)
	}
	return entry, nil
}

func decodeHuggingFaceString(decoder *json.Decoder, limit int) (string, *ResolutionError) {
	var raw json.RawMessage
	if err := decoder.Decode(&raw); err != nil || len(raw) == 0 || raw[0] != '"' {
		return "", newHubResolutionError(FailureInvalidResponse, 0, 0)
	}
	var value string
	if err := json.Unmarshal(raw, &value); err != nil || !isSafeNonemptyString(value, limit) {
		return "", newHubResolutionError(FailureInvalidResponse, 0, 0)
	}
	return value, nil
}

func decodeHuggingFaceBool(decoder *json.Decoder) (bool, *ResolutionError) {
	var raw json.RawMessage
	if err := decoder.Decode(&raw); err != nil {
		return false, newHubResolutionError(FailureInvalidResponse, 0, 0)
	}
	switch string(raw) {
	case "true":
		return true, nil
	case "false":
		return false, nil
	default:
		return false, newHubResolutionError(FailureInvalidResponse, 0, 0)
	}
}

func decodeHuggingFaceGated(decoder *json.Decoder) (bool, *ResolutionError) {
	var raw json.RawMessage
	if err := decoder.Decode(&raw); err != nil {
		return false, newHubResolutionError(FailureInvalidResponse, 0, 0)
	}
	switch string(raw) {
	case "true":
		return true, nil
	case "false":
		return false, nil
	}
	if len(raw) == 0 || raw[0] != '"' {
		return false, newHubResolutionError(FailureInvalidResponse, 0, 0)
	}
	var state string
	if err := json.Unmarshal(raw, &state); err != nil || (state != "auto" && state != "manual") {
		return false, newHubResolutionError(FailureInvalidResponse, 0, 0)
	}
	return true, nil
}

func decodeHuggingFaceTreeSize(decoder *json.Decoder) (uint64, *ResolutionError) {
	var raw json.RawMessage
	if err := decoder.Decode(&raw); err != nil || len(raw) == 0 || !decimalDigits(string(raw)) {
		return 0, newHubResolutionError(FailureInvalidResponse, 0, 0)
	}
	value, err := strconv.ParseUint(string(raw), 10, 64)
	if err != nil {
		return 0, newHubResolutionError(FailureInvalidResponse, 0, 0)
	}
	return value, nil
}

func skipHuggingFaceValue(decoder *json.Decoder) *ResolutionError {
	var ignored json.RawMessage
	if err := decoder.Decode(&ignored); err != nil {
		return newHubResolutionError(FailureInvalidResponse, 0, 0)
	}
	return nil
}

func retainHuggingFaceFile(repositoryPath string) bool {
	if repositoryPath == "config.json" || repositoryPath == "model.safetensors" ||
		repositoryPath == "model.safetensors.index.json" ||
		strings.HasSuffix(repositoryPath, ".safetensors") || strings.HasSuffix(repositoryPath, ".gguf") {
		return true
	}
	baseName := repositoryPath
	if separator := strings.LastIndexByte(baseName, '/'); separator >= 0 {
		baseName = baseName[separator+1:]
	}
	return baseName == "pytorch_model.bin" ||
		strings.HasPrefix(baseName, "pytorch_model-") && strings.HasSuffix(baseName, ".bin") ||
		baseName == "pytorch_model.bin.index.json" ||
		baseName == "adapter_model.bin" ||
		baseName == "tf_model.h5" ||
		baseName == "flax_model.msgpack"
}

func buildHuggingFaceModelInfoURL(origin, repositoryID, revision string) (string, *ResolutionError) {
	canonicalOrigin, _, ok := canonicalHuggingFaceOrigin(origin)
	if !ok || ValidateRepositoryID(repositoryID) != nil || ValidateRevision(revision) != nil {
		return "", newHubResolutionError(FailureInvalidRequest, 0, 0)
	}
	endpoint := canonicalOrigin + "/api/models/" + escapedRepositoryID(repositoryID) + "/revision/" + url.PathEscape(revision) +
		"?expand%5B%5D=sha&expand%5B%5D=private&expand%5B%5D=gated&expand%5B%5D=siblings&expand%5B%5D=config&expand%5B%5D=safetensors&expand%5B%5D=gguf"
	if len(endpoint) > maxURLBytes {
		return "", newHubResolutionError(FailureInvalidRequest, 0, 0)
	}
	return endpoint, nil
}

func buildHuggingFaceTreeURL(origin, repositoryID, sha string) (string, string, *ResolutionError) {
	canonicalOrigin, _, ok := canonicalHuggingFaceOrigin(origin)
	if !ok || ValidateRepositoryID(repositoryID) != nil || ValidateCommitSHA(sha) != nil {
		return "", "", newHubResolutionError(FailureInvalidRequest, 0, 0)
	}
	escapedPath := "/api/models/" + escapedRepositoryID(repositoryID) + "/tree/" + url.PathEscape(sha)
	endpoint := canonicalOrigin + escapedPath + "?recursive=true&expand=false"
	if len(endpoint) > maxURLBytes {
		return "", "", newHubResolutionError(FailureInvalidRequest, 0, 0)
	}
	return endpoint, escapedPath, nil
}

func buildHuggingFaceRepositoryURL(origin, repositoryID, sha string) (string, *ResolutionError) {
	canonicalOrigin, _, ok := canonicalHuggingFaceOrigin(origin)
	if !ok || ValidateRepositoryID(repositoryID) != nil || ValidateCommitSHA(sha) != nil {
		return "", newHubResolutionError(FailureInvalidRequest, 0, 0)
	}
	endpoint := canonicalOrigin + "/" + escapedRepositoryID(repositoryID) + "/tree/" + url.PathEscape(sha)
	if len(endpoint) > maxURLBytes {
		return "", newHubResolutionError(FailureInvalidRequest, 0, 0)
	}
	return endpoint, nil
}

func buildHuggingFaceResolveURL(origin, repositoryID, sha, repositoryPath string) (string, *ResolutionError) {
	canonicalOrigin, _, ok := canonicalHuggingFaceOrigin(origin)
	if !ok || ValidateRepositoryID(repositoryID) != nil || ValidateCommitSHA(sha) != nil ||
		ValidateRepositoryPath(repositoryPath) != nil {
		return "", newHubResolutionError(FailureInvalidRequest, 0, 0)
	}
	segments := strings.Split(repositoryPath, "/")
	for index := range segments {
		segments[index] = url.PathEscape(segments[index])
	}
	endpoint := canonicalOrigin + "/" + escapedRepositoryID(repositoryID) + "/resolve/" +
		url.PathEscape(sha) + "/" + strings.Join(segments, "/")
	if len(endpoint) > maxURLBytes {
		return "", newHubResolutionError(FailureInvalidRequest, 0, 0)
	}
	return endpoint, nil
}

func escapedRepositoryID(repositoryID string) string {
	parts := strings.Split(repositoryID, "/")
	return url.PathEscape(parts[0]) + "/" + url.PathEscape(parts[1])
}

func canonicalHuggingFaceOrigin(origin string) (string, *url.URL, bool) {
	if !isSafeNonemptyString(origin, maxURLBytes) || strings.Contains(origin, "#") {
		return "", nil, false
	}
	parsed, err := url.Parse(origin)
	if err != nil || parsed.Scheme != "https" || parsed.Hostname() == "" || parsed.User != nil ||
		parsed.Opaque != "" || parsed.RawQuery != "" || parsed.ForceQuery || parsed.Fragment != "" ||
		(parsed.EscapedPath() != "" && parsed.EscapedPath() != "/") {
		return "", nil, false
	}
	canonical := "https://" + parsed.Host
	canonicalURL, err := url.Parse(canonical)
	if err != nil {
		return "", nil, false
	}
	return canonical, canonicalURL, true
}

func nextHuggingFaceTreePage(header http.Header) (string, *ResolutionError) {
	values := header.Values("Link")
	if len(values) == 0 {
		return "", nil
	}
	totalBytes := 0
	nextURL := ""
	for _, value := range values {
		totalBytes += len(value)
		if totalBytes > maxLinkHeaderBytes {
			return "", newHubResolutionError(FailureInvalidResponse, 0, 0)
		}
		parts, splitErr := splitHuggingFaceLinkHeader(value)
		if splitErr != nil {
			return "", splitErr
		}
		for _, part := range parts {
			linkURL, relations, parseErr := parseHuggingFaceLink(part)
			if parseErr != nil {
				return "", parseErr
			}
			nextRelations := 0
			for _, relation := range relations {
				if strings.EqualFold(relation, "next") {
					nextRelations++
				}
			}
			if nextRelations > 1 || nextRelations == 1 && nextURL != "" {
				return "", newHubResolutionError(FailureInvalidResponse, 0, 0)
			}
			if nextRelations == 1 {
				nextURL = linkURL
			}
		}
	}
	return nextURL, nil
}

func splitHuggingFaceLinkHeader(value string) ([]string, *ResolutionError) {
	if strings.TrimSpace(value) == "" {
		return nil, newHubResolutionError(FailureInvalidResponse, 0, 0)
	}
	parts := []string{}
	start := 0
	inAngle := false
	inQuote := false
	escaped := false
	for index, character := range value {
		switch {
		case escaped:
			escaped = false
		case inQuote && character == '\\':
			escaped = true
		case character == '"' && !inAngle:
			inQuote = !inQuote
		case character == '<' && !inQuote:
			if inAngle {
				return nil, newHubResolutionError(FailureInvalidResponse, 0, 0)
			}
			inAngle = true
		case character == '>' && !inQuote:
			if !inAngle {
				return nil, newHubResolutionError(FailureInvalidResponse, 0, 0)
			}
			inAngle = false
		case character == ',' && !inAngle && !inQuote:
			part := strings.TrimSpace(value[start:index])
			if part == "" {
				return nil, newHubResolutionError(FailureInvalidResponse, 0, 0)
			}
			parts = append(parts, part)
			start = index + 1
		}
	}
	if inAngle || inQuote || escaped {
		return nil, newHubResolutionError(FailureInvalidResponse, 0, 0)
	}
	last := strings.TrimSpace(value[start:])
	if last == "" {
		return nil, newHubResolutionError(FailureInvalidResponse, 0, 0)
	}
	return append(parts, last), nil
}

func parseHuggingFaceLink(part string) (string, []string, *ResolutionError) {
	if !strings.HasPrefix(part, "<") {
		return "", nil, newHubResolutionError(FailureInvalidResponse, 0, 0)
	}
	closing := strings.IndexByte(part, '>')
	if closing <= 1 {
		return "", nil, newHubResolutionError(FailureInvalidResponse, 0, 0)
	}
	linkURL := part[1:closing]
	if len(linkURL) > maxURLBytes {
		return "", nil, newHubResolutionError(FailureInvalidResponse, 0, 0)
	}
	if _, err := url.ParseRequestURI(linkURL); err != nil {
		return "", nil, newHubResolutionError(FailureInvalidResponse, 0, 0)
	}
	parameters := strings.TrimSpace(part[closing+1:])
	if parameters == "" {
		return linkURL, nil, nil
	}
	if parameters[0] != ';' {
		return "", nil, newHubResolutionError(FailureInvalidResponse, 0, 0)
	}
	_, parsedParameters, err := mime.ParseMediaType("application/link" + parameters)
	if err != nil {
		return "", nil, newHubResolutionError(FailureInvalidResponse, 0, 0)
	}
	relations := strings.Fields(parsedParameters["rel"])
	return linkURL, relations, nil
}

func validateHuggingFaceTreePageURL(
	rawURL string,
	origin *url.URL,
	expectedEscapedPath string,
) (string, *ResolutionError) {
	if len(rawURL) == 0 || len(rawURL) > maxURLBytes || origin == nil || strings.Contains(rawURL, "#") {
		return "", newHubResolutionError(FailureInvalidResponse, 0, 0)
	}
	parsed, err := url.Parse(rawURL)
	if err != nil || parsed.Scheme != "https" || parsed.Host != origin.Host || parsed.Hostname() == "" ||
		parsed.User != nil || parsed.Opaque != "" || parsed.Fragment != "" || parsed.EscapedPath() != expectedEscapedPath {
		return "", newHubResolutionError(FailureInvalidResponse, 0, 0)
	}
	query, err := url.ParseQuery(parsed.RawQuery)
	if err != nil || len(query["recursive"]) != 1 || query.Get("recursive") != "true" ||
		len(query["expand"]) != 1 || query.Get("expand") != "false" {
		return "", newHubResolutionError(FailureInvalidResponse, 0, 0)
	}
	return "https://" + parsed.Host + parsed.EscapedPath() + "?" + query.Encode(), nil
}
