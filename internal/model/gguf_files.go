package model

import (
	"errors"
	"math"
	"reflect"
	"sort"
	"strconv"
	"strings"
)

var errInvalidGGUFArtifact = errors.New("GGUF artifact is invalid")

type ggufSplitNameKind uint8

const (
	ggufStandaloneName ggufSplitNameKind = iota
	ggufCanonicalSplitName
	ggufMalformedSplitName
)

type ggufGroup struct {
	id             string
	repositoryRole RepositoryRole
	files          []repoFile
}

type ggufSplitCandidate struct {
	file  repoFile
	index int
	total int
}

type ggufGroupingIssue struct {
	preferredSource string
	sortKey         string
	code            ReasonCode
	field           string
}

func groupGGUFFiles(repository Repository, files []repoFile) ([]ggufGroup, []Disposition) {
	groups := []ggufGroup{}
	dispositions := []Disposition{}

	role := repository.Role
	if !isKnownRepositoryRole(role) {
		role = RepositoryPrimary
	}
	if _, validRepository := safetensorsRepositoryOrigin(repository); !validRepository ||
		(repository.Role != RepositoryPrimary && repository.Role != RepositoryExplicitGGUF) {
		return groups, []Disposition{ggufDisposition(
			role,
			string(role)+":"+string(FormatGGUF)+":invalid/repository",
			ReasonInvalidMetadata,
			"repository",
		)}
	}

	catalog := append([]repoFile{}, files...)
	sort.Slice(catalog, func(left, right int) bool {
		if catalog[left].Path != catalog[right].Path {
			return catalog[left].Path < catalog[right].Path
		}
		return catalog[left].Size < catalog[right].Size
	})
	pathCounts := make(map[string]int, len(catalog))
	reserved := make(map[string]struct{}, len(catalog))
	for _, file := range catalog {
		pathCounts[file.Path]++
		if ValidateRepositoryPath(file.Path) == nil {
			reserved[file.Path] = struct{}{}
		}
	}

	standalone := make(map[string]repoFile)
	splits := make(map[string][]ggufSplitCandidate)
	invalidPrefixes := make(map[string]ggufGroupingIssue)
	issues := []ggufGroupingIssue{}
	seenCandidatePaths := make(map[string]struct{})
	for _, file := range catalog {
		if !strings.HasSuffix(file.Path, ".gguf") {
			continue
		}
		if _, seen := seenCandidatePaths[file.Path]; seen {
			continue
		}
		seenCandidatePaths[file.Path] = struct{}{}

		if ValidateRepositoryPath(file.Path) != nil {
			issues = append(issues, ggufGroupingIssue{
				sortKey: file.Path,
				code:    ReasonUnsafePath,
				field:   "files.path",
			})
			continue
		}

		nameKind, prefix, index, total := classifyGGUFSplitName(file.Path)
		if nameKind == ggufCanonicalSplitName {
			if ValidateRepositoryPath(prefix) != nil ||
				index == 0 || total == 0 || index > total {
				issues = append(issues, ggufGroupingIssue{
					preferredSource: file.Path,
					sortKey:         file.Path,
					code:            ReasonInvalidMetadata,
					field:           "files.path",
				})
				continue
			}
			if pathCounts[file.Path] > 1 {
				invalidPrefixes[prefix] = ggufGroupingIssue{
					preferredSource: ggufArtifactID(repository.Role, prefix),
					sortKey:         prefix,
					code:            ReasonDuplicateEntry,
					field:           "files.path",
				}
				continue
			}
			splits[prefix] = append(splits[prefix], ggufSplitCandidate{file: file, index: index, total: total})
			continue
		}

		if nameKind == ggufMalformedSplitName {
			code := ReasonInvalidMetadata
			if pathCounts[file.Path] > 1 {
				code = ReasonDuplicateEntry
			}
			issues = append(issues, ggufGroupingIssue{
				preferredSource: file.Path,
				sortKey:         file.Path,
				code:            code,
				field:           "files.path",
			})
			continue
		}
		if pathCounts[file.Path] > 1 {
			issues = append(issues, ggufGroupingIssue{
				preferredSource: ggufArtifactID(repository.Role, file.Path),
				sortKey:         file.Path,
				code:            ReasonDuplicateEntry,
				field:           "files.path",
			})
			continue
		}
		if file.Size == 0 {
			issues = append(issues, ggufGroupingIssue{
				preferredSource: ggufArtifactID(repository.Role, file.Path),
				sortKey:         file.Path,
				code:            ReasonInvalidSize,
				field:           "files.size_bytes",
			})
			continue
		}
		standalone[file.Path] = file
	}

	standalonePaths := make([]string, 0, len(standalone))
	for path := range standalone {
		standalonePaths = append(standalonePaths, path)
	}
	sort.Strings(standalonePaths)
	for _, path := range standalonePaths {
		groups = append(groups, ggufGroup{
			id:             ggufArtifactID(repository.Role, path),
			repositoryRole: repository.Role,
			files:          []repoFile{standalone[path]},
		})
	}

	prefixSet := make(map[string]struct{}, len(splits)+len(invalidPrefixes))
	for prefix := range splits {
		prefixSet[prefix] = struct{}{}
	}
	for prefix := range invalidPrefixes {
		prefixSet[prefix] = struct{}{}
	}
	prefixes := make([]string, 0, len(prefixSet))
	for prefix := range prefixSet {
		prefixes = append(prefixes, prefix)
	}
	sort.Strings(prefixes)
	for _, prefix := range prefixes {
		if issue, invalid := invalidPrefixes[prefix]; invalid {
			issues = append(issues, issue)
			continue
		}
		candidates := splits[prefix]
		sort.Slice(candidates, func(left, right int) bool {
			return candidates[left].file.Path < candidates[right].file.Path
		})
		total := candidates[0].total
		mixedTotal := false
		invalidSize := false
		indexes := make(map[int]struct{}, len(candidates))
		var weightBytes uint64
		overflow := false
		for _, candidate := range candidates {
			if candidate.total != total {
				mixedTotal = true
			}
			if candidate.file.Size == 0 {
				invalidSize = true
			}
			if _, duplicate := indexes[candidate.index]; duplicate {
				invalidPrefixes[prefix] = ggufGroupingIssue{
					preferredSource: ggufArtifactID(repository.Role, prefix),
					sortKey:         prefix,
					code:            ReasonDuplicateEntry,
					field:           "files.path",
				}
			}
			indexes[candidate.index] = struct{}{}
			if weightBytes > math.MaxUint64-candidate.file.Size {
				overflow = true
			} else {
				weightBytes += candidate.file.Size
			}
		}
		issue := ggufGroupingIssue{
			preferredSource: ggufArtifactID(repository.Role, prefix),
			sortKey:         prefix,
			field:           "files",
		}
		switch {
		case invalidPrefixes[prefix].code != "":
			issue = invalidPrefixes[prefix]
		case mixedTotal:
			issue.code = ReasonAmbiguousArtifact
		case invalidSize:
			issue.code = ReasonInvalidSize
			issue.field = "files.size_bytes"
		case overflow:
			issue.code = ReasonArithmeticOverflow
			issue.field = "weight_bytes"
		case len(indexes) != total || len(candidates) != total:
			issue.code = ReasonMissingFile
		default:
			groupFiles := make([]repoFile, len(candidates))
			for index := range candidates {
				groupFiles[index] = candidates[index].file
			}
			groups = append(groups, ggufGroup{
				id:             ggufArtifactID(repository.Role, prefix),
				repositoryRole: repository.Role,
				files:          groupFiles,
			})
		}
		if issue.code != "" {
			issues = append(issues, issue)
		}
	}

	sort.Slice(groups, func(left, right int) bool { return groups[left].id < groups[right].id })
	uniqueGroups := make([]ggufGroup, 0, len(groups))
	for start := 0; start < len(groups); {
		end := start + 1
		for end < len(groups) && groups[end].id == groups[start].id {
			end++
		}
		if end-start == 1 {
			uniqueGroups = append(uniqueGroups, groups[start])
		} else {
			issues = append(issues, ggufGroupingIssue{
				preferredSource: groups[start].id,
				sortKey:         groups[start].id,
				code:            ReasonAmbiguousArtifact,
				field:           "files",
			})
		}
		start = end
	}
	groups = uniqueGroups
	acceptedByPath := make(map[string]ggufGroup, len(groups))
	for _, group := range groups {
		if artifactPath, err := validateArtifactID(group.id, group.repositoryRole, FormatGGUF); err == nil {
			acceptedByPath[artifactPath] = group
		}
	}
	conflictingPaths := make(map[string]ggufGroup)
	for _, issue := range issues {
		issuePath, err := canonicalDispositionPath(issue.preferredSource, repository.Role, FormatGGUF)
		if err != nil {
			continue
		}
		if group, conflict := acceptedByPath[issuePath]; conflict {
			conflictingPaths[issuePath] = group
		}
	}
	if len(conflictingPaths) > 0 {
		filteredGroups := make([]ggufGroup, 0, len(groups)-len(conflictingPaths))
		for _, group := range groups {
			artifactPath, _ := validateArtifactID(group.id, group.repositoryRole, FormatGGUF)
			if _, conflict := conflictingPaths[artifactPath]; !conflict {
				filteredGroups = append(filteredGroups, group)
			}
		}
		groups = filteredGroups
		filteredIssues := make([]ggufGroupingIssue, 0, len(issues))
		for _, issue := range issues {
			issuePath, err := canonicalDispositionPath(issue.preferredSource, repository.Role, FormatGGUF)
			if err == nil {
				if _, conflict := conflictingPaths[issuePath]; conflict {
					continue
				}
			}
			filteredIssues = append(filteredIssues, issue)
		}
		conflictPathList := make([]string, 0, len(conflictingPaths))
		for path := range conflictingPaths {
			conflictPathList = append(conflictPathList, path)
		}
		sort.Strings(conflictPathList)
		for _, path := range conflictPathList {
			group := conflictingPaths[path]
			filteredIssues = append(filteredIssues, ggufGroupingIssue{
				preferredSource: group.id,
				sortKey:         group.id,
				code:            ReasonAmbiguousArtifact,
				field:           "files",
			})
		}
		issues = filteredIssues
	}
	for _, group := range groups {
		reserved[group.id] = struct{}{}
		if artifactPath, err := validateArtifactID(group.id, group.repositoryRole, FormatGGUF); err == nil {
			reserved[artifactPath] = struct{}{}
		}
	}
	dispositions = allocateGGUFDispositions(repository.Role, issues, reserved)
	return groups, SortDispositions(dispositions)
}

func mergeGGUFParts(repository Repository, group ggufGroup, parts []parsedGGUFPart) (Artifact, error) {
	origin, validRepository := safetensorsRepositoryOrigin(repository)
	if !validRepository || (repository.Role != RepositoryPrimary && repository.Role != RepositoryExplicitGGUF) ||
		group.repositoryRole != repository.Role || len(group.files) == 0 || len(parts) != len(group.files) {
		return Artifact{}, errInvalidGGUFArtifact
	}
	artifactPath, idErr := validateArtifactID(group.id, repository.Role, FormatGGUF)
	if idErr != nil {
		return Artifact{}, errInvalidGGUFArtifact
	}

	files := append([]repoFile{}, group.files...)
	sort.Slice(files, func(left, right int) bool { return files[left].Path < files[right].Path })
	partByPath := make(map[string]parsedGGUFPart, len(parts))
	for _, part := range parts {
		if ValidateRepositoryPath(part.path) != nil || !strings.HasSuffix(part.path, ".gguf") {
			return Artifact{}, errInvalidGGUFArtifact
		}
		if _, duplicate := partByPath[part.path]; duplicate {
			return Artifact{}, errInvalidGGUFArtifact
		}
		if !validParsedGGUFPart(part) {
			return Artifact{}, errInvalidGGUFArtifact
		}
		partByPath[part.path] = part
	}

	artifactFiles := make([]ArtifactFile, 0, len(files))
	seenFiles := make(map[string]struct{}, len(files))
	orderedParts := make([]parsedGGUFPart, 0, len(files))
	var weightBytes uint64
	for _, file := range files {
		if ValidateRepositoryPath(file.Path) != nil || !strings.HasSuffix(file.Path, ".gguf") || file.Size == 0 {
			return Artifact{}, errInvalidGGUFArtifact
		}
		if _, duplicate := seenFiles[file.Path]; duplicate {
			return Artifact{}, errInvalidGGUFArtifact
		}
		seenFiles[file.Path] = struct{}{}
		part, present := partByPath[file.Path]
		if !present {
			return Artifact{}, errInvalidGGUFArtifact
		}
		orderedParts = append(orderedParts, part)
		if weightBytes > math.MaxUint64-file.Size {
			return Artifact{}, errInvalidGGUFArtifact
		}
		weightBytes += file.Size
		sourceURL, buildErr := buildHuggingFaceResolveURL(origin, repository.ID, repository.CommitSHA, file.Path)
		if buildErr != nil {
			return Artifact{}, errInvalidGGUFArtifact
		}
		artifactFiles = append(artifactFiles, ArtifactFile{
			Path:      file.Path,
			SizeBytes: file.Size,
			SourceURL: sourceURL,
		})
	}
	if len(partByPath) != len(seenFiles) {
		return Artifact{}, errInvalidGGUFArtifact
	}

	baseline := orderedParts[0]
	tensorTypes := make(map[uint32]struct{})
	tensorNames := make(map[string]struct{})
	for index, part := range orderedParts {
		if part.order != baseline.order || part.gguf.Version != baseline.gguf.Version {
			return Artifact{}, errInvalidGGUFArtifact
		}
		// The standard splitter stores model metadata in the first part only.
		// Additional metadata, if present, must agree with the first part.
		if index > 0 && !consistentGGUFMetadata(baseline, part) {
			return Artifact{}, errInvalidGGUFArtifact
		}
		if part.tensorNames != nil {
			if len(orderedParts) > 1 {
				if part.splitIndex == nil || *part.splitIndex != uint64(index) ||
					part.splitCount == nil || *part.splitCount != uint64(len(orderedParts)) ||
					part.splitTensors == nil || !equalUint64Pointers(part.splitTensors, baseline.splitTensors) {
					return Artifact{}, errInvalidGGUFArtifact
				}
			} else if part.splitCount != nil && *part.splitCount > 1 ||
				part.splitIndex != nil && *part.splitIndex != 0 {
				return Artifact{}, errInvalidGGUFArtifact
			}
			for name := range part.tensorNames {
				if _, exists := tensorNames[name]; exists {
					return Artifact{}, errInvalidGGUFArtifact
				}
				tensorNames[name] = struct{}{}
			}
			if len(tensorNames) > maxGGUFTensorCount {
				return Artifact{}, errInvalidGGUFArtifact
			}
		}
		for _, tensorType := range part.gguf.TensorTypes {
			tensorTypes[tensorType] = struct{}{}
		}
	}
	if len(orderedParts) > 1 && baseline.splitTensors != nil && *baseline.splitTensors != uint64(len(tensorNames)) {
		return Artifact{}, errInvalidGGUFArtifact
	}
	mergedTypes := make([]uint32, 0, len(tensorTypes))
	for tensorType := range tensorTypes {
		mergedTypes = append(mergedTypes, tensorType)
	}
	sort.Slice(mergedTypes, func(left, right int) bool { return mergedTypes[left] < mergedTypes[right] })
	gguf := cloneGGUFMetadata(baseline.gguf)
	gguf.TensorTypes = mergedTypes
	artifact := Artifact{
		ID:             group.id,
		Format:         FormatGGUF,
		RepositoryRole: repository.Role,
		Files:          artifactFiles,
		WeightBytes:    weightBytes,
		Model:          cloneModelMetadata(baseline.model),
		GGUF:           &gguf,
	}
	if artifactPath == "" || artifact.Validate() != nil {
		return Artifact{}, errInvalidGGUFArtifact
	}
	return artifact, nil
}

func validParsedGGUFPart(part parsedGGUFPart) bool {
	if part.model.Validate() != nil || part.gguf.Validate() != nil || part.model.Architectures == nil ||
		part.gguf.TensorTypes == nil {
		return false
	}
	switch part.gguf.Version {
	case 2:
		return part.order == ggufLittleEndian
	case 3:
		return part.order == ggufLittleEndian || part.order == ggufBigEndian
	default:
		return false
	}
}

func consistentGGUFMetadata(baseline, part parsedGGUFPart) bool {
	empty := ModelMetadata{Architectures: []string{}}
	return (equalGGUFModelMetadata(part.model, empty) || equalGGUFModelMetadata(part.model, baseline.model)) &&
		(part.gguf.FileType == nil || equalUint32Pointers(part.gguf.FileType, baseline.gguf.FileType)) &&
		(part.gguf.QuantizationVersion == nil || equalUint32Pointers(part.gguf.QuantizationVersion, baseline.gguf.QuantizationVersion))
}

func equalGGUFModelMetadata(left, right ModelMetadata) bool {
	return left.ModelType == right.ModelType &&
		left.DeclaredDType == right.DeclaredDType &&
		left.DeclaredQuantization == right.DeclaredQuantization &&
		left.UnsupportedLayout == right.UnsupportedLayout &&
		equalUint64Pointers(left.IntermediateSize, right.IntermediateSize) &&
		reflect.DeepEqual(left.Architectures, right.Architectures) &&
		equalUint64Pointers(left.ContextLength, right.ContextLength) &&
		equalUint64Pointers(left.LayerCount, right.LayerCount) &&
		equalUint64Pointers(left.HiddenSize, right.HiddenSize) &&
		equalUint64Pointers(left.AttentionHeadCount, right.AttentionHeadCount) &&
		equalUint64Pointers(left.KVHeadCount, right.KVHeadCount) &&
		equalUint64Pointers(left.KeyHeadDimension, right.KeyHeadDimension) &&
		equalUint64Pointers(left.ValueHeadDimension, right.ValueHeadDimension)
}

func equalUint64Pointers(left, right *uint64) bool {
	return left == nil && right == nil || left != nil && right != nil && *left == *right
}

func equalUint32Pointers(left, right *uint32) bool {
	return left == nil && right == nil || left != nil && right != nil && *left == *right
}

func classifyGGUFSplitName(path string) (ggufSplitNameKind, string, int, int) {
	matches := ggufSplitFilePattern.FindStringSubmatch(path)
	if len(matches) == 4 {
		index, indexErr := strconv.Atoi(matches[2])
		total, totalErr := strconv.Atoi(matches[3])
		if indexErr != nil || totalErr != nil {
			return ggufMalformedSplitName, "", 0, 0
		}
		return ggufCanonicalSplitName, matches[1], index, total
	}

	base := path
	if separator := strings.LastIndexByte(base, '/'); separator >= 0 {
		base = base[separator+1:]
	}
	if !strings.HasSuffix(base, ".gguf") {
		return ggufStandaloneName, "", 0, 0
	}
	stem := strings.TrimSuffix(base, ".gguf")
	leftToken, rightToken, boundary := finalGGUFSplitBoundaryTokens(stem)
	if boundary && (isMalformedGGUFShardToken(leftToken) || isMalformedGGUFShardToken(rightToken)) {
		return ggufMalformedSplitName, "", 0, 0
	}
	return ggufStandaloneName, "", 0, 0
}

func finalGGUFSplitBoundaryTokens(stem string) (string, string, bool) {
	for index := len(stem) - 3; index >= 0; index-- {
		if !isGGUFSplitSeparator(stem[index]) || asciiLower(stem[index+1]) != 'o' || asciiLower(stem[index+2]) != 'f' {
			continue
		}
		rightStart := index + 3
		if rightStart < len(stem) && !isGGUFSplitSeparator(stem[rightStart]) {
			continue
		}
		if rightStart < len(stem) {
			rightStart++
		}
		left := stem[:index]
		right := stem[rightStart:]
		if separator := strings.LastIndexAny(left, "-_"); separator >= 0 {
			left = left[separator+1:]
		}
		if separator := strings.IndexAny(right, "-_"); separator >= 0 {
			right = right[:separator]
		}
		return left, right, true
	}
	return "", "", false
}

func isMalformedGGUFShardToken(token string) bool {
	return token == "" || token[0] >= '0' && token[0] <= '9'
}

func isGGUFSplitSeparator(character byte) bool {
	return character == '-' || character == '_'
}

func asciiLower(character byte) byte {
	if character >= 'A' && character <= 'Z' {
		return character + ('a' - 'A')
	}
	return character
}

func ggufArtifactID(role RepositoryRole, path string) string {
	return string(role) + ":" + string(FormatGGUF) + ":" + path
}

func ggufReason(code ReasonCode, field string) Reason {
	message, ok := fixedReasonMessage(code)
	if !ok {
		return Reason{}
	}
	return Reason{Code: code, Field: field, Message: message}
}

func ggufDisposition(role RepositoryRole, sourceID string, code ReasonCode, field string) Disposition {
	return Disposition{
		RepositoryRole: role,
		SourceID:       sourceID,
		Format:         FormatGGUF,
		Status:         DispositionRejected,
		Reasons:        []Reason{ggufReason(code, field)},
	}
}

func allocateGGUFDispositions(
	role RepositoryRole,
	issues []ggufGroupingIssue,
	reserved map[string]struct{},
) []Disposition {
	sort.Slice(issues, func(left, right int) bool {
		if issues[left].sortKey != issues[right].sortKey {
			return issues[left].sortKey < issues[right].sortKey
		}
		if issues[left].code != issues[right].code {
			return issues[left].code < issues[right].code
		}
		return issues[left].field < issues[right].field
	})
	allocated := make(map[string]struct{}, len(issues))
	allocatedPaths := make(map[string]struct{}, len(issues))
	dispositions := make([]Disposition, 0, len(issues))
	next := 0
	for _, issue := range issues {
		sourceID := issue.preferredSource
		canonicalPath, canonicalErr := canonicalDispositionPath(sourceID, role, FormatGGUF)
		if canonicalErr != nil {
			sourceID = ""
		}
		if _, collision := allocated[sourceID]; collision {
			sourceID = ""
		}
		if _, collision := reserved[sourceID]; collision {
			sourceID = ""
		}
		if _, collision := reserved[canonicalPath]; collision {
			sourceID = ""
		}
		if _, collision := allocatedPaths[canonicalPath]; collision {
			sourceID = ""
		}
		for sourceID == "" {
			next++
			candidate := "invalid/gguf-candidate-" + strconv.Itoa(next) + ".gguf"
			if _, collision := reserved[candidate]; collision {
				continue
			}
			if _, collision := allocated[candidate]; collision {
				continue
			}
			if _, collision := allocatedPaths[candidate]; collision {
				continue
			}
			sourceID = candidate
			canonicalPath = candidate
		}
		allocated[sourceID] = struct{}{}
		allocatedPaths[canonicalPath] = struct{}{}
		dispositions = append(dispositions, ggufDisposition(role, sourceID, issue.code, issue.field))
	}
	return dispositions
}
