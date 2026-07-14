package model

import (
	"bytes"
	"encoding/json"
	"errors"
	"io"
	"math"
	"net/url"
	"sort"
	"strconv"
	"strings"
	"unicode/utf8"
)

const (
	safetensorsSinglePath = "model.safetensors"
	safetensorsIndexPath  = "model.safetensors.index.json"
)

var errInvalidSafetensorsIndex = errors.New("safetensors index is invalid")

type safetensorsIndex struct {
	WeightMap map[string]string
}

func parseSafetensorsIndex(payload []byte) (safetensorsIndex, error) {
	if len(payload) == 0 || int64(len(payload)) > maxMetadataFileBytes || !utf8.Valid(payload) {
		return safetensorsIndex{}, errInvalidSafetensorsIndex
	}

	decoder := json.NewDecoder(bytes.NewReader(payload))
	opening, err := decoder.Token()
	if err != nil || opening != json.Delim('{') {
		return safetensorsIndex{}, errInvalidSafetensorsIndex
	}

	var weightMap map[string]string
	seenTopLevel := make(map[string]struct{})
	for decoder.More() {
		keyToken, tokenErr := decoder.Token()
		key, ok := keyToken.(string)
		if tokenErr != nil || !ok {
			return safetensorsIndex{}, errInvalidSafetensorsIndex
		}
		if _, duplicate := seenTopLevel[key]; duplicate {
			return safetensorsIndex{}, errInvalidSafetensorsIndex
		}
		seenTopLevel[key] = struct{}{}
		if key != "weight_map" {
			if skipErr := skipSafetensorsIndexValue(decoder); skipErr != nil {
				return safetensorsIndex{}, errInvalidSafetensorsIndex
			}
			continue
		}
		weightMap, err = decodeSafetensorsWeightMap(decoder)
		if err != nil {
			return safetensorsIndex{}, errInvalidSafetensorsIndex
		}
	}

	closing, err := decoder.Token()
	if err != nil || closing != json.Delim('}') {
		return safetensorsIndex{}, errInvalidSafetensorsIndex
	}
	if _, err := decoder.Token(); err != io.EOF {
		return safetensorsIndex{}, errInvalidSafetensorsIndex
	}
	if _, seenWeightMap := seenTopLevel["weight_map"]; !seenWeightMap || len(weightMap) == 0 {
		return safetensorsIndex{}, errInvalidSafetensorsIndex
	}

	return safetensorsIndex{WeightMap: weightMap}, nil
}

func decodeSafetensorsWeightMap(decoder *json.Decoder) (map[string]string, error) {
	opening, err := decoder.Token()
	if err != nil || opening != json.Delim('{') {
		return nil, errInvalidSafetensorsIndex
	}

	weightMap := make(map[string]string)
	uniqueShards := make(map[string]struct{})
	for decoder.More() {
		keyToken, tokenErr := decoder.Token()
		tensor, ok := keyToken.(string)
		if tokenErr != nil || !ok || !isSafeNonemptyString(tensor, maxRepositoryPathBytes) {
			return nil, errInvalidSafetensorsIndex
		}
		if _, duplicate := weightMap[tensor]; duplicate {
			return nil, errInvalidSafetensorsIndex
		}

		var raw json.RawMessage
		if decodeErr := decoder.Decode(&raw); decodeErr != nil || len(raw) == 0 || raw[0] != '"' {
			return nil, errInvalidSafetensorsIndex
		}
		var shard string
		if unmarshalErr := json.Unmarshal(raw, &shard); unmarshalErr != nil ||
			ValidateRepositoryPath(shard) != nil || !strings.HasSuffix(shard, ".safetensors") {
			return nil, errInvalidSafetensorsIndex
		}
		weightMap[tensor] = shard
		uniqueShards[shard] = struct{}{}
	}

	closing, err := decoder.Token()
	if err != nil || closing != json.Delim('}') || len(weightMap) == 0 || len(uniqueShards) == 0 {
		return nil, errInvalidSafetensorsIndex
	}
	return weightMap, nil
}

func skipSafetensorsIndexValue(decoder *json.Decoder) error {
	var ignored json.RawMessage
	if err := decoder.Decode(&ignored); err != nil {
		return errInvalidSafetensorsIndex
	}
	return nil
}

func enumerateSafetensors(
	repository Repository,
	files []repoFile,
	index *safetensorsIndex,
	metadata ModelMetadata,
) ([]Artifact, []Disposition) {
	artifacts := []Artifact{}
	dispositions := []Disposition{}

	if repository.Role != RepositoryPrimary {
		if repository.Role == RepositoryExplicitGGUF && repository.Validate() == nil {
			return artifacts, dispositions
		}
		return artifacts, []Disposition{safetensorsDisposition(
			safetensorsSingleArtifactID(),
			DispositionRejected,
			ReasonInvalidMetadata,
			"repository",
		)}
	}

	origin, validRepository := safetensorsRepositoryOrigin(repository)
	if !validRepository {
		return artifacts, []Disposition{safetensorsDisposition(
			safetensorsSingleArtifactID(),
			DispositionRejected,
			ReasonInvalidMetadata,
			"repository",
		)}
	}

	for _, file := range files {
		if ValidateRepositoryPath(file.Path) != nil {
			return artifacts, []Disposition{safetensorsDisposition(
				stableSafetensorsCatalogSource(files),
				DispositionRejected,
				ReasonUnsafePath,
				"files.path",
			)}
		}
	}

	catalog := make(map[string]repoFile, len(files))
	for _, file := range files {
		if _, duplicate := catalog[file.Path]; duplicate {
			return artifacts, []Disposition{safetensorsDisposition(
				stableSafetensorsCatalogSource(files),
				DispositionRejected,
				ReasonDuplicateEntry,
				"files.path",
			)}
		}
		catalog[file.Path] = file
	}

	referencedShards := safetensorsReferencedShards(index)
	indexFile, indexPresent := catalog[safetensorsIndexPath]
	_, rootReferencedByIndex := referencedShards[safetensorsSinglePath]
	rootRelationshipUnknown := indexPresent && (index == nil || len(index.WeightMap) == 0)

	metadataValid := metadata.Validate() == nil
	if single, present := catalog[safetensorsSinglePath]; present && !rootReferencedByIndex && !rootRelationshipUnknown {
		switch {
		case single.Size == 0:
			dispositions = append(dispositions, safetensorsDisposition(
				safetensorsSingleArtifactID(),
				DispositionRejected,
				ReasonInvalidSize,
				"files.size_bytes",
			))
		case !metadataValid:
			dispositions = append(dispositions, safetensorsDisposition(
				safetensorsSingleArtifactID(),
				DispositionRejected,
				ReasonInvalidMetadata,
				"model",
			))
		default:
			sourceURL, buildErr := buildHuggingFaceResolveURL(origin, repository.ID, repository.CommitSHA, single.Path)
			if buildErr != nil {
				dispositions = append(dispositions, safetensorsDisposition(
					safetensorsSingleArtifactID(),
					DispositionRejected,
					ReasonUnsafePath,
					"files.path",
				))
				break
			}
			artifacts = append(artifacts, Artifact{
				ID:             safetensorsSingleArtifactID(),
				Format:         FormatSafetensors,
				RepositoryRole: RepositoryPrimary,
				Files: []ArtifactFile{{
					Path:      single.Path,
					SizeBytes: single.Size,
					SourceURL: sourceURL,
				}},
				WeightBytes: single.Size,
				Model:       cloneModelMetadata(metadata),
			})
		}
	}

	switch {
	case index == nil && indexPresent:
		dispositions = append(dispositions, safetensorsDisposition(
			safetensorsIndexArtifactID(),
			DispositionUnknown,
			ReasonMetadataMissing,
			"model",
		))
	case index != nil && !indexPresent:
		dispositions = append(dispositions, safetensorsDisposition(
			safetensorsIndexArtifactID(),
			DispositionRejected,
			ReasonMissingFile,
			"files",
		))
	case index != nil && indexPresent:
		reasons := validateAndResolveSafetensorsIndex(
			origin,
			repository,
			catalog,
			indexFile,
			index,
			metadata,
			metadataValid,
			&artifacts,
		)
		if len(reasons) > 0 {
			dispositions = append(dispositions, safetensorsDispositionWithReasons(
				safetensorsIndexArtifactID(),
				DispositionRejected,
				reasons,
			))
		}
	}

	sourceAllocator := newSafetensorsSourceAllocator(catalog, dispositions)
	if !indexPresent || index != nil && len(index.WeightMap) > 0 {
		dispositions = append(dispositions, safetensorsUnindexedDispositions(catalog, referencedShards, sourceAllocator)...)
	}
	dispositions = append(dispositions, safetensorsLegacyDispositions(catalog, sourceAllocator)...)

	return SortArtifacts(artifacts), SortDispositions(dispositions)
}

func validateAndResolveSafetensorsIndex(
	origin string,
	repository Repository,
	catalog map[string]repoFile,
	indexFile repoFile,
	index *safetensorsIndex,
	metadata ModelMetadata,
	metadataValid bool,
	artifacts *[]Artifact,
) []Reason {
	reasons := []Reason{}
	if indexFile.Size == 0 {
		reasons = append(reasons, safetensorsReason(ReasonInvalidSize, "files.size_bytes"))
	}
	if index == nil || len(index.WeightMap) == 0 {
		reasons = append(reasons, safetensorsReason(ReasonInvalidMetadata, "model"))
		return normalizeSafetensorsReasons(reasons)
	}
	if !metadataValid {
		reasons = append(reasons, safetensorsReason(ReasonInvalidMetadata, "model"))
	}

	uniquePaths := make(map[string]struct{}, len(index.WeightMap))
	for tensor, path := range index.WeightMap {
		if !isSafeNonemptyString(tensor, maxRepositoryPathBytes) {
			reasons = append(reasons, safetensorsReason(ReasonInvalidMetadata, "model"))
		}
		if ValidateRepositoryPath(path) != nil {
			reasons = append(reasons, safetensorsReason(ReasonUnsafePath, "files.path"))
			continue
		}
		if !strings.HasSuffix(path, ".safetensors") {
			reasons = append(reasons, safetensorsReason(ReasonUnsupportedFormat, "format"))
			continue
		}
		uniquePaths[path] = struct{}{}
	}
	if len(uniquePaths) == 0 && len(reasons) == 0 {
		reasons = append(reasons, safetensorsReason(ReasonInvalidMetadata, "model"))
	}

	paths := make([]string, 0, len(uniquePaths))
	for path := range uniquePaths {
		paths = append(paths, path)
	}
	sort.Strings(paths)
	artifactFiles := make([]ArtifactFile, 0, len(paths))
	var total uint64
	for _, path := range paths {
		file, present := catalog[path]
		if !present {
			reasons = append(reasons, safetensorsReason(ReasonMissingFile, "files"))
			continue
		}
		if file.Size == 0 {
			reasons = append(reasons, safetensorsReason(ReasonInvalidSize, "files.size_bytes"))
			continue
		}
		if total > math.MaxUint64-file.Size {
			reasons = append(reasons, safetensorsReason(ReasonArithmeticOverflow, "weight_bytes"))
			continue
		}
		sourceURL, buildErr := buildHuggingFaceResolveURL(origin, repository.ID, repository.CommitSHA, path)
		if buildErr != nil {
			reasons = append(reasons, safetensorsReason(ReasonUnsafePath, "files.path"))
			continue
		}
		total += file.Size
		artifactFiles = append(artifactFiles, ArtifactFile{
			Path:      path,
			SizeBytes: file.Size,
			SourceURL: sourceURL,
		})
	}

	reasons = normalizeSafetensorsReasons(reasons)
	if len(reasons) != 0 {
		return reasons
	}
	*artifacts = append(*artifacts, Artifact{
		ID:             safetensorsIndexArtifactID(),
		Format:         FormatSafetensors,
		RepositoryRole: RepositoryPrimary,
		Files:          artifactFiles,
		WeightBytes:    total,
		Model:          cloneModelMetadata(metadata),
	})
	return reasons
}

func safetensorsReferencedShards(index *safetensorsIndex) map[string]struct{} {
	referenced := make(map[string]struct{})
	if index == nil {
		return referenced
	}
	for _, path := range index.WeightMap {
		if ValidateRepositoryPath(path) == nil && strings.HasSuffix(path, ".safetensors") {
			referenced[path] = struct{}{}
		}
	}
	return referenced
}

func safetensorsUnindexedDispositions(
	catalog map[string]repoFile,
	referenced map[string]struct{},
	sourceAllocator *safetensorsSourceAllocator,
) []Disposition {
	paths := []string{}
	for path := range catalog {
		if path == safetensorsSinglePath {
			continue
		}
		if _, indexed := referenced[path]; indexed {
			continue
		}
		if strings.HasSuffix(path, ".safetensors") {
			paths = append(paths, path)
		}
	}
	sort.Strings(paths)
	if len(paths) == 0 {
		return []Disposition{}
	}

	dispositions := make([]Disposition, 0, len(paths))
	for _, path := range paths {
		reasons := []Reason{}
		if catalog[path].Size == 0 {
			reasons = append(reasons, safetensorsReason(ReasonInvalidSize, "files.size_bytes"))
		}
		if len(paths) > 1 {
			reasons = append(reasons, safetensorsReason(ReasonAmbiguousArtifact, "files"))
		} else {
			reasons = append(reasons, safetensorsReason(ReasonUnsupportedFormat, "format"))
		}
		dispositions = append(dispositions, safetensorsDispositionWithReasons(
			sourceAllocator.allocate(path, "unindexed/safetensors", ".safetensors"),
			DispositionRejected,
			reasons,
		))
	}
	return dispositions
}

func safetensorsLegacyDispositions(
	catalog map[string]repoFile,
	sourceAllocator *safetensorsSourceAllocator,
) []Disposition {
	paths := make([]string, 0, len(catalog))
	for path := range catalog {
		if isPickleWeightPath(path) || isLegacyWeightPath(path) {
			paths = append(paths, path)
		}
	}
	sort.Strings(paths)

	dispositions := make([]Disposition, 0, len(paths))
	for _, path := range paths {
		code := ReasonUnsupportedFormat
		if isPickleWeightPath(path) {
			code = ReasonPickleUnsupported
		}
		dispositions = append(dispositions, safetensorsDisposition(
			sourceAllocator.allocate(path, "legacy/candidate", ""),
			DispositionRejected,
			code,
			"format",
		))
	}
	return dispositions
}

func isPickleWeightPath(path string) bool {
	base := path
	if separator := strings.LastIndexByte(base, '/'); separator >= 0 {
		base = base[separator+1:]
	}
	return base == "pytorch_model.bin" ||
		base == "pytorch_model.bin.index.json" ||
		base == "adapter_model.bin" ||
		strings.HasPrefix(base, "pytorch_model-") && strings.HasSuffix(base, ".bin")
}

func isLegacyWeightPath(path string) bool {
	base := path
	if separator := strings.LastIndexByte(base, '/'); separator >= 0 {
		base = base[separator+1:]
	}
	return base == "tf_model.h5" || base == "flax_model.msgpack"
}

func safetensorsRepositoryOrigin(repository Repository) (string, bool) {
	if repository.Validate() != nil {
		return "", false
	}
	parsed, err := url.Parse(repository.SourceURL)
	if err != nil {
		return "", false
	}
	origin := parsed.Scheme + "://" + parsed.Host
	expected, buildErr := buildHuggingFaceRepositoryURL(origin, repository.ID, repository.CommitSHA)
	if buildErr != nil || expected != repository.SourceURL {
		return "", false
	}
	return origin, true
}

func stableSafetensorsCatalogSource(files []repoFile) string {
	for _, file := range files {
		if file.Path == safetensorsSinglePath {
			return safetensorsSingleArtifactID()
		}
	}
	for _, file := range files {
		if file.Path == safetensorsIndexPath {
			return safetensorsIndexArtifactID()
		}
	}
	return safetensorsSingleArtifactID()
}

func safetensorsSingleArtifactID() string {
	return string(RepositoryPrimary) + ":" + string(FormatSafetensors) + ":" + safetensorsSinglePath
}

func safetensorsIndexArtifactID() string {
	return string(RepositoryPrimary) + ":" + string(FormatSafetensors) + ":" + safetensorsIndexPath
}

func safetensorsReason(code ReasonCode, field string) Reason {
	message, ok := fixedReasonMessage(code)
	if !ok {
		return Reason{}
	}
	return Reason{Code: code, Field: field, Message: message}
}

func safetensorsDisposition(
	sourceID string,
	status DispositionStatus,
	code ReasonCode,
	field string,
) Disposition {
	return safetensorsDispositionWithReasons(sourceID, status, []Reason{safetensorsReason(code, field)})
}

func safetensorsDispositionWithReasons(
	sourceID string,
	status DispositionStatus,
	reasons []Reason,
) Disposition {
	return Disposition{
		RepositoryRole: RepositoryPrimary,
		SourceID:       sourceID,
		Format:         FormatSafetensors,
		Status:         status,
		Reasons:        normalizeSafetensorsReasons(reasons),
	}
}

func normalizeSafetensorsReasons(reasons []Reason) []Reason {
	normalized := make([]Reason, 0, len(reasons))
	seen := make(map[string]struct{}, len(reasons))
	for _, reason := range reasons {
		key := string(reason.Code) + "\x00" + reason.Field
		if _, duplicate := seen[key]; duplicate {
			continue
		}
		seen[key] = struct{}{}
		normalized = append(normalized, reason)
	}
	sortReasons(normalized)
	return normalized
}

type safetensorsSourceAllocator struct {
	reserved  map[string]struct{}
	allocated map[string]struct{}
	next      map[string]int
}

func newSafetensorsSourceAllocator(
	catalog map[string]repoFile,
	dispositions []Disposition,
) *safetensorsSourceAllocator {
	allocator := &safetensorsSourceAllocator{
		reserved:  make(map[string]struct{}, len(catalog)),
		allocated: make(map[string]struct{}, len(dispositions)),
		next:      make(map[string]int),
	}
	for path := range catalog {
		allocator.reserved[path] = struct{}{}
	}
	for _, disposition := range dispositions {
		allocator.allocated[disposition.SourceID] = struct{}{}
	}
	return allocator
}

func (allocator *safetensorsSourceAllocator) allocate(
	preferred string,
	fallbackPrefix string,
	fallbackSuffix string,
) string {
	if !isCanonicalLookingSafetensorsSource(preferred) {
		if _, duplicate := allocator.allocated[preferred]; !duplicate {
			allocator.allocated[preferred] = struct{}{}
			return preferred
		}
	}

	for {
		allocator.next[fallbackPrefix]++
		candidate := fallbackPrefix + "-" + strconv.Itoa(allocator.next[fallbackPrefix]) + fallbackSuffix
		if ValidateRepositoryPath(candidate) != nil {
			continue
		}
		if _, collision := allocator.reserved[candidate]; collision {
			continue
		}
		if _, duplicate := allocator.allocated[candidate]; duplicate {
			continue
		}
		allocator.allocated[candidate] = struct{}{}
		return candidate
	}
}

func isCanonicalLookingSafetensorsSource(path string) bool {
	parts := strings.SplitN(path, ":", 3)
	return len(parts) == 3 &&
		isKnownRepositoryRole(RepositoryRole(parts[0])) &&
		isKnownArtifactFormat(ArtifactFormat(parts[1]))
}
