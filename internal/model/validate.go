package model

import (
	"encoding/json"
	"errors"
	"math"
	"net/url"
	"regexp"
	"strconv"
	"strings"
	"time"
	"unicode"
	"unicode/utf8"
)

const (
	maxRepositoryIDBytes   = 96
	maxRevisionBytes       = 256
	maxRepositoryPathBytes = 4096
	maxIdentifierBytes     = 128
	maxArchitectureBytes   = 256
	maxURLBytes            = 4096
)

var ggufSplitFilePattern = regexp.MustCompile(`^(.*)-([0-9]{5})-of-([0-9]{5})\.gguf$`)

type candidateKey struct {
	repositoryRole RepositoryRole
	format         ArtifactFormat
	path           string
}

func (p Profile) validatePresentFields() error {
	for _, repository := range p.Repositories {
		if err := repository.Validate(); err != nil {
			return err
		}
	}
	for _, artifact := range p.Artifacts {
		if err := artifact.Validate(); err != nil {
			return err
		}
	}
	for _, disposition := range p.Dispositions {
		if err := disposition.Validate(); err != nil {
			return err
		}
	}
	return nil
}

func (p Profile) Validate() error {
	if p.SchemaVersion != CurrentSchemaVersion {
		return errors.New("schema_version must be 1")
	}
	if p.CollectedAt.IsZero() || p.CollectedAt.Location() != time.UTC {
		return errors.New("collected_at must be nonzero UTC")
	}

	repositoryRoles := make(map[RepositoryRole]struct{}, len(p.Repositories))
	repositoryIDs := make(map[string]struct{}, len(p.Repositories))
	primaryCount := 0
	for _, repository := range p.Repositories {
		if err := repository.Validate(); err != nil {
			return err
		}
		if _, exists := repositoryRoles[repository.Role]; exists {
			return errors.New("repository roles must be unique")
		}
		repositoryRoles[repository.Role] = struct{}{}
		if _, exists := repositoryIDs[repository.ID]; exists {
			return errors.New("repository IDs must be unique")
		}
		repositoryIDs[repository.ID] = struct{}{}
		if repository.Role == RepositoryPrimary {
			primaryCount++
		}
	}
	if primaryCount != 1 {
		return errors.New("profile must include exactly one primary repository")
	}

	artifactIDs := make(map[string]struct{}, len(p.Artifacts))
	acceptedCandidates := make(map[candidateKey]struct{}, len(p.Artifacts))
	for _, artifact := range p.Artifacts {
		if _, exists := repositoryRoles[artifact.RepositoryRole]; !exists {
			return errors.New("artifact repository_role must reference a profile repository")
		}
		if err := artifact.Validate(); err != nil {
			return err
		}
		if _, exists := artifactIDs[artifact.ID]; exists {
			return errors.New("artifact IDs must be unique")
		}
		artifactIDs[artifact.ID] = struct{}{}
		artifactPath, err := validateArtifactID(artifact.ID, artifact.RepositoryRole, artifact.Format)
		if err != nil {
			return err
		}
		acceptedCandidates[candidateKey{
			repositoryRole: artifact.RepositoryRole,
			format:         artifact.Format,
			path:           artifactPath,
		}] = struct{}{}
	}

	dispositionKeys := make(map[candidateKey]struct{}, len(p.Dispositions))
	for _, disposition := range p.Dispositions {
		if _, exists := repositoryRoles[disposition.RepositoryRole]; !exists {
			return errors.New("disposition repository_role must reference a profile repository")
		}
		if err := disposition.Validate(); err != nil {
			return err
		}
		path, err := canonicalDispositionPath(disposition.SourceID, disposition.RepositoryRole, disposition.Format)
		if err != nil {
			return err
		}
		key := candidateKey{
			repositoryRole: disposition.RepositoryRole,
			format:         disposition.Format,
			path:           path,
		}
		if _, exists := acceptedCandidates[key]; exists {
			return errors.New("disposition must not match an accepted artifact")
		}
		if _, exists := dispositionKeys[key]; exists {
			return errors.New("dispositions must be unique by canonical candidate")
		}
		dispositionKeys[key] = struct{}{}
	}
	return nil
}

func (r Repository) Validate() error {
	if !isKnownRepositoryRole(r.Role) {
		return errors.New("repository role must be recognized")
	}
	if err := ValidateRepositoryID(r.ID); err != nil {
		return err
	}
	if err := ValidateCommitSHA(r.CommitSHA); err != nil {
		return err
	}
	if !isKnownAccessState(r.Access) {
		return errors.New("repository access must be recognized")
	}
	if !isSafeHTTPSURL(r.SourceURL) {
		return errors.New("repository source_url must be a safe HTTPS URL without credentials")
	}
	return nil
}

func (a Artifact) Validate() error {
	if !isKnownRepositoryRole(a.RepositoryRole) {
		return errors.New("artifact repository_role must be recognized")
	}
	if !isKnownArtifactFormat(a.Format) {
		return errors.New("artifact format must be recognized")
	}
	artifactPath, err := validateArtifactID(a.ID, a.RepositoryRole, a.Format)
	if err != nil {
		return err
	}
	if len(a.Files) == 0 {
		return errors.New("artifact must include at least one file")
	}

	paths := make(map[string]struct{}, len(a.Files))
	var total uint64
	for _, file := range a.Files {
		if err := file.Validate(); err != nil {
			return err
		}
		if _, exists := paths[file.Path]; exists {
			return errors.New("artifact file paths must be unique")
		}
		paths[file.Path] = struct{}{}
		if total > math.MaxUint64-file.SizeBytes {
			return errors.New("artifact file sizes overflow uint64")
		}
		total += file.SizeBytes
	}
	if a.WeightBytes == 0 || a.WeightBytes != total {
		return errors.New("artifact weight_bytes must equal the sum of file sizes")
	}
	if err := a.Model.Validate(); err != nil {
		return err
	}

	switch a.Format {
	case FormatSafetensors:
		if a.GGUF != nil {
			return errors.New("safetensors artifact must not include GGUF metadata")
		}
		if err := validateSafetensorsFiles(artifactPath, a.Files); err != nil {
			return err
		}
	case FormatGGUF:
		if a.GGUF == nil {
			return errors.New("GGUF artifact must include GGUF metadata")
		}
		if err := a.GGUF.Validate(); err != nil {
			return err
		}
		if err := validateGGUFFiles(artifactPath, a.Files); err != nil {
			return err
		}
	}
	return nil
}

func (f ArtifactFile) Validate() error {
	if err := ValidateRepositoryPath(f.Path); err != nil {
		return errors.New("artifact file path must be a safe repository-relative path")
	}
	if f.SizeBytes == 0 {
		return errors.New("artifact file size_bytes must be greater than zero")
	}
	if !isSafeHTTPSURL(f.SourceURL) {
		return errors.New("artifact file source_url must be a safe HTTPS URL without credentials")
	}
	return nil
}

func (m ModelMetadata) Validate() error {
	if m.ModelType != "" && !isNormalizedToken(m.ModelType) {
		return errors.New("model.model_type must be a normalized identifier when set")
	}
	if m.DeclaredDType != "" && !isNormalizedToken(m.DeclaredDType) {
		return errors.New("model.declared_dtype must be a normalized identifier when set")
	}
	if m.DeclaredQuantization != "" && !isNormalizedToken(m.DeclaredQuantization) {
		return errors.New("model.declared_quantization must be a normalized identifier when set")
	}
	architectures := make(map[string]struct{}, len(m.Architectures))
	for _, architecture := range m.Architectures {
		if !isSafeNonemptyString(architecture, maxArchitectureBytes) {
			return errors.New("model.architectures must contain safe nonempty strings")
		}
		if _, exists := architectures[architecture]; exists {
			return errors.New("model.architectures must be unique")
		}
		architectures[architecture] = struct{}{}
	}

	dimensions := []struct {
		name  string
		value *uint64
	}{
		{name: "model.context_length", value: m.ContextLength},
		{name: "model.layer_count", value: m.LayerCount},
		{name: "model.hidden_size", value: m.HiddenSize},
		{name: "model.intermediate_size", value: m.IntermediateSize},
		{name: "model.attention_head_count", value: m.AttentionHeadCount},
		{name: "model.kv_head_count", value: m.KVHeadCount},
		{name: "model.key_head_dimension", value: m.KeyHeadDimension},
		{name: "model.value_head_dimension", value: m.ValueHeadDimension},
	}
	for _, dimension := range dimensions {
		if dimension.value != nil && *dimension.value == 0 {
			return errors.New(dimension.name + " must be greater than zero when set")
		}
	}
	return nil
}

func (g GGUFMetadata) Validate() error {
	if g.Version == 0 {
		return errors.New("gguf.version must be greater than zero")
	}
	tensorTypes := make(map[uint32]struct{}, len(g.TensorTypes))
	for _, tensorType := range g.TensorTypes {
		if _, exists := tensorTypes[tensorType]; exists {
			return errors.New("gguf.tensor_types must be unique")
		}
		tensorTypes[tensorType] = struct{}{}
	}
	return nil
}

func (d Disposition) Validate() error {
	if !isKnownRepositoryRole(d.RepositoryRole) {
		return errors.New("disposition repository_role must be recognized")
	}
	if !isKnownArtifactFormat(d.Format) {
		return errors.New("disposition format must be recognized")
	}
	if _, err := canonicalDispositionPath(d.SourceID, d.RepositoryRole, d.Format); err != nil {
		return err
	}
	if d.Status != DispositionRejected && d.Status != DispositionUnknown {
		return errors.New("disposition status must be rejected or unknown")
	}
	if len(d.Reasons) == 0 {
		return errors.New("disposition must include at least one reason")
	}
	seenReasons := make(map[string]struct{}, len(d.Reasons))
	for _, reason := range d.Reasons {
		if err := reason.Validate(); err != nil {
			return err
		}
		key := string(reason.Code) + "\x00" + reason.Field
		if _, exists := seenReasons[key]; exists {
			return errors.New("disposition reasons must be unique by code and field")
		}
		seenReasons[key] = struct{}{}
	}
	return nil
}

func (r Reason) Validate() error {
	message, ok := fixedReasonMessage(r.Code)
	if !ok {
		return errors.New("reason code must be recognized")
	}
	if r.Field != "" && !isNormalizedIdentifier(r.Field) {
		return errors.New("reason field must be a normalized identifier when set")
	}
	if r.Message != message {
		return errors.New("reason message must match its code")
	}
	return nil
}

func (e ResolutionError) Validate() error {
	if _, ok := fixedFailureMessage(e.Code); !ok {
		return errors.New("resolution error code must be recognized")
	}
	if e.HTTPStatus != 0 && (e.HTTPStatus < 100 || e.HTTPStatus > 599) {
		return errors.New("resolution error HTTP status must be zero or between 100 and 599")
	}
	if e.RetryAfterSeconds < 0 {
		return errors.New("resolution error retry_after_seconds must be nonnegative")
	}
	return nil
}

func (e ResolutionError) Error() string {
	message, ok := fixedFailureMessage(e.Code)
	if !ok {
		return "resolution failed"
	}
	return message
}

func (e ResolutionError) MarshalJSON() ([]byte, error) {
	if err := e.Validate(); err != nil {
		return nil, errors.New("resolution error is invalid")
	}
	type plainResolutionError ResolutionError
	return json.Marshal(plainResolutionError(e))
}

func ValidateRepositoryID(value string) error {
	if len(value) == 0 || len(value) > maxRepositoryIDBytes || !utf8.ValidString(value) || strings.Contains(value, "\\") {
		return errors.New("repository ID must be a normalized owner/name")
	}
	parts := strings.Split(value, "/")
	if len(parts) != 2 || !isRepositoryIDPart(parts[0]) || !isRepositoryIDPart(parts[1]) {
		return errors.New("repository ID must be a normalized owner/name")
	}
	return nil
}

func ValidateRevision(value string) error {
	if len(value) == 0 || len(value) > maxRevisionBytes || !utf8.ValidString(value) || value == "@" || strings.HasPrefix(value, "/") || strings.HasSuffix(value, "/") || strings.HasSuffix(value, ".") {
		return errors.New("revision must be a normalized repository revision")
	}
	if strings.ContainsAny(value, "\\ ~^:?*[") || strings.Contains(value, "//") || strings.Contains(value, "..") || strings.Contains(value, "@{") {
		return errors.New("revision must be a normalized repository revision")
	}
	for _, character := range value {
		if isUnsafeRune(character) {
			return errors.New("revision must be a normalized repository revision")
		}
	}
	for _, part := range strings.Split(value, "/") {
		if part == "" || strings.HasPrefix(part, ".") || strings.HasSuffix(part, ".lock") {
			return errors.New("revision must be a normalized repository revision")
		}
	}
	return nil
}

func ValidateCommitSHA(value string) error {
	if len(value) != 40 {
		return errors.New("commit_sha must be a full lowercase hexadecimal SHA-1")
	}
	for _, character := range value {
		if (character < '0' || character > '9') && (character < 'a' || character > 'f') {
			return errors.New("commit_sha must be a full lowercase hexadecimal SHA-1")
		}
	}
	return nil
}

func ValidateRepositoryPath(value string) error {
	if len(value) == 0 || len(value) > maxRepositoryPathBytes || !utf8.ValidString(value) || strings.HasPrefix(value, "/") || strings.Contains(value, "\\") {
		return errors.New("repository path must be a safe slash-delimited relative path")
	}
	for _, character := range value {
		if isUnsafeRune(character) {
			return errors.New("repository path must be a safe slash-delimited relative path")
		}
	}
	for _, part := range strings.Split(value, "/") {
		if part == "" || part == "." || part == ".." {
			return errors.New("repository path must be a safe slash-delimited relative path")
		}
	}
	return nil
}

func validateArtifactID(id string, role RepositoryRole, format ArtifactFormat) (string, error) {
	parts := strings.SplitN(id, ":", 3)
	if len(parts) != 3 || parts[0] != string(role) || parts[1] != string(format) {
		return "", errors.New("artifact ID must match its role and format")
	}
	artifactPath := parts[2]
	if err := ValidateRepositoryPath(artifactPath); err != nil {
		return "", errors.New("artifact ID must match its role and format")
	}
	switch format {
	case FormatSafetensors:
		if role != RepositoryPrimary || (artifactPath != "model.safetensors" && artifactPath != "model.safetensors.index.json") {
			return "", errors.New("artifact ID must match its role and format")
		}
	case FormatGGUF:
		if role != RepositoryPrimary && role != RepositoryExplicitGGUF {
			return "", errors.New("artifact ID must match its role and format")
		}
	default:
		return "", errors.New("artifact ID must match its role and format")
	}
	return artifactPath, nil
}

func canonicalDispositionPath(sourceID string, role RepositoryRole, format ArtifactFormat) (string, error) {
	parts := strings.SplitN(sourceID, ":", 3)
	if len(parts) == 3 && isKnownRepositoryRole(RepositoryRole(parts[0])) && isKnownArtifactFormat(ArtifactFormat(parts[1])) {
		path, err := validateArtifactID(sourceID, role, format)
		if err != nil {
			return "", errors.New("disposition source_id must be a normalized artifact identifier or repository path")
		}
		return path, nil
	}
	if err := ValidateRepositoryPath(sourceID); err != nil {
		return "", errors.New("disposition source_id must be a normalized artifact identifier or repository path")
	}
	return sourceID, nil
}

func validateSafetensorsFiles(artifactPath string, files []ArtifactFile) error {
	if artifactPath == "model.safetensors" {
		if len(files) != 1 || files[0].Path != artifactPath {
			return errors.New("standalone safetensors artifact must contain model.safetensors")
		}
		return nil
	}
	for _, file := range files {
		if !strings.HasSuffix(file.Path, ".safetensors") {
			return errors.New("indexed safetensors artifact must contain only safetensors weight files")
		}
	}
	return nil
}

func validateGGUFFiles(artifactPath string, files []ArtifactFile) error {
	if strings.HasSuffix(strings.ToLower(artifactPath), ".gguf") {
		if len(files) != 1 || files[0].Path != artifactPath {
			return errors.New("standalone GGUF artifact must contain its identified file")
		}
		return nil
	}

	indexes := make(map[int]struct{}, len(files))
	total := 0
	for _, file := range files {
		matches := ggufSplitFilePattern.FindStringSubmatch(file.Path)
		if len(matches) != 4 || matches[1] != artifactPath {
			return errors.New("split GGUF artifact files must match the artifact prefix")
		}
		index, indexErr := strconv.Atoi(matches[2])
		fileTotal, totalErr := strconv.Atoi(matches[3])
		if indexErr != nil || totalErr != nil || fileTotal == 0 || index == 0 || index > fileTotal {
			return errors.New("split GGUF artifact files must use valid part numbers")
		}
		if total == 0 {
			total = fileTotal
		}
		if fileTotal != total {
			return errors.New("split GGUF artifact files must use one total part count")
		}
		indexes[index] = struct{}{}
	}
	if len(indexes) != total || len(files) != total {
		return errors.New("split GGUF artifact files must include every part exactly once")
	}
	return nil
}

func fixedReasonMessage(code ReasonCode) (string, bool) {
	switch code {
	case ReasonUnsafePath:
		return ReasonMessageUnsafePath, true
	case ReasonMissingFile:
		return ReasonMessageMissingFile, true
	case ReasonInvalidSize:
		return ReasonMessageInvalidSize, true
	case ReasonDuplicateEntry:
		return ReasonMessageDuplicateEntry, true
	case ReasonAmbiguousArtifact:
		return ReasonMessageAmbiguousArtifact, true
	case ReasonUnsupportedFormat:
		return ReasonMessageUnsupportedFormat, true
	case ReasonInvalidMetadata:
		return ReasonMessageInvalidMetadata, true
	case ReasonMetadataMissing:
		return ReasonMessageMetadataMissing, true
	case ReasonMetadataConflict:
		return ReasonMessageMetadataConflict, true
	case ReasonMetadataUnavailable:
		return ReasonMessageMetadataUnavailable, true
	case ReasonMetadataTooLarge:
		return ReasonMessageMetadataTooLarge, true
	case ReasonPickleUnsupported:
		return ReasonMessagePickleUnsupported, true
	case ReasonArithmeticOverflow:
		return ReasonMessageArithmeticOverflow, true
	default:
		return "", false
	}
}

func fixedFailureMessage(code FailureCode) (string, bool) {
	switch code {
	case FailureInvalidRequest:
		return "invalid request", true
	case FailureAuthentication:
		return "authentication failed", true
	case FailureNotFound:
		return "repository not found", true
	case FailureRateLimited:
		return "rate limited", true
	case FailureTimeout:
		return "request timed out", true
	case FailureRequestFailed:
		return "request failed", true
	case FailureUnavailable:
		return "service unavailable", true
	case FailureInvalidResponse:
		return "invalid response", true
	case FailureMetadataTooLarge:
		return "metadata exceeds size limit", true
	case FailureRevisionInconsistent:
		return "repository revision changed during resolution", true
	default:
		return "", false
	}
}

func isRepositoryIDPart(value string) bool {
	if value == "" || value[0] == '-' || value[0] == '.' || value[len(value)-1] == '-' || value[len(value)-1] == '.' || strings.Contains(value, "--") || strings.Contains(value, "..") {
		return false
	}
	for _, character := range value {
		if (character < 'a' || character > 'z') && (character < 'A' || character > 'Z') && (character < '0' || character > '9') && character != '-' && character != '_' && character != '.' {
			return false
		}
	}
	return true
}

func isKnownRepositoryRole(role RepositoryRole) bool {
	return role == RepositoryPrimary || role == RepositoryExplicitGGUF
}

func isKnownAccessState(access AccessState) bool {
	return access == AccessPublic || access == AccessPrivate || access == AccessGated
}

func isKnownArtifactFormat(format ArtifactFormat) bool {
	return format == FormatSafetensors || format == FormatGGUF
}

func isNormalizedToken(value string) bool {
	if len(value) == 0 || len(value) > maxIdentifierBytes || !utf8.ValidString(value) || value[0] < 'a' || value[0] > 'z' {
		return false
	}
	for _, character := range value {
		if (character < 'a' || character > 'z') && (character < '0' || character > '9') && character != '_' && character != '-' && character != '.' {
			return false
		}
	}
	return !strings.Contains(value, "..") && !strings.Contains(value, "--") && value[len(value)-1] != '.' && value[len(value)-1] != '-'
}

func isNormalizedIdentifier(value string) bool {
	if len(value) == 0 || len(value) > maxIdentifierBytes || !utf8.ValidString(value) {
		return false
	}
	for _, part := range strings.Split(value, ".") {
		if part == "" || part[0] < 'a' || part[0] > 'z' {
			return false
		}
		for _, character := range part {
			if (character < 'a' || character > 'z') && (character < '0' || character > '9') && character != '_' {
				return false
			}
		}
	}
	return true
}

func isSafeHTTPSURL(value string) bool {
	if !isSafeNonemptyString(value, maxURLBytes) {
		return false
	}
	parsed, err := url.Parse(value)
	if err != nil || parsed.Scheme != "https" || parsed.Hostname() == "" || parsed.User != nil || parsed.Opaque != "" || parsed.RawQuery != "" || parsed.Fragment != "" {
		return false
	}
	decodedPath, err := url.PathUnescape(parsed.EscapedPath())
	if err != nil || strings.Contains(decodedPath, "\\") {
		return false
	}
	relativePath := strings.TrimPrefix(decodedPath, "/")
	return relativePath == "" || ValidateRepositoryPath(relativePath) == nil
}

func isSafeNonemptyString(value string, limit int) bool {
	if value == "" || len(value) > limit || !utf8.ValidString(value) || strings.TrimSpace(value) == "" {
		return false
	}
	for _, character := range value {
		if isUnsafeRune(character) {
			return false
		}
	}
	return true
}

func isUnsafeRune(character rune) bool {
	return unicode.IsControl(character) || unicode.In(character, unicode.Cf, unicode.Zl, unicode.Zp)
}
