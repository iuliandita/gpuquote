package model

import (
	"encoding/json"
	"errors"
	"sort"
	"strings"
	"time"
)

const CurrentSchemaVersion = 1

const invalidProfileJSONMessage = "model profile is invalid"

type RepositoryRole string
type AccessState string
type ArtifactFormat string
type DispositionStatus string
type ReasonCode string
type FailureCode string

const (
	RepositoryPrimary      RepositoryRole = "primary"
	RepositoryExplicitGGUF RepositoryRole = "explicit_gguf"

	AccessPublic  AccessState = "public"
	AccessPrivate AccessState = "private"
	AccessGated   AccessState = "gated"

	FormatSafetensors ArtifactFormat = "safetensors"
	FormatGGUF        ArtifactFormat = "gguf"

	DispositionRejected DispositionStatus = "rejected"
	DispositionUnknown  DispositionStatus = "unknown"
)

const (
	ReasonUnsafePath          ReasonCode = "unsafe_path"
	ReasonMissingFile         ReasonCode = "missing_file"
	ReasonInvalidSize         ReasonCode = "invalid_size"
	ReasonDuplicateEntry      ReasonCode = "duplicate_entry"
	ReasonAmbiguousArtifact   ReasonCode = "ambiguous_artifact"
	ReasonUnsupportedFormat   ReasonCode = "unsupported_format"
	ReasonInvalidMetadata     ReasonCode = "invalid_metadata"
	ReasonMetadataMissing     ReasonCode = "metadata_missing"
	ReasonMetadataConflict    ReasonCode = "metadata_conflict"
	ReasonMetadataUnavailable ReasonCode = "metadata_unavailable"
	ReasonMetadataTooLarge    ReasonCode = "metadata_too_large"
	ReasonPickleUnsupported   ReasonCode = "pickle_unsupported"
	ReasonArithmeticOverflow  ReasonCode = "arithmetic_overflow"
)

const (
	ReasonMessageUnsafePath          = "repository path is unsafe"
	ReasonMessageMissingFile         = "required artifact file is missing"
	ReasonMessageInvalidSize         = "artifact size is invalid"
	ReasonMessageDuplicateEntry      = "artifact entry is duplicated"
	ReasonMessageAmbiguousArtifact   = "artifact selection is ambiguous"
	ReasonMessageUnsupportedFormat   = "artifact format is unsupported"
	ReasonMessageInvalidMetadata     = "artifact metadata is invalid"
	ReasonMessageMetadataMissing     = "required artifact metadata is missing"
	ReasonMessageMetadataConflict    = "artifact metadata conflicts across sources"
	ReasonMessageMetadataUnavailable = "artifact metadata could not be retrieved"
	ReasonMessageMetadataTooLarge    = "artifact metadata exceeds size limit"
	ReasonMessagePickleUnsupported   = "pickle-based weights are unsupported"
	ReasonMessageArithmeticOverflow  = "artifact size arithmetic overflow"
)

const (
	FailureInvalidRequest       FailureCode = "invalid_request"
	FailureAuthentication       FailureCode = "authentication"
	FailureNotFound             FailureCode = "not_found"
	FailureRateLimited          FailureCode = "rate_limited"
	FailureTimeout              FailureCode = "timeout"
	FailureRequestFailed        FailureCode = "request_failed"
	FailureUnavailable          FailureCode = "unavailable"
	FailureInvalidResponse      FailureCode = "invalid_response"
	FailureMetadataTooLarge     FailureCode = "metadata_too_large"
	FailureRevisionInconsistent FailureCode = "revision_inconsistent"
)

type Profile struct {
	SchemaVersion int           `json:"schema_version"`
	Repositories  []Repository  `json:"repositories"`
	Artifacts     []Artifact    `json:"artifacts"`
	Dispositions  []Disposition `json:"dispositions"`
	CollectedAt   time.Time     `json:"collected_at"`
}

type Repository struct {
	Role      RepositoryRole `json:"role"`
	ID        string         `json:"id"`
	CommitSHA string         `json:"commit_sha"`
	Access    AccessState    `json:"access"`
	SourceURL string         `json:"source_url"`
}

type Artifact struct {
	ID             string         `json:"id"`
	Format         ArtifactFormat `json:"format"`
	RepositoryRole RepositoryRole `json:"repository_role"`
	Files          []ArtifactFile `json:"files"`
	WeightBytes    uint64         `json:"weight_bytes"`
	Model          ModelMetadata  `json:"model"`
	GGUF           *GGUFMetadata  `json:"gguf,omitempty"`
}

type ArtifactFile struct {
	Path      string `json:"path"`
	SizeBytes uint64 `json:"size_bytes"`
	SourceURL string `json:"source_url"`
}

type ModelMetadata struct {
	ModelType            string   `json:"model_type,omitempty"`
	Architectures        []string `json:"architectures"`
	DeclaredDType        string   `json:"declared_dtype,omitempty"`
	DeclaredQuantization string   `json:"declared_quantization,omitempty"`
	ContextLength        *uint64  `json:"context_length,omitempty"`
	LayerCount           *uint64  `json:"layer_count,omitempty"`
	IntermediateSize     *uint64  `json:"intermediate_size,omitempty"`
	UnsupportedLayout    bool     `json:"unsupported_layout,omitempty"`
	HiddenSize           *uint64  `json:"hidden_size,omitempty"`
	AttentionHeadCount   *uint64  `json:"attention_head_count,omitempty"`
	KVHeadCount          *uint64  `json:"kv_head_count,omitempty"`
	KeyHeadDimension     *uint64  `json:"key_head_dimension,omitempty"`
	ValueHeadDimension   *uint64  `json:"value_head_dimension,omitempty"`
}

type GGUFMetadata struct {
	Version             uint32   `json:"version"`
	FileType            *uint32  `json:"file_type,omitempty"`
	QuantizationVersion *uint32  `json:"quantization_version,omitempty"`
	TensorTypes         []uint32 `json:"tensor_types"`
}

type Disposition struct {
	RepositoryRole RepositoryRole    `json:"repository_role"`
	SourceID       string            `json:"source_id"`
	Format         ArtifactFormat    `json:"format"`
	Status         DispositionStatus `json:"status"`
	Reasons        []Reason          `json:"reasons"`
}

type Reason struct {
	Code    ReasonCode `json:"code"`
	Field   string     `json:"field,omitempty"`
	Message string     `json:"message"`
}

type ResolutionError struct {
	Code              FailureCode `json:"code"`
	HTTPStatus        int         `json:"http_status,omitempty"`
	RetryAfterSeconds int64       `json:"retry_after_seconds,omitempty"`
}

func (p Profile) MarshalJSON() ([]byte, error) {
	type plainProfile Profile

	if err := p.validatePresentFields(); err != nil {
		return nil, errors.New(invalidProfileJSONMessage)
	}
	cloned := cloneProfile(p)
	sort.SliceStable(cloned.Repositories, func(left, right int) bool {
		return compareRepositories(cloned.Repositories[left], cloned.Repositories[right]) < 0
	})
	cloned.Artifacts = SortArtifacts(cloned.Artifacts)
	cloned.Dispositions = SortDispositions(cloned.Dispositions)
	return json.Marshal(plainProfile(cloned))
}

func (a Artifact) MarshalJSON() ([]byte, error) {
	type plainArtifact Artifact

	cloned := cloneArtifact(a)
	sortArtifactCollections(&cloned)
	return json.Marshal(plainArtifact(cloned))
}

func (m ModelMetadata) MarshalJSON() ([]byte, error) {
	type plainModelMetadata ModelMetadata

	cloned := cloneModelMetadata(m)
	sort.Strings(cloned.Architectures)
	return json.Marshal(plainModelMetadata(cloned))
}

func (g GGUFMetadata) MarshalJSON() ([]byte, error) {
	type plainGGUFMetadata GGUFMetadata

	cloned := cloneGGUFMetadata(g)
	sort.Slice(cloned.TensorTypes, func(left, right int) bool {
		return cloned.TensorTypes[left] < cloned.TensorTypes[right]
	})
	return json.Marshal(plainGGUFMetadata(cloned))
}

func (d Disposition) MarshalJSON() ([]byte, error) {
	type plainDisposition Disposition

	cloned := cloneDisposition(d)
	sortReasons(cloned.Reasons)
	return json.Marshal(plainDisposition(cloned))
}

func SortArtifacts(in []Artifact) []Artifact {
	out := make([]Artifact, len(in))
	for index, artifact := range in {
		out[index] = cloneArtifact(artifact)
		sortArtifactCollections(&out[index])
	}
	sort.SliceStable(out, func(left, right int) bool {
		return compareArtifacts(out[left], out[right]) < 0
	})
	return out
}

func SortDispositions(in []Disposition) []Disposition {
	out := make([]Disposition, len(in))
	for index, disposition := range in {
		out[index] = cloneDisposition(disposition)
		sortReasons(out[index].Reasons)
	}
	sort.SliceStable(out, func(left, right int) bool {
		return compareDispositions(out[left], out[right]) < 0
	})
	return out
}

func cloneProfile(profile Profile) Profile {
	cloned := profile
	cloned.Repositories = append([]Repository{}, profile.Repositories...)
	cloned.Artifacts = make([]Artifact, len(profile.Artifacts))
	for index, artifact := range profile.Artifacts {
		cloned.Artifacts[index] = cloneArtifact(artifact)
	}
	cloned.Dispositions = make([]Disposition, len(profile.Dispositions))
	for index, disposition := range profile.Dispositions {
		cloned.Dispositions[index] = cloneDisposition(disposition)
	}
	return cloned
}

func cloneArtifact(artifact Artifact) Artifact {
	cloned := artifact
	cloned.Files = append([]ArtifactFile{}, artifact.Files...)
	cloned.Model = cloneModelMetadata(artifact.Model)
	if artifact.GGUF != nil {
		gguf := cloneGGUFMetadata(*artifact.GGUF)
		cloned.GGUF = &gguf
	}
	return cloned
}

func cloneModelMetadata(metadata ModelMetadata) ModelMetadata {
	cloned := metadata
	cloned.Architectures = append([]string{}, metadata.Architectures...)
	cloned.ContextLength = cloneUint64Pointer(metadata.ContextLength)
	cloned.LayerCount = cloneUint64Pointer(metadata.LayerCount)
	cloned.HiddenSize = cloneUint64Pointer(metadata.HiddenSize)
	cloned.IntermediateSize = cloneUint64Pointer(metadata.IntermediateSize)
	cloned.AttentionHeadCount = cloneUint64Pointer(metadata.AttentionHeadCount)
	cloned.KVHeadCount = cloneUint64Pointer(metadata.KVHeadCount)
	cloned.KeyHeadDimension = cloneUint64Pointer(metadata.KeyHeadDimension)
	cloned.ValueHeadDimension = cloneUint64Pointer(metadata.ValueHeadDimension)
	return cloned
}

func cloneGGUFMetadata(metadata GGUFMetadata) GGUFMetadata {
	cloned := metadata
	cloned.FileType = cloneUint32Pointer(metadata.FileType)
	cloned.QuantizationVersion = cloneUint32Pointer(metadata.QuantizationVersion)
	cloned.TensorTypes = append([]uint32{}, metadata.TensorTypes...)
	return cloned
}

func cloneDisposition(disposition Disposition) Disposition {
	cloned := disposition
	cloned.Reasons = append([]Reason{}, disposition.Reasons...)
	return cloned
}

func cloneUint32Pointer(value *uint32) *uint32 {
	if value == nil {
		return nil
	}
	cloned := *value
	return &cloned
}

func cloneUint64Pointer(value *uint64) *uint64 {
	if value == nil {
		return nil
	}
	cloned := *value
	return &cloned
}

func sortArtifactCollections(artifact *Artifact) {
	sort.SliceStable(artifact.Files, func(left, right int) bool {
		return compareArtifactFiles(artifact.Files[left], artifact.Files[right]) < 0
	})
	sort.Strings(artifact.Model.Architectures)
	if artifact.GGUF != nil {
		sort.Slice(artifact.GGUF.TensorTypes, func(left, right int) bool {
			return artifact.GGUF.TensorTypes[left] < artifact.GGUF.TensorTypes[right]
		})
	}
}

func sortReasons(reasons []Reason) {
	sort.SliceStable(reasons, func(left, right int) bool {
		return compareReasons(reasons[left], reasons[right]) < 0
	})
}

func compareRepositories(left, right Repository) int {
	if comparison := strings.Compare(string(left.Role), string(right.Role)); comparison != 0 {
		return comparison
	}
	if comparison := strings.Compare(left.ID, right.ID); comparison != 0 {
		return comparison
	}
	if comparison := strings.Compare(left.CommitSHA, right.CommitSHA); comparison != 0 {
		return comparison
	}
	if comparison := strings.Compare(string(left.Access), string(right.Access)); comparison != 0 {
		return comparison
	}
	return strings.Compare(left.SourceURL, right.SourceURL)
}

func compareArtifacts(left, right Artifact) int {
	if comparison := strings.Compare(string(left.RepositoryRole), string(right.RepositoryRole)); comparison != 0 {
		return comparison
	}
	if comparison := strings.Compare(string(left.Format), string(right.Format)); comparison != 0 {
		return comparison
	}
	return strings.Compare(left.ID, right.ID)
}

func compareArtifactFiles(left, right ArtifactFile) int {
	if comparison := strings.Compare(left.Path, right.Path); comparison != 0 {
		return comparison
	}
	if left.SizeBytes < right.SizeBytes {
		return -1
	}
	if left.SizeBytes > right.SizeBytes {
		return 1
	}
	return strings.Compare(left.SourceURL, right.SourceURL)
}

func compareReasons(left, right Reason) int {
	if comparison := strings.Compare(string(left.Code), string(right.Code)); comparison != 0 {
		return comparison
	}
	if comparison := strings.Compare(left.Field, right.Field); comparison != 0 {
		return comparison
	}
	return strings.Compare(left.Message, right.Message)
}

func compareDispositions(left, right Disposition) int {
	if comparison := strings.Compare(string(left.RepositoryRole), string(right.RepositoryRole)); comparison != 0 {
		return comparison
	}
	if comparison := strings.Compare(left.SourceID, right.SourceID); comparison != 0 {
		return comparison
	}
	if comparison := strings.Compare(string(left.Format), string(right.Format)); comparison != 0 {
		return comparison
	}
	if comparison := strings.Compare(string(left.Status), string(right.Status)); comparison != 0 {
		return comparison
	}
	common := min(len(left.Reasons), len(right.Reasons))
	for index := 0; index < common; index++ {
		if comparison := compareReasons(left.Reasons[index], right.Reasons[index]); comparison != 0 {
			return comparison
		}
	}
	return len(left.Reasons) - len(right.Reasons)
}
