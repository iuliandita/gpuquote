package fit

import (
	"cmp"
	"slices"
	"strings"

	"github.com/iuliandita/gpuquote/internal/model"
	"github.com/iuliandita/gpuquote/internal/provider"
	"github.com/iuliandita/gpuquote/internal/workload"
)

type Status string

const (
	Feasible   Status = "feasible"
	Infeasible Status = "infeasible"
	Unknown    Status = "unknown"
)

type ReasonCode string

const (
	ReasonArtifact           ReasonCode = "artifact_invalid"
	ReasonRuntimeMetadata    ReasonCode = "runtime_metadata_missing"
	ReasonRuntimeUnsupported ReasonCode = "runtime_unsupported"
	ReasonWorkload           ReasonCode = "workload_invalid"
	ReasonContextMissing     ReasonCode = "model_context_missing"
	ReasonContextExceeded    ReasonCode = "model_context_exceeded"
	ReasonConcurrency        ReasonCode = "concurrency_inputs_missing"
	ReasonKVMissing          ReasonCode = "kv_dimensions_missing"
	ReasonKVDimensions       ReasonCode = "kv_dimensions_invalid"
	ReasonKVDType            ReasonCode = "kv_dtype_unsupported"
	ReasonGPUMemory          ReasonCode = "gpu_memory_missing"
	ReasonTopology           ReasonCode = "topology_unsupported"
	ReasonOverflow           ReasonCode = "arithmetic_overflow"
	ReasonEnvelope           ReasonCode = "envelope_unvalidated"
	ReasonCapacity           ReasonCode = "memory_capacity_exceeded"
)

type Reason struct {
	Code    ReasonCode `json:"code"`
	Message string     `json:"message"`
}

var reasonMessages = map[ReasonCode]string{
	ReasonArtifact:           "artifact completeness or metadata could not be verified",
	ReasonRuntimeMetadata:    "runtime compatibility requires additional structured artifact metadata",
	ReasonRuntimeUnsupported: "artifact architecture, layout, or quantization is outside the runtime calculation",
	ReasonWorkload:           "workload profile is invalid",
	ReasonContextMissing:     "model context limit is missing",
	ReasonContextExceeded:    "required sequence exceeds the model context limit",
	ReasonConcurrency:        "request rate requires positive time-to-first-token and decode targets",
	ReasonKVMissing:          "required attention dimensions are missing",
	ReasonKVDimensions:       "attention dimensions are not divisible for standard KV caching",
	ReasonKVDType:            "the vLLM calculation requires an explicit float16 or bfloat16 datatype",
	ReasonGPUMemory:          "usable GPU memory is missing from the offer",
	ReasonTopology:           "the accelerator shape is outside the runtime topology calculation",
	ReasonOverflow:           "memory or workload arithmetic exceeds uint64",
	ReasonEnvelope:           "no held-out validated envelope covers this runtime, accelerator shape, and workload",
	ReasonCapacity:           "the required memory bound exceeds advertised usable memory",
}

type Breakdown struct {
	WeightBytes       uint64  `json:"weight_bytes"`
	KVCacheBytes      *uint64 `json:"kv_cache_bytes"`
	WeightsPerGPU     *uint64 `json:"weights_per_gpu_bytes"`
	KVCachePerGPU     *uint64 `json:"kv_cache_per_gpu_bytes"`
	WorkspacePerGPU   *uint64 `json:"workspace_per_gpu_bytes"`
	ImbalancePerGPU   *uint64 `json:"topology_imbalance_per_gpu_bytes"`
	ReservePerGPU     *uint64 `json:"safety_reserve_per_gpu_bytes"`
	UsablePerGPU      *uint64 `json:"usable_per_gpu_bytes"`
	UsableAggregate   *uint64 `json:"usable_aggregate_bytes"`
	RequiredPerGPU    *uint64 `json:"required_per_gpu_bytes"`
	RequiredAggregate *uint64 `json:"required_aggregate_bytes"`
}

type Evaluation struct {
	Provider           provider.Provider    `json:"provider"`
	OfferID            string               `json:"offer_id"`
	Runtime            Runtime              `json:"runtime"`
	ArtifactSource     model.RepositoryRole `json:"artifact_source"`
	ArtifactID         string               `json:"artifact_id"`
	CalculationVersion string               `json:"calculation_version"`
	Bucket             *Bucket              `json:"bucket,omitempty"`
	EnvelopeVersion    string               `json:"envelope_version,omitempty"`
	RuntimeVersion     string               `json:"runtime_version,omitempty"`
	LaunchProfile      string               `json:"launch_profile,omitempty"`
	SequenceTokens     uint64               `json:"required_sequence_tokens,omitempty"`
	Sequences          uint64               `json:"required_simultaneous_sequences,omitempty"`
	MemoryFit          Status               `json:"memory_fit"`
	Memory             Breakdown            `json:"memory"`
	Reasons            []Reason             `json:"reasons"`
}

type Envelope struct {
	Bucket            Bucket `json:"bucket"`
	Version           string `json:"version"`
	RuntimeVersion    string `json:"runtime_version"`
	LaunchProfile     string `json:"launch_profile"`
	MaxSequenceTokens uint64 `json:"max_sequence_tokens"`
	MaxSequences      uint64 `json:"max_simultaneous_sequences"`
	MaxWeightBytes    uint64 `json:"max_weight_bytes"`
	WorkspacePerGPU   uint64 `json:"workspace_per_gpu_bytes"`
	ImbalancePerGPU   uint64 `json:"topology_imbalance_per_gpu_bytes"`
	ReservePerGPU     uint64 `json:"safety_reserve_per_gpu_bytes"`
}

// Only frozen envelopes whose exact values and scope passed the held-out gate
// belong here. The production list is empty until measured evidence exists.
var validatedEnvelopes = [...]Envelope{}

func Evaluate(profile model.Profile, workloadProfile workload.Profile, results []provider.ProviderResult) []Evaluation {
	return evaluateOffers(profile, workloadProfile, results, validatedEnvelopes[:])
}

func evaluateOffers(profile model.Profile, workloadProfile workload.Profile, results []provider.ProviderResult, envelopes []Envelope) []Evaluation {
	evaluations := []Evaluation{}
	profileValid := profile.Validate() == nil
	for _, result := range results {
		for _, disposition := range result.Dispositions {
			if disposition.Status != provider.DispositionAccepted || disposition.Offer == nil {
				continue
			}
			offer := disposition.Offer
			accelerator, shapeReason := offerShape(*offer)
			for _, artifact := range profile.Artifacts {
				adapter, ok := adapterFor(artifact.Format)
				if !ok {
					continue
				}
				evaluation := newEvaluation(adapter, artifact)
				switch {
				case !profileValid:
					evaluation.setVerdict(Unknown, ReasonArtifact)
				case shapeReason != "":
					evaluation.setVerdict(Unknown, shapeReason)
				default:
					evaluation = evaluateArtifact(adapter, artifact, workloadProfile, accelerator, envelopes)
				}
				evaluation.Provider = offer.Provider
				evaluation.OfferID = offer.ProviderOfferID
				evaluations = append(evaluations, evaluation)
			}
		}
	}
	slices.SortFunc(evaluations, func(left, right Evaluation) int {
		return cmp.Or(
			cmp.Compare(left.Provider, right.Provider),
			cmp.Compare(left.OfferID, right.OfferID),
			cmp.Compare(left.Runtime, right.Runtime),
			cmp.Compare(left.ArtifactSource, right.ArtifactSource),
			cmp.Compare(left.ArtifactID, right.ArtifactID),
		)
	})
	return evaluations
}

func offerShape(offer provider.Offer) (Accelerator, ReasonCode) {
	physical, reason := capacityBytes(offer.GPUMemoryGiB)
	if reason != "" {
		return Accelerator{}, reason
	}
	if offer.GPUCount <= 0 || strings.TrimSpace(offer.GPUModel) == "" {
		return Accelerator{}, ReasonTopology
	}
	return Accelerator{Model: offer.GPUModel, Count: uint64(offer.GPUCount), MemoryPerGPU: physical}, ""
}

func newEvaluation(adapter runtimeAdapter, artifact model.Artifact) Evaluation {
	return Evaluation{
		Runtime: adapter.runtime, ArtifactSource: artifact.RepositoryRole, ArtifactID: artifact.ID,
		CalculationVersion: calculationVersion,
		Memory:             Breakdown{WeightBytes: artifact.WeightBytes},
	}
}

func evaluateArtifact(adapter runtimeAdapter, artifact model.Artifact, workloadProfile workload.Profile, accelerator Accelerator, envelopes []Envelope) Evaluation {
	result := newEvaluation(adapter, artifact)
	reason := calculate(&result, adapter, artifact, workloadProfile, accelerator, envelopes)
	switch reason {
	case "":
		result.setVerdict(Feasible, "")
	case ReasonContextExceeded, ReasonCapacity:
		result.setVerdict(Infeasible, reason)
	default:
		result.setVerdict(Unknown, reason)
	}
	return result
}

func calculate(result *Evaluation, adapter runtimeAdapter, artifact model.Artifact, workloadProfile workload.Profile, accelerator Accelerator, envelopes []Envelope) ReasonCode {
	if accelerator.Count == 0 || accelerator.Model == "" {
		return ReasonTopology
	}
	if accelerator.MemoryPerGPU == 0 {
		return ReasonGPUMemory
	}
	result.Memory.UsablePerGPU = &accelerator.MemoryPerGPU
	usable, ok := multiply(accelerator.MemoryPerGPU, accelerator.Count)
	if !ok {
		return ReasonOverflow
	}
	result.Memory.UsableAggregate = &usable
	if artifact.WeightBytes == 0 {
		return ReasonArtifact
	}
	representation, reason := adapter.representation(artifact)
	if reason != "" {
		return reason
	}
	contextLength := value(artifact.Model.ContextLength)
	if contextLength == 0 {
		return ReasonContextMissing
	}
	geometry, reason := attentionGeometry(artifact.Model)
	if reason != "" {
		return reason
	}
	if !adapter.topology(geometry, accelerator.Count) {
		return ReasonTopology
	}
	demand, reason := workloadDemand(workloadProfile, contextLength)
	if reason != "" {
		return reason
	}
	result.SequenceTokens, result.Sequences = demand.tokens, demand.sequences
	if demand.tokens > contextLength {
		return ReasonContextExceeded
	}
	kv, ok := kvBytes(geometry, adapter.kvElementBytes, demand)
	if !ok {
		return ReasonOverflow
	}
	kvPerGPU := ceilDivide(kv, accelerator.Count)
	weightsPerGPU := ceilDivide(artifact.WeightBytes, accelerator.Count)
	result.Memory.KVCacheBytes = &kv
	result.Memory.WeightsPerGPU = &weightsPerGPU
	result.Memory.KVCachePerGPU = &kvPerGPU
	bucket := Bucket{
		Runtime: adapter.runtime, CalculationVersion: calculationVersion, Accelerator: accelerator,
		ModelType: artifact.Model.ModelType, Representation: representation, Geometry: geometry,
	}
	result.Bucket = &bucket
	envelope, ok := findEnvelope(envelopes, bucket, demand, artifact.WeightBytes)
	if !ok {
		return ReasonEnvelope
	}
	result.EnvelopeVersion, result.RuntimeVersion = envelope.Version, envelope.RuntimeVersion
	result.LaunchProfile = envelope.LaunchProfile
	result.Memory.WorkspacePerGPU = &envelope.WorkspacePerGPU
	result.Memory.ImbalancePerGPU = &envelope.ImbalancePerGPU
	result.Memory.ReservePerGPU = &envelope.ReservePerGPU
	required, ok := add(weightsPerGPU, kvPerGPU, envelope.WorkspacePerGPU, envelope.ImbalancePerGPU, envelope.ReservePerGPU)
	if !ok {
		return ReasonOverflow
	}
	result.Memory.RequiredPerGPU = &required
	requiredTotal, ok := multiply(required, accelerator.Count)
	if !ok {
		return ReasonOverflow
	}
	result.Memory.RequiredAggregate = &requiredTotal
	if required > accelerator.MemoryPerGPU || requiredTotal > usable {
		return ReasonCapacity
	}
	return ""
}

func (result *Evaluation) setVerdict(status Status, reason ReasonCode) {
	result.MemoryFit = status
	result.Reasons = []Reason{}
	if reason != "" {
		result.Reasons = append(result.Reasons, Reason{Code: reason, Message: reasonMessages[reason]})
	}
}

func findEnvelope(envelopes []Envelope, bucket Bucket, demand demand, weight uint64) (Envelope, bool) {
	var match Envelope
	matches := 0
	for _, candidate := range envelopes {
		if candidate.Bucket != bucket || !validEnvelope(candidate) ||
			demand.tokens > candidate.MaxSequenceTokens || demand.sequences > candidate.MaxSequences || weight > candidate.MaxWeightBytes {
			continue
		}
		match = candidate
		matches++
	}
	return match, matches == 1
}

func validEnvelope(envelope Envelope) bool {
	return strings.TrimSpace(envelope.Version) != "" && strings.TrimSpace(envelope.RuntimeVersion) != "" &&
		strings.TrimSpace(envelope.LaunchProfile) != "" && envelope.MaxSequenceTokens > 0 &&
		envelope.MaxSequences > 0 && envelope.MaxWeightBytes > 0 &&
		envelope.WorkspacePerGPU > 0 && envelope.ReservePerGPU > 0
}
