package fit

import (
	"fmt"
	"slices"
	"strings"

	"github.com/iuliandita/gpuquote/internal/model"
)

type Runtime string

const (
	VLLM     Runtime = "vllm"
	LlamaCPP Runtime = "llama.cpp"

	calculationVersion = "0.1"
)

type Accelerator struct {
	Model        string `json:"model"`
	Count        uint64 `json:"count"`
	MemoryPerGPU uint64 `json:"memory_per_gpu_bytes"`
}

type Bucket struct {
	Runtime            Runtime     `json:"runtime"`
	CalculationVersion string      `json:"calculation_version"`
	Accelerator        Accelerator `json:"accelerator"`
	ModelType          string      `json:"model_type"`
	Representation     string      `json:"representation"`
	Geometry           Geometry    `json:"geometry"`
}

type runtimeAdapter struct {
	runtime        Runtime
	representation func(model.Artifact) (string, ReasonCode)
	topology       func(Geometry, uint64) bool
	kvElementBytes uint64
}

func adapterFor(format model.ArtifactFormat) (runtimeAdapter, bool) {
	switch format {
	case model.FormatSafetensors:
		return runtimeAdapter{VLLM, vllmRepresentation, vllmTopology, 2}, true
	case model.FormatGGUF:
		return runtimeAdapter{LlamaCPP, llamaRepresentation, llamaTopology, 2}, true
	default:
		return runtimeAdapter{}, false
	}
}

func vllmRepresentation(artifact model.Artifact) (string, ReasonCode) {
	m := artifact.Model
	if m.ModelType == "" || len(m.Architectures) == 0 || m.DeclaredDType == "" {
		return "", ReasonRuntimeMetadata
	}
	var architecture string
	switch m.ModelType {
	case "llama":
		architecture = "LlamaForCausalLM"
	case "mistral":
		architecture = "MistralForCausalLM"
	case "qwen2":
		architecture = "Qwen2ForCausalLM"
	case "qwen3":
		architecture = "Qwen3ForCausalLM"
	}
	if m.UnsupportedLayout || architecture == "" || len(m.Architectures) != 1 || m.Architectures[0] != architecture {
		return "", ReasonRuntimeUnsupported
	}
	// v0.1 models explicit 16-bit KV and an unquantized 16-bit load.
	if m.DeclaredQuantization != "" {
		return "", ReasonRuntimeUnsupported
	}
	switch m.DeclaredDType {
	case "float16", "bfloat16":
		return m.DeclaredDType, ""
	default:
		return "", ReasonKVDType
	}
}

func vllmTopology(geometry Geometry, count uint64) bool {
	if count == 1 {
		return true
	}
	// Exclude KV-head replication and require even splits of attention,
	// hidden and feed-forward dimensions.
	return geometry.Intermediate > 0 && geometry.Intermediate%count == 0 &&
		geometry.HiddenSize%count == 0 && geometry.Heads%count == 0 && geometry.KVHeads%count == 0
}

func llamaRepresentation(artifact model.Artifact) (string, ReasonCode) {
	g := artifact.GGUF
	if artifact.Model.ModelType == "" || g == nil || g.FileType == nil || len(g.TensorTypes) == 0 {
		return "", ReasonRuntimeMetadata
	}
	switch artifact.Model.ModelType {
	case "llama", "qwen2", "qwen3":
		if artifact.Model.UnsupportedLayout {
			return "", ReasonRuntimeUnsupported
		}
	default:
		return "", ReasonRuntimeUnsupported
	}
	if g.Version != 2 && g.Version != 3 {
		return "", ReasonRuntimeUnsupported
	}
	// Restrict the calculation to F32, F16 and common Q4/Q5/Q8 and K-quants.
	// The private envelope must additionally cover the exact tensor types.
	switch *g.FileType {
	case 0, 1, 2, 3, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18:
	default:
		return "", ReasonRuntimeUnsupported
	}
	quantized := false
	types := slices.Clone(g.TensorTypes)
	slices.Sort(types)
	for _, tensor := range types {
		switch tensor {
		case 0, 1:
		case 2, 3, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15:
			quantized = true
		default:
			return "", ReasonRuntimeUnsupported
		}
	}
	var quantizationVersion uint32
	if g.QuantizationVersion != nil {
		quantizationVersion = *g.QuantizationVersion
	}
	if quantized && quantizationVersion == 0 {
		return "", ReasonRuntimeMetadata
	}
	if quantized != (*g.FileType > 1) {
		return "", ReasonRuntimeUnsupported
	}
	return fmt.Sprintf("gguf-v%d-filetype-%d-quantization-%d-tensors-%s", g.Version, *g.FileType, quantizationVersion,
		strings.Trim(fmt.Sprint(types), "[]")), ""
}

func llamaTopology(_ Geometry, count uint64) bool {
	// Full GPU offload on a single accelerator is the only modeled GGUF layout.
	return count == 1
}
