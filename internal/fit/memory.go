package fit

import (
	"math"
	"math/big"
	"math/bits"
	"strconv"

	"github.com/iuliandita/gpuquote/internal/model"
	"github.com/iuliandita/gpuquote/internal/workload"
)

type demand struct {
	tokens    uint64
	sequences uint64
}

func workloadDemand(profile workload.Profile, contextLength uint64) (demand, ReasonCode) {
	if profile.Validate() != nil {
		return demand{}, ReasonWorkload
	}
	if profile.Mode == workload.ModeBatch {
		return demand{tokens: contextLength, sequences: 1}, ""
	}
	tokens, ok := add(uint64(profile.InputTokens), uint64(profile.OutputTokens))
	if !ok {
		return demand{}, ReasonOverflow
	}
	sequences := max(1, uint64(profile.ConcurrentRequests))
	if profile.RequestsPerSecond > 0 {
		derived, reason := rateConcurrency(profile)
		if reason != "" {
			return demand{}, reason
		}
		sequences = max(sequences, derived)
	}
	return demand{tokens: tokens, sequences: sequences}, ""
}

func rateConcurrency(profile workload.Profile) (uint64, ReasonCode) {
	if profile.MaxTTFTMilliseconds <= 0 || profile.MinDecodeTokensPerSec <= 0 {
		return 0, ReasonConcurrency
	}
	// The shortest round-trip decimal is also the number exposed by workload JSON.
	// Keep it exact so a float rounding error cannot change the ceiling.
	rate, _ := new(big.Rat).SetString(strconv.FormatFloat(profile.RequestsPerSecond, 'g', -1, 64))
	decode, _ := new(big.Rat).SetString(strconv.FormatFloat(profile.MinDecodeTokensPerSec, 'g', -1, 64))
	duration := new(big.Rat).Quo(big.NewRat(profile.OutputTokens, 1), decode)
	duration.Add(duration, big.NewRat(profile.MaxTTFTMilliseconds, 1000))
	load := duration.Mul(duration, rate)
	ceiling, remainder := new(big.Int).QuoRem(load.Num(), load.Denom(), new(big.Int))
	if remainder.Sign() > 0 {
		ceiling.Add(ceiling, big.NewInt(1))
	}
	if !ceiling.IsUint64() {
		return 0, ReasonOverflow
	}
	return ceiling.Uint64(), ""
}

type Geometry struct {
	Layers         uint64 `json:"layers"`
	HiddenSize     uint64 `json:"hidden_size"`
	Intermediate   uint64 `json:"intermediate_size,omitempty"`
	Heads          uint64 `json:"attention_heads"`
	KVHeads        uint64 `json:"kv_heads"`
	KeyDimension   uint64 `json:"key_head_dimension"`
	ValueDimension uint64 `json:"value_head_dimension"`
}

func attentionGeometry(metadata model.ModelMetadata) (Geometry, ReasonCode) {
	shape := Geometry{
		Layers: value(metadata.LayerCount), HiddenSize: value(metadata.HiddenSize),
		Intermediate: value(metadata.IntermediateSize), Heads: value(metadata.AttentionHeadCount),
		KVHeads: value(metadata.KVHeadCount), KeyDimension: value(metadata.KeyHeadDimension),
		ValueDimension: value(metadata.ValueHeadDimension),
	}
	if shape.Layers == 0 || shape.HiddenSize == 0 || shape.Heads == 0 || shape.KVHeads == 0 {
		return Geometry{}, ReasonKVMissing
	}
	if shape.Heads%shape.KVHeads != 0 {
		return Geometry{}, ReasonKVDimensions
	}
	if shape.KeyDimension == 0 && shape.ValueDimension == 0 {
		if shape.HiddenSize%shape.Heads != 0 {
			return Geometry{}, ReasonKVDimensions
		}
		shape.KeyDimension = shape.HiddenSize / shape.Heads
		shape.ValueDimension = shape.KeyDimension
	}
	if shape.KeyDimension == 0 || shape.ValueDimension == 0 {
		return Geometry{}, ReasonKVMissing
	}
	return shape, ""
}

func kvBytes(shape Geometry, bytesPerElement uint64, demand demand) (uint64, bool) {
	width, ok := add(shape.KeyDimension, shape.ValueDimension)
	if !ok {
		return 0, false
	}
	return multiply(width, shape.Layers, shape.KVHeads, bytesPerElement, demand.tokens, demand.sequences)
}

func capacityBytes(gib float64) (uint64, ReasonCode) {
	if gib <= 0 || math.IsNaN(gib) || math.IsInf(gib, 0) {
		return 0, ReasonGPUMemory
	}
	bytes := math.Ldexp(gib, 30)
	if bytes >= 0x1p64 {
		return 0, ReasonOverflow
	}
	if bytes < 1 {
		return 0, ReasonGPUMemory
	}
	// Usable capacity is rounded down. Requirements are rounded up independently.
	return uint64(bytes), ""
}

func add(values ...uint64) (uint64, bool) {
	var total uint64
	for _, value := range values {
		sum, carry := bits.Add64(total, value, 0)
		if carry != 0 {
			return 0, false
		}
		total = sum
	}
	return total, true
}

func multiply(values ...uint64) (uint64, bool) {
	product := uint64(1)
	for _, value := range values {
		high, low := bits.Mul64(product, value)
		if high != 0 {
			return 0, false
		}
		product = low
	}
	return product, true
}

func ceilDivide(value, divisor uint64) uint64 {
	quotient := value / divisor
	if value%divisor != 0 {
		quotient++
	}
	return quotient
}

func value(pointer *uint64) uint64 {
	if pointer == nil {
		return 0
	}
	return *pointer
}
