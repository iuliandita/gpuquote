package fit

import (
	"math"
	"reflect"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/iuliandita/gpuquote/internal/model"
	"github.com/iuliandita/gpuquote/internal/provider"
	"github.com/iuliandita/gpuquote/internal/workload"
)

var fixtureTime = time.Date(2031, 3, 5, 0, 0, 0, 0, time.UTC)

func uintPointer(value uint64) *uint64 { return &value }

func fixtureArtifact(weight uint64) model.Artifact {
	return model.Artifact{
		ID: "primary:safetensors:model.safetensors", Format: model.FormatSafetensors,
		RepositoryRole: model.RepositoryPrimary, WeightBytes: weight,
		Files: []model.ArtifactFile{{Path: "model.safetensors", SizeBytes: weight}},
		Model: model.ModelMetadata{
			ModelType: "llama", Architectures: []string{"LlamaForCausalLM"}, DeclaredDType: "float16",
			ContextLength: uintPointer(64), LayerCount: uintPointer(2), HiddenSize: uintPointer(64),
			IntermediateSize: uintPointer(128), AttentionHeadCount: uintPointer(8), KVHeadCount: uintPointer(4),
		},
	}
}

func fixtureProfile(name, commit string, artifacts ...model.Artifact) model.Profile {
	id := "synthetic/" + name
	repoURL := "https://hub.synthetic.test/" + id
	for i := range artifacts {
		artifacts[i].Files = slices.Clone(artifacts[i].Files)
		for j := range artifacts[i].Files {
			artifacts[i].Files[j].SourceURL = repoURL + "/resolve/" + commit + "/" + artifacts[i].Files[j].Path
		}
	}
	return model.Profile{
		SchemaVersion: 1, CollectedAt: fixtureTime,
		Repositories: []model.Repository{{
			Role: model.RepositoryPrimary, ID: id, CommitSHA: commit,
			Access: model.AccessPublic, SourceURL: repoURL + "/tree/" + commit,
		}},
		Artifacts: artifacts,
	}
}

func fixtureWorkload() workload.Profile {
	return workload.Profile{
		Preset: "synthetic", PresetVersion: 1, Mode: workload.ModeInteractive,
		InputTokens: 8, OutputTokens: 8, ConcurrentRequests: 2, ActiveHoursPerDay: 1,
	}
}

func fixtureEnvelope(t *testing.T, shape Accelerator, artifact model.Artifact) Envelope {
	t.Helper()
	adapter, _ := adapterFor(artifact.Format)
	evaluation := evaluateArtifact(adapter, artifact, fixtureWorkload(), shape, nil)
	if evaluation.Bucket == nil {
		t.Fatalf("no bucket for fixture: %#v", evaluation.Reasons)
	}
	return Envelope{
		Bucket: *evaluation.Bucket, Version: "synthetic-envelope", RuntimeVersion: "synthetic-runtime",
		LaunchProfile: "synthetic-launch", MaxSequenceTokens: 64, MaxSequences: 4, MaxWeightBytes: 40_000,
		WorkspacePerGPU: 100, ImbalancePerGPU: 10, ReservePerGPU: 100,
	}
}

func TestWorkloadDemand(t *testing.T) {
	for _, test := range []struct {
		name   string
		mutate func(*workload.Profile)
		want   demand
		reason ReasonCode
	}{
		{name: "explicit", mutate: func(*workload.Profile) {}, want: demand{16, 2}},
		{name: "rate dominates", mutate: func(p *workload.Profile) {
			p.RequestsPerSecond, p.MaxTTFTMilliseconds, p.MinDecodeTokensPerSec = 2, 500, 3
		}, want: demand{16, 7}},
		{name: "exact decimal boundary", mutate: func(p *workload.Profile) {
			p.ConcurrentRequests = 1
			p.RequestsPerSecond, p.MaxTTFTMilliseconds, p.MinDecodeTokensPerSec = 0.1, 2000, 1
		}, want: demand{16, 1}},
		{name: "explicit floor", mutate: func(p *workload.Profile) {
			p.ConcurrentRequests = 5
			p.RequestsPerSecond, p.MaxTTFTMilliseconds, p.MinDecodeTokensPerSec = 1, 500, 16
		}, want: demand{16, 5}},
		{name: "missing latency", mutate: func(p *workload.Profile) {
			p.RequestsPerSecond, p.MinDecodeTokensPerSec = 1, 16
		}, reason: ReasonConcurrency},
		{name: "missing decode", mutate: func(p *workload.Profile) {
			p.RequestsPerSecond, p.MaxTTFTMilliseconds = 1, 500
		}, reason: ReasonConcurrency},
		{name: "overflow", mutate: func(p *workload.Profile) {
			p.RequestsPerSecond, p.MaxTTFTMilliseconds, p.MinDecodeTokensPerSec = math.MaxFloat64, 500, 1
		}, reason: ReasonOverflow},
		{name: "batch uses one full context sequence", mutate: func(p *workload.Profile) {
			*p, _ = workload.Resolve("batch-job")
		}, want: demand{64, 1}},
	} {
		t.Run(test.name, func(t *testing.T) {
			profile := fixtureWorkload()
			test.mutate(&profile)
			got, reason := workloadDemand(profile, 64)
			if got != test.want || reason != test.reason {
				t.Fatalf("workloadDemand() = %v, %q, want %v, %q", got, reason, test.want, test.reason)
			}
		})
	}
}

func TestMemoryEvaluation(t *testing.T) {
	for _, test := range []struct {
		name   string
		mutate func(*model.Artifact, *workload.Profile, *Accelerator, *[]Envelope)
		status Status
		reason ReasonCode
	}{
		{name: "exact capacity", mutate: func(*model.Artifact, *workload.Profile, *Accelerator, *[]Envelope) {}, status: Feasible},
		{name: "over capacity by one", mutate: func(_ *model.Artifact, _ *workload.Profile, gpu *Accelerator, list *[]Envelope) {
			gpu.MemoryPerGPU--
			(*list)[0].Bucket.Accelerator = *gpu
		}, status: Infeasible, reason: ReasonCapacity},
		{name: "unvalidated envelope", mutate: func(_ *model.Artifact, _ *workload.Profile, _ *Accelerator, list *[]Envelope) {
			*list = nil
		}, status: Unknown, reason: ReasonEnvelope},
		{name: "multiple matching envelopes", mutate: func(_ *model.Artifact, _ *workload.Profile, _ *Accelerator, list *[]Envelope) {
			*list = append(*list, (*list)[0])
		}, status: Unknown, reason: ReasonEnvelope},
		{name: "outside envelope scope", mutate: func(_ *model.Artifact, p *workload.Profile, _ *Accelerator, _ *[]Envelope) {
			p.ConcurrentRequests = 5
		}, status: Unknown, reason: ReasonEnvelope},
		{name: "context exceeds regardless of gate", mutate: func(a *model.Artifact, _ *workload.Profile, _ *Accelerator, list *[]Envelope) {
			a.Model.ContextLength = uintPointer(15)
			*list = nil
		}, status: Infeasible, reason: ReasonContextExceeded},
		{name: "missing context", mutate: func(a *model.Artifact, _ *workload.Profile, _ *Accelerator, _ *[]Envelope) {
			a.Model.ContextLength = nil
		}, status: Unknown, reason: ReasonContextMissing},
		{name: "missing GPU memory", mutate: func(_ *model.Artifact, _ *workload.Profile, gpu *Accelerator, _ *[]Envelope) {
			gpu.MemoryPerGPU = 0
		}, status: Unknown, reason: ReasonGPUMemory},
		{name: "missing KV heads", mutate: func(a *model.Artifact, _ *workload.Profile, _ *Accelerator, _ *[]Envelope) {
			a.Model.KVHeadCount = nil
		}, status: Unknown, reason: ReasonKVMissing},
		{name: "non-divisible grouped attention", mutate: func(a *model.Artifact, _ *workload.Profile, _ *Accelerator, _ *[]Envelope) {
			a.Model.KVHeadCount = uintPointer(3)
		}, status: Unknown, reason: ReasonKVDimensions},
		{name: "KV replication would be required", mutate: func(a *model.Artifact, _ *workload.Profile, _ *Accelerator, _ *[]Envelope) {
			a.Model.KVHeadCount = uintPointer(1)
		}, status: Unknown, reason: ReasonTopology},
		{name: "FFN split would be uneven", mutate: func(a *model.Artifact, _ *workload.Profile, _ *Accelerator, _ *[]Envelope) {
			a.Model.IntermediateSize = uintPointer(65)
		}, status: Unknown, reason: ReasonTopology},
		{name: "specialized layout", mutate: func(a *model.Artifact, _ *workload.Profile, _ *Accelerator, _ *[]Envelope) {
			a.Model.UnsupportedLayout = true
		}, status: Unknown, reason: ReasonRuntimeUnsupported},
		{name: "unknown KV dtype", mutate: func(a *model.Artifact, _ *workload.Profile, _ *Accelerator, _ *[]Envelope) {
			a.Model.DeclaredDType = "float32"
		}, status: Unknown, reason: ReasonKVDType},
		{name: "KV overflow", mutate: func(a *model.Artifact, _ *workload.Profile, _ *Accelerator, _ *[]Envelope) {
			a.Model.LayerCount = uintPointer(math.MaxUint64)
		}, status: Unknown, reason: ReasonOverflow},
		{name: "required total overflow", mutate: func(_ *model.Artifact, _ *workload.Profile, _ *Accelerator, list *[]Envelope) {
			(*list)[0].WorkspacePerGPU = math.MaxUint64
		}, status: Unknown, reason: ReasonOverflow},
	} {
		t.Run(test.name, func(t *testing.T) {
			artifact := fixtureArtifact(20001)
			profile := fixtureWorkload()
			shape := Accelerator{"Synthetic GPU", 2, 14307}
			envelopes := []Envelope{fixtureEnvelope(t, shape, artifact)}
			test.mutate(&artifact, &profile, &shape, &envelopes)
			adapter, _ := adapterFor(artifact.Format)
			result := evaluateArtifact(adapter, artifact, profile, shape, envelopes)
			gotReason := ReasonCode("")
			if len(result.Reasons) > 0 {
				gotReason = result.Reasons[0].Code
			}
			if gotReason != test.reason || result.MemoryFit != test.status {
				t.Fatalf("verdict = %q/%q, want %q/%q", result.MemoryFit, gotReason, test.status, test.reason)
			}
			if result.MemoryFit == Feasible && (value(result.Memory.KVCacheBytes) != 8192 ||
				value(result.Memory.WeightsPerGPU) != 10001 || value(result.Memory.KVCachePerGPU) != 4096 ||
				value(result.Memory.RequiredPerGPU) != 14307 || value(result.Memory.RequiredAggregate) != 28614) {
				t.Errorf("incorrect memory breakdown: %#v", result.Memory)
			}
			if test.reason == ReasonEnvelope && (result.Memory.KVCacheBytes == nil || result.Memory.RequiredPerGPU != nil) {
				t.Errorf("expected KV estimate and no envelope bound: %#v", result.Memory)
			}
		})
	}
}

func TestLlamaCPPFullOffloadAndUnequalKVDimensions(t *testing.T) {
	artifact := fixtureArtifact(10000)
	fileType, quantizationVersion := uint32(15), uint32(2)
	artifact.Format = model.FormatGGUF
	artifact.GGUF = &model.GGUFMetadata{Version: 3, FileType: &fileType, QuantizationVersion: &quantizationVersion, TensorTypes: []uint32{12, 1}}
	artifact.Model.KeyHeadDimension = uintPointer(16)
	artifact.Model.ValueHeadDimension = uintPointer(8)
	adapter, _ := adapterFor(artifact.Format)
	shape := Accelerator{"Synthetic GPU", 1, 30000}
	envelope := fixtureEnvelope(t, shape, artifact)
	result := evaluateArtifact(adapter, artifact, fixtureWorkload(), shape, []Envelope{envelope})
	if result.MemoryFit != Feasible || value(result.Memory.KVCacheBytes) != 12288 || value(result.Memory.RequiredPerGPU) != 22498 {
		t.Fatalf("full GPU offload result = %#v", result)
	}
	shape.Count = 2
	result = evaluateArtifact(adapter, artifact, fixtureWorkload(), shape, []Envelope{envelope})
	if result.MemoryFit != Unknown || result.Reasons[0].Code != ReasonTopology {
		t.Fatalf("multi-GPU result = %#v", result)
	}
	shape.Count = 1
	artifact.GGUF.QuantizationVersion = nil
	result = evaluateArtifact(adapter, artifact, fixtureWorkload(), shape, []Envelope{envelope})
	if result.MemoryFit != Unknown || result.Reasons[0].Code != ReasonRuntimeMetadata {
		t.Fatalf("unknown quantization result = %#v", result)
	}
}

func TestEvaluateAcceptedOffersOrderAndMissingVRAM(t *testing.T) {
	profile := fixtureProfile("test", strings.Repeat("a", 40), fixtureArtifact(20001))
	makeOffer := func(name provider.Provider, id string, gib float64) provider.Disposition {
		return provider.Disposition{
			Status: provider.DispositionAccepted,
			Offer:  &provider.Offer{Provider: name, ProviderOfferID: id, GPUCount: 1, GPUModel: "Synthetic GPU", GPUMemoryGiB: gib},
		}
	}
	results := []provider.ProviderResult{
		{Provider: provider.ProviderVastAI, Dispositions: []provider.Disposition{makeOffer(provider.ProviderVastAI, "a", 16)}},
		{Provider: provider.ProviderLambda, Dispositions: []provider.Disposition{
			makeOffer(provider.ProviderLambda, "b", 32), {Status: provider.DispositionRejected},
			makeOffer(provider.ProviderLambda, "a", 0),
		}},
	}
	got := Evaluate(profile, fixtureWorkload(), results)
	if len(got) != 3 || got[0].Provider != provider.ProviderLambda || got[0].OfferID != "a" ||
		got[0].Reasons[0].Code != ReasonGPUMemory || got[1].OfferID != "b" || got[1].Reasons[0].Code != ReasonEnvelope ||
		got[2].Provider != provider.ProviderVastAI {
		t.Fatalf("unexpected evaluations: %#v", got)
	}
	slices.Reverse(results)
	slices.Reverse(results[0].Dispositions)
	if reversed := Evaluate(profile, fixtureWorkload(), results); !reflect.DeepEqual(got, reversed) {
		t.Fatal("input order changed evaluations")
	}
}

func TestCapacityConversion(t *testing.T) {
	if bytes, reason := capacityBytes(math.Ldexp(10.9, -30)); bytes != 10 || reason != "" {
		t.Fatalf("capacityBytes = %d, %s", bytes, reason)
	}
	if _, reason := capacityBytes(0x1p34); reason != ReasonOverflow {
		t.Fatalf("capacity overflow reason = %s", reason)
	}
}

func FuzzMemoryArithmetic(f *testing.F) {
	f.Add(uint64(20001), uint64(2), uint64(16))
	f.Add(uint64(math.MaxUint64), uint64(2), uint64(16))
	f.Fuzz(func(t *testing.T, bytes, count, tokens uint64) {
		if count == 0 || tokens == 0 {
			return
		}
		rounded := ceilDivide(bytes, count)
		if rounded != bytes/count && rounded-1 != bytes/count || (rounded == bytes/count) != (bytes%count == 0) {
			t.Fatal("round-up division lost or added bytes")
		}
		got, ok := kvBytes(Geometry{KeyDimension: 1, ValueDimension: 1, Layers: count, KVHeads: 1}, 2, demand{tokens, 1})
		wantOK := count <= math.MaxUint64/4/tokens
		if ok != wantOK || ok && got != 4*count*tokens {
			t.Fatal("incorrect KV arithmetic or overflow check")
		}
	})
}
