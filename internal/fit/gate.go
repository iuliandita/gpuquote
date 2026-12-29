package fit

import (
	"fmt"
	"net/url"
	"slices"
	"strings"
	"time"

	"github.com/iuliandita/gpuquote/internal/model"
	"github.com/iuliandita/gpuquote/internal/workload"
)

type GateManifest struct {
	SchemaVersion int           `json:"schema_version"`
	Envelope      Envelope      `json:"envelope"`
	FrozenAt      time.Time     `json:"frozen_at"`
	Calibration   []Observation `json:"calibration"`
	HeldOut       []Observation `json:"held_out"`
}

type Observation struct {
	RecordedAt       time.Time        `json:"recorded_at"`
	Model            model.Profile    `json:"model"`
	ArtifactID       string           `json:"artifact_id"`
	Workload         workload.Profile `json:"workload"`
	Accelerator      Accelerator      `json:"accelerator"`
	Launch           Launch           `json:"launch"`
	Outcome          LoadOutcome      `json:"outcome"`
	ReachedTarget    bool             `json:"reached_target"`
	PeakMemoryPerGPU []uint64         `json:"peak_memory_per_gpu_bytes"`
}

type LoadOutcome string

const (
	Loaded      LoadOutcome = "loaded"
	OutOfMemory LoadOutcome = "out_of_memory"
	LoadFailed  LoadOutcome = "failed"
)

type Launch struct {
	RuntimeVersion  string   `json:"runtime_version"`
	Profile         string   `json:"profile"`
	Arguments       []string `json:"arguments"`
	SequenceTokens  uint64   `json:"sequence_tokens"`
	Sequences       uint64   `json:"simultaneous_sequences"`
	KVDataType      string   `json:"kv_dtype"`
	TensorParallel  uint64   `json:"tensor_parallel"`
	FullGPUOffload  bool     `json:"full_gpu_offload"`
	CPUOffloadBytes uint64   `json:"cpu_offload_bytes"`
	KVOffloadBytes  uint64   `json:"kv_offload_bytes"`
}

type GateResult struct {
	Passed         bool `json:"passed"`
	HeldOut        int  `json:"held_out"`
	Successful     int  `json:"successful"`
	MemoryBoundary int  `json:"memory_boundary_or_oom"`
	NearBoundary   int  `json:"near_predicted_boundary"`
	FalseFeasible  int  `json:"false_feasible"`
	FalseNegatives int  `json:"false_negatives"`
}

type measuredArtifact struct {
	commit   string
	artifact string
}

type measuredCase struct {
	artifact  measuredArtifact
	tokens    uint64
	sequences uint64
}

// CheckGate evaluates offline evidence against the same calculation used by fit.
// A passing result requires a reviewed source change to publish the frozen constants.
func CheckGate(manifest GateManifest) (GateResult, error) {
	if manifest.SchemaVersion != 1 || manifest.FrozenAt.IsZero() || !validEnvelope(manifest.Envelope) {
		return GateResult{}, fmt.Errorf("invalid gate schema or frozen envelope")
	}
	calibration := make(map[measuredArtifact]bool)
	for index, observation := range manifest.Calibration {
		artifact, _, err := evaluateObservation(manifest.Envelope, observation)
		if err != nil || observation.RecordedAt.IsZero() || observation.RecordedAt.After(manifest.FrozenAt) {
			return GateResult{}, fmt.Errorf("invalid calibration observation %d", index+1)
		}
		calibration[artifact] = true
	}

	result := GateResult{HeldOut: len(manifest.HeldOut)}
	cases := make(map[measuredCase]bool)
	successfulBoundary := 0
	for index, observation := range manifest.HeldOut {
		artifact, prediction, err := evaluateObservation(manifest.Envelope, observation)
		if err != nil || !observation.RecordedAt.After(manifest.FrozenAt) {
			return GateResult{}, fmt.Errorf("invalid held-out observation %d", index+1)
		}
		key := measuredCase{artifact, prediction.SequenceTokens, prediction.Sequences}
		if calibration[artifact] || cases[key] {
			return GateResult{}, fmt.Errorf("calibration overlap or duplicate in held-out observation %d", index+1)
		}
		cases[key] = true

		loaded := observation.Outcome == Loaded && observation.ReachedTarget
		if loaded {
			result.Successful++
		}
		peak := maxPeak(observation.PeakMemoryPerGPU)
		physical := observation.Accelerator.MemoryPerGPU
		if observation.Outcome == OutOfMemory || nearBoundary(peak, physical) {
			result.MemoryBoundary++
			if loaded {
				successfulBoundary++
			}
		}
		if nearBoundary(*prediction.Memory.RequiredPerGPU, physical) {
			result.NearBoundary++
		}
		if prediction.MemoryFit == Feasible && !loaded {
			result.FalseFeasible++
		}
		if prediction.MemoryFit == Infeasible && loaded {
			result.FalseNegatives++
		}
	}
	result.Passed = result.FalseFeasible == 0 && result.Successful > 0 && result.MemoryBoundary > 0 && result.NearBoundary > 0 &&
		result.Successful > result.FalseNegatives && result.Successful+result.MemoryBoundary-successfulBoundary > 1
	return result, nil
}

func evaluateObservation(envelope Envelope, observation Observation) (measuredArtifact, Evaluation, error) {
	invalid := fmt.Errorf("observation is outside the frozen calculation")
	if observation.Model.Validate() != nil || observation.Accelerator != envelope.Bucket.Accelerator ||
		!validMeasurement(observation) {
		return measuredArtifact{}, Evaluation{}, invalid
	}
	var artifact model.Artifact
	for _, candidate := range observation.Model.Artifacts {
		if candidate.ID == observation.ArtifactID {
			artifact = candidate
			break
		}
	}
	adapter, ok := adapterFor(artifact.Format)
	if !ok {
		return measuredArtifact{}, Evaluation{}, invalid
	}
	prediction := evaluateArtifact(adapter, artifact, observation.Workload, observation.Accelerator, []Envelope{envelope})
	if prediction.Bucket == nil || *prediction.Bucket != envelope.Bucket ||
		prediction.Memory.RequiredPerGPU == nil || prediction.Memory.RequiredAggregate == nil ||
		!matchesLaunch(observation.Launch, envelope, prediction) {
		return measuredArtifact{}, Evaluation{}, invalid
	}
	for _, repository := range observation.Model.Repositories {
		if repository.Role == artifact.RepositoryRole {
			identity, ok := pinnedArtifactIdentity(repository, artifact)
			if ok {
				return identity, prediction, nil
			}
			break
		}
	}
	return measuredArtifact{}, Evaluation{}, invalid
}

func pinnedArtifactIdentity(repository model.Repository, artifact model.Artifact) (measuredArtifact, bool) {
	source, err := url.Parse(repository.SourceURL)
	basePath := "/" + repository.ID
	if err != nil || source.Path != basePath+"/tree/"+repository.CommitSHA {
		return measuredArtifact{}, false
	}
	names := make([]string, len(artifact.Files))
	for index, file := range artifact.Files {
		fileURL, err := url.Parse(file.SourceURL)
		if err != nil || fileURL.Host != source.Host ||
			fileURL.Path != basePath+"/resolve/"+repository.CommitSHA+"/"+file.Path {
			return measuredArtifact{}, false
		}
		names[index] = file.Path
	}
	slices.Sort(names)
	return measuredArtifact{repository.CommitSHA, strings.Join(names, "\n")}, true
}

func validMeasurement(observation Observation) bool {
	if (observation.Outcome != Loaded && observation.Outcome != LoadFailed && observation.Outcome != OutOfMemory) ||
		observation.Outcome != Loaded && observation.ReachedTarget ||
		uint64(len(observation.PeakMemoryPerGPU)) != observation.Accelerator.Count {
		return false
	}
	var peak uint64
	for _, bytes := range observation.PeakMemoryPerGPU {
		if bytes > observation.Accelerator.MemoryPerGPU || bytes == 0 && observation.Outcome == Loaded {
			return false
		}
		peak = max(peak, bytes)
	}
	return peak > 0
}

func matchesLaunch(launch Launch, envelope Envelope, prediction Evaluation) bool {
	if launch.RuntimeVersion != envelope.RuntimeVersion || launch.Profile != envelope.LaunchProfile ||
		launch.SequenceTokens != prediction.SequenceTokens || launch.Sequences != prediction.Sequences ||
		len(launch.Arguments) == 0 || launch.CPUOffloadBytes != 0 || launch.KVOffloadBytes != 0 {
		return false
	}
	switch prediction.Runtime {
	case VLLM:
		return launch.KVDataType == envelope.Bucket.Representation && launch.TensorParallel == envelope.Bucket.Accelerator.Count &&
			launch.FullGPUOffload
	case LlamaCPP:
		return launch.KVDataType == "float16" && launch.TensorParallel == 1 && launch.FullGPUOffload
	default:
		return false
	}
}

func nearBoundary(bytes, capacity uint64) bool {
	return max(bytes, capacity)-min(bytes, capacity) <= capacity/10
}

func maxPeak(values []uint64) uint64 {
	var peak uint64
	for _, bytes := range values {
		peak = max(peak, bytes)
	}
	return peak
}
