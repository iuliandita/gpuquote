package fit

import (
	"strings"
	"testing"
	"time"
)

func TestHeldOutGate(t *testing.T) {
	makeManifest := func(t *testing.T) GateManifest {
		t.Helper()
		shape := Accelerator{"Synthetic GPU", 1, 20000}
		artifact := fixtureArtifact(10000)
		envelope := fixtureEnvelope(t, shape, artifact)
		observe := func(name, sha string, weight uint64, outcome LoadOutcome, peak uint64) Observation {
			pinned := fixtureProfile(name, strings.Repeat(sha, 40), fixtureArtifact(weight))
			return Observation{
				RecordedAt: fixtureTime.Add(time.Hour), Model: pinned, ArtifactID: pinned.Artifacts[0].ID,
				Accelerator: shape, Workload: fixtureWorkload(), Outcome: outcome,
				ReachedTarget: outcome == Loaded, PeakMemoryPerGPU: []uint64{peak},
				Launch: Launch{
					RuntimeVersion: envelope.RuntimeVersion, Profile: envelope.LaunchProfile,
					Arguments:      []string{"synthetic-runtime", "--synthetic-limit", "16"},
					SequenceTokens: 16, Sequences: 2, FullGPUOffload: true, KVDataType: "float16", TensorParallel: 1,
				},
			}
		}
		cal := observe("sizing", "1", 9000, Loaded, 17000)
		cal.RecordedAt = fixtureTime.Add(-time.Hour)
		return GateManifest{
			SchemaVersion: 1, Envelope: envelope, FrozenAt: fixtureTime,
			Calibration: []Observation{cal},
			HeldOut: []Observation{
				observe("success", "2", 10000, Loaded, 18200),
				observe("memory-failure", "3", 12000, OutOfMemory, 19900),
			},
		}
	}
	for _, test := range []struct {
		name          string
		mutate        func(*GateManifest)
		pass          bool
		err           bool
		falseFeasible int
		negatives     int
	}{
		{name: "zero false feasible across distinct success and boundary", mutate: func(*GateManifest) {}, pass: true},
		{name: "false feasible OOM", mutate: func(m *GateManifest) {
			m.HeldOut[1].Workload.ConcurrentRequests = 1
			m.HeldOut[1].Launch.Sequences = 1
		}, falseFeasible: 1},
		{name: "loaded without reaching target", mutate: func(m *GateManifest) {
			m.HeldOut[0].ReachedTarget = false
		}, falseFeasible: 1},
		{name: "false negative reported without failing another verified success", mutate: func(m *GateManifest) {
			negative := m.HeldOut[1]
			negative.Outcome, negative.ReachedTarget = Loaded, true
			m.HeldOut[1] = negative
		}, pass: true, negatives: 1},
		{name: "one observation cannot satisfy both categories", mutate: func(m *GateManifest) {
			m.HeldOut = m.HeldOut[:1]
		}},
		{name: "missing observed boundary", mutate: func(m *GateManifest) {
			m.HeldOut[0].PeakMemoryPerGPU[0] = 17000
			m.HeldOut[1].PeakMemoryPerGPU[0] = 17000
			m.HeldOut[1].Outcome = LoadFailed
		}},
		{name: "missing predicted boundary", mutate: func(m *GateManifest) {
			m.HeldOut[0].Workload.ConcurrentRequests, m.HeldOut[0].Launch.Sequences = 1, 1
			m.HeldOut[1].Workload.ConcurrentRequests, m.HeldOut[1].Launch.Sequences = 4, 4
		}},
		{name: "held-out recorded before freeze", mutate: func(m *GateManifest) {
			m.HeldOut[0].RecordedAt = m.FrozenAt
		}, err: true},
		{name: "calibration overlap", mutate: func(m *GateManifest) {
			m.HeldOut[0].Model = m.Calibration[0].Model
		}, err: true},
		{name: "duplicate case", mutate: func(m *GateManifest) {
			m.HeldOut = append(m.HeldOut, m.HeldOut[0])
		}, err: true},
		{name: "wrong immutable source", mutate: func(m *GateManifest) {
			m.HeldOut[0].Model.Artifacts[0].Files[0].SourceURL = "https://hub.synthetic.test/synthetic/success/resolve/main/model.safetensors"
		}, err: true},
		{name: "wrong runtime or launch", mutate: func(m *GateManifest) {
			m.HeldOut[0].Launch.KVOffloadBytes = 1
		}, err: true},
		{name: "wrong shape", mutate: func(m *GateManifest) {
			m.HeldOut[0].Accelerator.MemoryPerGPU++
		}, err: true},
		{name: "missing measurement", mutate: func(m *GateManifest) {
			m.HeldOut[0].PeakMemoryPerGPU = nil
		}, err: true},
	} {
		t.Run(test.name, func(t *testing.T) {
			manifest := makeManifest(t)
			test.mutate(&manifest)
			got, err := CheckGate(manifest)
			if (err != nil) != test.err || got.Passed != test.pass ||
				got.FalseFeasible != test.falseFeasible || got.FalseNegatives != test.negatives {
				t.Fatalf("gate result = %#v, error = %v", got, err)
			}
		})
	}
}
