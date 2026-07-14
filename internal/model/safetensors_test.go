package model

import (
	"math"
	"reflect"
	"strings"
	"testing"
	"time"
)

const safetensorsIndexErrorMessage = "safetensors index is invalid"

func TestSafetensorsSingleFileArtifact(t *testing.T) {
	repository := safetensorsTestRepository(t)
	contextLength := uint64(4096)
	metadata := ModelMetadata{
		ModelType:          "synthetic",
		Architectures:      []string{"ZetaSyntheticModel", "AlphaSyntheticModel"},
		DeclaredDType:      "float16",
		ContextLength:      &contextLength,
		LayerCount:         safetensorsUint64Pointer(24),
		HiddenSize:         safetensorsUint64Pointer(2048),
		KVHeadCount:        safetensorsUint64Pointer(8),
		AttentionHeadCount: safetensorsUint64Pointer(16),
	}
	files := []repoFile{
		{Path: "config.json", Size: 40},
		{Path: "model.safetensors", Size: 128},
	}
	originalFiles := append([]repoFile{}, files...)
	originalArchitectures := append([]string{}, metadata.Architectures...)

	artifacts, dispositions := enumerateSafetensors(repository, files, nil, metadata)
	if len(artifacts) != 1 {
		t.Fatalf("artifacts = %#v, want one", artifacts)
	}
	if len(dispositions) != 0 {
		t.Fatalf("dispositions = %#v, want none", dispositions)
	}
	artifact := artifacts[0]
	if artifact.ID != "primary:safetensors:model.safetensors" || artifact.Format != FormatSafetensors ||
		artifact.RepositoryRole != RepositoryPrimary || artifact.WeightBytes != 128 || artifact.GGUF != nil {
		t.Errorf("artifact = %#v, want canonical single-file safetensors artifact", artifact)
	}
	if len(artifact.Files) != 1 || artifact.Files[0].Path != "model.safetensors" || artifact.Files[0].SizeBytes != 128 {
		t.Errorf("artifact files = %#v, want model.safetensors", artifact.Files)
	}
	wantURL, buildErr := buildHuggingFaceResolveURL(
		"https://hub.synthetic.test",
		repository.ID,
		repository.CommitSHA,
		"model.safetensors",
	)
	if buildErr != nil {
		t.Fatalf("buildHuggingFaceResolveURL() error = %v", buildErr)
	}
	if artifact.Files[0].SourceURL != wantURL {
		t.Errorf("SourceURL = %q, want %q", artifact.Files[0].SourceURL, wantURL)
	}
	if !reflect.DeepEqual(files, originalFiles) || !reflect.DeepEqual(metadata.Architectures, originalArchitectures) || contextLength != 4096 {
		t.Fatal("enumerateSafetensors() mutated caller-owned input")
	}
	assertSafetensorsOutputsValidate(t, repository, artifacts, dispositions)

	t.Run("nonmutation and deep-copy", func(t *testing.T) {
		artifacts[0].Files[0].Path = "mutated.safetensors"
		artifacts[0].Model.Architectures[0] = "MutatedSyntheticModel"
		*artifacts[0].Model.ContextLength = 1
		if files[1].Path != "model.safetensors" || metadata.Architectures[0] != "ZetaSyntheticModel" || contextLength != 4096 {
			t.Fatal("returned artifact aliases caller-owned input")
		}
	})

	t.Run("only primary repositories are eligible", func(t *testing.T) {
		nonPrimary := repository
		nonPrimary.Role = RepositoryExplicitGGUF
		artifacts, dispositions := enumerateSafetensors(nonPrimary, files, nil, metadata)
		if artifacts == nil || dispositions == nil {
			t.Fatal("outputs must be nonnil")
		}
		if len(artifacts) != 0 || len(dispositions) != 0 {
			t.Fatalf("outputs = %#v / %#v, want empty", artifacts, dispositions)
		}
	})
}

func TestSafetensorsIndexCountsEachShardOnce(t *testing.T) {
	repository := safetensorsTestRepository(t)
	metadata := ModelMetadata{Architectures: []string{"ZetaSyntheticModel", "AlphaSyntheticModel"}, LayerCount: safetensorsUint64Pointer(2)}
	index := &safetensorsIndex{WeightMap: map[string]string{
		"decoder.layer.1.weight": "weights/shard-00002-of-00002.safetensors",
		"decoder.layer.0.bias":   "weights/shard one-00001-of-00002.safetensors",
		"decoder.layer.0.weight": "weights/shard one-00001-of-00002.safetensors",
	}}
	files := []repoFile{
		{Path: "weights/shard-00002-of-00002.safetensors", Size: 20},
		{Path: "model.safetensors.index.json", Size: 300},
		{Path: "weights/shard one-00001-of-00002.safetensors", Size: 10},
	}
	originalIndex := safetensorsIndex{WeightMap: cloneStringMap(index.WeightMap)}
	originalFiles := append([]repoFile{}, files...)

	artifacts, dispositions := enumerateSafetensors(repository, files, index, metadata)
	if len(artifacts) != 1 || len(dispositions) != 0 {
		t.Fatalf("outputs = %#v / %#v, want one artifact", artifacts, dispositions)
	}
	artifact := artifacts[0]
	if artifact.ID != "primary:safetensors:model.safetensors.index.json" || artifact.WeightBytes != 30 {
		t.Errorf("artifact = %#v, want indexed artifact totaling unique shards once", artifact)
	}
	wantPaths := []string{
		"weights/shard one-00001-of-00002.safetensors",
		"weights/shard-00002-of-00002.safetensors",
	}
	if len(artifact.Files) != len(wantPaths) {
		t.Fatalf("files = %#v, want %d", artifact.Files, len(wantPaths))
	}
	for position, wantPath := range wantPaths {
		if artifact.Files[position].Path != wantPath {
			t.Errorf("files[%d].Path = %q, want %q", position, artifact.Files[position].Path, wantPath)
		}
		if !strings.Contains(artifact.Files[position].SourceURL, repository.CommitSHA) {
			t.Errorf("SourceURL = %q, want immutable SHA", artifact.Files[position].SourceURL)
		}
	}
	if !strings.Contains(artifact.Files[0].SourceURL, "shard%20one-") {
		t.Errorf("SourceURL = %q, want escaped repository path", artifact.Files[0].SourceURL)
	}
	if !reflect.DeepEqual(files, originalFiles) || !reflect.DeepEqual(*index, originalIndex) {
		t.Fatal("enumerateSafetensors() mutated files or index")
	}
	assertSafetensorsOutputsValidate(t, repository, artifacts, dispositions)

	t.Run("repeated tensor-to-one-shard", func(t *testing.T) {
		if len(artifact.Files) != 2 || artifact.WeightBytes != 30 {
			t.Fatalf("files/weight = %d/%d, want 2/30", len(artifact.Files), artifact.WeightBytes)
		}
	})

	t.Run("root-index presence", func(t *testing.T) {
		withoutRoot := []repoFile{files[0], files[2]}
		artifacts, dispositions := enumerateSafetensors(repository, withoutRoot, index, metadata)
		if len(artifacts) != 0 {
			t.Fatalf("artifacts = %#v, want none", artifacts)
		}
		assertSafetensorsDisposition(t, dispositions, "primary:safetensors:model.safetensors.index.json", DispositionRejected, ReasonMissingFile, "files")
	})

	t.Run("index referencing root suppresses singleton", func(t *testing.T) {
		files := []repoFile{
			{Path: "model.safetensors", Size: 30},
			{Path: "model.safetensors.index.json", Size: 100},
		}
		index := &safetensorsIndex{WeightMap: map[string]string{"weight": "model.safetensors"}}
		artifacts, dispositions := enumerateSafetensors(repository, files, index, metadata)
		if len(artifacts) != 1 || artifacts[0].ID != "primary:safetensors:model.safetensors.index.json" ||
			len(artifacts[0].Files) != 1 || artifacts[0].Files[0].Path != "model.safetensors" {
			t.Fatalf("artifacts = %#v, want only indexed root-backed artifact", artifacts)
		}
		if len(dispositions) != 0 {
			t.Fatalf("dispositions = %#v, want none", dispositions)
		}
		assertSafetensorsOutputsValidate(t, repository, artifacts, dispositions)
	})

	t.Run("incomplete index referencing root suppresses singleton", func(t *testing.T) {
		files := []repoFile{
			{Path: "model.safetensors", Size: 30},
			{Path: "model.safetensors.index.json", Size: 100},
		}
		index := &safetensorsIndex{WeightMap: map[string]string{
			"present": "model.safetensors",
			"missing": "missing.safetensors",
		}}
		artifacts, dispositions := enumerateSafetensors(repository, files, index, metadata)
		if len(artifacts) != 0 {
			t.Fatalf("artifacts = %#v, want no false-complete singleton", artifacts)
		}
		assertSafetensorsDisposition(t, dispositions, "primary:safetensors:model.safetensors.index.json", DispositionRejected, ReasonMissingFile, "files")
		assertSafetensorsOutputsValidate(t, repository, artifacts, dispositions)
	})

	t.Run("independent root and index may coexist", func(t *testing.T) {
		files := []repoFile{
			{Path: "model.safetensors", Size: 30},
			{Path: "model.safetensors.index.json", Size: 100},
			{Path: "shard.safetensors", Size: 20},
		}
		index := &safetensorsIndex{WeightMap: map[string]string{"weight": "shard.safetensors"}}
		artifacts, dispositions := enumerateSafetensors(repository, files, index, metadata)
		if len(artifacts) != 2 || artifacts[0].ID != "primary:safetensors:model.safetensors" ||
			artifacts[1].ID != "primary:safetensors:model.safetensors.index.json" {
			t.Fatalf("artifacts = %#v, want independent singleton and indexed artifacts", artifacts)
		}
		if len(dispositions) != 0 {
			t.Fatalf("dispositions = %#v, want none", dispositions)
		}
		assertSafetensorsOutputsValidate(t, repository, artifacts, dispositions)
	})

	t.Run("deterministic ordering", func(t *testing.T) {
		reversed := []repoFile{files[2], files[1], files[0]}
		otherIndex := &safetensorsIndex{WeightMap: map[string]string{
			"decoder.layer.0.weight": "weights/shard one-00001-of-00002.safetensors",
			"decoder.layer.0.bias":   "weights/shard one-00001-of-00002.safetensors",
			"decoder.layer.1.weight": "weights/shard-00002-of-00002.safetensors",
		}}
		otherArtifacts, otherDispositions := enumerateSafetensors(repository, reversed, otherIndex, metadata)
		if !reflect.DeepEqual(artifacts, otherArtifacts) || !reflect.DeepEqual(dispositions, otherDispositions) {
			t.Errorf("enumeration is nondeterministic:\nfirst:  %#v / %#v\nsecond: %#v / %#v", artifacts, dispositions, otherArtifacts, otherDispositions)
		}
	})

	t.Run("source URL pinning and escaping", func(t *testing.T) {
		for _, file := range artifact.Files {
			if strings.Contains(file.SourceURL, "/resolve/main/") || !strings.Contains(file.SourceURL, "/resolve/"+repository.CommitSHA+"/") {
				t.Errorf("SourceURL = %q, want only immutable revision", file.SourceURL)
			}
		}
	})

	t.Run("metadata deep-copy", func(t *testing.T) {
		artifacts[0].Model.Architectures[0] = "MutatedSyntheticModel"
		*artifacts[0].Model.LayerCount = 99
		if metadata.Architectures[0] != "ZetaSyntheticModel" || *metadata.LayerCount != 2 {
			t.Fatal("artifact model metadata aliases input")
		}
	})
}

func TestSafetensorsRejectsMissingZeroSizedOrWrongSuffixShard(t *testing.T) {
	repository := safetensorsTestRepository(t)
	metadata := ModelMetadata{Architectures: []string{"SyntheticModel"}}

	tests := []struct {
		name      string
		files     []repoFile
		index     *safetensorsIndex
		wantCode  ReasonCode
		wantField string
	}{
		{
			name:      "missing referenced shard",
			files:     []repoFile{{Path: "model.safetensors.index.json", Size: 100}},
			index:     &safetensorsIndex{WeightMap: map[string]string{"weight": "missing.safetensors"}},
			wantCode:  ReasonMissingFile,
			wantField: "files",
		},
		{
			name: "zero-sized referenced shard",
			files: []repoFile{
				{Path: "model.safetensors.index.json", Size: 100},
				{Path: "zero.safetensors", Size: 0},
			},
			index:     &safetensorsIndex{WeightMap: map[string]string{"weight": "zero.safetensors"}},
			wantCode:  ReasonInvalidSize,
			wantField: "files.size_bytes",
		},
		{
			name: "wrong shard suffix",
			files: []repoFile{
				{Path: "model.safetensors.index.json", Size: 100},
				{Path: "weights.bin", Size: 10},
			},
			index:     &safetensorsIndex{WeightMap: map[string]string{"weight": "weights.bin"}},
			wantCode:  ReasonUnsupportedFormat,
			wantField: "format",
		},
		{
			name:      "missing index metadata",
			files:     []repoFile{{Path: "model.safetensors.index.json", Size: 100}},
			wantCode:  ReasonMetadataMissing,
			wantField: "model",
		},
		{
			name:      "empty index metadata",
			files:     []repoFile{{Path: "model.safetensors.index.json", Size: 100}},
			index:     &safetensorsIndex{WeightMap: map[string]string{}},
			wantCode:  ReasonInvalidMetadata,
			wantField: "model",
		},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			artifacts, dispositions := enumerateSafetensors(repository, test.files, test.index, metadata)
			if len(artifacts) != 0 {
				t.Fatalf("artifacts = %#v, want no partial artifact", artifacts)
			}
			wantStatus := DispositionRejected
			if test.wantCode == ReasonMetadataMissing {
				wantStatus = DispositionUnknown
			}
			assertSafetensorsDisposition(t, dispositions, "primary:safetensors:model.safetensors.index.json", wantStatus, test.wantCode, test.wantField)
			assertSafetensorsOutputsValidate(t, repository, artifacts, dispositions)
		})
	}

	t.Run("zero-sized root singleton", func(t *testing.T) {
		artifacts, dispositions := enumerateSafetensors(repository, []repoFile{{Path: "model.safetensors", Size: 0}}, nil, metadata)
		if len(artifacts) != 0 {
			t.Fatalf("artifacts = %#v, want none", artifacts)
		}
		assertSafetensorsDisposition(t, dispositions, "primary:safetensors:model.safetensors", DispositionRejected, ReasonInvalidSize, "files.size_bytes")
	})

	t.Run("missing index metadata does not guess at shards", func(t *testing.T) {
		files := []repoFile{
			{Path: "model.safetensors.index.json", Size: 100},
			{Path: "model-00001-of-00002.safetensors", Size: 10},
			{Path: "model-00002-of-00002.safetensors", Size: 20},
		}
		artifacts, dispositions := enumerateSafetensors(repository, files, nil, metadata)
		if len(artifacts) != 0 {
			t.Fatalf("artifacts = %#v, want none", artifacts)
		}
		assertSafetensorsDisposition(t, dispositions, "primary:safetensors:model.safetensors.index.json", DispositionUnknown, ReasonMetadataMissing, "model")
	})

	t.Run("missing index metadata suppresses root singleton", func(t *testing.T) {
		files := []repoFile{
			{Path: "model.safetensors", Size: 30},
			{Path: "model.safetensors.index.json", Size: 100},
		}
		artifacts, dispositions := enumerateSafetensors(repository, files, nil, metadata)
		if len(artifacts) != 0 {
			t.Fatalf("artifacts = %#v, want no root guess while index relationship is unknown", artifacts)
		}
		assertSafetensorsDisposition(t, dispositions, "primary:safetensors:model.safetensors.index.json", DispositionUnknown, ReasonMetadataMissing, "model")
		assertSafetensorsOutputsValidate(t, repository, artifacts, dispositions)
	})
}

func TestSafetensorsRejectsDuplicateIndexKeys(t *testing.T) {
	t.Run("duplicate tensor keys", func(t *testing.T) {
		assertSafetensorsIndexError(t, []byte(`{"weight_map":{"decoder.weight":"a.safetensors","decoder.weight":"b.safetensors"}}`))
	})

	t.Run("duplicate top-level weight_map", func(t *testing.T) {
		assertSafetensorsIndexError(t, []byte(`{"weight_map":{"a":"a.safetensors"},"weight_map":{"b":"b.safetensors"}}`))
	})

	t.Run("duplicate top-level metadata", func(t *testing.T) {
		assertSafetensorsIndexError(t, []byte(`{"metadata":{"total_size":10},"weight_map":{"a":"a.safetensors"},"metadata":{"total_size":20}}`))
	})

	t.Run("duplicate unknown top-level key", func(t *testing.T) {
		assertSafetensorsIndexError(t, []byte(`{"ignored":{"left":true},"weight_map":{"a":"a.safetensors"},"ignored":["SENSITIVE_MARKER"]}`))
	})

	t.Run("malformed root EOF and types", func(t *testing.T) {
		payloads := [][]byte{
			{},
			[]byte(`[]`),
			[]byte(`null`),
			[]byte(`{"weight_map":{"weight":"a.safetensors"}`),
			[]byte(`{"weight_map":{"weight":"a.safetensors"}} trailing`),
			[]byte(`{"weight_map":null}`),
			[]byte(`{"weight_map":[]}`),
			[]byte(`{"weight_map":{"weight":null}}`),
			[]byte(`{"weight_map":{"weight":1}}`),
			[]byte(`{"metadata":{"nested":[1,2,3]}}`),
		}
		for _, payload := range payloads {
			assertSafetensorsIndexError(t, payload)
		}
	})

	t.Run("empty weight map", func(t *testing.T) {
		assertSafetensorsIndexError(t, []byte(`{"weight_map":{}}`))
	})

	t.Run("valid metadata is ignored safely", func(t *testing.T) {
		payload := []byte(`{"metadata":{"total_size":30,"nested":{"array":[true,null]}},"weight_map":{"a":"one.safetensors","b":"one.safetensors"}}`)
		index, err := parseSafetensorsIndex(payload)
		if err != nil {
			t.Fatalf("parseSafetensorsIndex() error = %v", err)
		}
		if !reflect.DeepEqual(index.WeightMap, map[string]string{"a": "one.safetensors", "b": "one.safetensors"}) {
			t.Errorf("WeightMap = %#v", index.WeightMap)
		}
		payload[0] = '['
		if index.WeightMap["a"] != "one.safetensors" {
			t.Fatal("parsed index aliases input bytes")
		}
	})

	t.Run("invalid UTF-8 and bounded body", func(t *testing.T) {
		assertSafetensorsIndexError(t, []byte{0xff})
		assertSafetensorsIndexError(t, make([]byte, maxMetadataFileBytes+1))
	})
}

func TestSafetensorsDoesNotGuessMultipleUnindexedFiles(t *testing.T) {
	repository := safetensorsTestRepository(t)
	metadata := ModelMetadata{Architectures: []string{"SyntheticModel"}}
	files := []repoFile{
		{Path: "zeta.safetensors", Size: 20},
		{Path: "nested/alpha.safetensors", Size: 10},
	}
	artifacts, dispositions := enumerateSafetensors(repository, files, nil, metadata)
	if len(artifacts) != 0 {
		t.Fatalf("artifacts = %#v, want none", artifacts)
	}
	if len(dispositions) != 2 {
		t.Fatalf("dispositions = %#v, want two ambiguous candidates", dispositions)
	}
	for _, disposition := range dispositions {
		if disposition.Status != DispositionRejected || len(disposition.Reasons) != 1 || disposition.Reasons[0].Code != ReasonAmbiguousArtifact {
			t.Errorf("disposition = %#v, want rejected ambiguous artifact", disposition)
		}
	}
	assertSafetensorsOutputsValidate(t, repository, artifacts, dispositions)

	t.Run("valid root remains independent", func(t *testing.T) {
		withRoot := append(append([]repoFile{}, files...), repoFile{Path: "model.safetensors", Size: 30})
		artifacts, dispositions := enumerateSafetensors(repository, withRoot, nil, metadata)
		if len(artifacts) != 1 || artifacts[0].ID != "primary:safetensors:model.safetensors" {
			t.Fatalf("artifacts = %#v, want accepted root singleton", artifacts)
		}
		if len(dispositions) != 2 {
			t.Fatalf("dispositions = %#v, want only unindexed candidates", dispositions)
		}
		assertSafetensorsOutputsValidate(t, repository, artifacts, dispositions)
	})

	t.Run("one non-root safetensors is unsupported", func(t *testing.T) {
		artifacts, dispositions := enumerateSafetensors(repository, []repoFile{{Path: "nested/weights.safetensors", Size: 10}}, nil, metadata)
		if len(artifacts) != 0 {
			t.Fatalf("artifacts = %#v, want none", artifacts)
		}
		assertSafetensorsDisposition(t, dispositions, "nested/weights.safetensors", DispositionRejected, ReasonUnsupportedFormat, "format")
	})

	t.Run("fallback source ID avoids real catalog path", func(t *testing.T) {
		files := []repoFile{
			{Path: "primary:safetensors:shadow.safetensors", Size: 10},
			{Path: "unindexed/safetensors-1.safetensors", Size: 20},
		}
		artifacts, dispositions := enumerateSafetensors(repository, files, nil, metadata)
		if len(artifacts) != 0 || len(dispositions) != 2 {
			t.Fatalf("outputs = %#v / %#v, want two unindexed dispositions", artifacts, dispositions)
		}
		assertSafetensorsOutputsValidate(t, repository, artifacts, dispositions)
		sourceIDs := map[string]struct{}{}
		for _, disposition := range dispositions {
			if _, duplicate := sourceIDs[disposition.SourceID]; duplicate {
				t.Fatalf("duplicate disposition SourceID %q", disposition.SourceID)
			}
			sourceIDs[disposition.SourceID] = struct{}{}
		}
		if _, collision := sourceIDs["primary:safetensors:shadow.safetensors"]; collision {
			t.Fatal("canonical-looking catalog path was used as a disposition SourceID")
		}

		reversed := []repoFile{files[1], files[0]}
		otherArtifacts, otherDispositions := enumerateSafetensors(repository, reversed, nil, metadata)
		if !reflect.DeepEqual(artifacts, otherArtifacts) || !reflect.DeepEqual(dispositions, otherDispositions) {
			t.Fatalf("fallback allocation depends on catalog order:\nfirst:  %#v / %#v\nsecond: %#v / %#v", artifacts, dispositions, otherArtifacts, otherDispositions)
		}
	})

	t.Run("fallback allocation stays unique across legacy dispositions", func(t *testing.T) {
		files := []repoFile{
			{Path: "primary:safetensors:shadow.safetensors", Size: 10},
			{Path: "unindexed/safetensors-1.safetensors", Size: 20},
			{Path: "primary:safetensors:legacy/pytorch_model.bin", Size: 30},
			{Path: "legacy/candidate-1", Size: 40},
		}
		artifacts, dispositions := enumerateSafetensors(repository, files, nil, metadata)
		if len(artifacts) != 0 || len(dispositions) != 3 {
			t.Fatalf("outputs = %#v / %#v, want two unindexed and one legacy disposition", artifacts, dispositions)
		}
		assertSafetensorsOutputsValidate(t, repository, artifacts, dispositions)
		sourceIDs := map[string]struct{}{}
		for _, disposition := range dispositions {
			if ValidateRepositoryPath(disposition.SourceID) != nil {
				t.Fatalf("fallback SourceID = %q, want safe repository path", disposition.SourceID)
			}
			if _, duplicate := sourceIDs[disposition.SourceID]; duplicate {
				t.Fatalf("duplicate disposition SourceID %q", disposition.SourceID)
			}
			sourceIDs[disposition.SourceID] = struct{}{}
		}
		if _, collision := sourceIDs["legacy/candidate-1"]; collision {
			t.Fatal("legacy fallback collided with a real catalog path")
		}
	})
}

func TestSafetensorsRejectsUnsafePathsAndOverflow(t *testing.T) {
	t.Run("parser rejects unsafe shard and tensor paths without disclosure", func(t *testing.T) {
		unsafeValues := []string{
			"/absolute.safetensors",
			`nested\\backslash.safetensors`,
			"./dot.safetensors",
			"../parent.safetensors",
			"nested//empty.safetensors",
			"control\\u0000.safetensors",
			"upper.SAFETENSORS",
		}
		for _, value := range unsafeValues {
			payload := []byte(`{"weight_map":{"synthetic.weight":"` + value + `"}}`)
			assertSafetensorsIndexError(t, payload)
		}
		assertSafetensorsIndexError(t, []byte(`{"weight_map":{"":"one.safetensors"}}`))
		assertSafetensorsIndexError(t, []byte(`{"weight_map":{"unsafe\u0000tensor":"one.safetensors"}}`))
		oversizedTensor := strings.Repeat("t", maxRepositoryPathBytes+1)
		assertSafetensorsIndexError(t, []byte(`{"weight_map":{"`+oversizedTensor+`":"one.safetensors"}}`))
	})

	repository := safetensorsTestRepository(t)
	metadata := ModelMetadata{Architectures: []string{"SyntheticModel"}}

	t.Run("unsafe catalog path fails closed", func(t *testing.T) {
		files := []repoFile{
			{Path: "model.safetensors", Size: 10},
			{Path: "../SENSITIVE_MARKER.safetensors", Size: 20},
		}
		artifacts, dispositions := enumerateSafetensors(repository, files, nil, metadata)
		if len(artifacts) != 0 {
			t.Fatalf("artifacts = %#v, want fail closed", artifacts)
		}
		assertSafetensorsDisposition(t, dispositions, "primary:safetensors:model.safetensors", DispositionRejected, ReasonUnsafePath, "files.path")
		if strings.Contains(dispositions[0].SourceID, "SENSITIVE_MARKER") {
			t.Fatal("unsafe path leaked into disposition source ID")
		}
	})

	t.Run("unsafe index path fails closed", func(t *testing.T) {
		files := []repoFile{{Path: "model.safetensors.index.json", Size: 10}}
		index := &safetensorsIndex{WeightMap: map[string]string{"weight": "../SENSITIVE_MARKER.safetensors"}}
		artifacts, dispositions := enumerateSafetensors(repository, files, index, metadata)
		if len(artifacts) != 0 {
			t.Fatalf("artifacts = %#v, want none", artifacts)
		}
		assertSafetensorsDisposition(t, dispositions, "primary:safetensors:model.safetensors.index.json", DispositionRejected, ReasonUnsafePath, "files.path")
	})

	t.Run("catalog duplicate paths", func(t *testing.T) {
		files := []repoFile{
			{Path: "model.safetensors", Size: 10},
			{Path: "model.safetensors", Size: 10},
		}
		artifacts, dispositions := enumerateSafetensors(repository, files, nil, metadata)
		if len(artifacts) != 0 {
			t.Fatalf("artifacts = %#v, want fail closed", artifacts)
		}
		assertSafetensorsDisposition(t, dispositions, "primary:safetensors:model.safetensors", DispositionRejected, ReasonDuplicateEntry, "files.path")
	})

	t.Run("invalid catalog classification is order-independent", func(t *testing.T) {
		left := []repoFile{
			{Path: "model.safetensors", Size: 10},
			{Path: "duplicate.safetensors", Size: 10},
			{Path: "duplicate.safetensors", Size: 10},
			{Path: "../unsafe.safetensors", Size: 10},
		}
		right := []repoFile{left[3], left[2], left[1], left[0]}
		leftArtifacts, leftDispositions := enumerateSafetensors(repository, left, nil, metadata)
		rightArtifacts, rightDispositions := enumerateSafetensors(repository, right, nil, metadata)
		if !reflect.DeepEqual(leftArtifacts, rightArtifacts) || !reflect.DeepEqual(leftDispositions, rightDispositions) {
			t.Fatalf("invalid catalog result depends on input order:\nleft:  %#v / %#v\nright: %#v / %#v", leftArtifacts, leftDispositions, rightArtifacts, rightDispositions)
		}
		assertSafetensorsDisposition(t, leftDispositions, "primary:safetensors:model.safetensors", DispositionRejected, ReasonUnsafePath, "files.path")
	})

	t.Run("checked size addition", func(t *testing.T) {
		files := []repoFile{
			{Path: "model.safetensors.index.json", Size: 10},
			{Path: "one.safetensors", Size: math.MaxUint64},
			{Path: "two.safetensors", Size: 1},
		}
		index := &safetensorsIndex{WeightMap: map[string]string{
			"one": "one.safetensors",
			"two": "two.safetensors",
		}}
		artifacts, dispositions := enumerateSafetensors(repository, files, index, metadata)
		if len(artifacts) != 0 {
			t.Fatalf("artifacts = %#v, want none", artifacts)
		}
		assertSafetensorsDisposition(t, dispositions, "primary:safetensors:model.safetensors.index.json", DispositionRejected, ReasonArithmeticOverflow, "weight_bytes")
	})

	t.Run("invalid repository fails closed", func(t *testing.T) {
		invalid := repository
		invalid.SourceURL = "https://hub.synthetic.test/synthetic/model/tree/main"
		artifacts, dispositions := enumerateSafetensors(invalid, []repoFile{{Path: "model.safetensors", Size: 10}}, nil, metadata)
		if len(artifacts) != 0 {
			t.Fatalf("artifacts = %#v, want none", artifacts)
		}
		assertSafetensorsDisposition(t, dispositions, "primary:safetensors:model.safetensors", DispositionRejected, ReasonInvalidMetadata, "repository")
	})
}

func TestPickleOnlyRepositoryProducesRejectedDisposition(t *testing.T) {
	repository := safetensorsTestRepository(t)
	metadata := ModelMetadata{Architectures: []string{"SyntheticModel"}}
	artifacts, dispositions := enumerateSafetensors(
		repository,
		[]repoFile{{Path: "pytorch_model.bin", Size: 128}},
		nil,
		metadata,
	)
	if len(artifacts) != 0 {
		t.Fatalf("artifacts = %#v, want none", artifacts)
	}
	assertSafetensorsDisposition(t, dispositions, "pytorch_model.bin", DispositionRejected, ReasonPickleUnsupported, "format")
	assertSafetensorsOutputsValidate(t, repository, artifacts, dispositions)

	t.Run("pickle shards and index remain rejected", func(t *testing.T) {
		files := []repoFile{
			{Path: "pytorch_model.bin.index.json", Size: 80},
			{Path: "pytorch_model-00001-of-00002.bin", Size: 10},
			{Path: "pytorch_model-00002-of-00002.bin", Size: 20},
			{Path: "adapter_model.bin", Size: 5},
		}
		artifacts, dispositions := enumerateSafetensors(repository, files, nil, metadata)
		if len(artifacts) != 0 || len(dispositions) != len(files) {
			t.Fatalf("outputs = %#v / %#v, want one rejection per retained pickle candidate", artifacts, dispositions)
		}
		for _, disposition := range dispositions {
			if len(disposition.Reasons) != 1 || disposition.Reasons[0].Code != ReasonPickleUnsupported ||
				disposition.Reasons[0].Message != ReasonMessagePickleUnsupported {
				t.Errorf("disposition = %#v, want fixed pickle rejection", disposition)
			}
		}
		assertSafetensorsOutputsValidate(t, repository, artifacts, dispositions)
	})

	t.Run("other legacy formats are unsupported", func(t *testing.T) {
		files := []repoFile{
			{Path: "flax_model.msgpack", Size: 10},
			{Path: "tf_model.h5", Size: 20},
		}
		artifacts, dispositions := enumerateSafetensors(repository, files, nil, metadata)
		if len(artifacts) != 0 || len(dispositions) != 2 {
			t.Fatalf("outputs = %#v / %#v, want two rejections", artifacts, dispositions)
		}
		for _, disposition := range dispositions {
			if len(disposition.Reasons) != 1 || disposition.Reasons[0].Code != ReasonUnsupportedFormat ||
				disposition.Reasons[0].Message != ReasonMessageUnsupportedFormat {
				t.Errorf("disposition = %#v, want fixed unsupported-format rejection", disposition)
			}
		}
		assertSafetensorsOutputsValidate(t, repository, artifacts, dispositions)
	})

	t.Run("fixed reason and message validation", func(t *testing.T) {
		if err := dispositions[0].Validate(); err != nil {
			t.Fatalf("Disposition.Validate() error = %v", err)
		}
		reason := dispositions[0].Reasons[0]
		if reason.Code != ReasonPickleUnsupported || reason.Message != ReasonMessagePickleUnsupported || reason.Field != "format" {
			t.Errorf("reason = %#v, want normalized fixed fields", reason)
		}
	})
}

func safetensorsTestRepository(t *testing.T) Repository {
	t.Helper()
	const origin = "https://hub.synthetic.test"
	repository := Repository{
		Role:      RepositoryPrimary,
		ID:        "synthetic/model",
		CommitSHA: strings.Repeat("a", 40),
		Access:    AccessPublic,
	}
	sourceURL, buildErr := buildHuggingFaceRepositoryURL(origin, repository.ID, repository.CommitSHA)
	if buildErr != nil {
		t.Fatalf("buildHuggingFaceRepositoryURL() error = %v", buildErr)
	}
	repository.SourceURL = sourceURL
	if err := repository.Validate(); err != nil {
		t.Fatalf("test repository invalid: %v", err)
	}
	return repository
}

func safetensorsUint64Pointer(value uint64) *uint64 {
	return &value
}

func cloneStringMap(input map[string]string) map[string]string {
	output := make(map[string]string, len(input))
	for key, value := range input {
		output[key] = value
	}
	return output
}

func assertSafetensorsIndexError(t *testing.T, payload []byte) {
	t.Helper()
	_, err := parseSafetensorsIndex(payload)
	if err == nil {
		t.Fatal("parseSafetensorsIndex() error = nil, want fixed error")
	}
	if err.Error() != safetensorsIndexErrorMessage {
		t.Errorf("parseSafetensorsIndex() error = %q, want %q", err, safetensorsIndexErrorMessage)
	}
	if strings.Contains(err.Error(), "SENSITIVE_MARKER") {
		t.Errorf("parse error leaks payload: %q", err)
	}
}

func assertSafetensorsDisposition(
	t *testing.T,
	dispositions []Disposition,
	wantSourceID string,
	wantStatus DispositionStatus,
	wantCode ReasonCode,
	wantField string,
) {
	t.Helper()
	if len(dispositions) != 1 {
		t.Fatalf("dispositions = %#v, want one", dispositions)
	}
	disposition := dispositions[0]
	if disposition.RepositoryRole != RepositoryPrimary || disposition.SourceID != wantSourceID ||
		disposition.Format != FormatSafetensors || disposition.Status != wantStatus {
		t.Errorf("disposition = %#v, want canonical safetensors disposition", disposition)
	}
	if len(disposition.Reasons) != 1 {
		t.Fatalf("reasons = %#v, want one", disposition.Reasons)
	}
	reason := disposition.Reasons[0]
	wantMessage, ok := fixedReasonMessage(wantCode)
	if !ok {
		t.Fatalf("test uses unknown reason code %q", wantCode)
	}
	if reason.Code != wantCode || reason.Field != wantField || reason.Message != wantMessage {
		t.Errorf("reason = %#v, want code=%q field=%q message=%q", reason, wantCode, wantField, wantMessage)
	}
	if err := disposition.Validate(); err != nil {
		t.Errorf("Disposition.Validate() error = %v", err)
	}
}

func assertSafetensorsOutputsValidate(t *testing.T, repository Repository, artifacts []Artifact, dispositions []Disposition) {
	t.Helper()
	profile := Profile{
		SchemaVersion: CurrentSchemaVersion,
		Repositories:  []Repository{repository},
		Artifacts:     artifacts,
		Dispositions:  dispositions,
		CollectedAt:   time.Date(2026, time.July, 15, 12, 0, 0, 0, time.UTC),
	}
	if err := profile.Validate(); err != nil {
		t.Errorf("combined Profile.Validate() error = %v\nartifacts: %#v\ndispositions: %#v", err, artifacts, dispositions)
	}
}
