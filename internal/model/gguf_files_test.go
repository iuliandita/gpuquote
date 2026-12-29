package model

import (
	"math"
	"reflect"
	"strings"
	"testing"
	"time"
)

func TestGGUFFileGrouping(t *testing.T) {
	repository := ggufTestRepository(t, RepositoryPrimary)
	tests := []struct {
		name            string
		files           []repoFile
		wantIDs         []string
		wantDisposition ReasonCode
	}{
		{
			name:    "standalone",
			files:   []repoFile{{Path: "weights/model.gguf", Size: 11}},
			wantIDs: []string{"primary:gguf:weights/model.gguf"},
		},
		{
			name: "complete exact split",
			files: []repoFile{
				{Path: "weights/model-00002-of-00002.gguf", Size: 12},
				{Path: "weights/model-00001-of-00002.gguf", Size: 11},
			},
			wantIDs: []string{"primary:gguf:weights/model"},
		},
		{
			name:            "zero index",
			files:           []repoFile{{Path: "model-00000-of-00002.gguf", Size: 1}},
			wantDisposition: ReasonInvalidMetadata,
		},
		{
			name:            "zero total",
			files:           []repoFile{{Path: "model-00001-of-00000.gguf", Size: 1}},
			wantDisposition: ReasonInvalidMetadata,
		},
		{
			name:            "index beyond total",
			files:           []repoFile{{Path: "model-00003-of-00002.gguf", Size: 1}},
			wantDisposition: ReasonInvalidMetadata,
		},
		{
			name:            "missing part",
			files:           []repoFile{{Path: "model-00001-of-00002.gguf", Size: 1}},
			wantDisposition: ReasonMissingFile,
		},
		{
			name: "duplicate part",
			files: []repoFile{
				{Path: "model-00001-of-00002.gguf", Size: 1},
				{Path: "model-00001-of-00002.gguf", Size: 1},
				{Path: "model-00002-of-00002.gguf", Size: 1},
			},
			wantDisposition: ReasonDuplicateEntry,
		},
		{
			name: "mixed totals",
			files: []repoFile{
				{Path: "model-00001-of-00002.gguf", Size: 1},
				{Path: "model-00002-of-00003.gguf", Size: 1},
			},
			wantDisposition: ReasonAmbiguousArtifact,
		},
		{
			name:            "malformed split-like name",
			files:           []repoFile{{Path: "model-1-of-2.gguf", Size: 1}},
			wantDisposition: ReasonInvalidMetadata,
		},
		{
			name:            "malformed split-like name missing index",
			files:           []repoFile{{Path: "model-of-00002.gguf", Size: 1}},
			wantDisposition: ReasonInvalidMetadata,
		},
		{
			name:            "malformed split-like name missing total",
			files:           []repoFile{{Path: "model-00001-of-.gguf", Size: 1}},
			wantDisposition: ReasonInvalidMetadata,
		},
		{
			name:            "malformed split-like name empty index",
			files:           []repoFile{{Path: "model--of-00002.gguf", Size: 1}},
			wantDisposition: ReasonInvalidMetadata,
		},
		{
			name:            "malformed split-like underscore before total",
			files:           []repoFile{{Path: "model-00001-of_00002.gguf", Size: 1}},
			wantDisposition: ReasonInvalidMetadata,
		},
		{
			name:            "malformed split-like uppercase separator",
			files:           []repoFile{{Path: "model-00001-OF-00002.gguf", Size: 1}},
			wantDisposition: ReasonInvalidMetadata,
		},
		{
			name:            "malformed split-like underscore delimited",
			files:           []repoFile{{Path: "model_00001_of_00002.gguf", Size: 1}},
			wantDisposition: ReasonInvalidMetadata,
		},
		{
			name:            "malformed split-like mixed underscore delimited",
			files:           []repoFile{{Path: "model-00001_of_00002.gguf", Size: 1}},
			wantDisposition: ReasonInvalidMetadata,
		},
		{
			name:            "malformed numeric index with nonnumeric total",
			files:           []repoFile{{Path: "model-00001-of-choice.gguf", Size: 1}},
			wantDisposition: ReasonInvalidMetadata,
		},
		{
			name:            "malformed numeric total with trailing suffix",
			files:           []repoFile{{Path: "model-00001-of-00002-extra.gguf", Size: 1}},
			wantDisposition: ReasonInvalidMetadata,
		},
		{
			name:    "ordinary nonnumeric of name remains standalone",
			files:   []repoFile{{Path: "mixture-experts-of-choice.gguf", Size: 1}},
			wantIDs: []string{"primary:gguf:mixture-experts-of-choice.gguf"},
		},
		{
			name:    "ordinary nonnumeric shard-like boundary remains standalone",
			files:   []repoFile{{Path: "model-alpha-of-choice.gguf", Size: 1}},
			wantIDs: []string{"primary:gguf:model-alpha-of-choice.gguf"},
		},
		{
			name:    "of prefix without trailing boundary remains standalone",
			files:   []repoFile{{Path: "model-00001-office.gguf", Size: 1}},
			wantIDs: []string{"primary:gguf:model-00001-office.gguf"},
		},
		{
			name:            "unsafe candidate path",
			files:           []repoFile{{Path: "../secret.gguf", Size: 1}},
			wantDisposition: ReasonUnsafePath,
		},
		{
			name:            "zero standalone size",
			files:           []repoFile{{Path: "model.gguf", Size: 0}},
			wantDisposition: ReasonInvalidSize,
		},
		{
			name: "checked split total overflow",
			files: []repoFile{
				{Path: "model-00001-of-00002.gguf", Size: math.MaxUint64},
				{Path: "model-00002-of-00002.gguf", Size: 1},
			},
			wantDisposition: ReasonArithmeticOverflow,
		},
		{
			name:    "uppercase extension is not a candidate",
			files:   []repoFile{{Path: "model.GGUF", Size: 1}},
			wantIDs: []string{},
		},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			original := append([]repoFile{}, test.files...)
			groups, dispositions := groupGGUFFiles(repository, test.files)
			if groups == nil || dispositions == nil {
				t.Fatal("groupGGUFFiles() outputs must be nonnil")
			}
			if !reflect.DeepEqual(test.files, original) {
				t.Fatal("groupGGUFFiles() mutated its file catalog")
			}
			gotIDs := make([]string, len(groups))
			for index := range groups {
				gotIDs[index] = groups[index].id
				if groups[index].repositoryRole != repository.Role {
					t.Errorf("group role = %q, want %q", groups[index].repositoryRole, repository.Role)
				}
				for position := 1; position < len(groups[index].files); position++ {
					if groups[index].files[position-1].Path >= groups[index].files[position].Path {
						t.Errorf("group files are not strictly sorted: %#v", groups[index].files)
					}
				}
			}
			wantIDs := test.wantIDs
			if wantIDs == nil {
				wantIDs = []string{}
			}
			if !reflect.DeepEqual(gotIDs, wantIDs) {
				t.Errorf("group IDs = %#v, want %#v", gotIDs, test.wantIDs)
			}
			if test.wantDisposition == "" {
				if len(dispositions) != 0 {
					t.Fatalf("dispositions = %#v, want none", dispositions)
				}
				return
			}
			if len(groups) != 0 || len(dispositions) != 1 {
				t.Fatalf("groups/dispositions = %#v / %#v, want one rejection", groups, dispositions)
			}
			disposition := dispositions[0]
			if disposition.RepositoryRole != repository.Role || disposition.Format != FormatGGUF ||
				disposition.Status != DispositionRejected || len(disposition.Reasons) == 0 ||
				disposition.Reasons[0].Code != test.wantDisposition {
				t.Errorf("disposition = %#v, want fixed %q GGUF rejection", disposition, test.wantDisposition)
			}
			if err := disposition.Validate(); err != nil {
				t.Errorf("Disposition.Validate() error = %v", err)
			}
		})
	}
}

func TestGGUFFileGroupingDeterministicRolesAndSourceIDs(t *testing.T) {
	files := []repoFile{
		{Path: "zeta.gguf", Size: 2},
		{Path: "bad-1-of-2.gguf", Size: 1},
		{Path: "alpha.gguf", Size: 1},
		{Path: "../unsafe.gguf", Size: 1},
		{Path: "bad-1-of-2.gguf", Size: 1},
	}
	reordered := []repoFile{files[4], files[2], files[0], files[3], files[1]}

	for _, role := range []RepositoryRole{RepositoryPrimary, RepositoryExplicitGGUF} {
		t.Run(string(role), func(t *testing.T) {
			repository := ggufTestRepository(t, role)
			leftGroups, leftDispositions := groupGGUFFiles(repository, files)
			rightGroups, rightDispositions := groupGGUFFiles(repository, reordered)
			if !reflect.DeepEqual(leftGroups, rightGroups) || !reflect.DeepEqual(leftDispositions, rightDispositions) {
				t.Fatalf("grouping changed under input reorder\nleft: %#v / %#v\nright: %#v / %#v", leftGroups, leftDispositions, rightGroups, rightDispositions)
			}
			if len(leftGroups) != 2 || leftGroups[0].id != string(role)+":gguf:alpha.gguf" ||
				leftGroups[1].id != string(role)+":gguf:zeta.gguf" {
				t.Errorf("groups = %#v, want sorted role-specific artifact IDs", leftGroups)
			}
			seen := make(map[string]struct{})
			accepted := make(map[string]struct{}, len(leftGroups))
			for _, group := range leftGroups {
				accepted[group.id] = struct{}{}
			}
			for _, disposition := range leftDispositions {
				if err := disposition.Validate(); err != nil {
					t.Fatalf("Disposition.Validate() error = %v", err)
				}
				if _, duplicate := seen[disposition.SourceID]; duplicate {
					t.Fatalf("duplicate SourceID %q", disposition.SourceID)
				}
				seen[disposition.SourceID] = struct{}{}
				if _, conflict := accepted[disposition.SourceID]; conflict {
					t.Fatalf("disposition conflicts with accepted ID %q", disposition.SourceID)
				}
				if strings.Contains(disposition.SourceID, "..") {
					t.Fatalf("unsafe source ID %q", disposition.SourceID)
				}
			}
		})
	}
}

func TestGGUFFileGroupingAvoidsCanonicalAcceptedDispositionConflicts(t *testing.T) {
	repository := ggufTestRepository(t, RepositoryPrimary)
	groups, dispositions := groupGGUFFiles(repository, []repoFile{
		{Path: "invalid/gguf-candidate-1.gguf-00001-of-00001.gguf", Size: 1},
		{Path: "../unsafe.gguf", Size: 1},
	})
	if len(groups) != 1 || len(dispositions) != 1 {
		t.Fatalf("grouping = %#v / %#v, want one accepted group and one rejection", groups, dispositions)
	}
	acceptedPath, err := validateArtifactID(groups[0].id, repository.Role, FormatGGUF)
	if err != nil {
		t.Fatalf("accepted group ID invalid: %v", err)
	}
	dispositionPath, err := canonicalDispositionPath(dispositions[0].SourceID, repository.Role, FormatGGUF)
	if err != nil {
		t.Fatalf("disposition SourceID invalid: %v", err)
	}
	if dispositionPath == acceptedPath {
		t.Fatalf("accepted path and disposition path both equal %q", acceptedPath)
	}
}

func TestGGUFFileGroupingAvoidsCanonicalDispositionConflicts(t *testing.T) {
	repository := ggufTestRepository(t, RepositoryPrimary)
	_, dispositions := groupGGUFFiles(repository, []repoFile{
		{Path: "invalid/gguf-candidate-1.gguf-00001-of-00002.gguf", Size: 1},
		{Path: "zzz/../../unsafe.gguf", Size: 1},
	})
	if len(dispositions) != 2 {
		t.Fatalf("dispositions = %#v, want two", dispositions)
	}
	paths := make(map[string]struct{}, len(dispositions))
	for _, disposition := range dispositions {
		path, err := canonicalDispositionPath(disposition.SourceID, repository.Role, FormatGGUF)
		if err != nil {
			t.Fatalf("canonicalDispositionPath() error = %v", err)
		}
		if _, duplicate := paths[path]; duplicate {
			t.Fatalf("duplicate canonical disposition path %q", path)
		}
		paths[path] = struct{}{}
	}
}

func TestGGUFFileGroupingRejectsStandaloneSplitIDCollision(t *testing.T) {
	repository := ggufTestRepository(t, RepositoryPrimary)
	groups, dispositions := groupGGUFFiles(repository, []repoFile{
		{Path: "model.gguf", Size: 1},
		{Path: "model.gguf-00001-of-00001.gguf", Size: 1},
	})
	if len(groups) != 0 || len(dispositions) != 1 {
		t.Fatalf("grouping = %#v / %#v, want one ambiguous rejection", groups, dispositions)
	}
	if len(dispositions[0].Reasons) != 1 || dispositions[0].Reasons[0].Code != ReasonAmbiguousArtifact {
		t.Fatalf("disposition = %#v, want fixed ambiguous-artifact reason", dispositions[0])
	}
}

func TestGGUFFileGroupingRejectsStandaloneIncompleteSplitIDCollision(t *testing.T) {
	repository := ggufTestRepository(t, RepositoryPrimary)
	groups, dispositions := groupGGUFFiles(repository, []repoFile{
		{Path: "model.gguf", Size: 1},
		{Path: "model.gguf-00001-of-00002.gguf", Size: 1},
	})
	if len(groups) != 0 || len(dispositions) != 1 {
		t.Fatalf("grouping = %#v / %#v, want one ambiguous rejection", groups, dispositions)
	}
	if len(dispositions[0].Reasons) != 1 || dispositions[0].Reasons[0].Code != ReasonAmbiguousArtifact {
		t.Fatalf("disposition = %#v, want fixed ambiguous-artifact reason", dispositions[0])
	}
}

func TestGGUFGroupingAndMergeOutputsFormValidProfiles(t *testing.T) {
	payload := buildGGUFTestFile(t, ggufLittleEndian, 3, []ggufTestKV{
		{key: "general.architecture", valueType: ggufTypeString, value: "llama"},
	}, []ggufTestTensor{{name: "weight", dimensions: []uint64{1}, tensorType: 1}})
	for _, role := range []RepositoryRole{RepositoryPrimary, RepositoryExplicitGGUF} {
		t.Run(string(role), func(t *testing.T) {
			repository := ggufTestRepository(t, role)
			groups, dispositions := groupGGUFFiles(repository, []repoFile{
				{Path: "model.gguf", Size: 10},
				{Path: "zzz/../../unsafe.gguf", Size: 1},
			})
			if len(groups) != 1 || len(dispositions) != 1 {
				t.Fatalf("grouping = %#v / %#v, want one group and disposition", groups, dispositions)
			}
			part, err := parseGGUFPart("model.gguf", payload)
			if err != nil {
				t.Fatalf("parseGGUFPart() error = %v", err)
			}
			artifact, err := mergeGGUFParts(repository, groups[0], []parsedGGUFPart{part})
			if err != nil {
				t.Fatalf("mergeGGUFParts() error = %v", err)
			}
			repositories := []Repository{repository}
			if role == RepositoryExplicitGGUF {
				primary := ggufTestRepository(t, RepositoryPrimary)
				primary.ID = "synthetic/base-model"
				var buildErr *ResolutionError
				primary.SourceURL, buildErr = buildHuggingFaceRepositoryURL("https://hub.synthetic.test", primary.ID, primary.CommitSHA)
				if buildErr != nil {
					t.Fatalf("build primary SourceURL: %v", buildErr)
				}
				repositories = []Repository{primary, repository}
			}
			profile := Profile{
				SchemaVersion: CurrentSchemaVersion,
				Repositories:  repositories,
				Artifacts:     []Artifact{artifact},
				Dispositions:  dispositions,
				CollectedAt:   time.Date(2026, time.July, 15, 12, 0, 0, 0, time.UTC),
			}
			if err := profile.Validate(); err != nil {
				t.Fatalf("Profile.Validate() error = %v\nprofile: %#v", err, profile)
			}
		})
	}
}

func TestGGUFMergeStandaloneAndSplit(t *testing.T) {
	repository := ggufTestRepository(t, RepositoryPrimary)
	standaloneData := buildGGUFTestFile(t, ggufLittleEndian, 3, []ggufTestKV{
		{key: "general.architecture", valueType: ggufTypeString, value: "llama"},
		{key: "general.file_type", valueType: ggufTypeUint32, value: uint32(7)},
	}, []ggufTestTensor{{name: "weight", dimensions: []uint64{2, 3}, tensorType: 8}})
	part, err := parseGGUFPart("weights/model Q4_K_M.gguf", standaloneData)
	if err != nil {
		t.Fatalf("parseGGUFPart() error = %v", err)
	}
	groups, dispositions := groupGGUFFiles(repository, []repoFile{{Path: part.path, Size: 99}})
	if len(groups) != 1 || len(dispositions) != 0 {
		t.Fatalf("grouping = %#v / %#v, want one group", groups, dispositions)
	}
	originalGroup := cloneGGUFTestGroup(groups[0])
	originalPart := cloneGGUFTestPart(part)
	artifact, err := mergeGGUFParts(repository, groups[0], []parsedGGUFPart{part})
	if err != nil {
		t.Fatalf("mergeGGUFParts() error = %v", err)
	}
	if artifact.ID != "primary:gguf:weights/model Q4_K_M.gguf" || artifact.Format != FormatGGUF ||
		artifact.RepositoryRole != RepositoryPrimary || artifact.WeightBytes != 99 || artifact.GGUF == nil {
		t.Errorf("artifact = %#v, want canonical standalone GGUF", artifact)
	}
	if artifact.Model.DeclaredQuantization != "" || artifact.Model.DeclaredDType != "" {
		t.Errorf("filename populated structured metadata: %#v", artifact.Model)
	}
	if !strings.Contains(artifact.Files[0].SourceURL, "model%20Q4_K_M.gguf") ||
		!strings.Contains(artifact.Files[0].SourceURL, repository.CommitSHA) {
		t.Errorf("SourceURL = %q, want escaped pinned URL", artifact.Files[0].SourceURL)
	}
	if !reflect.DeepEqual(groups[0], originalGroup) || !reflect.DeepEqual(part, originalPart) {
		t.Fatal("mergeGGUFParts() mutated caller-owned input")
	}
	if err := artifact.Validate(); err != nil {
		t.Fatalf("Artifact.Validate() error = %v", err)
	}

	t.Run("split unions sorted tensor types", func(t *testing.T) {
		files := []repoFile{
			{Path: "model-00002-of-00002.gguf", Size: 20},
			{Path: "model-00001-of-00002.gguf", Size: 10},
		}
		groups, dispositions := groupGGUFFiles(repository, files)
		if len(groups) != 1 || len(dispositions) != 0 {
			t.Fatalf("grouping = %#v / %#v, want one split", groups, dispositions)
		}
		first := part
		first.path = "model-00001-of-00002.gguf"
		first.gguf.TensorTypes = []uint32{8, 2}
		first.splitIndex, first.splitCount, first.splitTensors = ggufUint64Pointer(0), ggufUint64Pointer(2), ggufUint64Pointer(2)
		second := cloneGGUFTestPart(first)
		second.path = "model-00002-of-00002.gguf"
		second.splitIndex = ggufUint64Pointer(1)
		second.gguf.TensorTypes = []uint32{7, 8}
		second.tensorNames = map[string]struct{}{"second_weight": {}}
		second.model = ModelMetadata{Architectures: []string{}}
		second.gguf.FileType = nil
		artifact, err := mergeGGUFParts(repository, groups[0], []parsedGGUFPart{second, first})
		if err != nil {
			t.Fatalf("mergeGGUFParts() error = %v", err)
		}
		if artifact.WeightBytes != 30 || !reflect.DeepEqual(artifact.GGUF.TensorTypes, []uint32{2, 7, 8}) {
			t.Errorf("artifact = %#v, want checked total and sorted tensor type union", artifact)
		}
	})
}

func TestGGUFMergeRejectsMismatchAndInvalidInputs(t *testing.T) {
	repository := ggufTestRepository(t, RepositoryPrimary)
	groups, dispositions := groupGGUFFiles(repository, []repoFile{
		{Path: "model-00001-of-00002.gguf", Size: 1},
		{Path: "model-00002-of-00002.gguf", Size: 1},
	})
	if len(groups) != 1 || len(dispositions) != 0 {
		t.Fatalf("grouping = %#v / %#v, want one split", groups, dispositions)
	}
	data := buildGGUFTestFile(t, ggufLittleEndian, 3, []ggufTestKV{
		{key: "general.architecture", valueType: ggufTypeString, value: "llama"},
		{key: "llama.context_length", valueType: ggufTypeUint64, value: uint64(4096)},
	}, []ggufTestTensor{{name: "weight", dimensions: []uint64{1}, tensorType: 1}})
	first, err := parseGGUFPart("model-00001-of-00002.gguf", data)
	if err != nil {
		t.Fatalf("parse first: %v", err)
	}
	second := cloneGGUFTestPart(first)
	second.path = "model-00002-of-00002.gguf"
	first.splitIndex, first.splitCount, first.splitTensors = ggufUint64Pointer(0), ggufUint64Pointer(2), ggufUint64Pointer(2)
	second.splitIndex, second.splitCount, second.splitTensors = ggufUint64Pointer(1), ggufUint64Pointer(2), ggufUint64Pointer(2)
	second.tensorNames = map[string]struct{}{"second_weight": {}}
	if _, err := mergeGGUFParts(repository, groups[0], []parsedGGUFPart{first, second}); err != nil {
		t.Fatalf("baseline merge: %v", err)
	}

	tests := []struct {
		name   string
		modify func(*parsedGGUFPart)
	}{
		{name: "version", modify: func(p *parsedGGUFPart) { p.gguf.Version = 2 }},
		{name: "byte order", modify: func(p *parsedGGUFPart) { p.order = ggufBigEndian }},
		{name: "architecture", modify: func(p *parsedGGUFPart) { p.model.ModelType = "other" }},
		{name: "missing versus present dimension", modify: func(p *parsedGGUFPart) { p.model.ContextLength = nil }},
		{name: "dimension value", modify: func(p *parsedGGUFPart) { p.model.ContextLength = ggufUint64Pointer(2048) }},
		{name: "declared dtype", modify: func(p *parsedGGUFPart) { p.model.DeclaredDType = "float16" }},
		{name: "declared quantization", modify: func(p *parsedGGUFPart) { p.model.DeclaredQuantization = "q4" }},
		{name: "file type", modify: func(p *parsedGGUFPart) { p.gguf.FileType = ggufUint32Pointer(9) }},
		{name: "quantization version", modify: func(p *parsedGGUFPart) { p.gguf.QuantizationVersion = ggufUint32Pointer(2) }},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			changed := cloneGGUFTestPart(second)
			test.modify(&changed)
			if _, err := mergeGGUFParts(repository, groups[0], []parsedGGUFPart{first, changed}); err != errInvalidGGUFArtifact {
				t.Fatalf("mergeGGUFParts() error = %v, want fixed invalid artifact error", err)
			}
		})
	}

	t.Run("correspondence", func(t *testing.T) {
		for _, parts := range [][]parsedGGUFPart{{first}, {first, first}, {first, {path: "other.gguf", model: second.model, gguf: second.gguf, order: second.order}}} {
			if _, err := mergeGGUFParts(repository, groups[0], parts); err != errInvalidGGUFArtifact {
				t.Errorf("mergeGGUFParts(%#v) error = %v, want fixed invalid artifact error", parts, err)
			}
		}
	})
}

func ggufTestRepository(t *testing.T, role RepositoryRole) Repository {
	t.Helper()
	const origin = "https://hub.synthetic.test"
	repository := Repository{
		Role:      role,
		ID:        "synthetic/gguf-model",
		CommitSHA: strings.Repeat("b", 40),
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

func cloneGGUFTestGroup(group ggufGroup) ggufGroup {
	cloned := group
	cloned.files = append([]repoFile{}, group.files...)
	return cloned
}

func cloneGGUFTestPart(part parsedGGUFPart) parsedGGUFPart {
	cloned := part
	cloned.model = cloneModelMetadata(part.model)
	cloned.gguf = cloneGGUFMetadata(part.gguf)
	return cloned
}

func ggufUint64Pointer(value uint64) *uint64 {
	return &value
}

func ggufUint32Pointer(value uint32) *uint32 {
	return &value
}
