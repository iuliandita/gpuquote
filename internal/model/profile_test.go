package model

import (
	"bytes"
	"encoding/json"
	"reflect"
	"strings"
	"testing"
	"time"
)

func uint32Pointer(value uint32) *uint32 {
	return &value
}

func uint64Pointer(value uint64) *uint64 {
	return &value
}

func validProfile() Profile {
	return Profile{
		SchemaVersion: 1,
		Repositories: []Repository{
			{
				Role:      RepositoryPrimary,
				ID:        "example/model",
				CommitSHA: strings.Repeat("a", 40),
				Access:    AccessPublic,
				SourceURL: "https://models.example.test/example/model",
			},
		},
		Artifacts: []Artifact{
			{
				ID:             "primary:safetensors:model.safetensors",
				Format:         FormatSafetensors,
				RepositoryRole: RepositoryPrimary,
				Files: []ArtifactFile{
					{
						Path:      "model.safetensors",
						SizeBytes: 128,
						SourceURL: "https://models.example.test/example/model/model.safetensors",
					},
				},
				WeightBytes: 128,
				Model: ModelMetadata{
					ModelType:          "example",
					Architectures:      []string{"ExampleModel"},
					DeclaredDType:      "float16",
					ContextLength:      uint64Pointer(4096),
					LayerCount:         uint64Pointer(24),
					HiddenSize:         uint64Pointer(2048),
					AttentionHeadCount: uint64Pointer(16),
					KVHeadCount:        uint64Pointer(8),
					KeyHeadDimension:   uint64Pointer(128),
					ValueHeadDimension: uint64Pointer(128),
				},
			},
		},
		Dispositions: []Disposition{},
		CollectedAt:  time.Date(2026, time.July, 14, 12, 0, 0, 0, time.UTC),
	}
}

func TestProfileValidationAndStableJSON(t *testing.T) {
	tests := []struct {
		name    string
		modify  func(*Profile)
		wantErr string
	}{
		{name: "valid"},
		{name: "unknown schema", modify: func(p *Profile) { p.SchemaVersion = 2 }, wantErr: "schema_version must be 1"},
		{name: "zero collection time", modify: func(p *Profile) { p.CollectedAt = time.Time{} }, wantErr: "collected_at must be nonzero UTC"},
		{name: "non-UTC collection time", modify: func(p *Profile) {
			p.CollectedAt = time.Date(2026, time.July, 14, 12, 0, 0, 0, time.FixedZone("offset", 3600))
		}, wantErr: "collected_at must be nonzero UTC"},
		{name: "missing primary repository", modify: func(p *Profile) { p.Repositories = nil }, wantErr: "profile must include exactly one primary repository"},
		{name: "duplicate repository role", modify: func(p *Profile) { p.Repositories = append(p.Repositories, p.Repositories[0]) }, wantErr: "repository roles must be unique"},
		{name: "duplicate artifact ID", modify: func(p *Profile) { p.Artifacts = append(p.Artifacts, p.Artifacts[0]) }, wantErr: "artifact IDs must be unique"},
		{name: "artifact without repository", modify: func(p *Profile) { p.Artifacts[0].RepositoryRole = RepositoryExplicitGGUF }, wantErr: "artifact repository_role must reference a profile repository"},
		{name: "zero file size", modify: func(p *Profile) { p.Artifacts[0].Files[0].SizeBytes = 0 }, wantErr: "artifact file size_bytes must be greater than zero"},
		{name: "inconsistent total", modify: func(p *Profile) { p.Artifacts[0].WeightBytes = 127 }, wantErr: "artifact weight_bytes must equal the sum of file sizes"},
		{name: "unsafe artifact ID", modify: func(p *Profile) { p.Artifacts[0].ID = "primary:safetensors:other.safetensors" }, wantErr: "artifact ID must match its role and format"},
		{name: "safetensors with GGUF metadata", modify: func(p *Profile) { p.Artifacts[0].GGUF = &GGUFMetadata{Version: 3} }, wantErr: "safetensors artifact must not include GGUF metadata"},
		{name: "duplicate disposition", modify: func(p *Profile) {
			disposition := Disposition{
				RepositoryRole: RepositoryPrimary,
				SourceID:       "unused.gguf",
				Format:         FormatGGUF,
				Status:         DispositionUnknown,
				Reasons:        []Reason{{Code: ReasonMetadataMissing, Field: "model", Message: ReasonMessageMetadataMissing}},
			}
			p.Dispositions = []Disposition{disposition, disposition}
		}, wantErr: "dispositions must be unique by canonical candidate"},
		{name: "invalid reason message", modify: func(p *Profile) {
			p.Dispositions = []Disposition{{
				RepositoryRole: RepositoryPrimary,
				SourceID:       "model.safetensors",
				Format:         FormatSafetensors,
				Status:         DispositionRejected,
				Reasons: []Reason{{
					Code:    ReasonMetadataMissing,
					Field:   "model.architectures",
					Message: "caller supplied content",
				}},
			}}
		}, wantErr: "reason message must match its code"},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			profile := validProfile()
			if test.modify != nil {
				test.modify(&profile)
			}
			err := profile.Validate()
			if test.wantErr == "" {
				if err != nil {
					t.Fatalf("Profile.Validate() error = %v, want nil", err)
				}
				return
			}
			if err == nil || err.Error() != test.wantErr {
				t.Fatalf("Profile.Validate() error = %v, want %q", err, test.wantErr)
			}
		})
	}

	t.Run("nil collections encode as arrays", func(t *testing.T) {
		emptyProfileJSON, err := json.Marshal(Profile{
			SchemaVersion: 1,
			CollectedAt:   time.Date(2026, time.July, 14, 12, 0, 0, 0, time.UTC),
		})
		if err != nil {
			t.Fatalf("json.Marshal(Profile) error = %v", err)
		}
		wantProfileJSON := `{"schema_version":1,"repositories":[],"artifacts":[],"dispositions":[],"collected_at":"2026-07-14T12:00:00Z"}`
		if string(emptyProfileJSON) != wantProfileJSON {
			t.Errorf("json.Marshal(Profile) = %s, want %s", emptyProfileJSON, wantProfileJSON)
		}

		values := []struct {
			name  string
			value any
			want  []string
		}{
			{
				name: "artifact collections",
				value: Artifact{
					Model: ModelMetadata{},
					GGUF:  &GGUFMetadata{},
				},
				want: []string{`"files":[]`, `"architectures":[]`, `"tensor_types":[]`},
			},
			{name: "model architectures", value: ModelMetadata{}, want: []string{`"architectures":[]`}},
			{name: "GGUF tensor types", value: GGUFMetadata{}, want: []string{`"tensor_types":[]`}},
			{name: "disposition reasons", value: Disposition{}, want: []string{`"reasons":[]`}},
		}
		for _, value := range values {
			t.Run(value.name, func(t *testing.T) {
				encoded, err := json.Marshal(value.value)
				if err != nil {
					t.Fatalf("json.Marshal() error = %v", err)
				}
				for _, want := range value.want {
					if !bytes.Contains(encoded, []byte(want)) {
						t.Errorf("json.Marshal() = %s, want substring %s", encoded, want)
					}
				}
				if bytes.Contains(encoded, []byte(":null")) {
					t.Errorf("json.Marshal() = %s, want no null collection", encoded)
				}
			})
		}
	})

	t.Run("equivalent profiles have stable order", func(t *testing.T) {
		left := validProfile()
		left.Repositories = append(left.Repositories, Repository{
			Role:      RepositoryExplicitGGUF,
			ID:        "example/quantized-model",
			CommitSHA: strings.Repeat("b", 40),
			Access:    AccessGated,
			SourceURL: "https://models.example.test/example/quantized-model",
		})
		left.Artifacts = append(left.Artifacts, Artifact{
			ID:             "explicit_gguf:gguf:weights/example",
			Format:         FormatGGUF,
			RepositoryRole: RepositoryExplicitGGUF,
			Files: []ArtifactFile{
				{Path: "weights/example-00002-of-00002.gguf", SizeBytes: 64, SourceURL: "https://models.example.test/example/quantized-model/weights/example-00002-of-00002.gguf"},
				{Path: "weights/example-00001-of-00002.gguf", SizeBytes: 64, SourceURL: "https://models.example.test/example/quantized-model/weights/example-00001-of-00002.gguf"},
			},
			WeightBytes: 128,
			Model:       ModelMetadata{Architectures: []string{"ExampleModel"}},
			GGUF:        &GGUFMetadata{Version: 3, TensorTypes: []uint32{2, 1}},
		})
		left.Dispositions = []Disposition{
			{
				RepositoryRole: RepositoryExplicitGGUF,
				SourceID:       "weights/unused.gguf",
				Format:         FormatGGUF,
				Status:         DispositionRejected,
				Reasons: []Reason{{
					Code:    ReasonUnsupportedFormat,
					Field:   "format",
					Message: ReasonMessageUnsupportedFormat,
				}},
			},
		}
		right := left
		right.Repositories = []Repository{left.Repositories[1], left.Repositories[0]}
		right.Artifacts = []Artifact{left.Artifacts[1], left.Artifacts[0]}

		leftJSON, err := json.Marshal(left)
		if err != nil {
			t.Fatalf("json.Marshal(left) error = %v", err)
		}
		rightJSON, err := json.Marshal(right)
		if err != nil {
			t.Fatalf("json.Marshal(right) error = %v", err)
		}
		if !bytes.Equal(leftJSON, rightJSON) {
			t.Errorf("equivalent profile JSON differs:\nleft:  %s\nright: %s", leftJSON, rightJSON)
		}
	})
}

func TestProfileMarshalJSONRejectsUnsafeNestedValues(t *testing.T) {
	const sensitiveMarker = "SENSITIVE_MARKER_123"
	tests := []struct {
		name   string
		modify func(*Profile)
	}{
		{
			name: "reason message",
			modify: func(profile *Profile) {
				profile.Dispositions = []Disposition{{
					RepositoryRole: RepositoryPrimary,
					SourceID:       "unused.gguf",
					Format:         FormatGGUF,
					Status:         DispositionRejected,
					Reasons: []Reason{{
						Code:    ReasonInvalidMetadata,
						Field:   "model",
						Message: sensitiveMarker,
					}},
				}}
			},
		},
		{
			name: "repository source URL",
			modify: func(profile *Profile) {
				profile.Repositories[0].SourceURL = "https://models.example.test/example/model?token=" + sensitiveMarker
			},
		},
		{
			name: "artifact file source URL",
			modify: func(profile *Profile) {
				profile.Artifacts[0].Files[0].SourceURL = "https://models.example.test/example/model/model.safetensors?token=" + sensitiveMarker
			},
		},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			profile := validProfile()
			test.modify(&profile)

			encoded, err := json.Marshal(profile)
			if err == nil {
				t.Fatalf("json.Marshal(Profile) error = nil, output = %s", encoded)
			}
			if bytes.Contains(encoded, []byte(sensitiveMarker)) {
				t.Errorf("json.Marshal(Profile) output contains sensitive marker: %s", encoded)
			}
			if strings.Contains(err.Error(), sensitiveMarker) {
				t.Errorf("json.Marshal(Profile) error contains sensitive marker: %q", err)
			}
			if !strings.Contains(err.Error(), "model profile is invalid") {
				t.Errorf("json.Marshal(Profile) error = %q, want fixed generic error", err)
			}
		})
	}
}

func TestProfileCanonicalCandidateConflicts(t *testing.T) {
	tests := []struct {
		name    string
		modify  func(*Profile)
		wantErr string
	}{
		{
			name: "accepted candidate dispositioned by raw path",
			modify: func(profile *Profile) {
				profile.Dispositions = []Disposition{{
					RepositoryRole: RepositoryPrimary,
					SourceID:       "model.safetensors",
					Format:         FormatSafetensors,
					Status:         DispositionUnknown,
					Reasons:        []Reason{{Code: ReasonMetadataConflict, Field: "model", Message: ReasonMessageMetadataConflict}},
				}}
			},
			wantErr: "disposition must not match an accepted artifact",
		},
		{
			name: "accepted candidate dispositioned by full artifact ID",
			modify: func(profile *Profile) {
				profile.Dispositions = []Disposition{{
					RepositoryRole: RepositoryPrimary,
					SourceID:       "primary:safetensors:model.safetensors",
					Format:         FormatSafetensors,
					Status:         DispositionRejected,
					Reasons:        []Reason{{Code: ReasonInvalidMetadata, Field: "model", Message: ReasonMessageInvalidMetadata}},
				}}
			},
			wantErr: "disposition must not match an accepted artifact",
		},
		{
			name: "raw path and full artifact ID are duplicate candidates",
			modify: func(profile *Profile) {
				reason := Reason{Code: ReasonMetadataMissing, Field: "model", Message: ReasonMessageMetadataMissing}
				profile.Dispositions = []Disposition{
					{RepositoryRole: RepositoryPrimary, SourceID: "weights/example.gguf", Format: FormatGGUF, Status: DispositionUnknown, Reasons: []Reason{reason}},
					{RepositoryRole: RepositoryPrimary, SourceID: "primary:gguf:weights/example.gguf", Format: FormatGGUF, Status: DispositionRejected, Reasons: []Reason{reason}},
				}
			},
			wantErr: "dispositions must be unique by canonical candidate",
		},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			profile := validProfile()
			test.modify(&profile)
			err := profile.Validate()
			if err == nil || err.Error() != test.wantErr {
				t.Fatalf("Profile.Validate() error = %v, want %q", err, test.wantErr)
			}
		})
	}
}

func TestArtifactDimensionsRemainLocal(t *testing.T) {
	dimensions := []struct {
		contextLength uint64
		layerCount    uint64
	}{
		{contextLength: 4096, layerCount: 24},
		{contextLength: 8192, layerCount: 32},
	}

	profile := validProfile()
	profile.Artifacts[0].Model.ContextLength = uint64Pointer(dimensions[0].contextLength)
	profile.Artifacts[0].Model.LayerCount = uint64Pointer(dimensions[0].layerCount)
	profile.Artifacts = append(profile.Artifacts, Artifact{
		ID:             "primary:gguf:weights/example.gguf",
		Format:         FormatGGUF,
		RepositoryRole: RepositoryPrimary,
		Files: []ArtifactFile{{
			Path:      "weights/example.gguf",
			SizeBytes: 64,
			SourceURL: "https://models.example.test/example/model/weights/example.gguf",
		}},
		WeightBytes: 64,
		Model: ModelMetadata{
			Architectures: []string{"ExampleModel"},
			ContextLength: uint64Pointer(dimensions[1].contextLength),
			LayerCount:    uint64Pointer(dimensions[1].layerCount),
		},
		GGUF: &GGUFMetadata{Version: 3, TensorTypes: []uint32{1}},
	})

	encoded, err := json.Marshal(profile)
	if err != nil {
		t.Fatalf("json.Marshal(Profile) error = %v", err)
	}
	var decoded struct {
		Model     json.RawMessage `json:"model"`
		Artifacts []struct {
			Model ModelMetadata `json:"model"`
		} `json:"artifacts"`
	}
	if err := json.Unmarshal(encoded, &decoded); err != nil {
		t.Fatalf("json.Unmarshal(Profile) error = %v", err)
	}
	if decoded.Model != nil {
		t.Errorf("profile-global model metadata = %s, want absent", decoded.Model)
	}
	if len(decoded.Artifacts) != 2 {
		t.Fatalf("artifact count = %d, want 2", len(decoded.Artifacts))
	}
	gotDimensions := map[uint64]uint64{}
	for _, artifact := range decoded.Artifacts {
		if artifact.Model.ContextLength == nil || artifact.Model.LayerCount == nil {
			t.Fatal("artifact dimensions are absent")
		}
		gotDimensions[*artifact.Model.ContextLength] = *artifact.Model.LayerCount
	}
	wantDimensions := make(map[uint64]uint64, len(dimensions))
	for _, dimension := range dimensions {
		wantDimensions[dimension.contextLength] = dimension.layerCount
	}
	if !reflect.DeepEqual(gotDimensions, wantDimensions) {
		t.Errorf("artifact dimensions = %v, want %v", gotDimensions, wantDimensions)
	}
}

func TestArtifactAndDispositionSortingDoesNotMutateInput(t *testing.T) {
	tests := []struct {
		name string
		run  func(*testing.T)
	}{
		{
			name: "artifacts",
			run: func(t *testing.T) {
				fileType := uint32(7)
				contextLength := uint64(8192)
				artifacts := []Artifact{
					{
						ID:             "primary:gguf:weights/zeta",
						Format:         FormatGGUF,
						RepositoryRole: RepositoryPrimary,
						Files: []ArtifactFile{
							{Path: "weights/zeta-00002-of-00002.gguf", SizeBytes: 20, SourceURL: "https://models.example.test/example/model/weights/zeta-00002-of-00002.gguf"},
							{Path: "weights/zeta-00001-of-00002.gguf", SizeBytes: 20, SourceURL: "https://models.example.test/example/model/weights/zeta-00001-of-00002.gguf"},
						},
						WeightBytes: 40,
						Model: ModelMetadata{
							Architectures: []string{"ZetaModel", "AlphaModel"},
							ContextLength: &contextLength,
						},
						GGUF: &GGUFMetadata{Version: 3, FileType: &fileType, TensorTypes: []uint32{7, 1}},
					},
					{
						ID:             "primary:safetensors:model.safetensors",
						Format:         FormatSafetensors,
						RepositoryRole: RepositoryPrimary,
						Files:          []ArtifactFile{{Path: "model.safetensors", SizeBytes: 10, SourceURL: "https://models.example.test/example/model/model.safetensors"}},
						WeightBytes:    10,
						Model:          ModelMetadata{Architectures: []string{"ExampleModel"}},
					},
				}

				sorted := SortArtifacts(artifacts)
				if sorted[0].ID != "primary:gguf:weights/zeta" || sorted[1].ID != "primary:safetensors:model.safetensors" {
					t.Errorf("SortArtifacts() order = [%q, %q]", sorted[0].ID, sorted[1].ID)
				}
				if sorted[0].Files[0].Path != "weights/zeta-00001-of-00002.gguf" {
					t.Errorf("SortArtifacts() nested file order starts with %q", sorted[0].Files[0].Path)
				}
				if sorted[0].Model.Architectures[0] != "AlphaModel" || sorted[0].GGUF.TensorTypes[0] != 1 {
					t.Error("SortArtifacts() did not sort nested collections")
				}
				if artifacts[0].Files[0].Path != "weights/zeta-00002-of-00002.gguf" || artifacts[0].Model.Architectures[0] != "ZetaModel" || artifacts[0].GGUF.TensorTypes[0] != 7 {
					t.Error("SortArtifacts() mutated input collections")
				}

				*sorted[0].Model.ContextLength = 1
				*sorted[0].GGUF.FileType = 1
				sorted[0].Files[0].Path = "mutated.gguf"
				sorted[0].Model.Architectures[0] = "MutatedModel"
				sorted[0].GGUF.TensorTypes[0] = 99
				if contextLength != 8192 || fileType != 7 || artifacts[0].Files[1].Path != "weights/zeta-00001-of-00002.gguf" || artifacts[0].Model.Architectures[1] != "AlphaModel" || artifacts[0].GGUF.TensorTypes[1] != 1 {
					t.Error("SortArtifacts() result aliases nested input data")
				}
			},
		},
		{
			name: "dispositions",
			run: func(t *testing.T) {
				dispositions := []Disposition{
					{
						RepositoryRole: RepositoryPrimary,
						SourceID:       "zeta.gguf",
						Format:         FormatGGUF,
						Status:         DispositionRejected,
						Reasons: []Reason{
							{Code: ReasonUnsafePath, Field: "files.path", Message: ReasonMessageUnsafePath},
							{Code: ReasonMissingFile, Field: "files", Message: ReasonMessageMissingFile},
						},
					},
					{
						RepositoryRole: RepositoryPrimary,
						SourceID:       "alpha.gguf",
						Format:         FormatGGUF,
						Status:         DispositionUnknown,
						Reasons:        []Reason{{Code: ReasonMetadataMissing, Field: "model", Message: ReasonMessageMetadataMissing}},
					},
				}

				sorted := SortDispositions(dispositions)
				if sorted[0].SourceID != "alpha.gguf" || sorted[1].Reasons[0].Code != ReasonMissingFile {
					t.Error("SortDispositions() did not deterministically sort dispositions and reasons")
				}
				if dispositions[0].Reasons[0].Code != ReasonUnsafePath {
					t.Error("SortDispositions() mutated input reasons")
				}
				sorted[1].Reasons[0].Message = "mutated"
				if dispositions[0].Reasons[1].Message != ReasonMessageMissingFile {
					t.Error("SortDispositions() result aliases input reasons")
				}
			},
		},
	}

	for _, test := range tests {
		t.Run(test.name, test.run)
	}
}
