package model

import (
	"bytes"
	"encoding/json"
	"strings"
	"testing"
)

func TestRepositoryIDValidation(t *testing.T) {
	tests := []struct {
		name    string
		value   string
		wantErr bool
	}{
		{name: "owner and name", value: "example/model"},
		{name: "safe punctuation", value: "example-org/model_name.v2"},
		{name: "empty", value: "", wantErr: true},
		{name: "missing owner", value: "model", wantErr: true},
		{name: "empty owner", value: "/model", wantErr: true},
		{name: "empty name", value: "example/", wantErr: true},
		{name: "extra segment", value: "example/team/model", wantErr: true},
		{name: "leading punctuation", value: "example/.model", wantErr: true},
		{name: "trailing punctuation", value: "example/model-", wantErr: true},
		{name: "double hyphen", value: "example/model--v2", wantErr: true},
		{name: "double dot", value: "example/model..v2", wantErr: true},
		{name: "backslash", value: `example\model`, wantErr: true},
		{name: "control", value: "example/model\n", wantErr: true},
		{name: "invalid UTF-8", value: string([]byte{'e', 'x', '/', 0xff}), wantErr: true},
		{name: "too long", value: "example/" + strings.Repeat("a", 90), wantErr: true},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			err := ValidateRepositoryID(test.value)
			if test.wantErr && err == nil {
				t.Fatal("ValidateRepositoryID() error = nil, want non-nil")
			}
			if !test.wantErr && err != nil {
				t.Fatalf("ValidateRepositoryID() error = %v, want nil", err)
			}
			if err != nil && test.value != "" && strings.Contains(err.Error(), test.value) {
				t.Errorf("ValidateRepositoryID() error echoes input: %q", err)
			}
		})
	}
}

func TestRevisionAndCommitValidation(t *testing.T) {
	revisions := []struct {
		name    string
		value   string
		wantErr bool
	}{
		{name: "branch", value: "main"},
		{name: "nested ref", value: "refs/pr/7"},
		{name: "release tag", value: "release-v2.1"},
		{name: "empty", value: "", wantErr: true},
		{name: "absolute", value: "/main", wantErr: true},
		{name: "empty segment", value: "refs//7", wantErr: true},
		{name: "dot segment", value: "refs/./7", wantErr: true},
		{name: "leading dot segment", value: "refs/.hidden", wantErr: true},
		{name: "parent segment", value: "refs/../7", wantErr: true},
		{name: "backslash", value: `refs\main`, wantErr: true},
		{name: "Git ref control", value: "main\x00hidden", wantErr: true},
		{name: "Git ref punctuation", value: "main~1", wantErr: true},
		{name: "invalid UTF-8", value: string([]byte{0xff}), wantErr: true},
		{name: "too long", value: strings.Repeat("a", 257), wantErr: true},
	}
	for _, test := range revisions {
		t.Run("revision "+test.name, func(t *testing.T) {
			err := ValidateRevision(test.value)
			if test.wantErr && err == nil {
				t.Fatal("ValidateRevision() error = nil, want non-nil")
			}
			if !test.wantErr && err != nil {
				t.Fatalf("ValidateRevision() error = %v, want nil", err)
			}
		})
	}

	commits := []struct {
		name    string
		value   string
		wantErr bool
	}{
		{name: "full lowercase SHA", value: strings.Repeat("a1", 20)},
		{name: "empty", value: "", wantErr: true},
		{name: "short", value: strings.Repeat("a", 39), wantErr: true},
		{name: "long", value: strings.Repeat("a", 41), wantErr: true},
		{name: "uppercase", value: strings.Repeat("A", 40), wantErr: true},
		{name: "non-hex", value: strings.Repeat("g", 40), wantErr: true},
	}
	for _, test := range commits {
		t.Run("commit "+test.name, func(t *testing.T) {
			err := ValidateCommitSHA(test.value)
			if test.wantErr && err == nil {
				t.Fatal("ValidateCommitSHA() error = nil, want non-nil")
			}
			if !test.wantErr && err != nil {
				t.Fatalf("ValidateCommitSHA() error = %v, want nil", err)
			}
		})
	}
}

func TestRepositoryPathValidation(t *testing.T) {
	tests := []struct {
		name    string
		value   string
		wantErr bool
	}{
		{name: "file", value: "model.safetensors"},
		{name: "nested file", value: "weights/model-00001-of-00002.safetensors"},
		{name: "Unicode file", value: "weights/model-\u03b1.gguf"},
		{name: "empty", value: "", wantErr: true},
		{name: "absolute", value: "/weights/model.gguf", wantErr: true},
		{name: "backslash", value: `weights\model.gguf`, wantErr: true},
		{name: "dot segment", value: "weights/./model.gguf", wantErr: true},
		{name: "parent segment", value: "weights/../model.gguf", wantErr: true},
		{name: "empty segment", value: "weights//model.gguf", wantErr: true},
		{name: "control character", value: "weights/model\n.gguf", wantErr: true},
		{name: "invalid UTF-8", value: string([]byte{'m', 0xff}), wantErr: true},
		{name: "over limit", value: strings.Repeat("a", 4097), wantErr: true},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			err := ValidateRepositoryPath(test.value)
			if test.wantErr && err == nil {
				t.Fatal("ValidateRepositoryPath() error = nil, want non-nil")
			}
			if !test.wantErr && err != nil {
				t.Fatalf("ValidateRepositoryPath() error = %v, want nil", err)
			}
		})
	}
}

func TestDispositionSourceCanonicalization(t *testing.T) {
	tests := []struct {
		name    string
		source  string
		role    RepositoryRole
		format  ArtifactFormat
		wantErr bool
	}{
		{name: "safe colon path", source: "weights/model:variant.gguf", role: RepositoryPrimary, format: FormatGGUF},
		{name: "unknown prefix remains a path", source: "release:gguf:model.gguf", role: RepositoryPrimary, format: FormatGGUF},
		{name: "matching structured ID", source: "primary:gguf:weights/model.gguf", role: RepositoryPrimary, format: FormatGGUF},
		{name: "structured role mismatch", source: "primary:gguf:weights/model.gguf", role: RepositoryExplicitGGUF, format: FormatGGUF, wantErr: true},
		{name: "structured format mismatch", source: "primary:gguf:weights/model.gguf", role: RepositoryPrimary, format: FormatSafetensors, wantErr: true},
		{name: "known structured prefix is not an ambiguous raw path", source: "primary:gguf:", role: RepositoryPrimary, format: FormatGGUF, wantErr: true},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			disposition := Disposition{
				RepositoryRole: test.role,
				SourceID:       test.source,
				Format:         test.format,
				Status:         DispositionUnknown,
				Reasons:        []Reason{{Code: ReasonMetadataMissing, Field: "model", Message: ReasonMessageMetadataMissing}},
			}
			err := disposition.Validate()
			if test.wantErr && err == nil {
				t.Fatal("Disposition.Validate() error = nil, want non-nil")
			}
			if !test.wantErr && err != nil {
				t.Fatalf("Disposition.Validate() error = %v, want nil", err)
			}
		})
	}
}

func TestResolutionErrorNeverEchoesUntrustedContent(t *testing.T) {
	tests := []struct {
		code    FailureCode
		message string
	}{
		{code: FailureInvalidRequest, message: "invalid request"},
		{code: FailureAuthentication, message: "authentication failed"},
		{code: FailureNotFound, message: "repository not found"},
		{code: FailureRateLimited, message: "rate limited"},
		{code: FailureTimeout, message: "request timed out"},
		{code: FailureRequestFailed, message: "request failed"},
		{code: FailureUnavailable, message: "service unavailable"},
		{code: FailureInvalidResponse, message: "invalid response"},
		{code: FailureMetadataTooLarge, message: "metadata exceeds size limit"},
		{code: FailureRevisionInconsistent, message: "repository revision changed during resolution"},
	}
	for _, test := range tests {
		t.Run(string(test.code), func(t *testing.T) {
			resolutionError := ResolutionError{Code: test.code}
			if err := resolutionError.Validate(); err != nil {
				t.Fatalf("ResolutionError.Validate() error = %v, want nil", err)
			}
			if got := resolutionError.Error(); got != test.message {
				t.Errorf("ResolutionError.Error() = %q, want %q", got, test.message)
			}
		})
	}

	t.Run("valid JSON is bounded", func(t *testing.T) {
		encoded, err := json.Marshal(ResolutionError{Code: FailureTimeout, HTTPStatus: 504, RetryAfterSeconds: 3})
		if err != nil {
			t.Fatalf("json.Marshal(ResolutionError) error = %v", err)
		}
		want := `{"code":"timeout","http_status":504,"retry_after_seconds":3}`
		if string(encoded) != want {
			t.Errorf("json.Marshal(ResolutionError) = %s, want %s", encoded, want)
		}
	})

	t.Run("invalid code is never echoed", func(t *testing.T) {
		untrusted := "repository/model?token=secret\ntransport failure: private body"
		resolutionError := ResolutionError{Code: FailureCode(untrusted)}
		if got := resolutionError.Error(); got != "resolution failed" {
			t.Errorf("ResolutionError.Error() = %q, want fixed fallback", got)
		}
		encoded, err := json.Marshal(resolutionError)
		if bytes.Contains(encoded, []byte(untrusted)) {
			t.Errorf("json.Marshal() output echoes untrusted content: %s", encoded)
		}
		if err != nil && strings.Contains(err.Error(), untrusted) {
			t.Errorf("json.Marshal() error echoes untrusted content: %q", err)
		}
		if err == nil {
			t.Fatal("json.Marshal() error = nil for invalid failure code")
		}
	})
}
