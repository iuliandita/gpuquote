package model

import (
	"errors"
	"math"
	"reflect"
	"strings"
	"testing"
)

func TestConfigExtractsOnlyGenericStandardFields(t *testing.T) {
	payload := []byte(`{
		"model_type":"synthetic_transformer",
		"architectures":["SyntheticForCausalLM","SyntheticForSequenceClassification"],
		"torch_dtype":"float16",
		"quantization_config":{"quant_method":"synthetic_quant","bits":4,"nested":{"quant_method":"ignored"}},
		"max_position_embeddings":8192,
		"num_hidden_layers":32,
		"hidden_size":4096,
		"num_attention_heads":32,
		"num_key_value_heads":8,
		"head_dim":128,
		"n_layer":999,
		"text_config":{"hidden_size":777},
		"vocab_size":32000
	}`)
	metadata, resolutionErr := parseConfigJSON(payload)
	if resolutionErr != nil {
		t.Fatalf("parseConfigJSON() error = %v, want nil", resolutionErr)
	}
	want := ModelMetadata{
		ModelType:            "synthetic_transformer",
		Architectures:        []string{"SyntheticForCausalLM", "SyntheticForSequenceClassification"},
		DeclaredDType:        "float16",
		DeclaredQuantization: "synthetic_quant",
		UnsupportedLayout:    true,
		ContextLength:        uint64Pointer(8192),
		LayerCount:           uint64Pointer(32),
		HiddenSize:           uint64Pointer(4096),
		AttentionHeadCount:   uint64Pointer(32),
		KVHeadCount:          uint64Pointer(8),
		KeyHeadDimension:     uint64Pointer(128),
		ValueHeadDimension:   uint64Pointer(128),
	}
	if !reflect.DeepEqual(metadata, want) {
		t.Errorf("metadata = %#v, want %#v", metadata, want)
	}
}

func TestConfigResolvesCanonicalAndAliasDType(t *testing.T) {
	tests := []struct {
		name     string
		payload  string
		want     string
		wantCode FailureCode
	}{
		{name: "canonical only", payload: `{"dtype":"float16"}`, want: "float16"},
		{name: "alias only", payload: `{"torch_dtype":"bfloat16"}`, want: "bfloat16"},
		{name: "equal dual", payload: `{"dtype":"float16","torch_dtype":"float16"}`, want: "float16"},
		{name: "conflicting dual", payload: `{"dtype":"float16","torch_dtype":"float32"}`, wantCode: FailureInvalidResponse},
		{name: "duplicate canonical", payload: `{"dtype":"float16","dtype":"float16"}`, wantCode: FailureInvalidResponse},
		{name: "duplicate alias", payload: `{"torch_dtype":"float16","torch_dtype":"float16"}`, wantCode: FailureInvalidResponse},
		{name: "both null", payload: `{"dtype":null,"torch_dtype":null}`},
		{name: "canonical null uses alias", payload: `{"dtype":null,"torch_dtype":"float32"}`, want: "float32"},
		{name: "alias null uses canonical", payload: `{"dtype":"bfloat16","torch_dtype":null}`, want: "bfloat16"},
		{name: "both empty", payload: `{"dtype":"","torch_dtype":""}`, wantCode: FailureInvalidResponse},
		{name: "canonical empty", payload: `{"dtype":"","torch_dtype":"float32"}`, wantCode: FailureInvalidResponse},
		{name: "alias empty", payload: `{"dtype":"bfloat16","torch_dtype":""}`, wantCode: FailureInvalidResponse},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			metadata, resolutionErr := parseConfigJSON([]byte(test.payload))
			if test.wantCode != "" {
				assertConfigResolutionError(t, resolutionErr, test.wantCode)
				return
			}
			if resolutionErr != nil {
				t.Fatalf("parseConfigJSON() error = %v, want nil", resolutionErr)
			}
			if metadata.DeclaredDType != test.want {
				t.Errorf("DeclaredDType = %q, want %q", metadata.DeclaredDType, test.want)
			}
		})
	}
}

func TestConfigPreservesMissingDimensions(t *testing.T) {
	tests := []struct {
		name      string
		payload   string
		wantKey   *uint64
		wantValue *uint64
	}{
		{name: "all absent", payload: `{}`, wantKey: nil, wantValue: nil},
		{name: "divisible dimensions derive head dimension", payload: `{"hidden_size":768,"num_attention_heads":12}`, wantKey: uint64Pointer(64), wantValue: uint64Pointer(64)},
		{name: "null head dimension derives from generic dimensions", payload: `{"hidden_size":768,"num_attention_heads":12,"head_dim":null}`, wantKey: uint64Pointer(64), wantValue: uint64Pointer(64)},
		{name: "nondivisible dimensions remain absent", payload: `{"hidden_size":769,"num_attention_heads":12}`},
		{name: "missing attention heads remains absent", payload: `{"hidden_size":768}`},
		{name: "missing hidden size remains absent", payload: `{"num_attention_heads":12}`},
		{name: "KV heads are never defaulted", payload: `{"num_attention_heads":12}`},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			metadata, resolutionErr := parseConfigJSON([]byte(test.payload))
			if resolutionErr != nil {
				t.Fatalf("parseConfigJSON() error = %v, want nil", resolutionErr)
			}
			if !reflect.DeepEqual(metadata.KeyHeadDimension, test.wantKey) || !reflect.DeepEqual(metadata.ValueHeadDimension, test.wantValue) {
				t.Errorf("head dimensions = %v/%v, want %v/%v", metadata.KeyHeadDimension, metadata.ValueHeadDimension, test.wantKey, test.wantValue)
			}
			if test.name == "KV heads are never defaulted" && metadata.KVHeadCount != nil {
				t.Errorf("KVHeadCount = %v, want nil", metadata.KVHeadCount)
			}
		})
	}

	t.Run("null optional numeric fields remain unset", func(t *testing.T) {
		for _, key := range []string{
			"max_position_embeddings",
			"num_hidden_layers",
			"hidden_size",
			"num_attention_heads",
			"num_key_value_heads",
			"head_dim",
		} {
			t.Run(key, func(t *testing.T) {
				metadata, resolutionErr := parseConfigJSON([]byte(`{"` + key + `":null}`))
				if resolutionErr != nil {
					t.Fatalf("parseConfigJSON() error = %v, want nil", resolutionErr)
				}
				if metadata.ContextLength != nil || metadata.LayerCount != nil || metadata.HiddenSize != nil ||
					metadata.AttentionHeadCount != nil || metadata.KVHeadCount != nil ||
					metadata.KeyHeadDimension != nil || metadata.ValueHeadDimension != nil {
					t.Errorf("numeric metadata = %#v, want all fields nil", metadata)
				}
			})
		}
	})
}

func TestConfigRejectsDuplicateCriticalKeysAndOverflow(t *testing.T) {
	t.Run("duplicate extracted top-level keys", func(t *testing.T) {
		for _, keyAndValues := range []string{
			`"model_type":"synthetic_a","model_type":"synthetic_b"`,
			`"architectures":[],"architectures":[]`,
			`"dtype":"float16","dtype":"float16"`,
			`"torch_dtype":"float16","torch_dtype":"float32"`,
			`"quantization_config":{},"quantization_config":{}`,
			`"max_position_embeddings":1,"max_position_embeddings":2`,
			`"num_hidden_layers":1,"num_hidden_layers":2`,
			`"hidden_size":1,"hidden_size":2`,
			`"num_attention_heads":1,"num_attention_heads":2`,
			`"num_key_value_heads":1,"num_key_value_heads":2`,
			`"head_dim":1,"head_dim":2`,
		} {
			_, resolutionErr := parseConfigJSON([]byte("{" + keyAndValues + "}"))
			assertConfigResolutionError(t, resolutionErr, FailureInvalidResponse)
		}
	})

	t.Run("duplicate quant method", func(t *testing.T) {
		_, resolutionErr := parseConfigJSON([]byte(`{"quantization_config":{"quant_method":"synthetic_a","quant_method":"synthetic_b"}}`))
		assertConfigResolutionError(t, resolutionErr, FailureInvalidResponse)
	})

	t.Run("duplicate architecture strings", func(t *testing.T) {
		_, resolutionErr := parseConfigJSON([]byte(`{"architectures":["SyntheticModel","SyntheticModel"]}`))
		assertConfigResolutionError(t, resolutionErr, FailureInvalidResponse)
	})

	t.Run("numeric overflow", func(t *testing.T) {
		payload := `{"hidden_size":` + strings.Repeat("9", len("18446744073709551615")+1) + `}`
		_, resolutionErr := parseConfigJSON([]byte(payload))
		assertConfigResolutionError(t, resolutionErr, FailureInvalidResponse)
	})

	t.Run("malformed and conflicting types", func(t *testing.T) {
		payloads := []string{
			`[]`,
			`null`,
			`{"model_type":null}`,
			`{"model_type":1}`,
			`{"architectures":"SyntheticModel"}`,
			`{"architectures":[1]}`,
			`{"torch_dtype":true}`,
			`{"quantization_config":null}`,
			`{"quantization_config":[]}`,
			`{"quantization_config":{}}`,
			`{"quantization_config":{"bits":4}}`,
			`{"quantization_config":{"quant_method":4}}`,
			`{"max_position_embeddings":0}`,
			`{"num_hidden_layers":-1}`,
			`{"hidden_size":1.5}`,
			`{"num_attention_heads":1e2}`,
			`{"num_key_value_heads":"8"}`,
			`{"head_dim":1.5}`,
			`{"model_type":"Synthetic Uppercase"}`,
			`{"architectures":["unsafe\narchitecture"]}`,
			`{"model_type":"synthetic"}{}`,
			`{"model_type":"synthetic"} trailing`,
		}
		for _, payload := range payloads {
			_, resolutionErr := parseConfigJSON([]byte(payload))
			assertConfigResolutionError(t, resolutionErr, FailureInvalidResponse)
			if strings.Contains(resolutionErr.Error(), payload) {
				t.Errorf("error exposes payload %q", payload)
			}
		}
	})

	t.Run("invalid UTF-8", func(t *testing.T) {
		payload := append([]byte(`{"model_type":"`), 0xff)
		payload = append(payload, []byte(`"}`)...)
		_, resolutionErr := parseConfigJSON(payload)
		assertConfigResolutionError(t, resolutionErr, FailureInvalidResponse)
	})

	t.Run("bounded input", func(t *testing.T) {
		payload := make([]byte, maxMetadataFileBytes+1)
		copy(payload, `{}`)
		_, resolutionErr := parseConfigJSON(payload)
		assertConfigResolutionError(t, resolutionErr, FailureMetadataTooLarge)
	})

	t.Run("maximum uint64 is accepted", func(t *testing.T) {
		metadata, resolutionErr := parseConfigJSON([]byte(`{"hidden_size":18446744073709551615}`))
		if resolutionErr != nil {
			t.Fatalf("parseConfigJSON() error = %v, want nil", resolutionErr)
		}
		if metadata.HiddenSize == nil || *metadata.HiddenSize != math.MaxUint64 {
			t.Errorf("HiddenSize = %v, want MaxUint64", metadata.HiddenSize)
		}
	})
}

func assertConfigResolutionError(t *testing.T, resolutionErr *ResolutionError, wantCode FailureCode) {
	t.Helper()
	if resolutionErr == nil {
		t.Fatalf("error = nil, want %q", wantCode)
	}
	var target *ResolutionError
	if !errors.As(resolutionErr, &target) {
		t.Fatalf("error type = %T, want *ResolutionError", resolutionErr)
	}
	if target.Code != wantCode {
		t.Errorf("error code = %q, want %q", target.Code, wantCode)
	}
}
