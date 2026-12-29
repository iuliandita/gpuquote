package model

import (
	"bytes"
	"encoding/json"
	"io"
	"strconv"
	"unicode/utf8"
)

var configExtractedKeys = map[string]struct{}{
	"model_type":              {},
	"architectures":           {},
	"dtype":                   {},
	"torch_dtype":             {},
	"quantization_config":     {},
	"max_position_embeddings": {},
	"num_hidden_layers":       {},
	"hidden_size":             {},
	"num_attention_heads":     {},
	"num_key_value_heads":     {},
	"head_dim":                {},
	"intermediate_size":       {},
	"auto_map":                {},
	"layer_types":             {},
	"kv_lora_rank":            {},
	"vision_config":           {},
	"audio_config":            {},
	"text_config":             {},
	"num_experts":             {},
	"num_local_experts":       {},
}

func parseConfigJSON(payload []byte) (ModelMetadata, *ResolutionError) {
	metadata := ModelMetadata{Architectures: []string{}}
	if len(payload) == 0 || int64(len(payload)) > maxMetadataFileBytes || !utf8.Valid(payload) {
		if int64(len(payload)) > maxMetadataFileBytes {
			return ModelMetadata{}, newHubResolutionError(FailureMetadataTooLarge, 0, 0)
		}
		return ModelMetadata{}, newHubResolutionError(FailureInvalidResponse, 0, 0)
	}

	decoder := json.NewDecoder(bytes.NewReader(payload))
	decoder.UseNumber()
	opening, err := decoder.Token()
	if err != nil || opening != json.Delim('{') {
		return ModelMetadata{}, newHubResolutionError(FailureInvalidResponse, 0, 0)
	}

	seen := make(map[string]struct{}, len(configExtractedKeys))
	canonicalDType := ""
	aliasDType := ""
	for decoder.More() {
		keyToken, tokenErr := decoder.Token()
		key, ok := keyToken.(string)
		if tokenErr != nil || !ok {
			return ModelMetadata{}, newHubResolutionError(FailureInvalidResponse, 0, 0)
		}
		if _, extracted := configExtractedKeys[key]; extracted {
			if _, duplicate := seen[key]; duplicate {
				return ModelMetadata{}, newHubResolutionError(FailureInvalidResponse, 0, 0)
			}
			seen[key] = struct{}{}
		}

		switch key {
		case "model_type":
			value, decodeErr := decodeConfigString(decoder)
			if decodeErr != nil {
				return ModelMetadata{}, decodeErr
			}
			metadata.ModelType = value
		case "architectures":
			architectures, decodeErr := decodeConfigArchitectures(decoder)
			if decodeErr != nil {
				return ModelMetadata{}, decodeErr
			}
			metadata.Architectures = architectures
		case "dtype":
			value, decodeErr := decodeOptionalConfigString(decoder)
			if decodeErr != nil {
				return ModelMetadata{}, decodeErr
			}
			canonicalDType = value
		case "torch_dtype":
			value, decodeErr := decodeOptionalConfigString(decoder)
			if decodeErr != nil {
				return ModelMetadata{}, decodeErr
			}
			aliasDType = value
		case "quantization_config":
			value, decodeErr := decodeQuantizationConfig(decoder)
			if decodeErr != nil {
				return ModelMetadata{}, decodeErr
			}
			metadata.DeclaredQuantization = value
		case "max_position_embeddings":
			value, decodeErr := decodeOptionalConfigUint64(decoder)
			if decodeErr != nil {
				return ModelMetadata{}, decodeErr
			}
			metadata.ContextLength = value
		case "num_hidden_layers":
			value, decodeErr := decodeOptionalConfigUint64(decoder)
			if decodeErr != nil {
				return ModelMetadata{}, decodeErr
			}
			metadata.LayerCount = value
		case "hidden_size":
			value, decodeErr := decodeOptionalConfigUint64(decoder)
			if decodeErr != nil {
				return ModelMetadata{}, decodeErr
			}
			metadata.HiddenSize = value
		case "intermediate_size":
			value, decodeErr := decodeOptionalConfigUint64(decoder)
			if decodeErr != nil {
				return ModelMetadata{}, decodeErr
			}
			metadata.IntermediateSize = value
		case "num_attention_heads":
			value, decodeErr := decodeOptionalConfigUint64(decoder)
			if decodeErr != nil {
				return ModelMetadata{}, decodeErr
			}
			metadata.AttentionHeadCount = value
		case "num_key_value_heads":
			value, decodeErr := decodeOptionalConfigUint64(decoder)
			if decodeErr != nil {
				return ModelMetadata{}, decodeErr
			}
			metadata.KVHeadCount = value
		case "head_dim":
			value, decodeErr := decodeOptionalConfigUint64(decoder)
			if decodeErr != nil {
				return ModelMetadata{}, decodeErr
			}
			metadata.KeyHeadDimension = value
			if value != nil {
				valueCopy := *value
				metadata.ValueHeadDimension = &valueCopy
			}
		case "auto_map", "kv_lora_rank", "vision_config", "audio_config", "text_config":
			var raw json.RawMessage
			if err := decoder.Decode(&raw); err != nil {
				return ModelMetadata{}, newHubResolutionError(FailureInvalidResponse, 0, 0)
			}
			metadata.UnsupportedLayout = metadata.UnsupportedLayout || string(raw) != "null"
		case "num_experts", "num_local_experts":
			var count *uint64
			if err := decoder.Decode(&count); err != nil {
				return ModelMetadata{}, newHubResolutionError(FailureInvalidResponse, 0, 0)
			}
			metadata.UnsupportedLayout = metadata.UnsupportedLayout || count != nil && *count > 0
		case "layer_types":
			var types []string
			if err := decoder.Decode(&types); err != nil {
				return ModelMetadata{}, newHubResolutionError(FailureInvalidResponse, 0, 0)
			}
			for _, layerType := range types {
				if layerType != "full_attention" && layerType != "sliding_attention" {
					metadata.UnsupportedLayout = true
				}
				if layerType != types[0] {
					metadata.UnsupportedLayout = true
				}
			}
		default:
			if decodeErr := skipConfigValue(decoder); decodeErr != nil {
				return ModelMetadata{}, decodeErr
			}
		}
	}

	closing, err := decoder.Token()
	if err != nil || closing != json.Delim('}') {
		return ModelMetadata{}, newHubResolutionError(FailureInvalidResponse, 0, 0)
	}
	if _, err := decoder.Token(); err != io.EOF {
		return ModelMetadata{}, newHubResolutionError(FailureInvalidResponse, 0, 0)
	}
	if canonicalDType != "" && aliasDType != "" && canonicalDType != aliasDType {
		return ModelMetadata{}, newHubResolutionError(FailureInvalidResponse, 0, 0)
	}
	metadata.DeclaredDType = canonicalDType
	if metadata.DeclaredDType == "" {
		metadata.DeclaredDType = aliasDType
	}

	if metadata.KeyHeadDimension == nil && metadata.HiddenSize != nil && metadata.AttentionHeadCount != nil {
		hiddenSize := *metadata.HiddenSize
		headCount := *metadata.AttentionHeadCount
		if hiddenSize%headCount == 0 {
			dimension := hiddenSize / headCount
			metadata.KeyHeadDimension = &dimension
			dimensionCopy := dimension
			metadata.ValueHeadDimension = &dimensionCopy
		}
	}
	if err := metadata.Validate(); err != nil {
		return ModelMetadata{}, newHubResolutionError(FailureInvalidResponse, 0, 0)
	}
	return metadata, nil
}

func decodeConfigString(decoder *json.Decoder) (string, *ResolutionError) {
	var raw json.RawMessage
	if err := decoder.Decode(&raw); err != nil {
		return "", newHubResolutionError(FailureInvalidResponse, 0, 0)
	}
	return decodeConfigStringValue(raw)
}

func decodeOptionalConfigString(decoder *json.Decoder) (string, *ResolutionError) {
	var raw json.RawMessage
	if err := decoder.Decode(&raw); err != nil || len(raw) == 0 {
		return "", newHubResolutionError(FailureInvalidResponse, 0, 0)
	}
	if string(raw) == "null" {
		return "", nil
	}
	return decodeConfigStringValue(raw)
}

func decodeConfigStringValue(raw json.RawMessage) (string, *ResolutionError) {
	if len(raw) == 0 || raw[0] != '"' {
		return "", newHubResolutionError(FailureInvalidResponse, 0, 0)
	}
	var value string
	if err := json.Unmarshal(raw, &value); err != nil || !isSafeNonemptyString(value, maxArchitectureBytes) {
		return "", newHubResolutionError(FailureInvalidResponse, 0, 0)
	}
	return value, nil
}

func decodeConfigArchitectures(decoder *json.Decoder) ([]string, *ResolutionError) {
	opening, err := decoder.Token()
	if err != nil || opening != json.Delim('[') {
		return nil, newHubResolutionError(FailureInvalidResponse, 0, 0)
	}
	architectures := []string{}
	seen := make(map[string]struct{})
	for decoder.More() {
		architecture, decodeErr := decodeConfigString(decoder)
		if decodeErr != nil {
			return nil, decodeErr
		}
		if _, duplicate := seen[architecture]; duplicate {
			return nil, newHubResolutionError(FailureInvalidResponse, 0, 0)
		}
		seen[architecture] = struct{}{}
		architectures = append(architectures, architecture)
	}
	closing, err := decoder.Token()
	if err != nil || closing != json.Delim(']') {
		return nil, newHubResolutionError(FailureInvalidResponse, 0, 0)
	}
	return architectures, nil
}

func decodeQuantizationConfig(decoder *json.Decoder) (string, *ResolutionError) {
	opening, err := decoder.Token()
	if err != nil || opening != json.Delim('{') {
		return "", newHubResolutionError(FailureInvalidResponse, 0, 0)
	}
	quantMethod := ""
	seenQuantMethod := false
	for decoder.More() {
		keyToken, tokenErr := decoder.Token()
		key, ok := keyToken.(string)
		if tokenErr != nil || !ok {
			return "", newHubResolutionError(FailureInvalidResponse, 0, 0)
		}
		if key == "quant_method" {
			if seenQuantMethod {
				return "", newHubResolutionError(FailureInvalidResponse, 0, 0)
			}
			seenQuantMethod = true
			value, decodeErr := decodeConfigString(decoder)
			if decodeErr != nil {
				return "", decodeErr
			}
			quantMethod = value
			continue
		}
		if decodeErr := skipConfigValue(decoder); decodeErr != nil {
			return "", decodeErr
		}
	}
	closing, err := decoder.Token()
	if err != nil || closing != json.Delim('}') || !seenQuantMethod {
		return "", newHubResolutionError(FailureInvalidResponse, 0, 0)
	}
	return quantMethod, nil
}

func decodeOptionalConfigUint64(decoder *json.Decoder) (*uint64, *ResolutionError) {
	var raw json.RawMessage
	if err := decoder.Decode(&raw); err != nil || len(raw) == 0 {
		return nil, newHubResolutionError(FailureInvalidResponse, 0, 0)
	}
	if string(raw) == "null" {
		return nil, nil
	}
	if !decimalDigits(string(raw)) {
		return nil, newHubResolutionError(FailureInvalidResponse, 0, 0)
	}
	value, err := strconv.ParseUint(string(raw), 10, 64)
	if err != nil || value == 0 {
		return nil, newHubResolutionError(FailureInvalidResponse, 0, 0)
	}
	return &value, nil
}

func skipConfigValue(decoder *json.Decoder) *ResolutionError {
	var ignored json.RawMessage
	if err := decoder.Decode(&ignored); err != nil {
		return newHubResolutionError(FailureInvalidResponse, 0, 0)
	}
	return nil
}
