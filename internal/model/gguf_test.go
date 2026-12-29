package model

import (
	"bytes"
	"encoding/binary"
	"errors"
	"math"
	"reflect"
	"strings"
	"testing"
)

type ggufTestKV struct {
	key       string
	valueType uint32
	value     any
}

type ggufTestArray struct {
	elementType uint32
	values      []any
}

type ggufTestTensor struct {
	name       string
	dimensions []uint64
	tensorType uint32
	offset     uint64
}

func TestGGUFMetadataVersionsAndByteOrders(t *testing.T) {
	for _, test := range []struct {
		name    string
		order   ggufByteOrder
		version uint32
	}{
		{name: "v2 little endian", order: ggufLittleEndian, version: 2},
		{name: "v3 little endian", order: ggufLittleEndian, version: 3},
		{name: "v3 big endian", order: ggufBigEndian, version: 3},
	} {
		t.Run(test.name, func(t *testing.T) {
			payload := buildGGUFTestFile(t, test.order, test.version, []ggufTestKV{
				{key: "llama.attention.value_length", valueType: ggufTypeUint32, value: uint32(64)},
				{key: "general.file_type", valueType: ggufTypeUint32, value: uint32(15)},
				{key: "llama.block_count", valueType: ggufTypeUint32, value: uint32(32)},
				{key: "general.quantization_version", valueType: ggufTypeUint32, value: uint32(2)},
				{key: "llama.attention.head_count_kv", valueType: ggufTypeUint64, value: uint64(8)},
				{key: "llama.embedding_length", valueType: ggufTypeUint64, value: uint64(4096)},
				{key: "general.architecture", valueType: ggufTypeString, value: "llama"},
				{key: "llama.attention.key_length", valueType: ggufTypeUint32, value: uint32(64)},
				{key: "llama.context_length", valueType: ggufTypeUint32, value: uint32(8192)},
				{key: "llama.attention.head_count", valueType: ggufTypeUint32, value: uint32(32)},
			}, []ggufTestTensor{
				{name: "blk.0.ffn.weight", dimensions: []uint64{2, 3}, tensorType: 8},
				{name: "token_embd.weight", dimensions: []uint64{4, 5}, tensorType: 2},
				{name: "output.weight", dimensions: []uint64{6}, tensorType: math.MaxUint32},
			})

			part, err := parseGGUFPart("model.gguf", payload)
			if err != nil {
				t.Fatalf("parseGGUFPart() error = %v", err)
			}
			if part.order != test.order || part.gguf.Version != test.version || part.path != "model.gguf" {
				t.Errorf("parsed identity = %#v, want version/order/path", part)
			}
			wantModel := ModelMetadata{
				ModelType:          "llama",
				Architectures:      []string{},
				ContextLength:      ggufUint64Pointer(8192),
				LayerCount:         ggufUint64Pointer(32),
				HiddenSize:         ggufUint64Pointer(4096),
				AttentionHeadCount: ggufUint64Pointer(32),
				KVHeadCount:        ggufUint64Pointer(8),
				KeyHeadDimension:   ggufUint64Pointer(64),
				ValueHeadDimension: ggufUint64Pointer(64),
			}
			wantGGUF := GGUFMetadata{
				Version:             test.version,
				FileType:            ggufUint32Pointer(15),
				QuantizationVersion: ggufUint32Pointer(2),
				TensorTypes:         []uint32{2, 8, math.MaxUint32},
			}
			if !reflect.DeepEqual(part.model, wantModel) || !reflect.DeepEqual(part.gguf, wantGGUF) {
				t.Errorf("parsed metadata = %#v / %#v, want %#v / %#v", part.model, part.gguf, wantModel, wantGGUF)
			}
			model, gguf, err := parseGGUFMetadata(payload)
			if err != nil || !reflect.DeepEqual(model, wantModel) || !reflect.DeepEqual(gguf, wantGGUF) {
				t.Errorf("parseGGUFMetadata() = %#v / %#v / %v", model, gguf, err)
			}
		})
	}
}

func TestGGUFMetadataSkipsEverySupportedScalarAndArray(t *testing.T) {
	metadata := []ggufTestKV{
		{key: "general.architecture", valueType: ggufTypeString, value: "llama"},
		{key: "extra.u8", valueType: ggufTypeUint8, value: uint8(1)},
		{key: "extra.i8", valueType: ggufTypeInt8, value: int8(-1)},
		{key: "extra.u16", valueType: ggufTypeUint16, value: uint16(2)},
		{key: "extra.i16", valueType: ggufTypeInt16, value: int16(-2)},
		{key: "extra.u32", valueType: ggufTypeUint32, value: uint32(3)},
		{key: "extra.i32", valueType: ggufTypeInt32, value: int32(-3)},
		{key: "extra.f32", valueType: ggufTypeFloat32, value: float32(1.5)},
		{key: "extra.bool", valueType: ggufTypeBool, value: true},
		{key: "extra.string", valueType: ggufTypeString, value: "synthetic"},
		{key: "extra.u64", valueType: ggufTypeUint64, value: uint64(4)},
		{key: "extra.i64", valueType: ggufTypeInt64, value: int64(-4)},
		{key: "extra.f64", valueType: ggufTypeFloat64, value: float64(2.5)},
		{key: "extra.array_u32", valueType: ggufTypeArray, value: ggufTestArray{elementType: ggufTypeUint32, values: []any{uint32(1), uint32(2)}}},
		{key: "extra.array_string", valueType: ggufTypeArray, value: ggufTestArray{elementType: ggufTypeString, values: []any{"a", "b"}}},
	}
	payload := buildGGUFTestFile(t, ggufLittleEndian, 3, metadata, nil)
	model, gguf, err := parseGGUFMetadata(payload)
	if err != nil {
		t.Fatalf("parseGGUFMetadata() error = %v", err)
	}
	if model.ModelType != "llama" || model.Architectures == nil || len(model.Architectures) != 0 ||
		gguf.Version != 3 || gguf.TensorTypes == nil || len(gguf.TensorTypes) != 0 {
		t.Errorf("metadata = %#v / %#v, want only structured critical values and nonnil collections", model, gguf)
	}
}

func TestGGUFMetadataNeedMoreUsesExactBoundedOffsets(t *testing.T) {
	payload := buildGGUFTestFile(t, ggufLittleEndian, 3, []ggufTestKV{
		{key: "general.architecture", valueType: ggufTypeString, value: "llama"},
		{key: "extra.array", valueType: ggufTypeArray, value: ggufTestArray{elementType: ggufTypeUint64, values: []any{uint64(1), uint64(2)}}},
	}, []ggufTestTensor{{name: "weight", dimensions: []uint64{2, 3}, tensorType: 1}})

	for _, test := range []struct {
		prefix int
		want   int
	}{
		{prefix: 0, want: 4},
		{prefix: 4, want: 8},
		{prefix: 8, want: 16},
		{prefix: 16, want: 24},
	} {
		_, _, err := parseGGUFMetadata(payload[:test.prefix])
		var more *needMore
		if !errors.As(err, &more) {
			t.Fatalf("prefix %d error = %v, want *needMore", test.prefix, err)
		}
		if more.required != test.want || more.RequiredPrefixLength() != test.want {
			t.Errorf("prefix %d requires %d, want %d", test.prefix, more.required, test.want)
		}
	}

	for prefix := 0; prefix < len(payload); prefix++ {
		_, _, err := parseGGUFMetadata(payload[:prefix])
		var more *needMore
		if !errors.As(err, &more) {
			t.Fatalf("progressive prefix %d error = %v, want *needMore", prefix, err)
		}
		if more.required <= prefix || more.required > len(payload) || int64(more.required) > maxGGUFMetadataBytes {
			t.Fatalf("progressive prefix %d required = %d, want (%d,%d]", prefix, more.required, prefix, len(payload))
		}
	}
	if _, _, err := parseGGUFMetadata(payload); err != nil {
		t.Fatalf("complete prefix error = %v", err)
	}
}

func TestGGUFMetadataRejectsMalformedInputs(t *testing.T) {
	valid := buildGGUFTestFile(t, ggufLittleEndian, 3, nil, nil)
	tests := []struct {
		name    string
		payload func() []byte
		want    error
	}{
		{name: "bad magic", payload: func() []byte { return []byte("NOPE\x03\x00\x00\x00") }, want: errInvalidGGUFMetadata},
		{name: "v1", payload: func() []byte { return ggufTestHeader(ggufLittleEndian, 1, 0, 0) }, want: errInvalidGGUFMetadata},
		{name: "future version", payload: func() []byte { return ggufTestHeader(ggufLittleEndian, 4, 0, 0) }, want: errInvalidGGUFMetadata},
		{name: "big endian v2", payload: func() []byte { return ggufTestHeader(ggufBigEndian, 2, 0, 0) }, want: errInvalidGGUFMetadata},
		{name: "little endian version with big endian body", payload: func() []byte {
			payload := buildGGUFTestFile(t, ggufBigEndian, 3, []ggufTestKV{
				{key: "general.architecture", valueType: ggufTypeString, value: "llama"},
			}, nil)
			binary.LittleEndian.PutUint32(payload[4:8], 3)
			return payload
		}, want: errGGUFMetadataTooLarge},
		{name: "big endian version with little endian body", payload: func() []byte {
			payload := buildGGUFTestFile(t, ggufLittleEndian, 3, []ggufTestKV{
				{key: "general.architecture", valueType: ggufTypeString, value: "llama"},
			}, nil)
			binary.BigEndian.PutUint32(payload[4:8], 3)
			return payload
		}, want: errGGUFMetadataTooLarge},
		{name: "no valid v3 byte order", payload: func() []byte {
			payload := append([]byte{}, valid...)
			copy(payload[4:8], []byte{1, 2, 3, 4})
			return payload
		}, want: errInvalidGGUFMetadata},
		{name: "excessive metadata count", payload: func() []byte { return ggufTestHeader(ggufLittleEndian, 3, 0, maxGGUFMetadataCount+1) }, want: errGGUFMetadataTooLarge},
		{name: "excessive tensor count", payload: func() []byte { return ggufTestHeader(ggufLittleEndian, 3, maxGGUFTensorCount+1, 0) }, want: errGGUFMetadataTooLarge},
		{name: "excessive tensor count at fixed-header prefix", payload: func() []byte {
			return ggufTestHeader(ggufLittleEndian, 3, maxGGUFTensorCount+1, 0)[:16]
		}, want: errGGUFMetadataTooLarge},
		{name: "duplicate metadata key", payload: func() []byte {
			return buildGGUFTestFile(t, ggufLittleEndian, 3, []ggufTestKV{
				{key: "extra.value", valueType: ggufTypeUint32, value: uint32(1)},
				{key: "extra.value", valueType: ggufTypeUint32, value: uint32(2)},
			}, nil)
		}, want: errInvalidGGUFMetadata},
		{name: "invalid key grammar", payload: func() []byte {
			return buildGGUFTestFile(t, ggufLittleEndian, 3, []ggufTestKV{{key: "SENSITIVE_MARKER.Bad-Key", valueType: ggufTypeUint32, value: uint32(1)}}, nil)
		}, want: errInvalidGGUFMetadata},
		{name: "invalid key UTF-8", payload: func() []byte {
			return buildGGUFTestFile(t, ggufLittleEndian, 3, []ggufTestKV{{key: "bad.\xff", valueType: ggufTypeUint32, value: uint32(1)}}, nil)
		}, want: errInvalidGGUFMetadata},
		{name: "oversized metadata key", payload: func() []byte {
			return buildGGUFTestFile(t, ggufLittleEndian, 3, []ggufTestKV{{key: "a" + strings.Repeat("x", maxGGUFMetadataKey), valueType: ggufTypeUint32, value: uint32(1)}}, nil)
		}, want: errInvalidGGUFMetadata},
		{name: "invalid string UTF-8", payload: func() []byte {
			return buildGGUFTestFile(t, ggufLittleEndian, 3, []ggufTestKV{{key: "extra.value", valueType: ggufTypeString, value: "bad\xff"}}, nil)
		}, want: errInvalidGGUFMetadata},
		{name: "oversized metadata string", payload: func() []byte {
			buffer := bytes.NewBuffer(ggufTestHeader(ggufLittleEndian, 3, 0, 1))
			ggufTestWriteString(t, buffer, binary.LittleEndian, "extra.value")
			ggufTestWrite(t, buffer, binary.LittleEndian, uint32(ggufTypeString))
			ggufTestWrite(t, buffer, binary.LittleEndian, uint64(maxGGUFStringBytes+1))
			return buffer.Bytes()
		}, want: errGGUFMetadataTooLarge},
		{name: "control string", payload: func() []byte {
			return buildGGUFTestFile(t, ggufLittleEndian, 3, []ggufTestKV{{key: "general.architecture", valueType: ggufTypeString, value: "bad\x00"}}, nil)
		}, want: errInvalidGGUFMetadata},
		{name: "invalid bool", payload: func() []byte {
			payload := buildGGUFTestFile(t, ggufLittleEndian, 3, []ggufTestKV{{key: "extra.flag", valueType: ggufTypeBool, value: true}}, nil)
			payload[len(payload)-1] = 2
			return payload
		}, want: errInvalidGGUFMetadata},
		{name: "invalid value type", payload: func() []byte {
			return buildGGUFTestFile(t, ggufLittleEndian, 3, []ggufTestKV{{key: "extra.value", valueType: 13, value: nil}}, nil)
		}, want: errInvalidGGUFMetadata},
		{name: "nested array", payload: func() []byte {
			return buildGGUFTestFile(t, ggufLittleEndian, 3, []ggufTestKV{{key: "extra.value", valueType: ggufTypeArray, value: ggufTestArray{elementType: ggufTypeArray}}}, nil)
		}, want: errInvalidGGUFMetadata},
		{name: "invalid array element type", payload: func() []byte {
			return buildGGUFTestFile(t, ggufLittleEndian, 3, []ggufTestKV{{key: "extra.value", valueType: ggufTypeArray, value: ggufTestArray{elementType: 13}}}, nil)
		}, want: errInvalidGGUFMetadata},
		{name: "excessive array elements", payload: func() []byte {
			buffer := bytes.NewBuffer(ggufTestHeader(ggufLittleEndian, 3, 0, 1))
			ggufTestWriteString(t, buffer, binary.LittleEndian, "extra.value")
			ggufTestWrite(t, buffer, binary.LittleEndian, uint32(ggufTypeArray))
			ggufTestWrite(t, buffer, binary.LittleEndian, uint32(ggufTypeUint8))
			ggufTestWrite(t, buffer, binary.LittleEndian, uint64(maxGGUFArrayElements+1))
			return buffer.Bytes()
		}, want: errGGUFMetadataTooLarge},
		{name: "duplicate tensor name", payload: func() []byte {
			return buildGGUFTestFile(t, ggufLittleEndian, 3, nil, []ggufTestTensor{
				{name: "weight", dimensions: []uint64{1}, tensorType: 1},
				{name: "weight", dimensions: []uint64{1}, tensorType: 2},
			})
		}, want: errInvalidGGUFMetadata},
		{name: "zero tensor dimensions", payload: func() []byte {
			return buildGGUFTestFile(t, ggufLittleEndian, 3, nil, []ggufTestTensor{{name: "weight", dimensions: nil, tensorType: 1}})
		}, want: errInvalidGGUFMetadata},
		{name: "too many tensor dimensions", payload: func() []byte {
			return buildGGUFTestFile(t, ggufLittleEndian, 3, nil, []ggufTestTensor{{name: "weight", dimensions: []uint64{1, 2, 3, 4, 5}, tensorType: 1}})
		}, want: errInvalidGGUFMetadata},
		{name: "zero tensor dimension", payload: func() []byte {
			return buildGGUFTestFile(t, ggufLittleEndian, 3, nil, []ggufTestTensor{{name: "weight", dimensions: []uint64{0}, tensorType: 1}})
		}, want: errInvalidGGUFMetadata},
		{name: "oversized tensor name", payload: func() []byte {
			return buildGGUFTestFile(t, ggufLittleEndian, 3, nil, []ggufTestTensor{{name: strings.Repeat("x", maxGGUFTensorNameBytes+1), dimensions: []uint64{1}, tensorType: 1}})
		}, want: errInvalidGGUFMetadata},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			_, _, err := parseGGUFMetadata(test.payload())
			if err != test.want {
				t.Fatalf("parseGGUFMetadata() error = %v, want fixed %v", err, test.want)
			}
			if strings.Contains(err.Error(), "SENSITIVE_MARKER") {
				t.Fatalf("parse error leaks input: %v", err)
			}
		})
	}
}

func TestGGUFMetadataCriticalTypeAndRangeValidation(t *testing.T) {
	tests := []struct {
		name      string
		key       string
		valueType uint32
		value     any
	}{
		{name: "architecture must be string", key: "general.architecture", valueType: ggufTypeUint32, value: uint32(1)},
		{name: "architecture must be normalized", key: "general.architecture", valueType: ggufTypeString, value: "Bad Architecture"},
		{name: "file type rejects signed alias", key: "general.file_type", valueType: ggufTypeInt32, value: int32(1)},
		{name: "file type rejects uint64 width", key: "general.file_type", valueType: ggufTypeUint64, value: uint64(1)},
		{name: "file type rejects oversized uint64 width", key: "general.file_type", valueType: ggufTypeUint64, value: uint64(math.MaxUint32) + 1},
		{name: "quantization version rejects string alias", key: "general.quantization_version", valueType: ggufTypeString, value: "2"},
		{name: "quantization version rejects uint64 width", key: "general.quantization_version", valueType: ggufTypeUint64, value: uint64(2)},
		{name: "context rejects float alias", key: "llama.context_length", valueType: ggufTypeFloat64, value: float64(4096)},
		{name: "context must be positive", key: "llama.context_length", valueType: ggufTypeUint32, value: uint32(0)},
		{name: "block count rejects signed alias", key: "llama.block_count", valueType: ggufTypeInt64, value: int64(1)},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			metadata := []ggufTestKV{{key: "general.architecture", valueType: ggufTypeString, value: "llama"}}
			if test.key == "general.architecture" {
				metadata = nil
			}
			metadata = append(metadata, ggufTestKV{key: test.key, valueType: test.valueType, value: test.value})
			payload := buildGGUFTestFile(t, ggufLittleEndian, 3, metadata, nil)
			if _, _, err := parseGGUFMetadata(payload); err != errInvalidGGUFMetadata {
				t.Fatalf("parseGGUFMetadata() error = %v, want fixed invalid metadata error", err)
			}
		})
	}

	t.Run("unrelated architecture fields are not adopted", func(t *testing.T) {
		payload := buildGGUFTestFile(t, ggufLittleEndian, 3, []ggufTestKV{
			{key: "other.context_length", valueType: ggufTypeString, value: "not-a-count"},
			{key: "general.architecture", valueType: ggufTypeString, value: "llama"},
		}, nil)
		model, _, err := parseGGUFMetadata(payload)
		if err != nil || model.ContextLength != nil {
			t.Fatalf("parseGGUFMetadata() = %#v / %v, want unrelated metadata ignored", model, err)
		}
	})
}

func buildGGUFTestFile(
	t *testing.T,
	order ggufByteOrder,
	version uint32,
	metadata []ggufTestKV,
	tensors []ggufTestTensor,
) []byte {
	t.Helper()
	byteOrder := ggufTestBinaryOrder(t, order)
	buffer := bytes.NewBuffer(ggufTestHeader(order, version, uint64(len(tensors)), uint64(len(metadata))))
	for _, entry := range metadata {
		ggufTestWriteString(t, buffer, byteOrder, entry.key)
		ggufTestWrite(t, buffer, byteOrder, entry.valueType)
		ggufTestWriteValue(t, buffer, byteOrder, entry.valueType, entry.value)
	}
	for _, tensor := range tensors {
		ggufTestWriteString(t, buffer, byteOrder, tensor.name)
		ggufTestWrite(t, buffer, byteOrder, uint32(len(tensor.dimensions)))
		for _, dimension := range tensor.dimensions {
			ggufTestWrite(t, buffer, byteOrder, dimension)
		}
		ggufTestWrite(t, buffer, byteOrder, tensor.tensorType)
		ggufTestWrite(t, buffer, byteOrder, tensor.offset)
	}
	return append([]byte{}, buffer.Bytes()...)
}

func ggufTestHeader(order ggufByteOrder, version uint32, tensorCount, metadataCount uint64) []byte {
	var byteOrder binary.ByteOrder = binary.LittleEndian
	if order == ggufBigEndian {
		byteOrder = binary.BigEndian
	}
	buffer := bytes.NewBufferString("GGUF")
	_ = binary.Write(buffer, byteOrder, version)
	_ = binary.Write(buffer, byteOrder, tensorCount)
	_ = binary.Write(buffer, byteOrder, metadataCount)
	return buffer.Bytes()
}

func ggufTestBinaryOrder(t *testing.T, order ggufByteOrder) binary.ByteOrder {
	t.Helper()
	switch order {
	case ggufLittleEndian:
		return binary.LittleEndian
	case ggufBigEndian:
		return binary.BigEndian
	default:
		t.Fatalf("unknown test byte order %d", order)
		return nil
	}
}

func ggufTestWriteString(t *testing.T, buffer *bytes.Buffer, order binary.ByteOrder, value string) {
	t.Helper()
	ggufTestWrite(t, buffer, order, uint64(len(value)))
	if _, err := buffer.WriteString(value); err != nil {
		t.Fatalf("write string: %v", err)
	}
}

func ggufTestWriteValue(t *testing.T, buffer *bytes.Buffer, order binary.ByteOrder, valueType uint32, value any) {
	t.Helper()
	switch valueType {
	case ggufTypeUint8, ggufTypeInt8, ggufTypeUint16, ggufTypeInt16, ggufTypeUint32, ggufTypeInt32,
		ggufTypeFloat32, ggufTypeUint64, ggufTypeInt64, ggufTypeFloat64:
		ggufTestWrite(t, buffer, order, value)
	case ggufTypeBool:
		boolean, ok := value.(bool)
		if !ok {
			t.Fatalf("bool test value has type %T", value)
		}
		if boolean {
			buffer.WriteByte(1)
		} else {
			buffer.WriteByte(0)
		}
	case ggufTypeString:
		stringValue, ok := value.(string)
		if !ok {
			t.Fatalf("string test value has type %T", value)
		}
		ggufTestWriteString(t, buffer, order, stringValue)
	case ggufTypeArray:
		array, ok := value.(ggufTestArray)
		if !ok {
			t.Fatalf("array test value has type %T", value)
		}
		ggufTestWrite(t, buffer, order, array.elementType)
		ggufTestWrite(t, buffer, order, uint64(len(array.values)))
		for _, element := range array.values {
			ggufTestWriteValue(t, buffer, order, array.elementType, element)
		}
	default:
		// Invalid type fixtures intentionally have no value bytes.
	}
}

func ggufTestWrite(t *testing.T, buffer *bytes.Buffer, order binary.ByteOrder, value any) {
	t.Helper()
	if err := binary.Write(buffer, order, value); err != nil {
		t.Fatalf("binary.Write(%T): %v", value, err)
	}
}
