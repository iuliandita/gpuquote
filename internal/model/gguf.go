package model

import (
	"encoding/binary"
	"errors"
	"math"
	"sort"
	"strings"
	"unicode/utf8"
)

const (
	maxGGUFMetadataCount   = 1 << 20
	maxGGUFTensorCount     = 1 << 20
	maxGGUFArrayElements   = 1 << 20
	maxGGUFStringBytes     = 16 << 20
	maxGGUFMetadataKey     = 65535
	maxGGUFTensorNameBytes = 64
	maxGGUFDimensions      = 4
	maxGGUFWorkItems       = 4 << 20
)

const (
	ggufTypeUint8 uint32 = iota
	ggufTypeInt8
	ggufTypeUint16
	ggufTypeInt16
	ggufTypeUint32
	ggufTypeInt32
	ggufTypeFloat32
	ggufTypeBool
	ggufTypeString
	ggufTypeArray
	ggufTypeUint64
	ggufTypeInt64
	ggufTypeFloat64
)

var (
	errInvalidGGUFMetadata  = errors.New("GGUF metadata is invalid")
	errGGUFMetadataTooLarge = errors.New("GGUF metadata exceeds size limit")
)

type ggufByteOrder uint8

const (
	ggufLittleEndian ggufByteOrder = iota + 1
	ggufBigEndian
)

type needMore struct {
	required int
}

func (err *needMore) Error() string {
	return "more GGUF metadata is required"
}

func (err *needMore) RequiredPrefixLength() int {
	if err == nil {
		return 0
	}
	return err.required
}

type parsedGGUFPart struct {
	path         string
	model        ModelMetadata
	gguf         GGUFMetadata
	order        ggufByteOrder
	splitIndex   *uint64
	splitCount   *uint64
	splitTensors *uint64
	tensorNames  map[string]struct{}
	headerLength int
	maxOffset    uint64
}

type ggufParsedValue struct {
	typeID uint32
	uint64 uint64
	text   string
}

type ggufCursor struct {
	data      []byte
	offset    int
	order     binary.ByteOrder
	workItems uint64
}

func parseGGUFMetadata(payload []byte) (ModelMetadata, GGUFMetadata, error) {
	part, err := parseGGUFPart("", payload)
	if err != nil {
		return ModelMetadata{}, GGUFMetadata{}, err
	}
	return cloneModelMetadata(part.model), cloneGGUFMetadata(part.gguf), nil
}

func parseGGUFPart(path string, payload []byte) (parsedGGUFPart, error) {
	if path != "" && (ValidateRepositoryPath(path) != nil || !strings.HasSuffix(path, ".gguf")) {
		return parsedGGUFPart{}, errInvalidGGUFMetadata
	}
	if int64(len(payload)) > maxGGUFMetadataBytes {
		return parsedGGUFPart{}, errGGUFMetadataTooLarge
	}
	magic := "GGUF"
	for index := 0; index < len(payload) && index < len(magic); index++ {
		if payload[index] != magic[index] {
			return parsedGGUFPart{}, errInvalidGGUFMetadata
		}
	}
	if len(payload) < len(magic) {
		return parsedGGUFPart{}, newGGUFNeedMore(len(magic))
	}
	if len(payload) < 8 {
		return parsedGGUFPart{}, newGGUFNeedMore(8)
	}

	versionBytes := payload[4:8]
	littleVersion := binary.LittleEndian.Uint32(versionBytes)
	bigVersion := binary.BigEndian.Uint32(versionBytes)
	if littleVersion == 2 {
		return parseGGUFWithOrder(path, payload, ggufLittleEndian, 2)
	}

	if littleVersion != 3 && bigVersion != 3 {
		return parsedGGUFPart{}, errInvalidGGUFMetadata
	}
	candidateOrders := []ggufByteOrder{ggufLittleEndian, ggufBigEndian}

	valid := []parsedGGUFPart{}
	needOffsets := []int{}
	sawTooLarge := false
	sawInvalid := false
	for _, order := range candidateOrders {
		part, err := parseGGUFWithOrder(path, payload, order, 3)
		switch {
		case err == nil:
			valid = append(valid, part)
		case errors.Is(err, errGGUFMetadataTooLarge):
			sawTooLarge = true
		default:
			var more *needMore
			if errors.As(err, &more) {
				needOffsets = append(needOffsets, more.required)
			} else {
				sawInvalid = true
			}
		}
	}
	if len(valid) == 1 && len(needOffsets) == 0 {
		return valid[0], nil
	}
	if len(valid) > 1 {
		return parsedGGUFPart{}, errInvalidGGUFMetadata
	}
	if len(needOffsets) > 0 {
		required := needOffsets[0]
		for _, offset := range needOffsets[1:] {
			if offset > required {
				required = offset
			}
		}
		return parsedGGUFPart{}, newGGUFNeedMore(required)
	}
	if sawTooLarge {
		return parsedGGUFPart{}, errGGUFMetadataTooLarge
	}
	if sawInvalid {
		return parsedGGUFPart{}, errInvalidGGUFMetadata
	}
	return parsedGGUFPart{}, errInvalidGGUFMetadata
}

func parseGGUFWithOrder(
	path string,
	payload []byte,
	order ggufByteOrder,
	wantVersion uint32,
) (parsedGGUFPart, error) {
	byteOrder, ok := ggufBinaryOrder(order)
	if !ok {
		return parsedGGUFPart{}, errInvalidGGUFMetadata
	}
	cursor := ggufCursor{data: payload, offset: 4, order: byteOrder}
	versionBytes, err := cursor.readBytes(4)
	if err != nil {
		return parsedGGUFPart{}, err
	}
	if byteOrder.Uint32(versionBytes) != wantVersion {
		return parsedGGUFPart{}, errInvalidGGUFMetadata
	}
	tensorCount, err := cursor.readUint64()
	if err != nil {
		return parsedGGUFPart{}, err
	}
	if tensorCount > maxGGUFTensorCount {
		return parsedGGUFPart{}, errGGUFMetadataTooLarge
	}
	metadataCount, err := cursor.readUint64()
	if err != nil {
		return parsedGGUFPart{}, err
	}
	if metadataCount > maxGGUFMetadataCount {
		return parsedGGUFPart{}, errGGUFMetadataTooLarge
	}
	if err := cursor.addWork(tensorCount + metadataCount); err != nil {
		return parsedGGUFPart{}, err
	}

	values := make(map[string]ggufParsedValue, int(min(metadataCount, 4096)))
	for metadataIndex := uint64(0); metadataIndex < metadataCount; metadataIndex++ {
		key, keyErr := cursor.readString(maxGGUFMetadataKey)
		if keyErr != nil {
			return parsedGGUFPart{}, keyErr
		}
		if !validGGUFMetadataKey(key) {
			return parsedGGUFPart{}, errInvalidGGUFMetadata
		}
		if _, duplicate := values[key]; duplicate {
			return parsedGGUFPart{}, errInvalidGGUFMetadata
		}
		valueType, typeErr := cursor.readUint32()
		if typeErr != nil {
			return parsedGGUFPart{}, typeErr
		}
		value, valueErr := cursor.readValue(valueType, valueType != ggufTypeString || key == "general.architecture" || key == "general.type")
		if valueErr != nil {
			return parsedGGUFPart{}, valueErr
		}
		values[key] = value
	}

	model, gguf, metadataErr := buildStructuredGGUFMetadata(wantVersion, values)
	if metadataErr != nil {
		return parsedGGUFPart{}, metadataErr
	}
	part := parsedGGUFPart{path: path, model: model, gguf: gguf, order: order}
	for _, field := range []struct {
		key    string
		kind   uint32
		target **uint64
	}{
		{"split.no", ggufTypeUint16, &part.splitIndex},
		{"split.count", ggufTypeUint16, &part.splitCount},
		{"split.tensors.count", ggufTypeInt32, &part.splitTensors},
	} {
		if value, present := values[field.key]; present {
			if value.typeID != field.kind || value.uint64 > math.MaxInt32 {
				return parsedGGUFPart{}, errInvalidGGUFMetadata
			}
			number := value.uint64
			*field.target = &number
		}
	}
	tensorNames := make(map[string]struct{}, int(min(tensorCount, 4096)))
	tensorTypes := make(map[uint32]struct{})
	for tensorIndex := uint64(0); tensorIndex < tensorCount; tensorIndex++ {
		name, nameErr := cursor.readString(maxGGUFTensorNameBytes)
		if nameErr != nil {
			return parsedGGUFPart{}, nameErr
		}
		if !isSafeNonemptyString(name, maxGGUFTensorNameBytes) {
			return parsedGGUFPart{}, errInvalidGGUFMetadata
		}
		if _, duplicate := tensorNames[name]; duplicate {
			return parsedGGUFPart{}, errInvalidGGUFMetadata
		}
		tensorNames[name] = struct{}{}
		dimensionCount, dimensionErr := cursor.readUint32()
		if dimensionErr != nil {
			return parsedGGUFPart{}, dimensionErr
		}
		if dimensionCount == 0 || dimensionCount > maxGGUFDimensions {
			return parsedGGUFPart{}, errInvalidGGUFMetadata
		}
		if err := cursor.addWork(uint64(dimensionCount)); err != nil {
			return parsedGGUFPart{}, err
		}
		elements := uint64(1)
		for dimensionIndex := uint32(0); dimensionIndex < dimensionCount; dimensionIndex++ {
			dimension, dimensionValueErr := cursor.readUint64()
			if dimensionValueErr != nil {
				return parsedGGUFPart{}, dimensionValueErr
			}
			if dimension == 0 || elements > math.MaxUint64/dimension {
				return parsedGGUFPart{}, errInvalidGGUFMetadata
			}
			elements *= dimension
		}
		tensorType, tensorTypeErr := cursor.readUint32()
		if tensorTypeErr != nil {
			return parsedGGUFPart{}, tensorTypeErr
		}
		offset, offsetErr := cursor.readUint64()
		if offsetErr != nil {
			return parsedGGUFPart{}, offsetErr
		}
		part.maxOffset = max(part.maxOffset, offset)
		tensorTypes[tensorType] = struct{}{}
	}
	gguf.TensorTypes = make([]uint32, 0, len(tensorTypes))
	for tensorType := range tensorTypes {
		gguf.TensorTypes = append(gguf.TensorTypes, tensorType)
	}
	sort.Slice(gguf.TensorTypes, func(left, right int) bool {
		return gguf.TensorTypes[left] < gguf.TensorTypes[right]
	})
	if model.Validate() != nil || gguf.Validate() != nil {
		return parsedGGUFPart{}, errInvalidGGUFMetadata
	}
	part.gguf = gguf
	part.tensorNames = tensorNames
	part.headerLength = cursor.offset
	return part, nil
}

func buildStructuredGGUFMetadata(
	version uint32,
	values map[string]ggufParsedValue,
) (ModelMetadata, GGUFMetadata, error) {
	model := ModelMetadata{Architectures: []string{}}
	gguf := GGUFMetadata{Version: version, TensorTypes: []uint32{}}
	if value, present := values["general.type"]; present {
		if value.typeID != ggufTypeString || !isNormalizedToken(value.text) {
			return ModelMetadata{}, GGUFMetadata{}, errInvalidGGUFMetadata
		}
		model.UnsupportedLayout = value.text != "model"
	}
	if value, present := values["general.architecture"]; present {
		if value.typeID != ggufTypeString || !isNormalizedToken(value.text) {
			return ModelMetadata{}, GGUFMetadata{}, errInvalidGGUFMetadata
		}
		model.ModelType = value.text
	}
	if value, present := values["general.file_type"]; present {
		parsed, valueErr := ggufCriticalUint32(value)
		if valueErr != nil {
			return ModelMetadata{}, GGUFMetadata{}, errInvalidGGUFMetadata
		}
		gguf.FileType = &parsed
	}
	if value, present := values["general.quantization_version"]; present {
		parsed, valueErr := ggufCriticalUint32(value)
		if valueErr != nil {
			return ModelMetadata{}, GGUFMetadata{}, errInvalidGGUFMetadata
		}
		gguf.QuantizationVersion = &parsed
	}
	critical := []struct {
		suffix string
		target **uint64
	}{
		{suffix: ".context_length", target: &model.ContextLength},
		{suffix: ".embedding_length", target: &model.HiddenSize},
		{suffix: ".feed_forward_length", target: &model.IntermediateSize},
		{suffix: ".block_count", target: &model.LayerCount},
		{suffix: ".attention.head_count", target: &model.AttentionHeadCount},
		{suffix: ".attention.head_count_kv", target: &model.KVHeadCount},
		{suffix: ".attention.key_length", target: &model.KeyHeadDimension},
		{suffix: ".attention.value_length", target: &model.ValueHeadDimension},
	}
	if model.ModelType == "" {
		// A later split may omit model metadata entirely. Architecture-dependent
		// dimensions without an architecture cannot be verified against it.
		for key := range values {
			for _, field := range critical {
				if strings.HasSuffix(key, field.suffix) {
					return ModelMetadata{}, GGUFMetadata{}, errInvalidGGUFMetadata
				}
			}
		}
		return model, gguf, nil
	}
	for key := range values {
		if strings.HasPrefix(key, model.ModelType+".ssm.") ||
			key == model.ModelType+".attention.kv_lora_rank" || strings.HasPrefix(key, "clip.") ||
			key == model.ModelType+".expert_count" && values[key].uint64 != 0 {
			model.UnsupportedLayout = true
		}
	}
	for _, field := range critical {
		value, present := values[model.ModelType+field.suffix]
		if !present {
			continue
		}
		parsed, valueErr := ggufCriticalUint(value, true)
		if valueErr != nil {
			return ModelMetadata{}, GGUFMetadata{}, errInvalidGGUFMetadata
		}
		valueCopy := parsed
		*field.target = &valueCopy
	}
	return model, gguf, nil
}

func ggufCriticalUint(value ggufParsedValue, positive bool) (uint64, error) {
	if value.typeID != ggufTypeUint32 && value.typeID != ggufTypeUint64 {
		return 0, errInvalidGGUFMetadata
	}
	if positive && value.uint64 == 0 {
		return 0, errInvalidGGUFMetadata
	}
	return value.uint64, nil
}

func ggufCriticalUint32(value ggufParsedValue) (uint32, error) {
	if value.typeID != ggufTypeUint32 {
		return 0, errInvalidGGUFMetadata
	}
	return uint32(value.uint64), nil
}

func (cursor *ggufCursor) readValue(valueType uint32, capture bool) (ggufParsedValue, error) {
	value := ggufParsedValue{typeID: valueType}
	switch valueType {
	case ggufTypeUint8:
		bytes, err := cursor.readBytes(1)
		if err != nil {
			return ggufParsedValue{}, err
		}
		if capture {
			value.uint64 = uint64(bytes[0])
		}
	case ggufTypeInt8:
		if _, err := cursor.readBytes(1); err != nil {
			return ggufParsedValue{}, err
		}
	case ggufTypeUint16, ggufTypeInt16:
		data, err := cursor.readBytes(2)
		if err != nil {
			return ggufParsedValue{}, err
		}
		if capture && valueType == ggufTypeUint16 {
			value.uint64 = uint64(cursor.order.Uint16(data))
		}
	case ggufTypeUint32:
		parsed, err := cursor.readUint32()
		if err != nil {
			return ggufParsedValue{}, err
		}
		if capture {
			value.uint64 = uint64(parsed)
		}
	case ggufTypeInt32, ggufTypeFloat32:
		data, err := cursor.readBytes(4)
		if err != nil {
			return ggufParsedValue{}, err
		}
		if capture && valueType == ggufTypeInt32 {
			value.uint64 = uint64(cursor.order.Uint32(data))
		}
	case ggufTypeBool:
		bytes, err := cursor.readBytes(1)
		if err != nil {
			return ggufParsedValue{}, err
		}
		if bytes[0] > 1 {
			return ggufParsedValue{}, errInvalidGGUFMetadata
		}
		if capture {
			value.uint64 = uint64(bytes[0])
		}
	case ggufTypeString:
		data, err := cursor.readStringData(maxGGUFStringBytes, true)
		if err != nil {
			return ggufParsedValue{}, err
		}
		if capture {
			value.text = string(data)
		}
	case ggufTypeArray:
		elementType, err := cursor.readUint32()
		if err != nil {
			return ggufParsedValue{}, err
		}
		if elementType > ggufTypeFloat64 || elementType == ggufTypeArray {
			return ggufParsedValue{}, errInvalidGGUFMetadata
		}
		elementCount, err := cursor.readUint64()
		if err != nil {
			return ggufParsedValue{}, err
		}
		if elementCount > maxGGUFArrayElements {
			return ggufParsedValue{}, errGGUFMetadataTooLarge
		}
		if err := cursor.addWork(elementCount); err != nil {
			return ggufParsedValue{}, err
		}
		for index := uint64(0); index < elementCount; index++ {
			if _, err := cursor.readValue(elementType, false); err != nil {
				return ggufParsedValue{}, err
			}
		}
	case ggufTypeUint64:
		parsed, err := cursor.readUint64()
		if err != nil {
			return ggufParsedValue{}, err
		}
		if capture {
			value.uint64 = parsed
		}
	case ggufTypeInt64, ggufTypeFloat64:
		if _, err := cursor.readBytes(8); err != nil {
			return ggufParsedValue{}, err
		}
	default:
		return ggufParsedValue{}, errInvalidGGUFMetadata
	}
	return value, nil
}

func (cursor *ggufCursor) readString(limit int) (string, error) {
	data, err := cursor.readStringData(limit, false)
	if err != nil {
		return "", err
	}
	value := string(data)
	for _, character := range value {
		if isUnsafeRune(character) {
			return "", errInvalidGGUFMetadata
		}
	}
	return value, nil
}

func (cursor *ggufCursor) readStringData(limit int, metadataValue bool) ([]byte, error) {
	length, err := cursor.readUint64()
	if err != nil {
		return nil, err
	}
	if length > uint64(limit) {
		if metadataValue {
			return nil, errGGUFMetadataTooLarge
		}
		return nil, errInvalidGGUFMetadata
	}
	data, err := cursor.readBytes(length)
	if err != nil {
		return nil, err
	}
	if !utf8.Valid(data) {
		return nil, errInvalidGGUFMetadata
	}
	return data, nil
}

func (cursor *ggufCursor) readUint32() (uint32, error) {
	bytes, err := cursor.readBytes(4)
	if err != nil {
		return 0, err
	}
	return cursor.order.Uint32(bytes), nil
}

func (cursor *ggufCursor) readUint64() (uint64, error) {
	bytes, err := cursor.readBytes(8)
	if err != nil {
		return 0, err
	}
	return cursor.order.Uint64(bytes), nil
}

func (cursor *ggufCursor) readBytes(length uint64) ([]byte, error) {
	if length > uint64(maxGGUFMetadataBytes) || cursor.offset < 0 || int64(cursor.offset) > maxGGUFMetadataBytes ||
		length > uint64(maxGGUFMetadataBytes-int64(cursor.offset)) {
		return nil, errGGUFMetadataTooLarge
	}
	end := cursor.offset + int(length)
	if end > len(cursor.data) {
		return nil, newGGUFNeedMore(end)
	}
	value := cursor.data[cursor.offset:end]
	cursor.offset = end
	return value, nil
}

func (cursor *ggufCursor) addWork(count uint64) error {
	if count > maxGGUFWorkItems || cursor.workItems > maxGGUFWorkItems-count {
		return errGGUFMetadataTooLarge
	}
	cursor.workItems += count
	return nil
}

func newGGUFNeedMore(required int) error {
	if int64(required) > maxGGUFMetadataBytes {
		return errGGUFMetadataTooLarge
	}
	return &needMore{required: required}
}

func ggufBinaryOrder(order ggufByteOrder) (binary.ByteOrder, bool) {
	switch order {
	case ggufLittleEndian:
		return binary.LittleEndian, true
	case ggufBigEndian:
		return binary.BigEndian, true
	default:
		return nil, false
	}
}

func validGGUFMetadataKey(key string) bool {
	if key == "" || len(key) > maxGGUFMetadataKey {
		return false
	}
	for index, segment := range strings.Split(key, ".") {
		// Indexed provenance keys contain a decimal namespace component.
		if index > 0 && decimalDigits(segment) {
			continue
		}
		if segment == "" || segment[0] < 'a' || segment[0] > 'z' {
			return false
		}
		for index := 1; index < len(segment); index++ {
			character := segment[index]
			if (character < 'a' || character > 'z') && (character < '0' || character > '9') && character != '_' {
				return false
			}
		}
	}
	return true
}
