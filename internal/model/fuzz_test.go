package model

import (
	"encoding/binary"
	"testing"
)

func FuzzModelIdentifiers(f *testing.F) {
	f.Add("synthetic/model", "refs/heads/synthetic", "weights/model.gguf")
	f.Add("synthetic/../model", "ref#invalid", "weights/../model.gguf")
	f.Fuzz(func(t *testing.T, id, revision, path string) {
		if ValidateRepositoryID(id) != nil || ValidateRevision(revision) != nil || ValidateRepositoryPath(path) != nil {
			return
		}
		if _, err := buildHuggingFaceModelInfoURL("https://hub.synthetic.test", id, revision); err != nil {
			t.Fatal("validated repository and revision rejected by URL builder")
		}
		if _, err := buildHuggingFaceResolveURL("https://hub.synthetic.test", id, testPrimarySHA, path); err != nil {
			t.Fatal("validated repository and path rejected by URL builder")
		}
	})
}

func FuzzTreeMetadata(f *testing.F) {
	f.Add([]byte(`[{"type":"file","path":"model.safetensors","size":129}]`))
	f.Add([]byte(`[{"type":"file","path":"../model.gguf","size":18446744073709551616}]`))
	f.Fuzz(func(t *testing.T, data []byte) {
		entries, err := parseHuggingFaceTreePage(data)
		if err != nil {
			return
		}
		for _, entry := range entries {
			if ValidateRepositoryPath(entry.path) != nil {
				t.Fatal("parsed unsafe path")
			}
		}
	})
}

func FuzzSafetensorsIndex(f *testing.F) {
	f.Add([]byte(`{"weight_map":{"model.weight":"synthetic.safetensors"}}`))
	f.Add([]byte(`{"weight_map":{"a":"synthetic.safetensors","a":"second.safetensors"}}`))
	f.Fuzz(func(t *testing.T, data []byte) {
		index, err := parseSafetensorsIndex(data)
		if err == nil && len(index.WeightMap) == 0 {
			t.Fatal("parsed an empty weight map")
		}
	})
}

func FuzzGGUFHeader(f *testing.F) {
	f.Add(ggufTestHeader(ggufLittleEndian, 3, 0, 0))
	f.Add(ggufTestHeader(ggufBigEndian, 3, 1, 0))
	f.Fuzz(func(t *testing.T, data []byte) {
		part, err := parseGGUFPart("synthetic.gguf", data)
		if err == nil && (part.headerLength > len(data) || !validParsedGGUFPart(part)) {
			t.Fatal("parsed an invalid GGUF header")
		}
	})
}

func FuzzGGUFTensorDimensions(f *testing.F) {
	f.Add(uint64(1), uint64(2))
	f.Add(^uint64(0), uint64(2))
	f.Fuzz(func(t *testing.T, width, height uint64) {
		data := ggufTestHeader(ggufLittleEndian, 3, 1, 0)
		data = binary.LittleEndian.AppendUint64(data, 1)
		data = append(data, 'w')
		data = binary.LittleEndian.AppendUint32(data, 2)
		data = binary.LittleEndian.AppendUint64(data, width)
		data = binary.LittleEndian.AppendUint64(data, height)
		data = binary.LittleEndian.AppendUint32(data, 1)
		data = binary.LittleEndian.AppendUint64(data, 0)
		_, err := parseGGUFPart("synthetic.gguf", data)
		valid := width > 0 && height > 0 && width <= ^uint64(0)/height
		if valid != (err == nil) {
			t.Fatalf("GGUF dimension validity mismatch for %d x %d: %v", width, height, err)
		}
	})
}
