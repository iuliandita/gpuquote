package model

import (
	"context"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strconv"
	"strings"
	"sync"
	"testing"
)

func TestResolveEnumeratesPinnedArtifacts(t *testing.T) {
	const primary = "synthetic-owner/primary"
	const explicit = "synthetic-owner/conversion"
	const config = `{"model_type":"llama","architectures":["LlamaForCausalLM"],"dtype":"float16","hidden_size":64}`
	const index = `{"weight_map":{"a":"first.safetensors","b":"second.safetensors"}}`
	const weightFileBytes = 1 << 20
	weights := []ggufTestTensor{{name: "weight", dimensions: []uint64{2}, tensorType: 8}}
	metadata := []ggufTestKV{
		{key: "general.architecture", valueType: ggufTypeString, value: "llama"},
		{key: "general.base_model.0.name", valueType: ggufTypeString, value: "synthetic"},
		{key: "tokenizer.chat_template", valueType: ggufTypeString, value: "line one\nline two"},
		{key: "general.file_type", valueType: ggufTypeUint32, value: uint32(7)},
		{key: "general.quantization_version", valueType: ggufTypeUint32, value: uint32(2)},
	}
	splitKeys := func(part uint16) []ggufTestKV {
		return []ggufTestKV{
			{key: "split.no", valueType: ggufTypeUint16, value: part},
			{key: "split.count", valueType: ggufTypeUint16, value: uint16(2)},
			{key: "split.tensors.count", valueType: ggufTypeInt32, value: int32(2)},
		}
	}
	primaryGGUF := buildGGUFTestFile(t, ggufLittleEndian, 3, metadata, weights)
	firstPart := buildGGUFTestFile(t, ggufLittleEndian, 3, append(metadata, splitKeys(0)...), weights)
	secondPart := buildGGUFTestFile(t, ggufLittleEndian, 3, splitKeys(1),
		[]ggufTestTensor{{name: "other_weight", dimensions: []uint64{1}, tensorType: 1}})
	files := map[string][]byte{
		"/" + primary + "/resolve/" + testPrimarySHA + "/model.gguf":              primaryGGUF,
		"/" + explicit + "/resolve/" + testGGUFSHA + "/model-00001-of-00002.gguf": firstPart,
		"/" + explicit + "/resolve/" + testGGUFSHA + "/model-00002-of-00002.gguf": secondPart,
	}
	bytesByFile := map[string]int{}
	var bytesMu sync.Mutex
	server := httptest.NewTLSServer(http.HandlerFunc(func(writer http.ResponseWriter, request *http.Request) {
		path := request.URL.Path
		switch path {
		case "/api/models/" + primary + "/revision/main":
			if got := request.URL.Query()["expand[]"]; len(got) != 7 {
				t.Errorf("model-info expansions = %q", got)
			}
			_, _ = fmt.Fprintf(writer, `{"id":%q,"sha":%q,"private":false,"gated":false}`, primary, testPrimarySHA)
		case "/api/models/" + explicit + "/revision/alternate":
			_, _ = fmt.Fprintf(writer, `{"id":%q,"sha":%q,"private":false,"gated":false}`, explicit, testGGUFSHA)
		case "/api/models/" + primary + "/tree/" + testPrimarySHA:
			_, _ = fmt.Fprintf(writer, `[
				{"type":"file","path":"config.json","size":%d},
				{"type":"file","path":"model.safetensors","size":30},
				{"type":"file","path":"model.safetensors.index.json","size":%d},
				{"type":"file","path":"first.safetensors","size":40},
				{"type":"file","path":"second.safetensors","size":50},
				{"type":"file","path":"model.gguf","size":%d}
			]`, len(config), len(index), weightFileBytes)
		case "/api/models/" + explicit + "/tree/" + testGGUFSHA:
			_, _ = fmt.Fprintf(writer, `[
				{"type":"file","path":"config.json","size":123},
				{"type":"file","path":"model.safetensors","size":456},
				{"type":"file","path":"model-00001-of-00002.gguf","size":%d},
				{"type":"file","path":"model-00002-of-00002.gguf","size":%d}
			]`, weightFileBytes, weightFileBytes)
		case "/" + primary + "/resolve/" + testPrimarySHA + "/config.json":
			http.Redirect(writer, request, "/api/resolve-cache/models/"+primary+"/"+testPrimarySHA+"/config.json", http.StatusTemporaryRedirect)
		case "/api/resolve-cache/models/" + primary + "/" + testPrimarySHA + "/config.json":
			if request.Header.Get("Authorization") != "" || request.Header.Get("Referer") != "" {
				t.Error("public cache received authorization or referrer")
			}
			_, _ = io.WriteString(writer, config)
		case "/" + primary + "/resolve/" + testPrimarySHA + "/model.safetensors.index.json":
			_, _ = io.WriteString(writer, index)
		default:
			header, known := files[path]
			if !known {
				t.Errorf("unexpected request %q", path)
				http.Error(writer, "synthetic unexpected request", http.StatusBadRequest)
				return
			}
			if request.Header.Get("Authorization") != "" || request.Header.Get("Accept-Encoding") != "identity" {
				t.Error("unexpected authorization or range encoding")
			}
			bytesMu.Lock()
			defer bytesMu.Unlock()
			var start, end int
			if n, err := fmt.Sscanf(request.Header.Get("Range"), "bytes=%d-%d", &start, &end); err != nil || n != 2 ||
				start != bytesByFile[path] || end < start || end >= weightFileBytes-1 {
				t.Errorf("unexpected range %q for %s", request.Header.Get("Range"), path)
				http.Error(writer, "synthetic invalid range", http.StatusBadRequest)
				return
			}
			data := make([]byte, end+1)
			copy(data, header)
			writer.Header().Set("Content-Range", fmt.Sprintf("bytes %d-%d/%d", start, end, weightFileBytes))
			writer.WriteHeader(http.StatusPartialContent)
			_, _ = writer.Write(data[start:])
			bytesByFile[path] = end + 1
		}
	}))
	defer server.Close()

	resolver := newHuggingFaceResolver(server.URL, "synthetic-token", server.Client(), nil)
	profile, err := resolver.Resolve(context.Background(), ResolveRequest{
		RepositoryID: primary, GGUFRepositoryID: explicit, GGUFRevision: "alternate",
	})
	if err != nil {
		t.Fatalf("Resolve: %v", err)
	}
	if len(profile.Repositories) != 2 || len(profile.Artifacts) != 4 || len(profile.Dispositions) != 0 {
		t.Fatalf("profile has %d repositories, %d artifacts and %d dispositions: %#v", len(profile.Repositories), len(profile.Artifacts), len(profile.Dispositions), profile.Dispositions)
	}
	var sharded, split bool
	for _, artifact := range profile.Artifacts {
		if artifact.Format == FormatSafetensors {
			sharded = sharded || artifact.WeightBytes == 90 && len(artifact.Files) == 2 && artifact.Model.DeclaredDType == "float16"
		}
		if artifact.RepositoryRole == RepositoryExplicitGGUF {
			split = artifact.WeightBytes == 2*weightFileBytes && len(artifact.Files) == 2 &&
				artifact.Model.ModelType == "llama" && len(artifact.GGUF.TensorTypes) == 2
		}
	}
	if !sharded || !split {
		t.Fatalf("missing complete sharded safetensors or split GGUF: %#v", profile.Artifacts)
	}
	bytesMu.Lock()
	defer bytesMu.Unlock()
	for path, header := range files {
		if bytesByFile[path] < len(header) || bytesByFile[path] >= weightFileBytes/100 {
			t.Errorf("GGUF body bytes %d for %q, metadata length %d", bytesByFile[path], path, len(header))
		}
	}
}

func TestResolveGatedAuthenticationAndPinnedRawMetadata(t *testing.T) {
	const id = "synthetic-owner/gated"
	const config = `{"model_type":"llama"}`
	for _, token := range []string{"", "synthetic-token", "synthetic-invalid"} {
		t.Run(strconv.FormatBool(token != "")+"/"+token, func(t *testing.T) {
			requests := 0
			server := httptest.NewTLSServer(http.HandlerFunc(func(writer http.ResponseWriter, request *http.Request) {
				requests++
				switch request.URL.Path {
				case "/api/models/" + id + "/revision/main":
					_, _ = fmt.Fprintf(writer, `{"id":%q,"sha":%q,"private":false,"gated":"manual"}`, id, testPrimarySHA)
				case "/api/models/" + id + "/tree/" + testPrimarySHA:
					_, _ = fmt.Fprintf(writer, `[{"type":"file","path":"config.json","size":%d},{"type":"file","path":"model.safetensors","size":123}]`, len(config))
				case "/" + id + "/raw/" + testPrimarySHA + "/config.json":
					if request.Header.Get("Authorization") != "Bearer synthetic-token" {
						http.Error(writer, "synthetic private body", http.StatusForbidden)
						return
					}
					_, _ = io.WriteString(writer, config)
				default:
					t.Errorf("unexpected URL %q", request.URL.Path)
					writer.WriteHeader(http.StatusNotFound)
				}
			}))
			defer server.Close()
			profile, err := newHuggingFaceResolver(server.URL, token, server.Client(), nil).Resolve(context.Background(), ResolveRequest{RepositoryID: id})
			switch token {
			case "":
				assertHuggingFaceResolutionError(t, err, FailureAuthentication)
				if requests != 1 {
					t.Fatalf("unauthenticated requests = %d, want 1", requests)
				}
			case "synthetic-invalid":
				assertHuggingFaceResolutionError(t, err, FailureAuthentication)
				if requests != 3 || strings.Contains(err.Error(), "synthetic") {
					t.Fatalf("requests = %d, error = %v", requests, err)
				}
			default:
				if err != nil || len(profile.Artifacts) != 1 || profile.Repositories[0].Access != AccessGated || requests != 3 {
					t.Fatalf("profile = %#v, error = %v, requests = %d", profile, err, requests)
				}
			}
		})
	}
}
