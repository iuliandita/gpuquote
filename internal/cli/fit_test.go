package cli

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"net/url"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/iuliandita/gpuquote/internal/fit"
	"github.com/iuliandita/gpuquote/internal/model"
	"github.com/iuliandita/gpuquote/internal/provider"
)

const fitTestRepository = "synthetic-owner/synthetic-model"
const fitTestRevision = "0123456789abcdef0123456789abcdef01234567"

func TestFitUsageAndInvalidInputAvoidNetwork(t *testing.T) {
	deps := dependencies{
		getenv: func(string) string { return "" },
		newAdapters: func(string, map[provider.Provider]string, *http.Client, func() time.Time) ([]provider.Adapter, error) {
			t.Fatal("invalid input reached provider setup")
			return nil, nil
		},
	}
	for _, test := range []struct {
		name       string
		args       []string
		exit       int
		diagnostic string
	}{
		{"help", []string{"--help"}, 0, "usage: gpuquote fit"},
		{"no model", []string{"--preset", "coding-agent"}, 2, "usage: gpuquote fit"},
		{"extra model", []string{fitTestRepository, "synthetic/other", "--preset", "coding-agent"}, 2, "usage: gpuquote fit"},
		{"unsafe model", []string{"https://synthetic.test/model", "--preset", "coding-agent"}, 2, "usage: gpuquote fit"},
		{"no preset", []string{fitTestRepository}, 2, "-preset is required"},
		{"orphaned GGUF revision", []string{fitTestRepository, "--gguf-revision", "main"}, 2, "invalid revision"},
		{"duplicate source", []string{fitTestRepository, "--gguf-repo", strings.ToUpper(fitTestRepository)}, 2, "invalid revision"},
		{"empty explicit revision", []string{fitTestRepository, "--revision="}, 2, "invalid revision"},
		{"bad revision", []string{fitTestRepository, "--revision", "../synthetic"}, 2, "invalid revision"},
		{"invalid provider", []string{fitTestRepository, "--provider", "synthetic"}, 2, "provider must be"},
		{"invalid output", []string{fitTestRepository, "--output", "check"}, 2, "output must be"},
		{"invalid timeout", []string{fitTestRepository, "--timeout", "500ms"}, 2, "timeout must be"},
		{"interactive override in batch", []string{"--preset", "batch-job", fitTestRepository, "--input-tokens", "8"}, 2, "batch"},
		{"no provider credential", []string{"--preset", "coding-agent", fitTestRepository}, 2, "no provider credentials"},
	} {
		t.Run(test.name, func(t *testing.T) {
			var output, diagnostics bytes.Buffer
			exit := run(append([]string{"fit"}, test.args...), &output, &diagnostics, deps)
			if exit != test.exit || output.Len() != 0 || !strings.Contains(diagnostics.String(), test.diagnostic) {
				t.Fatalf("exit %d, output %q, diagnostics %q", exit, output.String(), diagnostics.String())
			}
		})
	}
}

func TestFitReportsMixedVerdictsAndPartialDiscovery(t *testing.T) {
	const lambdaResponse = `{"data":{"gpu.synthetic":{
		"instance_type":{"name":"gpu.synthetic","description":"Synthetic instance","gpu_description":"Synthetic <GPU>",
			"price_cents_per_hour":128,"specs":{"vcpus":24,"memory_gib":128,"storage_gib":720,"gpus":1}},
		"regions_with_capacity_available":[{"name":"synthetic-lambda","description":"Synthetic region"}]
	}}}`
	const digitalOceanResponse = `{"sizes":[{
		"slug":"gpu-synthetic","gpu_info":{"count":1,"model":"Synthetic \"GPU\"","vram":{"amount":32,"unit":"gib"}},
		"available":true,"regions":["synthetic-do"],"vcpus":8,"memory":16384,"disk":50,"transfer":2,"price_hourly":0.5
	},{
		"slug":"gpu-synthetic-unavailable","gpu_info":{"count":1,"model":"Synthetic GPU","vram":{"amount":32,"unit":"gib"}},
		"available":false,"regions":["synthetic-do"],"vcpus":8,"memory":16384,"disk":50,"transfer":2,"price_hourly":0.5
	}],"links":{"pages":{}}}`
	const config = `{"model_type":"qwen3","architectures":["Qwen3ForCausalLM"],"dtype":"bfloat16",
		"max_position_embeddings":12,"num_hidden_layers":2,"hidden_size":64,"num_attention_heads":8,"num_key_value_heads":4}`
	server := httptest.NewTLSServer(http.HandlerFunc(func(writer http.ResponseWriter, request *http.Request) {
		writer.Header().Set("Content-Type", "application/json")
		switch request.URL.Path {
		case "/api/models/" + fitTestRepository + "/revision/synthetic-branch":
			_, _ = fmt.Fprintf(writer, `{"id":%q,"sha":%q,"private":false,"gated":false}`, fitTestRepository, fitTestRevision)
		case "/api/models/" + fitTestRepository + "/tree/" + fitTestRevision:
			_, _ = fmt.Fprintf(writer, `[{"type":"file","path":"config.json","size":%d},{"type":"file","path":"model.safetensors","size":20001}]`, len(config))
		case "/" + fitTestRepository + "/resolve/" + fitTestRevision + "/config.json":
			_, _ = io.WriteString(writer, config)
		case "/api/v1/instance-types":
			_, _ = io.WriteString(writer, lambdaResponse)
		case "/v2/sizes":
			_, _ = io.WriteString(writer, digitalOceanResponse)
		case "/api/v0/bundles/":
			http.Error(writer, "synthetic-body-private", http.StatusServiceUnavailable)
		default:
			t.Errorf("unexpected request %q", request.URL.Path)
			http.Error(writer, "unexpected synthetic request", http.StatusBadRequest)
		}
	}))
	defer server.Close()
	client := routeFitTestRequests(t, server)
	deps := dependencies{
		getenv: func(key string) string {
			switch key {
			case "LAMBDA_API_KEY", "DIGITALOCEAN_TOKEN", "VAST_API_KEY":
				return "synthetic-credential"
			default:
				return ""
			}
		},
		httpClient: client, now: func() time.Time { return offersTestNow }, newAdapters: newProviderAdapters,
	}
	args := []string{"fit", "--preset", "coding-agent", fitTestRepository, "--revision=synthetic-branch", "--input-tokens", "8", "--output-tokens", "8"}
	var previous string
	for range 2 {
		var output, diagnostics bytes.Buffer
		if exit := run(append(args, "--output", "json"), &output, &diagnostics, deps); exit != 1 || diagnostics.Len() != 0 {
			t.Fatalf("exit %d, diagnostics %q, output %q", exit, diagnostics.String(), output.String())
		}
		if previous != "" && output.String() != previous {
			t.Fatal("repeated fit changed deterministic JSON")
		}
		previous = output.String()
		if strings.Contains(previous, "synthetic-credential") || strings.Contains(previous, "synthetic-body-private") ||
			strings.Contains(previous, "<GPU>") || !strings.Contains(previous, `\u003cGPU\u003e`) {
			t.Fatalf("unsafe JSON: %s", previous)
		}
		var report fitOutput
		if err := json.Unmarshal(output.Bytes(), &report); err != nil {
			t.Fatal(err)
		}
		if report.SchemaVersion != 1 || report.Model == nil || len(report.Model.Artifacts) != 1 ||
			report.Model.Repositories[0].CommitSHA != fitTestRevision || len(report.UnsupportedClaims) != 5 {
			t.Fatalf("model report = %#v", report)
		}
		failures, rejected := 0, 0
		for _, result := range report.Providers {
			if result.Status == provider.ResultFailed && result.Failure.Code == provider.FailureProviderUnavailable {
				failures++
			}
			for _, disposition := range result.Dispositions {
				if disposition.Status == provider.DispositionRejected {
					rejected++
				}
			}
		}
		if failures != 1 || rejected == 0 || len(report.Evaluations) != 2 {
			t.Fatalf("failures %d, rejections %d, evaluations %d: %s", failures, rejected, len(report.Evaluations), previous)
		}
		if got := report.Evaluations[0]; got.Provider != provider.ProviderDigitalOcean || got.MemoryFit != fit.Infeasible ||
			got.Reasons[0].Code != fit.ReasonContextExceeded || got.SequenceTokens != 16 {
			t.Fatalf("DigitalOcean evaluation %#v", got)
		}
		if got := report.Evaluations[1]; got.Provider != provider.ProviderLambda || got.MemoryFit != fit.Unknown ||
			got.Reasons[0].Code != fit.ReasonGPUMemory {
			t.Fatalf("Lambda evaluation %#v", got)
		}
	}

	var output, diagnostics bytes.Buffer
	if exit := run(args, &output, &diagnostics, deps); exit != 1 || diagnostics.Len() != 0 {
		t.Fatalf("text exit %d, diagnostics %q", exit, diagnostics.String())
	}
	for _, expected := range []string{
		`model="synthetic-owner/synthetic-model"`, "memory_fit=infeasible", "memory_fit=unknown",
		`gpu_model="Synthetic \"GPU\""`, "reason=model_context_exceeded", "reason=gpu_memory_missing",
		"Excluded from memory fit: throughput, latency, deadline, cost, ranking.",
	} {
		if !strings.Contains(output.String(), expected) {
			t.Errorf("missing %q in %s", expected, output.String())
		}
	}
	diagnostics.Reset()
	if exit := run(append(args, "--output", "json"), offersShortWriter{}, &diagnostics, deps); exit != 1 ||
		diagnostics.String() != "fit: write output\n" {
		t.Fatalf("short write exit %d, diagnostics %q", exit, diagnostics.String())
	}
}

func TestFitResolutionFailureIsStructuredAndSkipsDiscovery(t *testing.T) {
	var requests atomic.Int32
	client := &http.Client{Transport: offersRoundTripFunc(func(request *http.Request) (*http.Response, error) {
		requests.Add(1)
		if request.URL.Host != "huggingface.co" {
			t.Errorf("unexpected discovery request %s", request.URL.Host)
		}
		return &http.Response{
			StatusCode: http.StatusTooManyRequests, Header: http.Header{"Retry-After": []string{"5"}},
			Body: io.NopCloser(strings.NewReader("synthetic-body-private")),
		}, nil
	})}
	deps := dependencies{
		getenv: func(key string) string {
			if key == "LAMBDA_API_KEY" {
				return "synthetic-credential"
			}
			return ""
		},
		httpClient: client, now: func() time.Time { return offersTestNow }, newAdapters: newProviderAdapters,
	}
	var output, diagnostics bytes.Buffer
	exit := run([]string{"fit", fitTestRepository, "--preset", "coding-agent", "--provider=lambda", "--output=json"}, &output, &diagnostics, deps)
	var report fitOutput
	if err := json.Unmarshal(output.Bytes(), &report); err != nil {
		t.Fatal(err)
	}
	if exit != 1 || requests.Load() != 1 || report.ResolutionError == nil || report.ResolutionError.Code != model.FailureRateLimited ||
		report.ResolutionError.RetryAfterSeconds != 5 || len(report.Providers) != 0 || strings.Contains(output.String(), "synthetic-body-private") {
		t.Fatalf("exit %d, requests %d, output %s, diagnostics %s", exit, requests.Load(), output.String(), diagnostics.String())
	}
}

func routeFitTestRequests(t *testing.T, server *httptest.Server) *http.Client {
	t.Helper()
	target, err := url.Parse(server.URL)
	if err != nil {
		t.Fatal(err)
	}
	transport := server.Client().Transport
	return &http.Client{Transport: offersRoundTripFunc(func(request *http.Request) (*http.Response, error) {
		switch request.URL.Host {
		case "huggingface.co", "api.digitalocean.com", "cloud.lambda.ai", "console.vast.ai":
			clone := request.Clone(request.Context())
			clone.URL.Scheme, clone.URL.Host = target.Scheme, target.Host
			clone.Host = target.Host
			return transport.RoundTrip(clone)
		default:
			t.Errorf("unmapped request %s", request.URL.Host)
			return nil, errors.New("unmapped request")
		}
	})}
}
