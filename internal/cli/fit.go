package cli

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"strings"
	"time"

	"github.com/iuliandita/gpuquote/internal/fit"
	"github.com/iuliandita/gpuquote/internal/model"
	"github.com/iuliandita/gpuquote/internal/provider"
	"github.com/iuliandita/gpuquote/internal/workload"
)

type fitOutput struct {
	SchemaVersion     int                       `json:"schema_version"`
	CollectedAt       time.Time                 `json:"collected_at"`
	Model             *model.Profile            `json:"model"`
	ResolutionError   *model.ResolutionError    `json:"model_resolution_failure,omitempty"`
	Workload          workload.Profile          `json:"workload"`
	Providers         []provider.ProviderResult `json:"providers"`
	Evaluations       []fit.Evaluation          `json:"evaluations"`
	Reason            string                    `json:"reason,omitempty"`
	UnsupportedClaims []string                  `json:"unsupported_claims"`
}

const (
	fitUsage         = "usage: gpuquote fit OWNER/NAME --preset PRESET [options]\n"
	fitProviderSetup = "fit: no provider credentials configured for the selection; set RUNPOD_API_KEY, VAST_API_KEY, LAMBDA_API_KEY, or DIGITALOCEAN_TOKEN\n"
	fitHubSetup      = "fit: set HF_TOKEN with read access to the selected repository and accept any gating terms on Hugging Face\n"
)

func runFit(args []string, stdout, stderr io.Writer, deps dependencies) int {
	flags := flag.NewFlagSet("fit", flag.ContinueOnError)
	flags.SetOutput(io.Discard)
	revision := flags.String("revision", "", "model revision before immutable resolution")
	ggufRepo := flags.String("gguf-repo", "", "explicit separate GGUF repository (OWNER/NAME)")
	ggufRevision := flags.String("gguf-revision", "", "revision of the explicit GGUF repository")
	selection := flags.String("provider", "all", "provider: all, runpod, vastai, lambda, or digitalocean")
	output := flags.String("output", "text", "output format: text or json")
	timeout := flags.Duration("timeout", 20*time.Second, "whole-operation timeout (1s to 2m)")
	expand := registerWorkloadFlags(flags)
	flagArgs, positional := splitFitArgs(flags, args)
	if err := flags.Parse(flagArgs); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			flags.SetOutput(stderr)
			_, _ = io.WriteString(stderr, fitUsage)
			flags.PrintDefaults()
			return 0
		}
		_, _ = io.WriteString(stderr, "fit: invalid arguments; use gpuquote fit --help\n")
		return 2
	}
	if len(positional) != 1 || model.ValidateRepositoryID(positional[0]) != nil {
		_, _ = io.WriteString(stderr, fitUsage)
		return 2
	}
	request := model.ResolveRequest{
		RepositoryID: positional[0], Revision: *revision, GGUFRepositoryID: *ggufRepo, GGUFRevision: *ggufRevision,
	}
	if !validFitSource(flags, request) {
		_, _ = io.WriteString(stderr, "fit: invalid revision or explicit GGUF repository\n")
		return 2
	}
	if !validProviderSelection(*selection) {
		_, _ = io.WriteString(stderr, "fit: provider must be one of all, runpod, vastai, lambda, or digitalocean\n")
		return 2
	}
	if validateOutputFormat(*output) != nil {
		_, _ = io.WriteString(stderr, "fit: output must be text or json\n")
		return 2
	}
	if *timeout < time.Second || *timeout > 2*time.Minute {
		_, _ = io.WriteString(stderr, "fit: timeout must be between 1s and 2m0s\n")
		return 2
	}
	profile, err := expand()
	if err != nil {
		_, _ = fmt.Fprintf(stderr, "fit: %v\n", err)
		return 2
	}
	credentials := loadProviderCredentials(deps.getenv)
	if !hasSelectedCredential(*selection, credentials) {
		_, _ = io.WriteString(stderr, fitProviderSetup)
		return 2
	}
	collectedAt := deps.now().UTC()
	stableNow := func() time.Time { return collectedAt }
	adapters, err := deps.newAdapters(*selection, credentials, deps.httpClient, stableNow)
	if err != nil {
		_, _ = io.WriteString(stderr, "fit: initialize providers\n")
		return 2
	}
	discoverer, err := provider.NewDiscoverer(adapters...)
	if err != nil {
		_, _ = io.WriteString(stderr, "fit: initialize providers\n")
		return 2
	}
	ctx, cancel := context.WithTimeout(context.Background(), *timeout)
	defer cancel()
	resolver := model.NewHuggingFaceResolver(deps.getenv("HF_TOKEN"), deps.httpClient, stableNow)
	report := fitOutput{
		SchemaVersion: 1, CollectedAt: collectedAt, Workload: profile,
		Providers: []provider.ProviderResult{}, Evaluations: []fit.Evaluation{},
		UnsupportedClaims: []string{"throughput", "latency", "deadline", "cost", "ranking"},
	}
	modelProfile, resolveErr := resolver.Resolve(ctx, request)
	exit := 1
	if resolveErr != nil {
		report.ResolutionError, _ = errors.AsType[*model.ResolutionError](resolveErr)
		if report.ResolutionError == nil {
			report.ResolutionError = &model.ResolutionError{Code: model.FailureRequestFailed}
		}
		switch report.ResolutionError.Code {
		case model.FailureInvalidRequest:
			exit = 2
		case model.FailureAuthentication:
			_, _ = io.WriteString(stderr, fitHubSetup)
		}
	} else {
		report.Model = &modelProfile
		report.Providers = discoverer.Discover(ctx)
		if allProvidersSkipped(report.Providers) {
			_, _ = io.WriteString(stderr, fitProviderSetup)
			return 2
		}
		report.Evaluations = fit.Evaluate(modelProfile, profile, report.Providers)
		switch {
		case !anyProviderUsable(report.Providers):
			report.Reason = "provider_discovery_failed"
		case len(modelProfile.Artifacts) == 0:
			report.Reason = "no_supported_artifacts"
		case len(report.Evaluations) == 0:
			report.Reason = "no_accepted_offers"
		}
		for _, evaluation := range report.Evaluations {
			if evaluation.MemoryFit == fit.Feasible {
				exit = 0
				break
			}
		}
	}
	if err := writeFitOutput(stdout, *output, report); err != nil {
		_, _ = io.WriteString(stderr, "fit: write output\n")
		return 1
	}
	return exit
}

// Every supported option takes a value. Keep those values attached to their
// options so the repository may appear anywhere without changing flag parsing.
func splitFitArgs(flags *flag.FlagSet, args []string) ([]string, []string) {
	options := []string{}
	positional := []string{}
	for i := 0; i < len(args); i++ {
		arg := args[i]
		if arg == "--" {
			positional = append(positional, args[i+1:]...)
			break
		}
		if !strings.HasPrefix(arg, "-") || arg == "-" {
			positional = append(positional, arg)
			continue
		}
		options = append(options, arg)
		name, _, attached := strings.Cut(strings.TrimPrefix(strings.TrimPrefix(arg, "-"), "-"), "=")
		if flags.Lookup(name) != nil && !attached && i+1 < len(args) {
			i++
			options = append(options, args[i])
		}
	}
	return options, positional
}

func validFitSource(flags *flag.FlagSet, request model.ResolveRequest) bool {
	valid := true
	flags.Visit(func(item *flag.Flag) {
		switch item.Name {
		case "revision", "gguf-revision":
			valid = valid && model.ValidateRevision(item.Value.String()) == nil
		case "gguf-repo":
			valid = valid && model.ValidateRepositoryID(item.Value.String()) == nil
		}
	})
	return valid && (request.GGUFRepositoryID != "" || request.GGUFRevision == "") &&
		!strings.EqualFold(request.GGUFRepositoryID, request.RepositoryID)
}

func hasSelectedCredential(selection string, credentials map[provider.Provider]string) bool {
	for name, credential := range credentials {
		if (selection == "all" || selection == string(name)) && strings.TrimSpace(credential) != "" {
			return true
		}
	}
	return false
}

func writeFitOutput(writer io.Writer, format string, report fitOutput) error {
	var encoded bytes.Buffer
	switch format {
	case "json":
		encoder := json.NewEncoder(&encoded)
		encoder.SetEscapeHTML(true)
		if err := encoder.Encode(report); err != nil {
			return err
		}
	case "text":
		writeFitText(&encoded, report)
	default:
		return errors.New("unsupported fit output")
	}
	return writeOutputBuffer(writer, &encoded)
}

func writeFitText(output *bytes.Buffer, report fitOutput) {
	fmt.Fprintf(output, "collected_at=%s\n", report.CollectedAt.Format(time.RFC3339Nano))
	if report.ResolutionError != nil {
		fmt.Fprintf(output, "model_resolution_failure=%s", report.ResolutionError.Code)
		if report.ResolutionError.RetryAfterSeconds > 0 {
			fmt.Fprintf(output, " retry_after_seconds=%d", report.ResolutionError.RetryAfterSeconds)
		}
		fmt.Fprintf(output, " message=%q\n", report.ResolutionError.Error())
	}
	if report.Model != nil {
		for _, repository := range report.Model.Repositories {
			fmt.Fprintf(output, "model=%q revision=%q role=%s access=%s\n", repository.ID, repository.CommitSHA, repository.Role, repository.Access)
		}
		for _, artifact := range report.Model.Artifacts {
			fmt.Fprintf(output, "artifact=%q source=%s format=%s weight_bytes=%d\n", artifact.ID, artifact.RepositoryRole, artifact.Format, artifact.WeightBytes)
		}
		for _, disposition := range report.Model.Dispositions {
			for _, reason := range disposition.Reasons {
				fmt.Fprintf(output, "artifact=%q source=%s %s reason=%s message=%q\n", disposition.SourceID, disposition.RepositoryRole, disposition.Status, reason.Code, reason.Message)
			}
		}
	}
	_ = writeProfile(output, report.Workload, "text")
	writeOffersText(output, report.Providers)
	for _, evaluation := range report.Evaluations {
		fmt.Fprintf(output, "memory_fit=%s provider=%s offer=%q runtime=%s artifact=%q source=%s calculation=%s",
			evaluation.MemoryFit, evaluation.Provider, evaluation.OfferID, evaluation.Runtime, evaluation.ArtifactID, evaluation.ArtifactSource, evaluation.CalculationVersion)
		if evaluation.EnvelopeVersion != "" {
			fmt.Fprintf(output, " envelope=%q runtime_version=%q launch_profile=%q", evaluation.EnvelopeVersion, evaluation.RuntimeVersion, evaluation.LaunchProfile)
		}
		for _, reason := range evaluation.Reasons {
			fmt.Fprintf(output, " reason=%s message=%q", reason.Code, reason.Message)
		}
		output.WriteByte('\n')
		writeFitMemory(output, evaluation)
	}
	if report.Reason != "" {
		fmt.Fprintf(output, "reason=%s\n", report.Reason)
	}
	fmt.Fprintf(output, "Excluded from memory fit: %s.\n", strings.Join(report.UnsupportedClaims, ", "))
}

func writeFitMemory(output *bytes.Buffer, evaluation fit.Evaluation) {
	memory := evaluation.Memory
	fmt.Fprintf(output, "  weight_bytes=%d", memory.WeightBytes)
	if evaluation.SequenceTokens > 0 {
		fmt.Fprintf(output, " sequence_tokens=%d simultaneous_sequences=%d", evaluation.SequenceTokens, evaluation.Sequences)
	}
	for _, component := range []struct {
		name  string
		bytes *uint64
	}{
		{"kv_cache_bytes", memory.KVCacheBytes}, {"weights_per_gpu_bytes", memory.WeightsPerGPU},
		{"kv_cache_per_gpu_bytes", memory.KVCachePerGPU}, {"workspace_per_gpu_bytes", memory.WorkspacePerGPU},
		{"topology_imbalance_per_gpu_bytes", memory.ImbalancePerGPU}, {"safety_reserve_per_gpu_bytes", memory.ReservePerGPU},
		{"usable_per_gpu_bytes", memory.UsablePerGPU}, {"usable_aggregate_bytes", memory.UsableAggregate},
		{"required_per_gpu_bytes", memory.RequiredPerGPU}, {"required_aggregate_bytes", memory.RequiredAggregate},
	} {
		if component.bytes != nil {
			fmt.Fprintf(output, " %s=%d", component.name, *component.bytes)
		}
	}
	output.WriteByte('\n')
}
