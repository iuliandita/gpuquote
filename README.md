# GPUQuote

GPUQuote is an open-source CLI for choosing raw GPU rentals for LLM inference. It provides versioned workload profiles and read-only provider offer discovery, and conservative model memory-fit evaluation.

## Requirements

- Go 1.26 or newer

Install the binary from the repository checkout:

```sh
go install ./cmd/gpuquote
```

## Verify

```sh
./scripts/check.sh
```

## List workload presets

```sh
gpuquote presets
gpuquote presets -output json
```

## Expand a workload

```sh
gpuquote workload -preset coding-agent
gpuquote workload \
  -preset coding-agent \
  -concurrency 4 \
  -input-tokens 4096 \
  -output json
```

The built-in presets are `personal-chat`, `coding-agent`, `interactive-service`, and `batch-job`. Every assumption is printed and can be overridden explicitly.

## Discover provider offers

Use a short-lived environment variable without placing the credential value in shell history:

```zsh
go install ./cmd/gpuquote
read -rs "DIGITALOCEAN_TOKEN?DigitalOcean token: "
export DIGITALOCEAN_TOKEN
print
gpuquote offers -provider digitalocean
gpuquote offers -provider digitalocean -output check
unset DIGITALOCEAN_TOKEN
```

The `offers` command accepts `-provider all|runpod|vastai|lambda|digitalocean`, `-output text|json|check`, and a whole-operation `-timeout` from 1 second through 2 minutes. The defaults are `all`, `text`, and 20 seconds. `check` is an explicit local live probe for stable status and coverage fields; it records no raw response body and is not a CI probe.

Discovery safety and coverage limits:

- Discovery is read-only and never rents or provisions infrastructure.
- Public tests use synthetic fixtures. Live responses remain local in memory.
- DigitalOcean supports narrowly scoped `sizes:read` and `regions:read` tokens. Discovery covers self-service `/v2/sizes` only; per-contract GPU plans are excluded.
- RunPod should use a separate restricted/read key. Its exact minimum GraphQL permission set remains unverified and is reported as a warning. RunPod candidates remain rejected discovery records until price scope and billing increment are documented.
- Lambda and Vast currently do not expose a strictly read-only key for these endpoints. Create separate least-privilege credentials and rotate or revoke them independently.
- Never paste credential values into shell history, startup files, command arguments, or project `.env` files. Prefer secret-manager injection when available, keep the environment lifetime short, and unset the variable after use.

## Check model memory fit

```sh
gpuquote fit Qwen/Qwen3-32B --preset coding-agent
gpuquote fit example/model --preset batch-job --provider digitalocean --output json
```

Set a provider credential as for `offers`. Public Hugging Face repositories work without `HF_TOKEN`. For private or gated repositories, set a read token with access to the repository and accept any gating terms on Hugging Face.

- `--revision REF` selects a model revision. GPUQuote pins it to a commit before reading files.
- `--gguf-repo OWNER/NAME` adds a separate GGUF repository. Pair it with `--gguf-revision REF` to choose that repository's revision.
- `--provider all|runpod|vastai|lambda|digitalocean` selects discovery. `--timeout` applies to resolution and discovery together and defaults to 20 seconds, with a range of 1 second to 2 minutes.
- `--output text|json` selects human output or versioned machine output. `fit --help` lists the same workload overrides accepted by `workload`.

The resolver reads bounded metadata for complete safetensors sets and standalone or split GGUF artifacts. Interactive fit uses the requested token length and simultaneous sequence count. Batch fit uses one full model-context sequence. A fit result reports memory only. Throughput, latency, deadlines, cost estimates, and ranking are outside this calculation.

| Exit | Result |
| --- | --- |
| `0` | At least one artifact and offer pair is conservatively feasible. |
| `1` | No pair is feasible, or resolution or discovery failed. |
| `2` | Invalid arguments or unusable configuration, including no credential for the provider selection. |

A runtime needs a held-out validated envelope for its accelerator shape and workload before it can return `feasible`. Both runtime envelope registries are empty. Supported cases with enough metadata report analytical weight and KV estimates and `unknown` with `envelope_unvalidated`. A supported evaluation that exceeds the model context reports `infeasible`. Missing critical inputs and unsupported layouts have their own reasons. Authenticated redirects are rejected, so GGUF files served only through an authenticated redirect remain unknown.

### Validate a runtime envelope

Run the offline gate with a private manifest. The gate reads observations and returns aggregate counts and a pass/fail result:

```sh
go run ./internal/fit/cmd/fitgate < data/local/memory-fit-gate.json
```

The [manifest types](internal/fit/gate.go) describe the input schema. Record the frozen envelope and freeze time, the exact model and artifact commits, runtime version and launch settings, accelerator shape, sequence length and concurrency, whether the run reached both targets, and peak memory for every accelerator. Keep calibration and held-out artifacts disjoint. Freeze the envelope before collecting held-out results.

Each envelope needs a successful predicted fit and a distinct observed memory boundary or out-of-memory case, with at least one held-out prediction within 10 percent of physical memory capacity. Every predicted feasible case must load and reach its context and concurrency targets. The gate reports false negatives and requires zero false-feasible results. Keep evidence private. After a pass, publish only the frozen constants and their exact scope in the evaluator.
