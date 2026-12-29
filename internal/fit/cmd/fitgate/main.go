// fitgate checks a private held-out memory-fit manifest without running models.
package main

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"

	"github.com/iuliandita/gpuquote/internal/fit"
)

const maxManifestBytes = 32 << 20

func main() {
	os.Exit(run(os.Stdin, os.Stdout, os.Stderr, os.Args[1:]))
}

func run(input io.Reader, output, diagnostics io.Writer, args []string) int {
	if len(args) != 0 {
		_, _ = fmt.Fprintln(diagnostics, "usage: fitgate < private-manifest.json")
		return 2
	}
	payload, err := io.ReadAll(io.LimitReader(input, maxManifestBytes+1))
	if err != nil || len(payload) > maxManifestBytes {
		_, _ = fmt.Fprintln(diagnostics, "fitgate: cannot read manifest within size limit")
		return 2
	}
	decoder := json.NewDecoder(bytes.NewReader(payload))
	decoder.DisallowUnknownFields()
	var manifest fit.GateManifest
	if err := decoder.Decode(&manifest); err != nil || !errors.Is(decoder.Decode(new(json.RawMessage)), io.EOF) {
		_, _ = fmt.Fprintln(diagnostics, "fitgate: invalid manifest JSON")
		return 2
	}
	result, err := fit.CheckGate(manifest)
	if err != nil {
		_, _ = fmt.Fprintf(diagnostics, "fitgate: %v\n", err)
		return 2
	}
	if err := json.NewEncoder(output).Encode(result); err != nil {
		_, _ = fmt.Fprintln(diagnostics, "fitgate: write result")
		return 2
	}
	if !result.Passed {
		return 1
	}
	return 0
}
