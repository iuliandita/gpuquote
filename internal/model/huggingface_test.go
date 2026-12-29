package model

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"net/url"
	"reflect"
	"strconv"
	"strings"
	"sync/atomic"
	"testing"
	"time"
)

const (
	testPrimarySHA = "0123456789abcdef0123456789abcdef01234567"
	testGGUFSHA    = "89abcdef0123456789abcdef0123456789abcdef"
)

func TestHuggingFacePinsMutableRevisionBeforeTreeReads(t *testing.T) {
	var requests []string
	server := httptest.NewTLSServer(http.HandlerFunc(func(writer http.ResponseWriter, request *http.Request) {
		requests = append(requests, request.URL.EscapedPath()+"?"+request.URL.RawQuery)
		switch len(requests) {
		case 1:
			writeSyntheticJSON(t, writer, map[string]any{
				"id":      "synthetic-owner/synthetic-model",
				"sha":     testPrimarySHA,
				"private": false,
				"gated":   false,
			})
		case 2:
			writeSyntheticJSON(t, writer, []map[string]any{
				{"type": "file", "path": "weights/z.safetensors", "size": 13},
				{"type": "directory", "path": "weights"},
				{"type": "file", "path": "config.json", "size": 7},
				{"type": "file", "path": "notes.txt", "size": 5},
				{"type": "file", "path": "weights/a.gguf", "size": 11},
			})
		default:
			t.Errorf("unexpected request %s", request.URL.String())
			writer.WriteHeader(http.StatusInternalServerError)
		}
	}))
	defer server.Close()

	clockCalls := 0
	collectedAt := time.Date(2031, 2, 3, 4, 5, 6, 0, time.FixedZone("synthetic", 3600))
	resolver := newHuggingFaceResolver(server.URL, "synthetic-token", server.Client(), func() time.Time {
		clockCalls++
		return collectedAt
	})
	profile, err := resolver.Resolve(context.Background(), ResolveRequest{
		RepositoryID: "synthetic-owner/synthetic-model",
		Revision:     "refs/heads/synthetic",
	})
	if err != nil {
		t.Fatalf("Resolve() error = %v, want nil", err)
	}
	if clockCalls != 1 {
		t.Fatalf("clock calls = %d, want 1", clockCalls)
	}
	wantProfile := Profile{
		SchemaVersion: CurrentSchemaVersion,
		Repositories: []Repository{{
			Role:      RepositoryPrimary,
			ID:        "synthetic-owner/synthetic-model",
			CommitSHA: testPrimarySHA,
			Access:    AccessPublic,
			SourceURL: server.URL + "/synthetic-owner/synthetic-model/tree/" + testPrimarySHA,
		}},
		Artifacts: []Artifact{},
		Dispositions: []Disposition{
			{
				RepositoryRole: RepositoryPrimary, SourceID: "primary:gguf:weights/a.gguf", Format: FormatGGUF,
				Status: DispositionUnknown, Reasons: []Reason{{Code: ReasonInvalidMetadata, Field: "gguf", Message: ReasonMessageInvalidMetadata}},
			},
			{
				RepositoryRole: RepositoryPrimary, SourceID: "weights/z.safetensors", Format: FormatSafetensors,
				Status: DispositionRejected, Reasons: []Reason{{Code: ReasonUnsupportedFormat, Field: "format", Message: ReasonMessageUnsupportedFormat}},
			},
		},
		CollectedAt: collectedAt.UTC(),
	}
	if !reflect.DeepEqual(profile, wantProfile) {
		t.Errorf("Resolve() profile = %#v, want %#v", profile, wantProfile)
	}
	if len(requests) != 2 {
		t.Fatalf("requests = %#v, want model-info then tree", requests)
	}
	if !strings.Contains(requests[0], "/revision/refs%2Fheads%2Fsynthetic?") {
		t.Errorf("model-info request = %q, want revision encoded as one segment", requests[0])
	}
	wantTree := "/api/models/synthetic-owner/synthetic-model/tree/" + testPrimarySHA + "?recursive=true&expand=false"
	if requests[1] != wantTree {
		t.Errorf("tree request = %q, want %q", requests[1], wantTree)
	}
	if strings.Contains(requests[1], "refs/heads") {
		t.Errorf("tree request reused mutable revision: %q", requests[1])
	}

	t.Run("retained files are sorted and all pinned URL builders use SHA", func(t *testing.T) {
		requests = nil
		concrete := resolver.(*huggingFaceResolver)
		repository, files, resolutionErr := concrete.resolveRepository(
			context.Background(), RepositoryPrimary, "synthetic-owner/synthetic-model", "refs/heads/synthetic",
		)
		if resolutionErr != nil {
			t.Fatalf("resolveRepository() error = %v, want nil", resolutionErr)
		}
		wantFiles := []repoFile{
			{Path: "config.json", Size: 7},
			{Path: "weights/a.gguf", Size: 11},
			{Path: "weights/z.safetensors", Size: 13},
		}
		if !reflect.DeepEqual(files, wantFiles) {
			t.Errorf("files = %#v, want %#v", files, wantFiles)
		}
		if repository.CommitSHA != testPrimarySHA {
			t.Fatalf("commit SHA = %q, want pinned SHA", repository.CommitSHA)
		}
		for _, path := range []string{
			"config.json",
			"model.safetensors.index.json",
			"weights/model ?#% α.safetensors",
		} {
			sourceURL, buildErr := buildHuggingFaceResolveURL(server.URL, repository.ID, repository.CommitSHA, path)
			if buildErr != nil {
				t.Fatalf("buildHuggingFaceResolveURL(%q) error = %v", path, buildErr)
			}
			if !strings.Contains(sourceURL, "/resolve/"+testPrimarySHA+"/") || strings.Contains(sourceURL, "refs/heads") {
				t.Errorf("source URL = %q, want immutable SHA", sourceURL)
			}
			parsed, parseErr := url.Parse(sourceURL)
			if parseErr != nil {
				t.Fatalf("url.Parse() error = %v", parseErr)
			}
			if parsed.RawQuery != "" || parsed.Fragment != "" {
				t.Errorf("source URL interpreted path data as query or fragment: %q", sourceURL)
			}
			decodedPath, unescapeErr := url.PathUnescape(parsed.EscapedPath())
			if unescapeErr != nil || !strings.HasSuffix(decodedPath, "/"+path) {
				t.Errorf("decoded source path = %q, %v; want suffix %q", decodedPath, unescapeErr, path)
			}
		}
	})

	t.Run("primary and explicit GGUF are independently pinned", func(t *testing.T) {
		var call int
		dualServer := httptest.NewTLSServer(http.HandlerFunc(func(writer http.ResponseWriter, request *http.Request) {
			call++
			switch call {
			case 1:
				_, _ = io.WriteString(writer, `{"id":"synthetic-owner/primary","sha":"`+testPrimarySHA+`","private":false,"gated":false}`)
			case 2:
				_, _ = io.WriteString(writer, `[]`)
			case 3:
				_, _ = io.WriteString(writer, `{"id":"synthetic-owner/gguf","sha":"`+testGGUFSHA+`","private":false,"gated":false}`)
			case 4:
				_, _ = io.WriteString(writer, `[]`)
			default:
				t.Errorf("unexpected request %s", request.URL.String())
			}
		}))
		defer dualServer.Close()
		profile, err := newHuggingFaceResolver(dualServer.URL, "", dualServer.Client(), nil).Resolve(
			context.Background(),
			ResolveRequest{
				RepositoryID:     "synthetic-owner/primary",
				GGUFRepositoryID: "synthetic-owner/gguf",
			},
		)
		if err != nil {
			t.Fatalf("Resolve() error = %v, want nil", err)
		}
		if len(profile.Repositories) != 2 || profile.Repositories[0].CommitSHA != testPrimarySHA || profile.Repositories[1].CommitSHA != testGGUFSHA {
			t.Errorf("repositories = %#v, want independently pinned repositories", profile.Repositories)
		}
	})
}

func TestHuggingFacePaginatesRecursiveTreeAtImmutableSHA(t *testing.T) {
	var requests []string
	server := httptest.NewTLSServer(http.HandlerFunc(func(writer http.ResponseWriter, request *http.Request) {
		requests = append(requests, request.URL.RequestURI())
		switch len(requests) {
		case 1:
			_, _ = io.WriteString(writer, `{"id":"synthetic-owner/paginated","sha":"`+testPrimarySHA+`","private":false,"gated":false}`)
		case 2:
			writer.Header().Set("Link", "<"+serverOrigin(request)+request.URL.Path+"?recursive=true&expand=false&cursor=synthetic-next>; rel=\"next\"")
			_, _ = io.WriteString(writer, `[{"type":"file","path":"z.gguf","size":9}]`)
		case 3:
			_, _ = io.WriteString(writer, `[{"type":"file","path":"a.safetensors","size":7}]`)
		default:
			t.Errorf("unexpected request %s", request.URL.String())
		}
	}))
	defer server.Close()

	concrete := newHuggingFaceResolver(server.URL, "", server.Client(), nil).(*huggingFaceResolver)
	repository, files, resolutionErr := concrete.resolveRepository(
		context.Background(), RepositoryPrimary, "synthetic-owner/paginated", "main",
	)
	if resolutionErr != nil {
		t.Fatalf("resolveRepository() error = %v, want nil", resolutionErr)
	}
	if repository.CommitSHA != testPrimarySHA {
		t.Errorf("CommitSHA = %q, want %q", repository.CommitSHA, testPrimarySHA)
	}
	wantFiles := []repoFile{{Path: "a.safetensors", Size: 7}, {Path: "z.gguf", Size: 9}}
	if !reflect.DeepEqual(files, wantFiles) {
		t.Errorf("files = %#v, want %#v", files, wantFiles)
	}
	for _, requestURI := range requests[1:] {
		if !strings.Contains(requestURI, "/tree/"+testPrimarySHA+"?") || strings.Contains(requestURI, "/main") {
			t.Errorf("tree page request = %q, want immutable SHA", requestURI)
		}
	}

	t.Run("rejects invalid and malicious pagination links", func(t *testing.T) {
		tests := []struct {
			name string
			link func(origin, path string) string
		}{
			{name: "malformed", link: func(string, string) string { return "not-a-link" }},
			{name: "multiple next", link: func(origin, path string) string {
				return "<" + origin + path + "?recursive=true&expand=false&cursor=a>; rel=\"next\", <" + origin + path + "?recursive=true&expand=false&cursor=b>; rel=\"next\""
			}},
			{name: "conflicting rel", link: func(origin, path string) string {
				return "<" + origin + path + "?recursive=true&expand=false&cursor=a>; rel=\"next\"; rel=\"last\""
			}},
			{name: "userinfo", link: func(origin, path string) string {
				return strings.Replace(origin, "https://", "https://synthetic@", 1) + path + "?recursive=true&expand=false&cursor=a>; rel=\"next\""
			}},
			{name: "fragment", link: func(origin, path string) string {
				return "<" + origin + path + "?recursive=true&expand=false&cursor=a#synthetic>; rel=\"next\""
			}},
			{name: "empty fragment", link: func(origin, path string) string {
				return "<" + origin + path + "?recursive=true&expand=false&cursor=a#>; rel=\"next\""
			}},
			{name: "non HTTPS", link: func(origin, path string) string {
				return "<" + strings.Replace(origin, "https://", "http://", 1) + path + "?recursive=true&expand=false&cursor=a>; rel=\"next\""
			}},
			{name: "origin change", link: func(_ string, path string) string {
				return "<https://other.invalid" + path + "?recursive=true&expand=false&cursor=a>; rel=\"next\""
			}},
			{name: "path change", link: func(origin string, _ string) string {
				return "<" + origin + "/api/models/synthetic-owner/other/tree/" + testPrimarySHA + "?recursive=true&expand=false&cursor=a>; rel=\"next\""
			}},
			{name: "revision change", link: func(origin, path string) string {
				return "<" + origin + strings.Replace(path, testPrimarySHA, testGGUFSHA, 1) + "?recursive=true&expand=false&cursor=a>; rel=\"next\""
			}},
			{name: "recursive lost", link: func(origin, path string) string {
				return "<" + origin + path + "?expand=false&cursor=a>; rel=\"next\""
			}},
			{name: "expand changed", link: func(origin, path string) string {
				return "<" + origin + path + "?recursive=true&expand=true&cursor=a>; rel=\"next\""
			}},
			{name: "reserved query duplicated", link: func(origin, path string) string {
				return "<" + origin + path + "?recursive=true&recursive=true&expand=false&cursor=a>; rel=\"next\""
			}},
			{name: "cycle", link: func(origin, path string) string {
				return "<" + origin + path + "?recursive=true&expand=false>; rel=\"next\""
			}},
			{name: "oversized", link: func(origin, path string) string {
				return "<" + origin + path + "?recursive=true&expand=false&cursor=" + strings.Repeat("a", maxURLBytes) + ">; rel=\"next\""
			}},
		}
		for _, test := range tests {
			t.Run(test.name, func(t *testing.T) {
				calls := 0
				emittedLink := ""
				badServer := httptest.NewTLSServer(http.HandlerFunc(func(writer http.ResponseWriter, request *http.Request) {
					calls++
					if calls == 1 {
						_, _ = io.WriteString(writer, `{"id":"synthetic-owner/paginated","sha":"`+testPrimarySHA+`","private":false,"gated":false}`)
						return
					}
					origin := serverOrigin(request)
					link := test.link(origin, request.URL.Path)
					if test.name == "userinfo" {
						link = "<" + link
					}
					emittedLink = link
					writer.Header().Set("Link", link)
					_, _ = io.WriteString(writer, `[]`)
				}))
				defer badServer.Close()
				_, err := newHuggingFaceResolver(badServer.URL, "synthetic-secret", badServer.Client(), nil).Resolve(
					context.Background(), ResolveRequest{RepositoryID: "synthetic-owner/paginated"},
				)
				assertHuggingFaceResolutionError(t, err, FailureInvalidResponse)
				if calls != 2 {
					t.Errorf("transport calls = %d, want 2", calls)
				}
				assertHuggingFaceErrorOmits(t, err, "synthetic-secret", badServer.URL, emittedLink, "synthetic-owner/paginated")
			})
		}
	})

	t.Run("duplicate tree paths fail closed", func(t *testing.T) {
		server := newSyntheticHubServer(t,
			`{"id":"synthetic-owner/duplicate","sha":"`+testPrimarySHA+`","private":false,"gated":false}`,
			`[{"type":"file","path":"same.gguf","size":1},{"type":"directory","path":"same.gguf"}]`,
			nil,
		)
		defer server.Close()
		_, err := newHuggingFaceResolver(server.URL, "", server.Client(), nil).Resolve(
			context.Background(), ResolveRequest{RepositoryID: "synthetic-owner/duplicate"},
		)
		assertHuggingFaceResolutionError(t, err, FailureInvalidResponse)
	})
}

func TestHuggingFaceCapsTreePagesAndEntries(t *testing.T) {
	t.Run("exactly 1000 pages are allowed", func(t *testing.T) {
		var calls atomic.Int64
		transport := modelRoundTripFunc(func(request *http.Request) (*http.Response, error) {
			call := calls.Add(1)
			if call == 1 {
				return modelHTTPResponse(http.StatusOK, `{"id":"synthetic-owner/page-cap","sha":"`+testPrimarySHA+`","private":false,"gated":false}`, nil), nil
			}
			page := call - 1
			header := make(http.Header)
			if page < 1000 {
				next := "https://synthetic.invalid" + request.URL.Path + "?recursive=true&expand=false&page=" + strconv.FormatInt(page+1, 10)
				header.Set("Link", "<"+next+">; rel=\"next\"")
			}
			return modelHTTPResponse(http.StatusOK, `[]`, header), nil
		})
		client := &http.Client{Transport: transport}
		profile, err := newHuggingFaceResolver("https://synthetic.invalid", "", client, nil).Resolve(
			context.Background(), ResolveRequest{RepositoryID: "synthetic-owner/page-cap"},
		)
		if err != nil {
			t.Fatalf("Resolve() error = %v, want nil", err)
		}
		if len(profile.Repositories) != 1 || calls.Load() != 1001 {
			t.Errorf("repositories = %d, calls = %d; want 1 and 1001", len(profile.Repositories), calls.Load())
		}
	})

	t.Run("next after page 1000 is rejected without page 1001 contact", func(t *testing.T) {
		var calls atomic.Int64
		transport := modelRoundTripFunc(func(request *http.Request) (*http.Response, error) {
			call := calls.Add(1)
			if call == 1 {
				return modelHTTPResponse(http.StatusOK, `{"id":"synthetic-owner/page-cap","sha":"`+testPrimarySHA+`","private":false,"gated":false}`, nil), nil
			}
			page := call - 1
			next := "https://synthetic.invalid" + request.URL.Path + "?recursive=true&expand=false&page=" + strconv.FormatInt(page+1, 10)
			return modelHTTPResponse(http.StatusOK, `[]`, http.Header{"Link": []string{"<" + next + ">; rel=\"next\""}}), nil
		})
		_, err := newHuggingFaceResolver("https://synthetic.invalid", "", &http.Client{Transport: transport}, nil).Resolve(
			context.Background(), ResolveRequest{RepositoryID: "synthetic-owner/page-cap"},
		)
		assertHuggingFaceResolutionError(t, err, FailureMetadataTooLarge)
		if calls.Load() != 1001 {
			t.Errorf("transport calls = %d, want model-info plus 1000 pages", calls.Load())
		}
	})

	t.Run("entry 100001 is rejected", func(t *testing.T) {
		entries := make([]map[string]any, 100001)
		for index := range entries {
			entries[index] = map[string]any{"type": "directory", "path": fmt.Sprintf("d%06d", index)}
		}
		body, marshalErr := json.Marshal(entries)
		if marshalErr != nil {
			t.Fatalf("json.Marshal() error = %v", marshalErr)
		}
		if int64(len(body)) >= maxJSONBytes {
			t.Fatalf("fixture size = %d, want under maxJSONBytes", len(body))
		}
		server := newSyntheticHubServer(t,
			`{"id":"synthetic-owner/entry-cap","sha":"`+testPrimarySHA+`","private":false,"gated":false}`,
			string(body),
			nil,
		)
		defer server.Close()
		_, err := newHuggingFaceResolver(server.URL, "", server.Client(), nil).Resolve(
			context.Background(), ResolveRequest{RepositoryID: "synthetic-owner/entry-cap"},
		)
		assertHuggingFaceResolutionError(t, err, FailureMetadataTooLarge)
	})
}

func TestHuggingFaceClassifiesPublicPrivateAndGatedAccess(t *testing.T) {
	tests := []struct {
		name       string
		accessJSON string
		want       AccessState
		wantCode   FailureCode
	}{
		{name: "public missing fields", accessJSON: "", want: AccessPublic},
		{name: "public false", accessJSON: `,"private":false,"gated":false`, want: AccessPublic},
		{name: "private", accessJSON: `,"private":true,"gated":false`, want: AccessPrivate},
		{name: "gated boolean", accessJSON: `,"private":false,"gated":true`, want: AccessGated},
		{name: "gated auto", accessJSON: `,"private":false,"gated":"auto"`, want: AccessGated},
		{name: "gated manual", accessJSON: `,"private":false,"gated":"manual"`, want: AccessGated},
		{name: "private and boolean gated", accessJSON: `,"private":true,"gated":true`, want: AccessPrivate},
		{name: "private and auto gated", accessJSON: `,"private":true,"gated":"auto"`, want: AccessPrivate},
		{name: "private and manual gated", accessJSON: `,"private":true,"gated":"manual"`, want: AccessPrivate},
		{name: "malformed private", accessJSON: `,"private":"true"`, wantCode: FailureInvalidResponse},
		{name: "malformed gated", accessJSON: `,"gated":null`, wantCode: FailureInvalidResponse},
		{name: "unsupported gated state", accessJSON: `,"gated":"synthetic-unknown"`, wantCode: FailureInvalidResponse},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			info := `{"id":"synthetic-owner/access","sha":"` + testPrimarySHA + `"` + test.accessJSON + `}`
			server := newSyntheticHubServer(t, info, `[]`, nil)
			defer server.Close()
			profile, err := newHuggingFaceResolver(server.URL, "synthetic-token", server.Client(), nil).Resolve(
				context.Background(), ResolveRequest{RepositoryID: "synthetic-owner/access"},
			)
			if test.wantCode != "" {
				assertHuggingFaceResolutionError(t, err, test.wantCode)
				return
			}
			if err != nil {
				t.Fatalf("Resolve() error = %v, want nil", err)
			}
			if got := profile.Repositories[0].Access; got != test.want {
				t.Errorf("access = %q, want %q", got, test.want)
			}
		})
	}

	t.Run("duplicate critical identity and access fields fail closed", func(t *testing.T) {
		for _, duplicate := range []string{
			`"id":"synthetic-owner/access"`,
			`"sha":"` + testPrimarySHA + `"`,
			`"private":false`,
			`"gated":false`,
		} {
			t.Run(strings.SplitN(duplicate, ":", 2)[0], func(t *testing.T) {
				info := `{"id":"synthetic-owner/access","sha":"` + testPrimarySHA + `","private":false,"gated":false,` + duplicate + `}`
				server := newSyntheticHubServer(t, info, `[]`, nil)
				defer server.Close()
				_, err := newHuggingFaceResolver(server.URL, "", server.Client(), nil).Resolve(
					context.Background(), ResolveRequest{RepositoryID: "synthetic-owner/access"},
				)
				assertHuggingFaceResolutionError(t, err, FailureInvalidResponse)
			})
		}
	})
}

func TestHuggingFaceRejectsInconsistentRevision(t *testing.T) {
	t.Run("immutable caller SHA must match exactly", func(t *testing.T) {
		calls := 0
		server := httptest.NewTLSServer(http.HandlerFunc(func(writer http.ResponseWriter, request *http.Request) {
			calls++
			_, _ = io.WriteString(writer, `{"id":"synthetic-owner/revision","sha":"`+testGGUFSHA+`","private":false,"gated":false}`)
		}))
		defer server.Close()
		_, err := newHuggingFaceResolver(server.URL, "synthetic-secret", server.Client(), nil).Resolve(
			context.Background(), ResolveRequest{RepositoryID: "synthetic-owner/revision", Revision: testPrimarySHA},
		)
		assertHuggingFaceResolutionError(t, err, FailureRevisionInconsistent)
		if calls != 1 {
			t.Errorf("transport calls = %d, want model-info only", calls)
		}
		assertHuggingFaceErrorOmits(t, err, "synthetic-secret", server.URL, "synthetic-owner/revision")
	})

	t.Run("response identity and SHA are validated before tree contact", func(t *testing.T) {
		for _, info := range []string{
			`{"id":"synthetic-owner/other","sha":"` + testPrimarySHA + `","private":false,"gated":false}`,
			`{"id":"synthetic-owner/revision","sha":"ABCDEF0123456789ABCDEF0123456789ABCDEF01","private":false,"gated":false}`,
			`{"id":"synthetic-owner/revision","sha":"short","private":false,"gated":false}`,
		} {
			calls := 0
			server := httptest.NewTLSServer(http.HandlerFunc(func(writer http.ResponseWriter, request *http.Request) {
				calls++
				_, _ = io.WriteString(writer, info)
			}))
			_, err := newHuggingFaceResolver(server.URL, "", server.Client(), nil).Resolve(
				context.Background(), ResolveRequest{RepositoryID: "synthetic-owner/revision"},
			)
			server.Close()
			assertHuggingFaceResolutionError(t, err, FailureInvalidResponse)
			if calls != 1 {
				t.Errorf("transport calls = %d, want model-info only", calls)
			}
		}
	})

	t.Run("invalid requests make no contact", func(t *testing.T) {
		calls := 0
		client := &http.Client{Transport: modelRoundTripFunc(func(*http.Request) (*http.Response, error) {
			calls++
			return modelHTTPResponse(http.StatusOK, `{}`, nil), nil
		})}
		resolver := newHuggingFaceResolver("https://synthetic.invalid", "", client, nil)
		tests := []struct {
			name    string
			ctx     context.Context
			request ResolveRequest
		}{
			{name: "nil context", request: ResolveRequest{RepositoryID: "synthetic-owner/model"}},
			{name: "invalid primary ID", ctx: context.Background(), request: ResolveRequest{RepositoryID: "private/path/extra"}},
			{name: "invalid primary revision", ctx: context.Background(), request: ResolveRequest{RepositoryID: "synthetic-owner/model", Revision: "refs/../private"}},
			{name: "GGUF revision without repository", ctx: context.Background(), request: ResolveRequest{RepositoryID: "synthetic-owner/model", GGUFRevision: "main"}},
			{name: "same repository in both roles", ctx: context.Background(), request: ResolveRequest{RepositoryID: "synthetic-owner/model", GGUFRepositoryID: "synthetic-owner/model"}},
			{name: "invalid GGUF repository", ctx: context.Background(), request: ResolveRequest{RepositoryID: "synthetic-owner/model", GGUFRepositoryID: "invalid"}},
		}
		for _, test := range tests {
			t.Run(test.name, func(t *testing.T) {
				_, err := resolver.Resolve(test.ctx, test.request)
				assertHuggingFaceResolutionError(t, err, FailureInvalidRequest)
				assertHuggingFaceErrorOmits(t, err, "private/path", "refs/../private")
			})
		}
		if calls != 0 {
			t.Errorf("transport calls = %d, want zero", calls)
		}
	})

	t.Run("fixed operational errors omit bodies URLs repositories paths and tokens", func(t *testing.T) {
		const sensitiveBody = "synthetic private response body"
		client := &http.Client{Transport: modelRoundTripFunc(func(*http.Request) (*http.Response, error) {
			return modelHTTPResponse(http.StatusBadGateway, sensitiveBody, nil), nil
		})}
		_, err := newHuggingFaceResolver("https://synthetic.invalid", "synthetic-secret", client, nil).Resolve(
			context.Background(), ResolveRequest{RepositoryID: "synthetic-owner/private-model"},
		)
		assertHuggingFaceResolutionError(t, err, FailureUnavailable)
		assertHuggingFaceErrorOmits(t, err, "synthetic-secret", sensitiveBody, "synthetic.invalid", "synthetic-owner/private-model")
	})
}

func newSyntheticHubServer(t *testing.T, info, tree string, treeHeader http.Header) *httptest.Server {
	t.Helper()
	call := 0
	return httptest.NewTLSServer(http.HandlerFunc(func(writer http.ResponseWriter, request *http.Request) {
		call++
		switch call {
		case 1:
			_, _ = io.WriteString(writer, info)
		case 2:
			for name, values := range treeHeader {
				for _, value := range values {
					writer.Header().Add(name, value)
				}
			}
			_, _ = io.WriteString(writer, tree)
		default:
			t.Errorf("unexpected request %s", request.URL.String())
			writer.WriteHeader(http.StatusInternalServerError)
		}
	}))
}

func serverOrigin(request *http.Request) string {
	return "https://" + request.Host
}

func writeSyntheticJSON(t *testing.T, writer http.ResponseWriter, value any) {
	t.Helper()
	writer.Header().Set("Content-Type", "application/json")
	if err := json.NewEncoder(writer).Encode(value); err != nil {
		t.Errorf("json.Encode() error = %v", err)
	}
}

func assertHuggingFaceResolutionError(t *testing.T, err error, wantCode FailureCode) {
	t.Helper()
	if err == nil {
		t.Fatalf("error = nil, want %q", wantCode)
	}
	var resolutionErr *ResolutionError
	if !errors.As(err, &resolutionErr) {
		t.Fatalf("error type = %T, want *ResolutionError", err)
	}
	if resolutionErr.Code != wantCode {
		t.Errorf("error code = %q, want %q", resolutionErr.Code, wantCode)
	}
	if validationErr := resolutionErr.Validate(); validationErr != nil {
		t.Errorf("ResolutionError.Validate() error = %v", validationErr)
	}
}

func assertHuggingFaceErrorOmits(t *testing.T, err error, values ...string) {
	t.Helper()
	if err == nil {
		t.Fatal("error = nil, want non-nil")
	}
	encoded, marshalErr := json.Marshal(err)
	if marshalErr != nil {
		t.Fatalf("json.Marshal(error) error = %v", marshalErr)
	}
	for _, value := range values {
		if value == "" {
			continue
		}
		if strings.Contains(err.Error(), value) || strings.Contains(string(encoded), value) {
			t.Errorf("error exposes untrusted value %q", value)
		}
	}
}
