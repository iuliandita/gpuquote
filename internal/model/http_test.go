package model

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"io"
	"math"
	"net/http"
	"net/http/cookiejar"
	"net/http/httptest"
	"net/url"
	"reflect"
	"strings"
	"testing"
	"time"
)

func TestHTTPPublicRequestOmitsAuthorization(t *testing.T) {
	var method, authorization, requestURI string
	server := httptest.NewTLSServer(http.HandlerFunc(func(writer http.ResponseWriter, request *http.Request) {
		method = request.Method
		authorization = request.Header.Get("Authorization")
		requestURI = request.URL.RequestURI()
		_, _ = writer.Write([]byte("safe"))
	}))
	defer server.Close()

	payload, resolutionErr := (&hubHTTP{client: server.Client()}).getBytes(
		context.Background(),
		server.URL+"/metadata?revision=synthetic",
		4,
	)
	if resolutionErr != nil {
		t.Fatalf("getBytes() error = %v, want nil", resolutionErr)
	}
	if string(payload) != "safe" {
		t.Errorf("getBytes() payload = %q, want safe", payload)
	}
	if method != http.MethodGet || requestURI != "/metadata?revision=synthetic" {
		t.Errorf("request = %s %s, want GET /metadata?revision=synthetic", method, requestURI)
	}
	if authorization != "" {
		t.Errorf("Authorization = %q, want omitted", authorization)
	}
}

func TestHTTPAuthenticatedRequestUsesBearerHeaderOnly(t *testing.T) {
	const token = "synthetic-test-token"

	var authorization, requestURI string
	var tokenOutsideAuthorization bool
	server := httptest.NewTLSServer(http.HandlerFunc(func(writer http.ResponseWriter, request *http.Request) {
		authorization = request.Header.Get("Authorization")
		requestURI = request.URL.RequestURI()
		for name, values := range request.Header {
			for _, value := range values {
				if !strings.EqualFold(name, "Authorization") && strings.Contains(value, token) {
					tokenOutsideAuthorization = true
				}
			}
		}
		_, _ = writer.Write([]byte("safe"))
	}))
	defer server.Close()

	payload, resolutionErr := (&hubHTTP{client: server.Client(), token: token}).getBytes(
		context.Background(),
		server.URL+"/metadata?revision=synthetic",
		4,
	)
	if resolutionErr != nil {
		t.Fatalf("getBytes() error = %v, want nil", resolutionErr)
	}
	if authorization != "Bearer "+token {
		t.Errorf("Authorization = %q, want bearer token", authorization)
	}
	if tokenOutsideAuthorization || strings.Contains(requestURI, token) || bytes.Contains(payload, []byte(token)) {
		t.Fatal("bearer token escaped the Authorization header")
	}

	t.Run("fixed failure does not expose token", func(t *testing.T) {
		client := &http.Client{Transport: modelRoundTripFunc(func(*http.Request) (*http.Response, error) {
			return modelHTTPResponse(http.StatusNotFound, "synthetic response body", nil), nil
		})}
		_, resolutionErr := (&hubHTTP{client: client, token: token}).getBytes(
			context.Background(),
			"https://metadata.example.test/synthetic/path",
			32,
		)
		assertModelResolutionError(t, resolutionErr, FailureNotFound, http.StatusNotFound, 0)
		assertModelResolutionErrorOmits(t, resolutionErr, token, "metadata.example.test", "synthetic response body")
	})
}

func TestHTTPRejectsAuthenticatedRedirectBeforeTargetContact(t *testing.T) {
	const token = "synthetic-redirect-token"

	targetCalls := 0
	target := httptest.NewTLSServer(http.HandlerFunc(func(writer http.ResponseWriter, request *http.Request) {
		targetCalls++
		_, _ = writer.Write([]byte("unexpected"))
	}))
	defer target.Close()

	source := httptest.NewTLSServer(http.HandlerFunc(func(writer http.ResponseWriter, request *http.Request) {
		http.Redirect(writer, request, target.URL+"/synthetic-target", http.StatusFound)
	}))
	defer source.Close()

	callerRedirectCalls := 0
	callerRedirect := func(*http.Request, []*http.Request) error {
		callerRedirectCalls++
		return nil
	}
	client := source.Client()
	client.CheckRedirect = callerRedirect

	_, resolutionErr := (&hubHTTP{client: client, token: token}).getBytes(
		context.Background(),
		source.URL+"/redirect",
		32,
	)
	assertModelResolutionError(t, resolutionErr, FailureRequestFailed, http.StatusFound, 0)
	if targetCalls != 0 || callerRedirectCalls != 0 {
		t.Errorf("target calls = %d, caller redirect calls = %d; want zero", targetCalls, callerRedirectCalls)
	}
	assertModelResolutionErrorOmits(t, resolutionErr, token, source.URL, target.URL, "synthetic-target")
}

func TestHTTPDoesNotMutateCallerClient(t *testing.T) {
	transport := &modelRoutingTransport{roundTrip: func(*http.Request) (*http.Response, error) {
		return modelHTTPResponse(http.StatusOK, "safe", nil), nil
	}}
	callerRedirect := func(*http.Request, []*http.Request) error { return nil }
	timeout := 17 * time.Second
	client := &http.Client{
		Transport:     transport,
		CheckRedirect: callerRedirect,
		Timeout:       timeout,
	}

	payload, resolutionErr := (&hubHTTP{client: client, token: "synthetic-client-token"}).getBytes(
		context.Background(),
		"https://metadata.example.test/file",
		4,
	)
	if resolutionErr != nil || string(payload) != "safe" {
		t.Fatalf("getBytes() = %q, %v; want safe, nil", payload, resolutionErr)
	}
	if client.Transport != transport || client.Timeout != timeout {
		t.Error("getBytes() mutated caller transport or timeout")
	}
	if client.CheckRedirect == nil || reflect.ValueOf(client.CheckRedirect).Pointer() != reflect.ValueOf(callerRedirect).Pointer() {
		t.Error("getBytes() mutated caller CheckRedirect")
	}

	t.Run("does not use caller cookie jar", func(t *testing.T) {
		var cookieHeader string
		server := httptest.NewTLSServer(http.HandlerFunc(func(writer http.ResponseWriter, request *http.Request) {
			cookieHeader = request.Header.Get("Cookie")
			http.SetCookie(writer, &http.Cookie{
				Name:     "synthetic_response",
				Value:    "synthetic-response-cookie",
				Path:     "/",
				Secure:   true,
				HttpOnly: true,
			})
			_, _ = writer.Write([]byte("safe"))
		}))
		defer server.Close()

		serverURL, err := url.Parse(server.URL)
		if err != nil {
			t.Fatalf("url.Parse() error = %v", err)
		}
		jar, err := cookiejar.New(nil)
		if err != nil {
			t.Fatalf("cookiejar.New() error = %v", err)
		}
		jar.SetCookies(serverURL, []*http.Cookie{{
			Name:   "synthetic_session",
			Value:  "synthetic-seeded-cookie",
			Path:   "/",
			Secure: true,
		}})
		beforeCookies := jar.Cookies(serverURL)

		transport := server.Client().Transport
		callerRedirect := func(*http.Request, []*http.Request) error { return nil }
		timeout := 23 * time.Second
		client := &http.Client{
			Transport:     transport,
			CheckRedirect: callerRedirect,
			Jar:           jar,
			Timeout:       timeout,
		}
		payload, resolutionErr := (&hubHTTP{client: client}).getBytes(
			context.Background(), server.URL+"/metadata", 4,
		)
		if resolutionErr != nil || string(payload) != "safe" {
			t.Fatalf("getBytes() = %q, %v; want safe, nil", payload, resolutionErr)
		}
		if cookieHeader != "" {
			t.Errorf("Cookie = %q, want omitted", cookieHeader)
		}
		if afterCookies := jar.Cookies(serverURL); !reflect.DeepEqual(afterCookies, beforeCookies) {
			t.Errorf("caller cookie jar changed from %#v to %#v", beforeCookies, afterCookies)
		}
		if client.Transport != transport || client.Jar != jar || client.Timeout != timeout {
			t.Error("getBytes() mutated caller transport, cookie jar, or timeout")
		}
		if client.CheckRedirect == nil || reflect.ValueOf(client.CheckRedirect).Pointer() != reflect.ValueOf(callerRedirect).Pointer() {
			t.Error("getBytes() mutated caller CheckRedirect")
		}
	})
}

func TestHTTPJSONLimitsAndSingleValue(t *testing.T) {
	t.Run("exact cap and UseNumber", func(t *testing.T) {
		body := `{"number":9007199254740993.25}`
		target := map[string]any{}
		resolutionErr := modelHubWithBody(body).getJSON(
			context.Background(),
			"https://metadata.example.test/file",
			int64(len(body)),
			&target,
		)
		if resolutionErr != nil {
			t.Fatalf("getJSON() error = %v, want nil", resolutionErr)
		}
		number, ok := target["number"].(json.Number)
		if !ok || number.String() != "9007199254740993.25" {
			t.Errorf("decoded number = %#v, want preserved json.Number", target["number"])
		}
	})

	t.Run("cap plus one", func(t *testing.T) {
		body := `{"ok":true} `
		target := map[string]any{"sentinel": true}
		resolutionErr := modelHubWithBody(body).getJSON(
			context.Background(),
			"https://metadata.example.test/file",
			int64(len(body)-1),
			&target,
		)
		assertModelResolutionError(t, resolutionErr, FailureMetadataTooLarge, 0, 0)
		if len(target) != 1 || target["sentinel"] != true {
			t.Errorf("oversized JSON mutated target to %#v", target)
		}
	})

	t.Run("one value with trailing whitespace", func(t *testing.T) {
		body := "{\"ok\":true}\n\t "
		target := map[string]any{}
		resolutionErr := modelHubWithBody(body).getJSON(
			context.Background(),
			"https://metadata.example.test/file",
			int64(len(body)),
			&target,
		)
		if resolutionErr != nil || target["ok"] != true {
			t.Fatalf("getJSON() target = %#v, error = %v; want one decoded value", target, resolutionErr)
		}
	})

	for _, test := range []struct {
		name string
		body string
	}{
		{name: "second value", body: `{"ok":true}{}`},
		{name: "trailing junk", body: `{"ok":true}synthetic-junk`},
		{name: "malformed value", body: `{"ok":`},
	} {
		t.Run(test.name, func(t *testing.T) {
			target := map[string]any{"sentinel": true}
			resolutionErr := modelHubWithBody(test.body).getJSON(
				context.Background(),
				"https://metadata.example.test/file",
				int64(len(test.body)),
				&target,
			)
			assertModelResolutionError(t, resolutionErr, FailureInvalidResponse, 0, 0)
			if len(target) != 1 || target["sentinel"] != true {
				t.Errorf("invalid JSON mutated target to %#v", target)
			}
			assertModelResolutionErrorOmits(t, resolutionErr, test.body, "synthetic-junk")
		})
	}

	t.Run("invalid input does not contact transport", func(t *testing.T) {
		calls := 0
		client := &http.Client{Transport: modelRoundTripFunc(func(*http.Request) (*http.Response, error) {
			calls++
			return modelHTTPResponse(http.StatusOK, `{}`, nil), nil
		})}
		hub := &hubHTTP{client: client}
		var typedNil *map[string]any
		tests := []struct {
			name     string
			ctx      context.Context
			endpoint string
			limit    int64
			target   any
		}{
			{name: "nil context", endpoint: "https://metadata.example.test/file", limit: 2, target: &map[string]any{}},
			{name: "nil target", ctx: context.Background(), endpoint: "https://metadata.example.test/file", limit: 2},
			{name: "typed nil target", ctx: context.Background(), endpoint: "https://metadata.example.test/file", limit: 2, target: typedNil},
			{name: "nonpointer target", ctx: context.Background(), endpoint: "https://metadata.example.test/file", limit: 2, target: map[string]any{}},
			{name: "zero limit", ctx: context.Background(), endpoint: "https://metadata.example.test/file", target: &map[string]any{}},
			{name: "overflowing limit", ctx: context.Background(), endpoint: "https://metadata.example.test/file", limit: math.MaxInt64, target: &map[string]any{}},
			{name: "invalid endpoint", ctx: context.Background(), endpoint: "/synthetic/private/path", limit: 2, target: &map[string]any{}},
		}
		for _, test := range tests {
			t.Run(test.name, func(t *testing.T) {
				before := calls
				resolutionErr := hub.getJSON(test.ctx, test.endpoint, test.limit, test.target)
				assertModelResolutionError(t, resolutionErr, FailureInvalidResponse, 0, 0)
				if calls != before {
					t.Errorf("transport calls = %d, want %d", calls, before)
				}
				assertModelResolutionErrorOmits(t, resolutionErr, test.endpoint)
			})
		}
	})

	t.Run("close failure is fixed", func(t *testing.T) {
		closed := false
		body := &modelReadCloser{
			Reader:   strings.NewReader(`{"ok":true}`),
			closeErr: errors.New("synthetic sensitive close failure"),
			closed:   &closed,
		}
		client := &http.Client{Transport: modelRoundTripFunc(func(*http.Request) (*http.Response, error) {
			return &http.Response{StatusCode: http.StatusOK, Header: make(http.Header), Body: body}, nil
		})}
		resolutionErr := (&hubHTTP{client: client}).getJSON(
			context.Background(),
			"https://metadata.example.test/file",
			64,
			&map[string]any{},
		)
		assertModelResolutionError(t, resolutionErr, FailureInvalidResponse, 0, 0)
		if !closed {
			t.Error("response body was not closed")
		}
		assertModelResolutionErrorOmits(t, resolutionErr, "synthetic sensitive close failure")
	})
}

func TestHTTPRangeRequiresExactPartialResponse(t *testing.T) {
	const endpoint = "https://metadata.example.test/file"

	t.Run("exact partial response", func(t *testing.T) {
		calls := 0
		client := &http.Client{Transport: modelRoundTripFunc(func(request *http.Request) (*http.Response, error) {
			calls++
			if got := request.Header.Get("Range"); got != "bytes=2-5" {
				t.Errorf("Range = %q, want bytes=2-5", got)
			}
			if got := request.Header.Get("Accept-Encoding"); got != "identity" {
				t.Errorf("Accept-Encoding = %q, want identity", got)
			}
			return modelHTTPResponse(http.StatusPartialContent, "cdef", http.Header{
				"Content-Range": []string{"bytes 2-5/10"},
			}), nil
		})}
		payload, resolutionErr := (&hubHTTP{client: client}).getRange(context.Background(), endpoint, 2, 5, 10)
		if resolutionErr != nil || string(payload) != "cdef" {
			t.Fatalf("getRange() = %q, %v; want cdef, nil", payload, resolutionErr)
		}
		if calls != 1 {
			t.Errorf("transport calls = %d, want 1", calls)
		}
	})

	t.Run("requested range exceeds cap", func(t *testing.T) {
		calls := 0
		client := &http.Client{Transport: modelRoundTripFunc(func(*http.Request) (*http.Response, error) {
			calls++
			return modelHTTPResponse(http.StatusPartialContent, "", nil), nil
		})}
		end := uint64(maxGGUFMetadataBytes)
		_, resolutionErr := (&hubHTTP{client: client}).getRange(context.Background(), endpoint, 0, end, end+1)
		assertModelResolutionError(t, resolutionErr, FailureMetadataTooLarge, 0, 0)
		if calls != 0 {
			t.Errorf("transport calls = %d, want zero", calls)
		}
	})

	t.Run("invalid range arguments", func(t *testing.T) {
		calls := 0
		client := &http.Client{Transport: modelRoundTripFunc(func(*http.Request) (*http.Response, error) {
			calls++
			return modelHTTPResponse(http.StatusPartialContent, "", nil), nil
		})}
		tests := []struct {
			name              string
			start, end, total uint64
		}{
			{name: "zero total", start: 0, end: 0, total: 0},
			{name: "start after end", start: 4, end: 3, total: 10},
			{name: "end equals total", start: 0, end: 10, total: 10},
		}
		for _, test := range tests {
			t.Run(test.name, func(t *testing.T) {
				_, resolutionErr := (&hubHTTP{client: client}).getRange(
					context.Background(), endpoint, test.start, test.end, test.total,
				)
				assertModelResolutionError(t, resolutionErr, FailureInvalidResponse, 0, 0)
			})
		}
		if calls != 0 {
			t.Errorf("transport calls = %d, want zero", calls)
		}
	})

	for _, test := range []struct {
		name         string
		status       int
		contentRange string
		body         string
		wantCode     FailureCode
		wantStatus   int
	}{
		{name: "missing Content-Range", status: http.StatusPartialContent, body: "cdef", wantCode: FailureInvalidResponse},
		{name: "wildcard range", status: http.StatusPartialContent, contentRange: "bytes */10", body: "cdef", wantCode: FailureInvalidResponse},
		{name: "wildcard total", status: http.StatusPartialContent, contentRange: "bytes 2-5/*", body: "cdef", wantCode: FailureInvalidResponse},
		{name: "malformed separator", status: http.StatusPartialContent, contentRange: "bytes 2 -5/10", body: "cdef", wantCode: FailureInvalidResponse},
		{name: "loose unit", status: http.StatusPartialContent, contentRange: "Bytes 2-5/10", body: "cdef", wantCode: FailureInvalidResponse},
		{name: "trailing whitespace", status: http.StatusPartialContent, contentRange: "bytes 2-5/10 ", body: "cdef", wantCode: FailureInvalidResponse},
		{name: "mismatched start", status: http.StatusPartialContent, contentRange: "bytes 1-5/10", body: "cdef", wantCode: FailureInvalidResponse},
		{name: "mismatched end", status: http.StatusPartialContent, contentRange: "bytes 2-6/10", body: "cdef", wantCode: FailureInvalidResponse},
		{name: "mismatched total", status: http.StatusPartialContent, contentRange: "bytes 2-5/11", body: "cdef", wantCode: FailureInvalidResponse},
		{name: "start after end", status: http.StatusPartialContent, contentRange: "bytes 6-5/10", body: "cdef", wantCode: FailureInvalidResponse},
		{name: "end outside total", status: http.StatusPartialContent, contentRange: "bytes 2-10/10", body: "cdef", wantCode: FailureInvalidResponse},
		{name: "zero response total", status: http.StatusPartialContent, contentRange: "bytes 2-5/0", body: "cdef", wantCode: FailureInvalidResponse},
		{name: "truncated body", status: http.StatusPartialContent, contentRange: "bytes 2-5/10", body: "cde", wantCode: FailureInvalidResponse},
		{name: "overlong body", status: http.StatusPartialContent, contentRange: "bytes 2-5/10", body: "cdefg", wantCode: FailureInvalidResponse},
		{name: "range not satisfiable", status: http.StatusRequestedRangeNotSatisfiable, body: "synthetic body", wantCode: FailureRequestFailed, wantStatus: http.StatusRequestedRangeNotSatisfiable},
	} {
		t.Run(test.name, func(t *testing.T) {
			header := make(http.Header)
			if test.contentRange != "" {
				header.Set("Content-Range", test.contentRange)
			}
			calls := 0
			client := &http.Client{Transport: modelRoundTripFunc(func(request *http.Request) (*http.Response, error) {
				calls++
				if request.Header.Get("Range") != "bytes=2-5" || request.Header.Get("Accept-Encoding") != "identity" {
					t.Errorf("range request headers = %q, %q", request.Header.Get("Range"), request.Header.Get("Accept-Encoding"))
				}
				return modelHTTPResponse(test.status, test.body, header), nil
			})}
			_, resolutionErr := (&hubHTTP{client: client}).getRange(context.Background(), endpoint, 2, 5, 10)
			assertModelResolutionError(t, resolutionErr, test.wantCode, test.wantStatus, 0)
			if calls != 1 {
				t.Errorf("transport calls = %d, want 1", calls)
			}
			assertModelResolutionErrorOmits(t, resolutionErr, test.contentRange, test.body)
		})
	}
}

func TestHTTPRangeRejectsEncodingAndIgnoredRange(t *testing.T) {
	const endpoint = "https://metadata.example.test/file"
	tests := []struct {
		name            string
		status          int
		contentEncoding string
		uncompressed    bool
	}{
		{name: "gzip encoding", status: http.StatusPartialContent, contentEncoding: "gzip"},
		{name: "mixed identity and gzip", status: http.StatusPartialContent, contentEncoding: "identity, gzip"},
		{name: "transport decoded response", status: http.StatusPartialContent, uncompressed: true},
		{name: "server ignores Range", status: http.StatusOK},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			calls := 0
			client := &http.Client{Transport: modelRoundTripFunc(func(request *http.Request) (*http.Response, error) {
				calls++
				if got := request.Header.Get("Range"); got != "bytes=0-3" {
					t.Errorf("Range = %q, want bytes=0-3", got)
				}
				if got := request.Header.Get("Accept-Encoding"); got != "identity" {
					t.Errorf("Accept-Encoding = %q, want identity", got)
				}
				header := http.Header{"Content-Range": []string{"bytes 0-3/8"}}
				if test.contentEncoding != "" {
					header.Set("Content-Encoding", test.contentEncoding)
				}
				response := modelHTTPResponse(test.status, "abcd", header)
				response.Uncompressed = test.uncompressed
				return response, nil
			})}
			_, resolutionErr := (&hubHTTP{client: client}).getRange(context.Background(), endpoint, 0, 3, 8)
			assertModelResolutionError(t, resolutionErr, FailureInvalidResponse, 0, 0)
			if calls != 1 {
				t.Errorf("transport calls = %d, want 1", calls)
			}
			assertModelResolutionErrorOmits(t, resolutionErr, test.contentEncoding, endpoint)
		})
	}
}

func TestHTTPMapsStatusAndRetryAfterWithoutBodyLeak(t *testing.T) {
	const (
		endpoint = "https://metadata.example.test/synthetic/repository/file"
		token    = "synthetic-status-token"
		body     = "synthetic sensitive response body"
	)

	t.Run("stable status mapping", func(t *testing.T) {
		tests := []struct {
			name     string
			status   int
			wantCode FailureCode
		}{
			{name: "unauthorized", status: http.StatusUnauthorized, wantCode: FailureAuthentication},
			{name: "forbidden", status: http.StatusForbidden, wantCode: FailureAuthentication},
			{name: "not found", status: http.StatusNotFound, wantCode: FailureNotFound},
			{name: "request timeout", status: http.StatusRequestTimeout, wantCode: FailureTimeout},
			{name: "gateway timeout", status: http.StatusGatewayTimeout, wantCode: FailureTimeout},
			{name: "bad request", status: http.StatusBadRequest, wantCode: FailureRequestFailed},
			{name: "other 4xx", status: http.StatusTeapot, wantCode: FailureRequestFailed},
			{name: "redirect", status: http.StatusTemporaryRedirect, wantCode: FailureRequestFailed},
			{name: "internal error", status: http.StatusInternalServerError, wantCode: FailureUnavailable},
			{name: "service unavailable", status: http.StatusServiceUnavailable, wantCode: FailureUnavailable},
			{name: "upper 5xx", status: 599, wantCode: FailureUnavailable},
		}
		for _, test := range tests {
			t.Run(test.name, func(t *testing.T) {
				calls := 0
				closed := false
				responseBody := &modelReadCloser{Reader: strings.NewReader(body), closed: &closed}
				client := &http.Client{Transport: modelRoundTripFunc(func(*http.Request) (*http.Response, error) {
					calls++
					return &http.Response{
						StatusCode: test.status,
						Header:     http.Header{"X-Synthetic-Detail": []string{"synthetic sensitive header"}},
						Body:       responseBody,
					}, nil
				})}
				nowCalls := 0
				hub := &hubHTTP{client: client, token: token, now: func() time.Time {
					nowCalls++
					return time.Date(2026, time.July, 14, 12, 0, 0, 0, time.UTC)
				}}
				payload, resolutionErr := hub.getBytes(context.Background(), endpoint, 64)
				assertModelResolutionError(t, resolutionErr, test.wantCode, test.status, 0)
				if payload != nil {
					t.Errorf("getBytes() payload = %q, want nil", payload)
				}
				if calls != 1 || nowCalls != 0 || !closed {
					t.Errorf("calls = %d, clock calls = %d, closed = %v; want 1, 0, true", calls, nowCalls, closed)
				}
				assertModelResolutionErrorOmits(t, resolutionErr, token, endpoint, "synthetic/repository/file", body, "synthetic sensitive header")
			})
		}
	})

	t.Run("getBytes rejects non-200 success", func(t *testing.T) {
		for _, status := range []int{http.StatusPartialContent, http.StatusNoContent} {
			t.Run(http.StatusText(status), func(t *testing.T) {
				calls := 0
				closed := false
				responseBody := &modelReadCloser{Reader: strings.NewReader("synthetic successful body"), closed: &closed}
				client := &http.Client{Transport: modelRoundTripFunc(func(*http.Request) (*http.Response, error) {
					calls++
					return &http.Response{
						StatusCode: status,
						Header:     http.Header{"X-Synthetic-Detail": []string{"synthetic successful header"}},
						Body:       responseBody,
					}, nil
				})}
				payload, resolutionErr := (&hubHTTP{client: client}).getBytes(
					context.Background(), endpoint, 64,
				)
				assertModelResolutionError(t, resolutionErr, FailureInvalidResponse, 0, 0)
				if payload != nil {
					t.Errorf("getBytes() payload = %q, want nil", payload)
				}
				if calls != 1 || !closed {
					t.Errorf("transport calls = %d, closed = %v; want 1, true", calls, closed)
				}
				assertModelResolutionErrorOmits(t, resolutionErr, "synthetic successful body", "synthetic successful header")
			})
		}
	})

	t.Run("validated Retry-After", func(t *testing.T) {
		now := time.Date(2026, time.July, 14, 12, 0, 0, 0, time.UTC)
		tests := []struct {
			name           string
			retryAfter     string
			wantSeconds    int64
			wantClockCalls int
		}{
			{name: "delta seconds", retryAfter: "17", wantSeconds: 17},
			{name: "HTTP date", retryAfter: now.Add(45 * time.Second).Format(http.TimeFormat), wantSeconds: 45, wantClockCalls: 1},
			{name: "zero delta", retryAfter: "0"},
			{name: "negative delta", retryAfter: "-1"},
			{name: "overflowing delta", retryAfter: "999999999999999999999999999999"},
			{name: "past HTTP date", retryAfter: now.Add(-time.Second).Format(http.TimeFormat), wantClockCalls: 1},
			{name: "invalid", retryAfter: "synthetic-invalid-retry"},
		}
		for _, test := range tests {
			t.Run(test.name, func(t *testing.T) {
				calls := 0
				nowCalls := 0
				client := &http.Client{Transport: modelRoundTripFunc(func(*http.Request) (*http.Response, error) {
					calls++
					return modelHTTPResponse(http.StatusTooManyRequests, body, http.Header{
						"Retry-After": []string{test.retryAfter},
					}), nil
				})}
				hub := &hubHTTP{client: client, token: token, now: func() time.Time {
					nowCalls++
					return now
				}}
				_, resolutionErr := hub.getBytes(context.Background(), endpoint, 64)
				assertModelResolutionError(t, resolutionErr, FailureRateLimited, http.StatusTooManyRequests, test.wantSeconds)
				if calls != 1 || nowCalls != test.wantClockCalls {
					t.Errorf("calls = %d, clock calls = %d; want 1, %d", calls, nowCalls, test.wantClockCalls)
				}
				assertModelResolutionErrorOmits(t, resolutionErr, token, endpoint, body)
			})
		}
	})
}

func TestHTTPClassifiesCancellationAndTimeoutSafely(t *testing.T) {
	const (
		endpoint       = "https://metadata.example.test/synthetic/repository/private-file"
		token          = "synthetic-context-token"
		transportText  = "synthetic sensitive transport failure"
		responseDetail = "synthetic sensitive response read failure"
	)

	t.Run("request errors", func(t *testing.T) {
		tests := []struct {
			name     string
			context  func() (context.Context, context.CancelFunc)
			request  error
			wantCode FailureCode
		}{
			{
				name: "canceled context",
				context: func() (context.Context, context.CancelFunc) {
					ctx, cancel := context.WithCancel(context.Background())
					cancel()
					return ctx, func() {}
				},
				request:  errors.New(transportText),
				wantCode: FailureRequestFailed,
			},
			{
				name: "expired deadline",
				context: func() (context.Context, context.CancelFunc) {
					return context.WithDeadline(context.Background(), time.Now().Add(-time.Second))
				},
				request:  errors.New(transportText),
				wantCode: FailureTimeout,
			},
			{
				name:     "transport timeout",
				context:  modelBackgroundContext,
				request:  modelTimeoutError(transportText),
				wantCode: FailureTimeout,
			},
			{
				name:     "other transport failure",
				context:  modelBackgroundContext,
				request:  errors.New(transportText),
				wantCode: FailureRequestFailed,
			},
		}
		for _, test := range tests {
			t.Run(test.name, func(t *testing.T) {
				ctx, cancel := test.context()
				defer cancel()
				client := &http.Client{Transport: modelRoundTripFunc(func(*http.Request) (*http.Response, error) {
					return nil, test.request
				})}
				_, resolutionErr := (&hubHTTP{client: client, token: token}).getBytes(ctx, endpoint, 64)
				assertModelResolutionError(t, resolutionErr, test.wantCode, 0, 0)
				assertModelResolutionErrorOmits(t, resolutionErr, token, endpoint, "synthetic/repository/private-file", transportText)
			})
		}
	})

	t.Run("body read errors", func(t *testing.T) {
		tests := []struct {
			name     string
			context  func() (context.Context, context.CancelFunc)
			readErr  error
			wantCode FailureCode
		}{
			{name: "deadline error", context: modelBackgroundContext, readErr: context.DeadlineExceeded, wantCode: FailureTimeout},
			{name: "body timeout", context: modelBackgroundContext, readErr: modelTimeoutError(responseDetail), wantCode: FailureTimeout},
			{name: "body canceled", context: modelBackgroundContext, readErr: context.Canceled, wantCode: FailureRequestFailed},
			{name: "other body failure", context: modelBackgroundContext, readErr: errors.New(responseDetail), wantCode: FailureInvalidResponse},
		}
		for _, test := range tests {
			t.Run(test.name, func(t *testing.T) {
				ctx, cancel := test.context()
				defer cancel()
				closed := false
				body := &modelReadCloser{Reader: modelErrorReader{err: test.readErr}, closed: &closed}
				client := &http.Client{Transport: modelRoundTripFunc(func(*http.Request) (*http.Response, error) {
					return &http.Response{StatusCode: http.StatusOK, Header: make(http.Header), Body: body}, nil
				})}
				_, resolutionErr := (&hubHTTP{client: client, token: token}).getBytes(ctx, endpoint, 64)
				assertModelResolutionError(t, resolutionErr, test.wantCode, 0, 0)
				if !closed {
					t.Error("response body was not closed")
				}
				assertModelResolutionErrorOmits(t, resolutionErr, token, endpoint, "synthetic/repository/private-file", responseDetail)
			})
		}
	})
}

type modelRoundTripFunc func(*http.Request) (*http.Response, error)

func (function modelRoundTripFunc) RoundTrip(request *http.Request) (*http.Response, error) {
	return function(request)
}

type modelRoutingTransport struct {
	roundTrip modelRoundTripFunc
}

func (transport *modelRoutingTransport) RoundTrip(request *http.Request) (*http.Response, error) {
	return transport.roundTrip(request)
}

type modelReadCloser struct {
	io.Reader
	closeErr error
	closed   *bool
}

func (body *modelReadCloser) Close() error {
	if body.closed != nil {
		*body.closed = true
	}
	return body.closeErr
}

type modelErrorReader struct {
	err error
}

func (reader modelErrorReader) Read([]byte) (int, error) {
	return 0, reader.err
}

type modelTimeoutError string

func (err modelTimeoutError) Error() string { return string(err) }
func (modelTimeoutError) Timeout() bool     { return true }
func (modelTimeoutError) Temporary() bool   { return true }

func modelBackgroundContext() (context.Context, context.CancelFunc) {
	return context.Background(), func() {}
}

func modelHubWithBody(body string) *hubHTTP {
	return &hubHTTP{client: &http.Client{Transport: modelRoundTripFunc(func(*http.Request) (*http.Response, error) {
		return modelHTTPResponse(http.StatusOK, body, nil), nil
	})}}
}

func modelHTTPResponse(status int, body string, header http.Header) *http.Response {
	if header == nil {
		header = make(http.Header)
	}
	return &http.Response{
		StatusCode: status,
		Header:     header,
		Body:       io.NopCloser(strings.NewReader(body)),
	}
}

func assertModelResolutionError(
	t *testing.T,
	resolutionErr *ResolutionError,
	wantCode FailureCode,
	wantStatus int,
	wantRetryAfter int64,
) {
	t.Helper()
	if resolutionErr == nil {
		t.Fatalf("resolution error = nil, want code %q", wantCode)
	}
	if resolutionErr.Code != wantCode || resolutionErr.HTTPStatus != wantStatus || resolutionErr.RetryAfterSeconds != wantRetryAfter {
		t.Fatalf(
			"resolution error = %#v, want code %q, status %d, retry %d",
			resolutionErr,
			wantCode,
			wantStatus,
			wantRetryAfter,
		)
	}
	if err := resolutionErr.Validate(); err != nil {
		t.Errorf("ResolutionError.Validate() error = %v, want nil", err)
	}
}

func assertModelResolutionErrorOmits(t *testing.T, resolutionErr *ResolutionError, values ...string) {
	t.Helper()
	if resolutionErr == nil {
		t.Fatal("resolution error = nil, want fixed error")
	}
	encoded, marshalErr := json.Marshal(resolutionErr)
	if marshalErr != nil {
		t.Fatalf("json.Marshal(ResolutionError) error = %v", marshalErr)
	}
	output := resolutionErr.Error() + string(encoded)
	for _, value := range values {
		if value != "" && strings.Contains(output, value) {
			t.Errorf("resolution error exposed untrusted value %q in %q", value, output)
		}
	}
}
