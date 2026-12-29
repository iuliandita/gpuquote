package model

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"io"
	"math"
	"net"
	"net/http"
	"net/url"
	"reflect"
	"strconv"
	"strings"
	"time"
)

const (
	maxJSONBytes         int64 = 8 << 20
	maxMetadataFileBytes int64 = 2 << 20
	maxGGUFMetadataBytes int64 = 64 << 20
)

type hubHTTP struct {
	client        *http.Client
	token         string
	now           func() time.Time
	allowRedirect func(*url.URL) bool
}

func (h *hubHTTP) getJSON(ctx context.Context, endpoint string, limit int64, target any) *ResolutionError {
	if !validJSONTarget(target) {
		return newHubResolutionError(FailureInvalidResponse, 0, 0)
	}
	payload, resolutionErr := h.getBytes(ctx, endpoint, limit)
	if resolutionErr != nil {
		return resolutionErr
	}

	targetValue := reflect.ValueOf(target)
	temporary := reflect.New(targetValue.Elem().Type())
	decoder := json.NewDecoder(bytes.NewReader(payload))
	decoder.UseNumber()
	if err := decoder.Decode(temporary.Interface()); err != nil {
		return newHubResolutionError(FailureInvalidResponse, 0, 0)
	}
	var trailing json.RawMessage
	if err := decoder.Decode(&trailing); err != io.EOF {
		return newHubResolutionError(FailureInvalidResponse, 0, 0)
	}
	targetValue.Elem().Set(temporary.Elem())
	return nil
}

func (h *hubHTTP) getBytes(ctx context.Context, endpoint string, limit int64) ([]byte, *ResolutionError) {
	if limit <= 0 || limit == math.MaxInt64 {
		return nil, newHubResolutionError(FailureInvalidResponse, 0, 0)
	}
	response, resolutionErr := h.doGET(ctx, endpoint, nil)
	if resolutionErr != nil {
		return nil, resolutionErr
	}
	if response.StatusCode != http.StatusOK {
		closeHubResponse(response)
		if response.StatusCode >= http.StatusOK && response.StatusCode < http.StatusMultipleChoices {
			return nil, newHubResolutionError(FailureInvalidResponse, 0, 0)
		}
		return nil, h.errorForStatus(response)
	}

	payload, readErr, closeErr := readAndCloseHubBody(response, limit+1)
	if readErr != nil {
		return nil, newHubResolutionError(h.failureForError(ctx, readErr, FailureInvalidResponse), 0, 0)
	}
	if int64(len(payload)) > limit {
		return nil, newHubResolutionError(FailureMetadataTooLarge, 0, 0)
	}
	if closeErr != nil {
		return nil, newHubResolutionError(h.failureForError(ctx, closeErr, FailureInvalidResponse), 0, 0)
	}
	return payload, nil
}

func (h *hubHTTP) getRange(
	ctx context.Context,
	endpoint string,
	start uint64,
	end uint64,
	total uint64,
) ([]byte, *ResolutionError) {
	if total == 0 || start > end || end >= total {
		return nil, newHubResolutionError(FailureInvalidResponse, 0, 0)
	}
	expected := end - start + 1
	if expected > uint64(maxGGUFMetadataBytes) {
		return nil, newHubResolutionError(FailureMetadataTooLarge, 0, 0)
	}

	header := make(http.Header)
	header.Set("Range", "bytes="+strconv.FormatUint(start, 10)+"-"+strconv.FormatUint(end, 10))
	header.Set("Accept-Encoding", "identity")
	response, resolutionErr := h.doGET(ctx, endpoint, header)
	if resolutionErr != nil {
		return nil, resolutionErr
	}
	if response.StatusCode != http.StatusPartialContent {
		closeHubResponse(response)
		if response.StatusCode >= http.StatusOK && response.StatusCode < http.StatusMultipleChoices {
			return nil, newHubResolutionError(FailureInvalidResponse, 0, 0)
		}
		return nil, h.errorForStatus(response)
	}
	if response.Uncompressed || !hasOnlyIdentityEncoding(response.Header) || !matchesContentRange(response.Header, start, end, total) {
		closeHubResponse(response)
		return nil, newHubResolutionError(FailureInvalidResponse, 0, 0)
	}

	payload, readErr, closeErr := readAndCloseHubBody(response, int64(expected)+1)
	if readErr != nil {
		return nil, newHubResolutionError(h.failureForError(ctx, readErr, FailureInvalidResponse), 0, 0)
	}
	if uint64(len(payload)) != expected {
		return nil, newHubResolutionError(FailureInvalidResponse, 0, 0)
	}
	if closeErr != nil {
		return nil, newHubResolutionError(h.failureForError(ctx, closeErr, FailureInvalidResponse), 0, 0)
	}
	return payload, nil
}

func (h *hubHTTP) doGET(ctx context.Context, endpoint string, header http.Header) (*http.Response, *ResolutionError) {
	if ctx == nil || !validHubEndpoint(endpoint) {
		return nil, newHubResolutionError(FailureInvalidResponse, 0, 0)
	}
	request, err := http.NewRequestWithContext(ctx, http.MethodGet, endpoint, nil)
	if err != nil {
		return nil, newHubResolutionError(FailureInvalidResponse, 0, 0)
	}
	for name, values := range header {
		for _, value := range values {
			request.Header.Add(name, value)
		}
	}
	if h != nil && h.token != "" {
		request.Header.Set("Authorization", "Bearer "+h.token)
	}

	baseClient := http.DefaultClient
	if h != nil && h.client != nil {
		baseClient = h.client
	}
	clonedClient := *baseClient
	clonedClient.Jar = nil
	clonedClient.CheckRedirect = func(next *http.Request, previous []*http.Request) error {
		if h == nil || h.token != "" || h.allowRedirect == nil || len(previous) != 1 ||
			!validHubEndpoint(next.URL.String()) || !h.allowRedirect(next.URL) {
			return http.ErrUseLastResponse
		}
		next.Header.Del("Referer")
		return nil
	}
	response, err := clonedClient.Do(request)
	if err != nil {
		closeHubResponse(response)
		return nil, newHubResolutionError(h.failureForError(ctx, err, FailureRequestFailed), 0, 0)
	}
	if response == nil {
		return nil, newHubResolutionError(FailureRequestFailed, 0, 0)
	}
	return response, nil
}

func (h *hubHTTP) errorForStatus(response *http.Response) *ResolutionError {
	code := FailureRequestFailed
	switch {
	case response.StatusCode == http.StatusUnauthorized || response.StatusCode == http.StatusForbidden:
		code = FailureAuthentication
	case response.StatusCode == http.StatusNotFound:
		code = FailureNotFound
	case response.StatusCode == http.StatusRequestTimeout || response.StatusCode == http.StatusGatewayTimeout:
		code = FailureTimeout
	case response.StatusCode == http.StatusTooManyRequests:
		code = FailureRateLimited
	case response.StatusCode >= http.StatusInternalServerError && response.StatusCode <= 599:
		code = FailureUnavailable
	}
	retryAfter := int64(0)
	if code == FailureRateLimited {
		retryAfter = h.parseRetryAfter(response.Header)
	}
	return newHubResolutionError(code, response.StatusCode, retryAfter)
}

func (h *hubHTTP) failureForError(ctx context.Context, err error, fallback FailureCode) FailureCode {
	if errors.Is(err, context.DeadlineExceeded) || ctx != nil && errors.Is(ctx.Err(), context.DeadlineExceeded) {
		return FailureTimeout
	}
	if errors.Is(err, context.Canceled) || ctx != nil && errors.Is(ctx.Err(), context.Canceled) {
		return FailureRequestFailed
	}
	var netErr net.Error
	if errors.As(err, &netErr) && netErr.Timeout() {
		return FailureTimeout
	}
	return fallback
}

func (h *hubHTTP) parseRetryAfter(header http.Header) int64 {
	value := strings.TrimSpace(header.Get("Retry-After"))
	if value == "" {
		return 0
	}
	if decimalDigits(value) {
		seconds, err := strconv.ParseInt(value, 10, 64)
		if err != nil {
			return 0
		}
		return seconds
	}
	retryAt, err := http.ParseTime(value)
	if err != nil {
		return 0
	}
	now := time.Now
	if h != nil && h.now != nil {
		now = h.now
	}
	delay := retryAt.UTC().Sub(now().UTC())
	if delay <= 0 {
		return 0
	}
	seconds := int64(delay / time.Second)
	if delay%time.Second != 0 {
		seconds++
	}
	return seconds
}

func readAndCloseHubBody(response *http.Response, limit int64) ([]byte, error, error) {
	if response == nil || response.Body == nil {
		return nil, errors.New("missing response body"), nil
	}
	payload, readErr := io.ReadAll(io.LimitReader(response.Body, limit))
	closeErr := response.Body.Close()
	return payload, readErr, closeErr
}

func closeHubResponse(response *http.Response) {
	if response != nil && response.Body != nil {
		_ = response.Body.Close()
	}
}

func validHubEndpoint(endpoint string) bool {
	parsed, err := url.Parse(endpoint)
	return err == nil &&
		parsed.Scheme == "https" &&
		parsed.Hostname() != "" &&
		parsed.User == nil &&
		parsed.Opaque == "" &&
		parsed.Fragment == ""
}

func validJSONTarget(target any) bool {
	value := reflect.ValueOf(target)
	return value.IsValid() && value.Kind() == reflect.Pointer && !value.IsNil()
}

func hasOnlyIdentityEncoding(header http.Header) bool {
	for _, value := range header.Values("Content-Encoding") {
		for _, encoding := range strings.Split(value, ",") {
			if strings.TrimSpace(encoding) == "" || !strings.EqualFold(strings.TrimSpace(encoding), "identity") {
				return false
			}
		}
	}
	return true
}

func matchesContentRange(header http.Header, expectedStart, expectedEnd, expectedTotal uint64) bool {
	values := header.Values("Content-Range")
	if len(values) != 1 || !strings.HasPrefix(values[0], "bytes ") {
		return false
	}
	value := strings.TrimPrefix(values[0], "bytes ")
	rangeAndTotal := strings.Split(value, "/")
	if len(rangeAndTotal) != 2 {
		return false
	}
	startAndEnd := strings.Split(rangeAndTotal[0], "-")
	if len(startAndEnd) != 2 {
		return false
	}
	start, startOK := parseUint64Decimal(startAndEnd[0])
	end, endOK := parseUint64Decimal(startAndEnd[1])
	total, totalOK := parseUint64Decimal(rangeAndTotal[1])
	if !startOK || !endOK || !totalOK || total == 0 || start > end || end >= total {
		return false
	}
	return start == expectedStart && end == expectedEnd && total == expectedTotal
}

func parseUint64Decimal(value string) (uint64, bool) {
	if !decimalDigits(value) {
		return 0, false
	}
	parsed, err := strconv.ParseUint(value, 10, 64)
	return parsed, err == nil
}

func decimalDigits(value string) bool {
	if value == "" {
		return false
	}
	for index := range len(value) {
		if value[index] < '0' || value[index] > '9' {
			return false
		}
	}
	return true
}

func newHubResolutionError(code FailureCode, status int, retryAfter int64) *ResolutionError {
	resolutionErr := &ResolutionError{
		Code:              code,
		HTTPStatus:        status,
		RetryAfterSeconds: retryAfter,
	}
	if resolutionErr.Validate() != nil {
		return &ResolutionError{Code: FailureRequestFailed}
	}
	return resolutionErr
}
