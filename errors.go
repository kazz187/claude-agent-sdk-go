package claudeagent

import (
	"errors"
	"fmt"
	"strings"
)

// ClaudeSDKError is the base error type for all SDK errors.
type ClaudeSDKError struct {
	Message string
	Cause   error
}

func (e *ClaudeSDKError) Error() string {
	if e.Cause != nil {
		return fmt.Sprintf("%s: %v", e.Message, e.Cause)
	}
	return e.Message
}

func (e *ClaudeSDKError) Unwrap() error {
	return e.Cause
}

// CLIConnectionError indicates a connection error to the Claude CLI.
type CLIConnectionError struct {
	ClaudeSDKError
}

// NewCLIConnectionError creates a new CLIConnectionError.
func NewCLIConnectionError(message string, cause error) *CLIConnectionError {
	return &CLIConnectionError{
		ClaudeSDKError: ClaudeSDKError{
			Message: message,
			Cause:   cause,
		},
	}
}

// CLINotFoundError indicates the Claude CLI was not found.
// It embeds CLIConnectionError to match the Python SDK's inheritance hierarchy.
type CLINotFoundError struct {
	CLIConnectionError
}

// NewCLINotFoundError creates a new CLINotFoundError.
func NewCLINotFoundError(message string) *CLINotFoundError {
	return &CLINotFoundError{
		CLIConnectionError: CLIConnectionError{
			ClaudeSDKError: ClaudeSDKError{
				Message: message,
			},
		},
	}
}

// ProcessError indicates a process execution error.
type ProcessError struct {
	ClaudeSDKError
	ExitCode int
	Stderr   string
}

func (e *ProcessError) Error() string {
	msg := fmt.Sprintf("%s (exit code: %d)", e.Message, e.ExitCode)
	if e.Stderr != "" {
		msg = fmt.Sprintf("%s\nError output: %s", msg, e.Stderr)
	}
	return msg
}

// NewProcessError creates a new ProcessError.
func NewProcessError(message string, exitCode int, stderr string) *ProcessError {
	return &ProcessError{
		ClaudeSDKError: ClaudeSDKError{
			Message: message,
		},
		ExitCode: exitCode,
		Stderr:   stderr,
	}
}

// ResultError is returned when the CLI exits after reporting a terminal error
// result.
//
// The CLI ends a failed run by emitting a result message with is_error true
// (delivered to you as a *ResultMessage) and then exiting non-zero. This error
// replaces the bare "exit code 1" ProcessError for that case and carries the
// result's payload, so callers can branch on why the run failed without
// string matching:
//
//	var re *claudeagent.ResultError
//	if errors.As(err, &re) {
//	    if re.TerminalReason == "api_error" { retry() }
//	    if re.Subtype == "error_max_turns" { ... }
//	}
//
// errors.As(err, &processErr) with a *ProcessError target also matches a
// *ResultError, so existing ProcessError handling keeps working.
type ResultError struct {
	ProcessError
	// Subtype is the result subtype ("error_max_turns",
	// "error_during_execution", ... — or "success" when the agent loop
	// completed but the last turn was an API error).
	Subtype string
	// Errors are the error strings reported by the CLI (may be empty).
	Errors []string
	// Result is the result text, if any. For API failures this holds the
	// "API Error: ..." prose.
	Result string
	// APIErrorStatus is the HTTP status of the failing API call, if any.
	APIErrorStatus *int
	// TerminalReason says why the run ended (e.g. "api_error",
	// "max_turns"), if reported by the CLI.
	TerminalReason string
	// SessionID is the session the result belongs to, if reported.
	SessionID string
	// Data is the raw result message payload as emitted by the CLI.
	Data map[string]any
}

// As lets errors.As match a *ResultError against a **ProcessError target.
func (e *ResultError) As(target any) bool {
	if pe, ok := target.(**ProcessError); ok {
		*pe = &e.ProcessError
		return true
	}
	return false
}

// newResultError builds a ResultError from a result message payload.
func newResultError(data map[string]any, exitCode int) *ResultError {
	text := "Claude Code returned an error result: " + errorResultText(data)
	e := &ResultError{
		ProcessError: ProcessError{
			ClaudeSDKError: ClaudeSDKError{Message: text},
			ExitCode:       exitCode,
		},
		Data:   data,
		Errors: normalizeResultErrors(data["errors"]),
	}
	e.Subtype, _ = data["subtype"].(string)
	e.Result, _ = data["result"].(string)
	e.TerminalReason, _ = data["terminal_reason"].(string)
	e.SessionID, _ = data["session_id"].(string)
	if f, ok := data["api_error_status"].(float64); ok {
		n := int(f)
		e.APIErrorStatus = &n
	}
	return e
}

// normalizeResultErrors normalizes the errors field of a result frame to
// clean strings. The CLI emits a list of strings; a bare string is tolerated
// and non-string or blank entries are dropped.
func normalizeResultErrors(raw any) []string {
	var items []any
	switch v := raw.(type) {
	case string:
		items = []any{v}
	case []any:
		items = v
	case []string:
		for _, s := range v {
			items = append(items, s)
		}
	default:
		return nil
	}
	var out []string
	for _, item := range items {
		if s, ok := item.(string); ok {
			if s = strings.TrimSpace(s); s != "" {
				out = append(out, s)
			}
		}
	}
	return out
}

// errorResultText picks the most informative text from a result frame with
// is_error: errors[], then result, then a non-success subtype, then the HTTP
// status.
func errorResultText(message map[string]any) string {
	if errs := normalizeResultErrors(message["errors"]); len(errs) > 0 {
		return strings.Join(errs, "; ")
	}
	if result, ok := message["result"].(string); ok && strings.TrimSpace(result) != "" {
		return strings.TrimSpace(result)
	}
	if subtype, ok := message["subtype"].(string); ok && subtype != "" && subtype != "success" {
		return subtype
	}
	if status, ok := message["api_error_status"]; ok && status != nil {
		return fmt.Sprintf("API error (HTTP %v)", status)
	}
	return "unknown error"
}

// JSONDecodeError indicates a JSON decoding error.
type JSONDecodeError struct {
	ClaudeSDKError
	RawData string
}

// NewJSONDecodeError creates a new JSONDecodeError.
func NewJSONDecodeError(message string, cause error, rawData string) *JSONDecodeError {
	return &JSONDecodeError{
		ClaudeSDKError: ClaudeSDKError{
			Message: message,
			Cause:   cause,
		},
		RawData: rawData,
	}
}

// MessageParseError indicates a message parsing error.
type MessageParseError struct {
	ClaudeSDKError
	RawData any
}

// NewMessageParseError creates a new MessageParseError.
func NewMessageParseError(message string, rawData any) *MessageParseError {
	return &MessageParseError{
		ClaudeSDKError: ClaudeSDKError{
			Message: message,
		},
		RawData: rawData,
	}
}

// Common sentinel errors
var (
	ErrNotConnected     = errors.New("not connected")
	ErrAlreadyConnected = errors.New("already connected")
	ErrTransportClosed  = errors.New("transport closed")
)
