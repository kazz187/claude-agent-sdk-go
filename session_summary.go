package claudeagent

// Incremental session-summary derivation for SessionStore adapters.
//
// FoldSessionSummary lets a store maintain a per-session SessionSummaryEntry
// sidecar incrementally inside Append so ListSessionsFromStore can fetch all
// metadata in a single ListSessionSummaries call instead of N per-session
// Load calls. Every derived field is append-incremental (set-once or
// last-wins) so adapters never need to re-read previously appended entries.
//
// Ported from claude-agent-sdk-python/_internal/session_summary.py.

import (
	"strings"
	"time"
)

// lastWinsSummaryFields maps JSONL entry keys to summary data keys for
// last-wins string fields.
var lastWinsSummaryFields = [][2]string{
	{"customTitle", "custom_title"},
	{"aiTitle", "ai_title"},
	{"lastPrompt", "last_prompt"},
	{"summary", "summary_hint"},
	{"gitBranch", "git_branch"},
}

// isoToEpochMs parses an ISO-8601 timestamp to Unix epoch milliseconds.
func isoToEpochMs(ts any) (int64, bool) {
	s, ok := ts.(string)
	if !ok || s == "" {
		return 0, false
	}
	for _, layout := range []string{time.RFC3339Nano, "2006-01-02T15:04:05.999999999", "2006-01-02T15:04:05"} {
		if t, err := time.Parse(layout, s); err == nil {
			return t.UnixMilli(), true
		}
	}
	return 0, false
}

// entryTextBlocks extracts text strings from a user entry's message content.
func entryTextBlocks(entry map[string]any) []string {
	message, ok := entry["message"].(map[string]any)
	if !ok {
		return nil
	}
	var texts []string
	switch content := message["content"].(type) {
	case string:
		texts = append(texts, content)
	case []any:
		for _, b := range content {
			block, ok := b.(map[string]any)
			if !ok {
				continue
			}
			if t, _ := block["type"].(string); t != "text" {
				continue
			}
			if text, ok := block["text"].(string); ok {
				texts = append(texts, text)
			}
		}
	}
	return texts
}

// truncatePrompt caps a prompt at firstPromptMaxChars characters (runes),
// appending an ellipsis when truncated.
func truncatePrompt(s string) string {
	runes := []rune(s)
	if len(runes) <= firstPromptMaxChars {
		return s
	}
	return strings.TrimRight(string(runes[:firstPromptMaxChars]), " \t\n\r\f\v") + "…"
}

// isSkippedFirstPrompt reports whether text is an auto-generated prompt that
// should not be used as a session's first prompt.
func isSkippedFirstPrompt(text string) bool {
	return skipPromptRE.MatchString(text) || skipIDEOpenRE.MatchString(text) || skipIDESelRE.MatchString(text)
}

// foldFirstPrompt replicates extractFirstPromptFromHead for a single parsed
// entry, mutating data in place.
func foldFirstPrompt(data map[string]any, entry map[string]any) {
	if locked, _ := data["first_prompt_locked"].(bool); locked {
		return
	}
	if t, _ := entry["type"].(string); t != "user" {
		return
	}
	if b, _ := entry["isMeta"].(bool); b {
		return
	}
	if b, _ := entry["isCompactSummary"].(bool); b {
		return
	}
	if message, ok := entry["message"].(map[string]any); ok {
		if content, ok := message["content"].([]any); ok {
			for _, b := range content {
				if block, ok := b.(map[string]any); ok {
					if t, _ := block["type"].(string); t == "tool_result" {
						return
					}
				}
			}
		}
	}

	for _, raw := range entryTextBlocks(entry) {
		result := strings.TrimSpace(strings.ReplaceAll(raw, "\n", " "))
		if result == "" {
			continue
		}
		if m := commandNameRE.FindStringSubmatch(result); m != nil {
			if fb, _ := data["command_fallback"].(string); fb == "" {
				data["command_fallback"] = m[1]
			}
			continue
		}
		if isSkippedFirstPrompt(result) {
			continue
		}
		data["first_prompt"] = truncatePrompt(result)
		data["first_prompt_locked"] = true
		return
	}
}

// FoldSessionSummary folds a batch of appended entries into the running
// summary for key. Stores call it from inside Append to keep a
// SessionSummaryEntry sidecar up to date without re-reading the transcript.
// prev is the previous summary for the same key, or nil for the first append.
//
// Do not call it for keys with a Subpath — subagent transcripts must not
// contribute to the main session's summary.
//
// Mtime is not touched by the fold (a new summary has Mtime 0): it is the
// sidecar's storage write time and must be stamped by the adapter after
// persisting, using the same clock as ListSessions.
func FoldSessionSummary(prev *SessionSummaryEntry, key SessionKey, entries []SessionStoreEntry) SessionSummaryEntry {
	var summary SessionSummaryEntry
	if prev != nil {
		summary = cloneSummary(*prev)
	} else {
		summary = SessionSummaryEntry{SessionID: key.SessionID, Mtime: 0, Data: map[string]any{}}
	}
	if summary.Data == nil {
		summary.Data = map[string]any{}
	}
	data := summary.Data

	for _, entry := range entries {
		if entry == nil {
			continue
		}
		if _, ok := data["is_sidechain"]; !ok {
			b, _ := entry["isSidechain"].(bool)
			data["is_sidechain"] = b
		}
		if _, ok := data["created_at"]; !ok {
			if ms, ok := isoToEpochMs(entry["timestamp"]); ok {
				data["created_at"] = ms
			}
		}
		if _, ok := data["cwd"]; !ok {
			if cwd, ok := entry["cwd"].(string); ok && cwd != "" {
				data["cwd"] = cwd
			}
		}

		foldFirstPrompt(data, entry)

		for _, f := range lastWinsSummaryFields {
			if v, ok := entry[f[0]].(string); ok {
				data[f[1]] = v
			}
		}

		if t, _ := entry["type"].(string); t == "tag" {
			if tag, ok := entry["tag"].(string); ok && tag != "" {
				data["tag"] = tag
			} else {
				delete(data, "tag")
			}
		}
	}
	return summary
}

func summaryString(data map[string]any, key string) string {
	s, _ := data[key].(string)
	return s
}

// summaryInt64 reads an integer stored in summary data, tolerating values
// that went through a JSON round-trip (float64).
func summaryInt64(data map[string]any, key string) (int64, bool) {
	switch v := data[key].(type) {
	case int64:
		return v, true
	case int:
		return int64(v), true
	case float64:
		return int64(v), true
	}
	return 0, false
}

// summaryEntryToSDKInfo converts a SessionSummaryEntry to SDKSessionInfo.
// Returns nil for sidechain sessions or sessions with no extractable summary.
func summaryEntryToSDKInfo(entry SessionSummaryEntry, projectPath string) *SDKSessionInfo {
	data := entry.Data
	if b, _ := data["is_sidechain"].(bool); b {
		return nil
	}

	var firstPrompt string
	if locked, _ := data["first_prompt_locked"].(bool); locked {
		firstPrompt = summaryString(data, "first_prompt")
	} else {
		firstPrompt = summaryString(data, "command_fallback")
	}
	customTitle := summaryString(data, "custom_title")
	if customTitle == "" {
		customTitle = summaryString(data, "ai_title")
	}
	summary := customTitle
	if summary == "" {
		summary = summaryString(data, "last_prompt")
	}
	if summary == "" {
		summary = summaryString(data, "summary_hint")
	}
	if summary == "" {
		summary = firstPrompt
	}
	if summary == "" {
		return nil
	}

	cwd := summaryString(data, "cwd")
	if cwd == "" {
		cwd = projectPath
	}
	info := &SDKSessionInfo{
		SessionID:    entry.SessionID,
		Summary:      summary,
		LastModified: entry.Mtime,
		CustomTitle:  customTitle,
		FirstPrompt:  firstPrompt,
		GitBranch:    summaryString(data, "git_branch"),
		Cwd:          cwd,
		Tag:          summaryString(data, "tag"),
	}
	if ms, ok := summaryInt64(data, "created_at"); ok {
		info.CreatedAt = &ms
	}
	return info
}
