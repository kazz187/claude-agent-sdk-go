package claudeagent

// Portable session mutation functions.
//
// Rename/tag append typed metadata entries to the session's JSONL (matching
// the CLI pattern); delete removes the JSONL file and its subagent
// transcripts; fork creates a new session with UUID remapping. The *ViaStore
// variants do the same against a SessionStore.
//
// Ported from claude-agent-sdk-python/_internal/session_mutations.py.

import (
	"bytes"
	"context"
	"crypto/rand"
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"maps"
	"os"
	"path/filepath"
	"strings"
	"time"
	"unicode"

	"golang.org/x/text/unicode/norm"
)

// ErrSessionNotFound matches (via errors.Is) the error returned when a
// session cannot be found. Such errors also match fs.ErrNotExist.
var ErrSessionNotFound = errors.New("session not found")

type sessionNotFoundError struct{ msg string }

func (e *sessionNotFoundError) Error() string { return e.msg }

func (e *sessionNotFoundError) Is(target error) bool {
	return target == ErrSessionNotFound || target == fs.ErrNotExist
}

func errSessionNotFound(format string, args ...any) error {
	return &sessionNotFoundError{msg: fmt.Sprintf(format, args...)}
}

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

// customTitleEntry and tagEntry keep "type" first on the wire: session
// listing finds tag lines by their {"type":"tag" prefix.
type customTitleEntry struct {
	Type        string `json:"type"`
	CustomTitle string `json:"customTitle"`
	SessionID   string `json:"sessionId"`
	UUID        string `json:"uuid,omitempty"`
	Timestamp   string `json:"timestamp,omitempty"`
}

type tagEntry struct {
	Type      string `json:"type"`
	Tag       string `json:"tag"`
	SessionID string `json:"sessionId"`
	UUID      string `json:"uuid,omitempty"`
	Timestamp string `json:"timestamp,omitempty"`
}

// RenameSession renames a session by appending a custom-title entry.
// Repeated calls are safe — the most recent wins.
func RenameSession(sessionID, title, directory string) error {
	if validateUUID(sessionID) == "" {
		return fmt.Errorf("invalid session_id: %s", sessionID)
	}
	stripped := strings.TrimSpace(title)
	if stripped == "" {
		return errors.New("title must be non-empty")
	}

	data, err := jsonMarshalNoEscape(customTitleEntry{
		Type:        "custom-title",
		CustomTitle: stripped,
		SessionID:   sessionID,
	})
	if err != nil {
		return err
	}
	return appendToSession(sessionID, string(data)+"\n", directory)
}

// TagSession tags a session. Pass an empty string to clear the tag.
// Tags are Unicode-sanitized before storing.
func TagSession(sessionID, tag, directory string) error {
	if validateUUID(sessionID) == "" {
		return fmt.Errorf("invalid session_id: %s", sessionID)
	}
	finalTag, err := sanitizeTag(tag)
	if err != nil {
		return err
	}
	data, err := jsonMarshalNoEscape(tagEntry{
		Type:      "tag",
		Tag:       finalTag,
		SessionID: sessionID,
	})
	if err != nil {
		return err
	}
	return appendToSession(sessionID, string(data)+"\n", directory)
}

func sanitizeTag(tag string) (string, error) {
	if tag == "" {
		return "", nil
	}
	sanitized := strings.TrimSpace(sanitizeUnicode(tag))
	if sanitized == "" {
		return "", errors.New("tag must be non-empty (use empty string to clear)")
	}
	return sanitized, nil
}

// DeleteSession deletes a session by removing its JSONL file, along with the
// sibling {sessionID}/ directory that holds subagent transcripts (if it
// exists). This is a hard delete; for soft-delete semantics use
// TagSession(id, "__hidden") and filter on listing instead.
func DeleteSession(sessionID, directory string) error {
	if validateUUID(sessionID) == "" {
		return fmt.Errorf("invalid session_id: %s", sessionID)
	}
	path := findSessionFile(sessionID, directory)
	if path == "" {
		return errSessionNotFound("session %s not found", sessionID)
	}
	if err := os.Remove(path); err != nil {
		if errors.Is(err, fs.ErrNotExist) {
			return errSessionNotFound("session %s not found", sessionID)
		}
		return err
	}
	// Subagent transcripts live in a sibling {sessionID}/ dir; often absent.
	_ = os.RemoveAll(filepath.Join(filepath.Dir(path), sessionID))
	return nil
}

// ForkSession forks a session into a new branch with fresh UUIDs.
// If upToMessageID is non-empty, the transcript is sliced up to (and
// including) that message. If title is empty, one is derived from the source.
func ForkSession(sessionID, directory, upToMessageID, title string) (*ForkSessionResult, error) {
	if validateUUID(sessionID) == "" {
		return nil, fmt.Errorf("invalid session_id: %s", sessionID)
	}
	if upToMessageID != "" && validateUUID(upToMessageID) == "" {
		return nil, fmt.Errorf("invalid up_to_message_id: %s", upToMessageID)
	}

	filePath, projectDir := findSessionFileWithDir(sessionID, directory)
	if filePath == "" {
		return nil, errSessionNotFound("session %s not found", sessionID)
	}

	content, err := os.ReadFile(filePath)
	if err != nil {
		return nil, err
	}
	if len(content) == 0 {
		return nil, fmt.Errorf("session %s has no messages to fork", sessionID)
	}

	transcript, contentReplacements := parseForkTranscript(content, sessionID)

	deriveTitle := func() string {
		bufLen := len(content)
		head := string(content[:min(bufLen, liteReadBufSize)])
		tail := string(content[max(0, bufLen-liteReadBufSize):])
		for _, f := range []func() string{
			func() string { return extractLastJSONStringField(tail, "customTitle") },
			func() string { return extractLastJSONStringField(head, "customTitle") },
			func() string { return extractLastJSONStringField(tail, "aiTitle") },
			func() string { return extractLastJSONStringField(head, "aiTitle") },
			func() string { return extractFirstPromptFromHead(head) },
		} {
			if v := f(); v != "" {
				return v
			}
		}
		return ""
	}

	forkedSessionID, entries, err := buildForkEntries(transcript, contentReplacements, sessionID, upToMessageID, title, deriveTitle)
	if err != nil {
		return nil, err
	}

	var buf bytes.Buffer
	for _, e := range entries {
		line, err := marshalEntryTypeFirst(e)
		if err != nil {
			return nil, err
		}
		buf.Write(line)
		buf.WriteByte('\n')
	}

	forkPath := filepath.Join(projectDir, forkedSessionID+".jsonl")
	f, err := os.OpenFile(forkPath, os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0o600)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	if _, err := f.Write(buf.Bytes()); err != nil {
		return nil, err
	}

	return &ForkSessionResult{SessionID: forkedSessionID}, nil
}

// remapCompactMetadata points a compaction's lists of kept messages at the
// fork's UUIDs.
//
// On resume, the CLI puts the kept messages after their anchor (normally the
// summary). A fork cut at or before the anchor has no place for them, so its
// list is left unchanged: the CLI skips a list whose UUIDs it can't find.
func remapCompactMetadata(meta map[string]any, newUUIDs map[string]string, forkEnd string) map[string]any {
	var remap func(value any) any
	remap = func(value any) any {
		switch v := value.(type) {
		case []any:
			out := make([]any, len(v))
			for i, item := range v {
				out[i] = remap(item)
			}
			return out
		case string:
			if mapped, ok := newUUIDs[v]; ok {
				return mapped
			}
		}
		return value
	}

	remapped := maps.Clone(meta)
	for _, key := range []string{"preservedMessages", "preservedSegment"} {
		kept, ok := meta[key].(map[string]any)
		if !ok {
			continue
		}
		anchor, _ := kept["anchorUuid"].(string)
		if _, ok := newUUIDs[anchor]; !ok || anchor == forkEnd {
			continue
		}
		out := make(map[string]any, len(kept))
		for field, value := range kept {
			out[field] = remap(value)
		}
		remapped[key] = out
	}
	return remapped
}

// buildForkEntries is the core fork transform shared by the filesystem and
// SessionStore paths: it remaps UUIDs and returns the new session id and the
// entries to write. deriveTitle is invoked only when no explicit title is
// given.
func buildForkEntries(transcript []map[string]any, contentReplacements []any, sessionID, upToMessageID, title string, deriveTitle func() string) (string, []map[string]any, error) {
	// Filter out sidechains (subagent sessions with separate parentUuid
	// graphs). Keep isMeta entries — they're interleaved in the main chain.
	var filtered []map[string]any
	for _, e := range transcript {
		if b, _ := e["isSidechain"].(bool); !b {
			filtered = append(filtered, e)
		}
	}
	transcript = filtered

	if len(transcript) == 0 {
		return "", nil, fmt.Errorf("session %s has no messages to fork", sessionID)
	}

	if upToMessageID != "" {
		cutoff := -1
		for i, e := range transcript {
			if uid, _ := e["uuid"].(string); uid == upToMessageID {
				cutoff = i
				break
			}
		}
		if cutoff == -1 {
			return "", nil, fmt.Errorf("message %s not found in session %s", upToMessageID, sessionID)
		}
		transcript = transcript[:cutoff+1]
	}

	// Include progress entries in the mapping — needed for the parentUuid walk.
	uuidMapping := make(map[string]string, len(transcript))
	for _, e := range transcript {
		uid, _ := e["uuid"].(string)
		uuidMapping[uid] = newUUID()
	}

	// Filter out progress messages from written output.
	var writable []map[string]any
	for _, e := range transcript {
		if t, _ := e["type"].(string); t != "progress" {
			writable = append(writable, e)
		}
	}
	if len(writable) == 0 {
		return "", nil, fmt.Errorf("session %s has no messages to fork", sessionID)
	}

	byUUID := make(map[string]map[string]any, len(transcript))
	for _, e := range transcript {
		uid, _ := e["uuid"].(string)
		byUUID[uid] = e
	}

	forkedSessionID := newUUID()
	now := isoNow()

	entries := make([]map[string]any, 0, len(writable)+2)
	for i, original := range writable {
		originalUID, _ := original["uuid"].(string)

		// Resolve parentUuid, skipping progress ancestors
		var newParentUUID any
		parentID, _ := original["parentUuid"].(string)
		for parentID != "" {
			parent, ok := byUUID[parentID]
			if !ok {
				break
			}
			if pt, _ := parent["type"].(string); pt != "progress" {
				newParentUUID = uuidMapping[parentID]
				break
			}
			parentID, _ = parent["parentUuid"].(string)
		}

		// Only update the timestamp on the last message (leaf detection on resume).
		timestamp := now
		if i != len(writable)-1 {
			if ts, ok := original["timestamp"].(string); ok && ts != "" {
				timestamp = ts
			}
		}

		// Remap logicalParentUuid (compact-boundary backpointer).
		var newLogicalParent any
		if lp, ok := original["logicalParentUuid"].(string); ok && lp != "" {
			if mapped, ok := uuidMapping[lp]; ok {
				newLogicalParent = mapped
			}
		}

		forked := make(map[string]any, len(original)+4)
		for k, v := range original {
			forked[k] = v
		}
		forked["uuid"] = uuidMapping[originalUID]
		forked["parentUuid"] = newParentUUID
		forked["logicalParentUuid"] = newLogicalParent
		forked["sessionId"] = forkedSessionID
		forked["timestamp"] = timestamp
		forked["isSidechain"] = false
		forked["forkedFrom"] = map[string]any{
			"sessionId":   sessionID,
			"messageUuid": originalUID,
		}
		if meta, ok := original["compactMetadata"].(map[string]any); ok {
			forked["compactMetadata"] = remapCompactMetadata(meta, uuidMapping, upToMessageID)
		}
		for _, k := range []string{"teamName", "agentName", "slug", "sourceToolAssistantUUID"} {
			delete(forked, k)
		}
		entries = append(entries, forked)
	}

	if len(contentReplacements) > 0 {
		entries = append(entries, map[string]any{
			"type":         "content-replacement",
			"sessionId":    forkedSessionID,
			"replacements": contentReplacements,
			"uuid":         newUUID(),
			"timestamp":    now,
		})
	}

	// Derive title: explicit > original customTitle > original aiTitle >
	// first prompt, suffixed with " (fork)" when derived.
	forkTitle := strings.TrimSpace(title)
	if forkTitle == "" {
		base := deriveTitle()
		if base == "" {
			base = "Forked session"
		}
		forkTitle = base + " (fork)"
	}
	entries = append(entries, map[string]any{
		"type":        "custom-title",
		"sessionId":   forkedSessionID,
		"customTitle": forkTitle,
		"uuid":        newUUID(),
		"timestamp":   now,
	})

	return forkedSessionID, entries, nil
}

// ---------------------------------------------------------------------------
// SessionStore-backed mutations
// ---------------------------------------------------------------------------

// RenameSessionViaStore renames a session by appending a custom-title entry
// to a SessionStore. directory determines the project key (the current
// working directory when empty).
func RenameSessionViaStore(ctx context.Context, store SessionStore, sessionID, title, directory string) error {
	if validateUUID(sessionID) == "" {
		return fmt.Errorf("invalid session_id: %s", sessionID)
	}
	stripped := strings.TrimSpace(title)
	if stripped == "" {
		return errors.New("title must be non-empty")
	}
	key := SessionKey{ProjectKey: ProjectKeyForDirectory(directory), SessionID: sessionID}
	return store.Append(ctx, key, []SessionStoreEntry{{
		"type":        "custom-title",
		"customTitle": stripped,
		"sessionId":   sessionID,
		"uuid":        newUUID(),
		"timestamp":   isoNow(),
	}})
}

// TagSessionViaStore tags a session by appending a tag entry to a
// SessionStore. Pass an empty string to clear the tag.
func TagSessionViaStore(ctx context.Context, store SessionStore, sessionID, tag, directory string) error {
	if validateUUID(sessionID) == "" {
		return fmt.Errorf("invalid session_id: %s", sessionID)
	}
	finalTag, err := sanitizeTag(tag)
	if err != nil {
		return err
	}
	key := SessionKey{ProjectKey: ProjectKeyForDirectory(directory), SessionID: sessionID}
	return store.Append(ctx, key, []SessionStoreEntry{{
		"type":      "tag",
		"tag":       finalTag,
		"sessionId": sessionID,
		"uuid":      newUUID(),
		"timestamp": isoNow(),
	}})
}

// DeleteSessionViaStore deletes a session from a SessionStore. If the store
// does not implement SessionStoreDeleter, this is a no-op (appropriate for
// WORM/append-only backends). Whether subagent transcripts are also removed
// depends on the store's Delete semantics.
func DeleteSessionViaStore(ctx context.Context, store SessionStore, sessionID, directory string) error {
	if validateUUID(sessionID) == "" {
		return fmt.Errorf("invalid session_id: %s", sessionID)
	}
	deleter, ok := store.(SessionStoreDeleter)
	if !ok {
		return nil
	}
	err := deleter.Delete(ctx, SessionKey{ProjectKey: ProjectKeyForDirectory(directory), SessionID: sessionID})
	if errors.Is(err, ErrNotImplemented) {
		return nil
	}
	return err
}

// ForkSessionViaStore forks a session into a new branch with fresh UUIDs via
// a SessionStore: it loads the source, runs the fork transform, and appends
// the result under a new session id. A storage-layer copy is not sufficient,
// since the transform remaps every UUID.
func ForkSessionViaStore(ctx context.Context, store SessionStore, sessionID, directory, upToMessageID, title string) (*ForkSessionResult, error) {
	if validateUUID(sessionID) == "" {
		return nil, fmt.Errorf("invalid session_id: %s", sessionID)
	}
	if upToMessageID != "" && validateUUID(upToMessageID) == "" {
		return nil, fmt.Errorf("invalid up_to_message_id: %s", upToMessageID)
	}
	projectKey := ProjectKeyForDirectory(directory)
	loaded, err := store.Load(ctx, SessionKey{ProjectKey: projectKey, SessionID: sessionID})
	if err != nil {
		return nil, err
	}
	if len(loaded) == 0 {
		return nil, errSessionNotFound("session %s not found", sessionID)
	}

	var transcript []map[string]any
	var contentReplacements []any
	for _, entry := range loaded {
		entryType, _ := entry["type"].(string)
		if _, hasUUID := entry["uuid"].(string); forkTranscriptTypes[entryType] && hasUUID {
			transcript = append(transcript, entry)
		} else if entryType == "content-replacement" {
			if sid, _ := entry["sessionId"].(string); sid == sessionID {
				if reps, ok := entry["replacements"].([]any); ok {
					contentReplacements = append(contentReplacements, reps...)
				}
			}
		}
	}

	forkedSessionID, entries, err := buildForkEntries(transcript, contentReplacements, sessionID, upToMessageID, title,
		func() string { return deriveTitleFromEntries(loaded) })
	if err != nil {
		return nil, err
	}

	// Round-trip through JSON so the store receives plain JSON values, the
	// same shape it gets from the mirror path.
	out := make([]SessionStoreEntry, 0, len(entries))
	for _, e := range entries {
		raw, err := json.Marshal(e)
		if err != nil {
			return nil, err
		}
		var m SessionStoreEntry
		if err := json.Unmarshal(raw, &m); err != nil {
			return nil, err
		}
		out = append(out, m)
	}
	if err := store.Append(ctx, SessionKey{ProjectKey: projectKey, SessionID: forkedSessionID}, out); err != nil {
		return nil, err
	}
	return &ForkSessionResult{SessionID: forkedSessionID}, nil
}

// deriveTitleFromEntries mirrors the disk path's head/tail title scan over
// parsed entries: last customTitle, then last aiTitle, then the first prompt.
func deriveTitleFromEntries(raw []SessionStoreEntry) string {
	var custom, ai string
	for _, e := range raw {
		if ct, ok := e["customTitle"].(string); ok && ct != "" {
			custom = ct
		}
		if at, ok := e["aiTitle"].(string); ok && at != "" {
			ai = at
		}
	}
	if custom != "" {
		return custom
	}
	if ai != "" {
		return ai
	}
	return extractFirstPromptFromHead(entriesToJSONL(raw))
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

// newUUID generates a random UUIDv4 string.
func newUUID() string {
	b := make([]byte, 16)
	_, _ = rand.Read(b)
	b[6] = (b[6] & 0x0f) | 0x40 // version 4
	b[8] = (b[8] & 0x3f) | 0x80 // variant 10
	return fmt.Sprintf("%08x-%04x-%04x-%04x-%012x",
		b[0:4], b[4:6], b[6:8], b[8:10], b[10:16])
}

// isoNow returns the current UTC time as an ISO-8601 string with a Z suffix.
func isoNow() string {
	return time.Now().UTC().Format("2006-01-02T15:04:05.000Z")
}

// jsonMarshalNoEscape marshals v without HTML escaping (matching how the CLI
// writes transcripts).
func jsonMarshalNoEscape(v any) ([]byte, error) {
	var buf bytes.Buffer
	enc := json.NewEncoder(&buf)
	enc.SetEscapeHTML(false)
	if err := enc.Encode(v); err != nil {
		return nil, err
	}
	return bytes.TrimRight(buf.Bytes(), "\n"), nil
}

// marshalEntryTypeFirst marshals a transcript entry with its "type" key
// first, matching the byte shape the CLI writes. Session listing scans for
// lines that start with {"type":"tag".
func marshalEntryTypeFirst(e map[string]any) ([]byte, error) {
	t, ok := e["type"]
	if !ok {
		return jsonMarshalNoEscape(e)
	}
	rest := make(map[string]any, len(e))
	for k, v := range e {
		if k != "type" {
			rest[k] = v
		}
	}
	tb, err := jsonMarshalNoEscape(t)
	if err != nil {
		return nil, err
	}
	rb, err := jsonMarshalNoEscape(rest)
	if err != nil {
		return nil, err
	}
	var buf bytes.Buffer
	buf.WriteString(`{"type":`)
	buf.Write(tb)
	if len(rb) > 2 {
		buf.WriteByte(',')
		buf.Write(rb[1:])
	} else {
		buf.WriteByte('}')
	}
	return buf.Bytes(), nil
}

func findSessionFile(sessionID, directory string) string {
	p, _ := findSessionFileWithDir(sessionID, directory)
	return p
}

func findSessionFileWithDir(sessionID, directory string) (string, string) {
	fileName := sessionID + ".jsonl"

	tryDir := func(projectDir string) (string, string) {
		path := filepath.Join(projectDir, fileName)
		info, err := os.Stat(path)
		if err == nil && info.Size() > 0 {
			return path, projectDir
		}
		return "", ""
	}

	if directory != "" {
		canonical := canonicalizePath(directory)
		if projectDir := findProjectDir(canonical); projectDir != "" {
			if p, d := tryDir(projectDir); p != "" {
				return p, d
			}
		}
		for _, wt := range getWorktreePaths(canonical) {
			if wt == canonical {
				continue
			}
			if wtProjectDir := findProjectDir(wt); wtProjectDir != "" {
				if p, d := tryDir(wtProjectDir); p != "" {
					return p, d
				}
			}
		}
		return "", ""
	}

	projectsDir := getProjectsDir()
	entries, err := os.ReadDir(projectsDir)
	if err != nil {
		return "", ""
	}
	for _, e := range entries {
		if !e.IsDir() {
			continue
		}
		if p, d := tryDir(filepath.Join(projectsDir, e.Name())); p != "" {
			return p, d
		}
	}
	return "", ""
}

var forkTranscriptTypes = map[string]bool{
	"user": true, "assistant": true, "attachment": true, "system": true, "progress": true,
}

// parseForkTranscript parses JSONL content into transcript entries +
// content-replacement records.
func parseForkTranscript(content []byte, sessionID string) ([]map[string]any, []any) {
	var transcript []map[string]any
	var contentReplacements []any

	for _, line := range strings.Split(string(content), "\n") {
		line = strings.TrimSpace(line)
		if line == "" {
			continue
		}
		var entry map[string]any
		if err := json.Unmarshal([]byte(line), &entry); err != nil {
			continue
		}
		entryType, _ := entry["type"].(string)
		if forkTranscriptTypes[entryType] {
			if _, ok := entry["uuid"].(string); ok {
				transcript = append(transcript, entry)
			}
		} else if entryType == "content-replacement" {
			if sid, _ := entry["sessionId"].(string); sid == sessionID {
				if reps, ok := entry["replacements"].([]any); ok {
					contentReplacements = append(contentReplacements, reps...)
				}
			}
		}
	}
	return transcript, contentReplacements
}

// appendToSession appends data to an existing session file.
func appendToSession(sessionID, data, directory string) error {
	fileName := sessionID + ".jsonl"

	if directory != "" {
		canonical := canonicalizePath(directory)
		if projectDir := findProjectDir(canonical); projectDir != "" {
			if ok, err := tryAppend(filepath.Join(projectDir, fileName), data); ok {
				return nil
			} else if err != nil {
				return err
			}
		}
		for _, wt := range getWorktreePaths(canonical) {
			if wt == canonical {
				continue
			}
			if wtProjectDir := findProjectDir(wt); wtProjectDir != "" {
				if ok, err := tryAppend(filepath.Join(wtProjectDir, fileName), data); ok {
					return nil
				} else if err != nil {
					return err
				}
			}
		}
		return errSessionNotFound("session %s not found in project directory for %s", sessionID, directory)
	}

	projectsDir := getProjectsDir()
	entries, err := os.ReadDir(projectsDir)
	if err != nil {
		return errSessionNotFound("session %s not found (no projects directory): %v", sessionID, err)
	}
	for _, e := range entries {
		if !e.IsDir() {
			continue
		}
		if ok, err := tryAppend(filepath.Join(projectsDir, e.Name(), fileName), data); ok {
			return nil
		} else if err != nil {
			return err
		}
	}
	return errSessionNotFound("session %s not found in any project directory", sessionID)
}

// tryAppend tries to append to a path. Returns (ok, err):
//   - (true, nil) on successful write
//   - (false, nil) if the file does not exist or is 0-byte
//   - (false, err) on other I/O errors
func tryAppend(path, data string) (bool, error) {
	f, err := os.OpenFile(path, os.O_WRONLY|os.O_APPEND, 0)
	if err != nil {
		if errors.Is(err, fs.ErrNotExist) {
			return false, nil
		}
		return false, err
	}
	defer f.Close()

	stat, err := f.Stat()
	if err != nil {
		return false, err
	}
	if stat.Size() == 0 {
		return false, nil
	}
	if _, err := f.WriteString(data); err != nil {
		return false, err
	}
	return true, nil
}

// ---------------------------------------------------------------------------
// Unicode sanitization
// ---------------------------------------------------------------------------

// sanitizeUnicode strips dangerous Unicode characters (zero-width spaces,
// directional marks, private-use, unassigned) and applies NFKC normalization.
// Iterates until stable or 10 iterations.
func sanitizeUnicode(value string) string {
	current := value
	for range 10 {
		previous := current

		// Apply NFKC normalization to handle composed character sequences.
		current = norm.NFKC.String(current)

		// Strip Cf (format), Co (private use), Cn (unassigned) characters.
		var b strings.Builder
		b.Grow(len(current))
		for _, r := range current {
			if unicode.In(r, unicode.Cf, unicode.Co) {
				continue
			}
			if !unicode.IsPrint(r) && !unicode.IsSpace(r) {
				continue
			}
			// Explicit dangerous ranges
			if (r >= 0x200b && r <= 0x200f) ||
				(r >= 0x202a && r <= 0x202e) ||
				(r >= 0x2066 && r <= 0x2069) ||
				r == 0xfeff ||
				(r >= 0xe000 && r <= 0xf8ff) {
				continue
			}
			b.WriteRune(r)
		}
		current = b.String()

		if current == previous {
			break
		}
	}
	return current
}
