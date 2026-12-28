package claudeagent

// SessionStore-backed counterparts of the session listing/reading helpers,
// and ImportSessionToStore.
//
// Ported from claude-agent-sdk-python/_internal/sessions.py and
// _internal/session_import.py.

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"sync"
	"time"
)

// storeListLoadConcurrency bounds concurrent Load calls issued by
// ListSessionsFromStore.
const storeListLoadConcurrency = 16

// entriesToJSONL serializes store entries to a JSONL string, hoisting "type"
// to the front of each line so the store path matches the byte shape the
// disk path produces.
func entriesToJSONL(entries []SessionStoreEntry) string {
	var buf bytes.Buffer
	for _, e := range entries {
		line, err := marshalEntryTypeFirst(e)
		if err != nil {
			continue
		}
		buf.Write(line)
		buf.WriteByte('\n')
	}
	return buf.String()
}

// jsonlToLite builds the head/tail/size lite shape from an in-memory JSONL
// string, matching readSessionLite's byte semantics.
func jsonlToLite(jsonl string, mtime int64) *liteSessionFile {
	size := len(jsonl)
	head := jsonl[:min(size, liteReadBufSize)]
	tail := head
	if size > liteReadBufSize {
		tail = jsonl[size-liteReadBufSize:]
	}
	return &liteSessionFile{mtime: mtime, size: int64(size), head: head, tail: tail}
}

// mtimeFromJSONLTail returns the last entry's timestamp in epoch ms, or the
// current time when absent or unparseable.
func mtimeFromJSONLTail(jsonl string) int64 {
	trimmed := strings.TrimRight(jsonl, " \t\r\n")
	lastLine := trimmed[strings.LastIndex(trimmed, "\n")+1:]
	var obj map[string]any
	if err := json.Unmarshal([]byte(lastLine), &obj); err == nil {
		if ms, ok := isoToEpochMs(obj["timestamp"]); ok {
			return ms
		}
	}
	return time.Now().UnixMilli()
}

// filterTranscriptEntries keeps store-loaded entries of transcript message
// types that carry a uuid, so chain-building never sees metadata-only
// entries (custom-title, tag, agent_metadata, ...).
func filterTranscriptEntries(entries []SessionStoreEntry) []transcriptEntry {
	var result []transcriptEntry
	for _, e := range entries {
		t, _ := e["type"].(string)
		if _, ok := e["uuid"].(string); ok && transcriptEntryTypes[t] {
			result = append(result, transcriptEntry(e))
		}
	}
	return result
}

// loadStoreEntriesAsJSONL loads a session from a store and serializes it to
// JSONL. Returns "" if the session has no entries.
func loadStoreEntriesAsJSONL(ctx context.Context, store SessionStore, sessionID, directory string) (string, error) {
	key := SessionKey{ProjectKey: ProjectKeyForDirectory(directory), SessionID: sessionID}
	entries, err := store.Load(ctx, key)
	if err != nil {
		return "", err
	}
	if len(entries) == 0 {
		return "", nil
	}
	return entriesToJSONL(entries), nil
}

// deriveInfosViaLoad derives SDKSessionInfo for each listing entry via a
// per-session Load + lite-parse, with bounded concurrency. Adapter errors
// degrade that row to an empty summary; sidechain and no-summary sessions
// are dropped.
func deriveInfosViaLoad(ctx context.Context, store SessionStore, listing []SessionStoreListEntry, directory, projectPath string) []*SDKSessionInfo {
	type outcome struct {
		jsonl string
		err   error
	}
	settled := make([]outcome, len(listing))
	sem := make(chan struct{}, storeListLoadConcurrency)
	var wg sync.WaitGroup
	for i, e := range listing {
		wg.Go(func() {
			sem <- struct{}{}
			defer func() { <-sem }()
			defer func() {
				if r := recover(); r != nil {
					settled[i] = outcome{err: fmt.Errorf("panic: %v", r)}
				}
			}()
			jsonl, err := loadStoreEntriesAsJSONL(ctx, store, e.SessionID, directory)
			settled[i] = outcome{jsonl: jsonl, err: err}
		})
	}
	wg.Wait()

	var results []*SDKSessionInfo
	for i, entry := range listing {
		o := settled[i]
		if o.err != nil {
			results = append(results, &SDKSessionInfo{SessionID: entry.SessionID, LastModified: entry.Mtime})
			continue
		}
		if o.jsonl == "" {
			continue
		}
		parsed := parseSessionInfoFromLite(entry.SessionID, jsonlToLite(o.jsonl, entry.Mtime), projectPath)
		if parsed == nil {
			continue
		}
		parsed.LastModified = entry.Mtime
		results = append(results, parsed)
	}
	return results
}

// ListSessionsFromStore lists sessions from a SessionStore, sorted by
// LastModified descending. It is the store-backed counterpart of
// ListSessions; directory determines the project key (the current working
// directory when empty). limit == 0 means unlimited.
//
// If the store implements SessionStoreSummaryLister, this is one batch
// summary call plus one ListSessions call to gap-fill sessions whose
// sidecar is missing or stale — zero per-session Load calls when sidecars
// are complete and fresh. Otherwise it falls back to one Load per session
// (at most 16 concurrently). The store must implement SessionStoreLister,
// SessionStoreSummaryLister, or both. Worktrees are not consulted: the
// store operates on a single project key.
func ListSessionsFromStore(ctx context.Context, store SessionStore, directory string, limit, offset int) ([]*SDKSessionInfo, error) {
	if directory == "" {
		directory = "."
	}
	projectPath := canonicalizePath(directory)
	projectKey := sanitizePath(projectPath)
	lister, hasListSessions := store.(SessionStoreLister)

	if summaryLister, ok := store.(SessionStoreSummaryLister); ok {
		summaries, err := summaryLister.ListSessionSummaries(ctx, projectKey)
		switch {
		case errors.Is(err, ErrNotImplemented):
			// Fall through to the slow path.
		case err != nil:
			return nil, err
		default:
			return listSessionsFromSummaries(ctx, store, lister, hasListSessions, summaries, directory, projectPath, projectKey, limit, offset)
		}
	}

	if !hasListSessions {
		return nil, errors.New("SessionStore implements neither ListSessionSummaries nor ListSessions; cannot list sessions")
	}
	listing, err := lister.ListSessions(ctx, projectKey)
	if err != nil {
		return nil, err
	}
	listing = append([]SessionStoreListEntry(nil), listing...)
	results := deriveInfosViaLoad(ctx, store, listing, directory, projectPath)
	return applySortLimitOffset(results, limit, offset), nil
}

func listSessionsFromSummaries(ctx context.Context, store SessionStore, lister SessionStoreLister, hasListSessions bool, summaries []SessionSummaryEntry, directory, projectPath, projectKey string, limit, offset int) ([]*SDKSessionInfo, error) {
	type slot struct {
		mtime     int64
		sessionID string
		info      *SDKSessionInfo
	}

	var listing []SessionStoreListEntry
	knownMtimes := map[string]int64{}
	if hasListSessions {
		l, err := lister.ListSessions(ctx, projectKey)
		if errors.Is(err, ErrNotImplemented) {
			hasListSessions = false
		} else if err != nil {
			return nil, err
		}
		listing = l
		for _, e := range listing {
			knownMtimes[e.SessionID] = e.Mtime
		}
	}

	// Fresh summaries get their info up front; sessions listed but missing
	// a sidecar, or with a stale one, get a placeholder slot routed through
	// gap-fill. Summary-backed sidechain/empty sessions are dropped here so
	// they don't consume offset/limit positions.
	var slots []slot
	freshSummaryIDs := map[string]bool{}
	for _, s := range summaries {
		if hasListSessions {
			known, ok := knownMtimes[s.SessionID]
			if !ok {
				continue // no longer reported by ListSessions
			}
			if s.Mtime < known {
				continue // stale sidecar: re-fold from source
			}
		}
		freshSummaryIDs[s.SessionID] = true
		if info := summaryEntryToSDKInfo(s, projectPath); info != nil {
			slots = append(slots, slot{mtime: s.Mtime, info: info})
		}
	}
	if hasListSessions {
		for _, e := range listing {
			if !freshSummaryIDs[e.SessionID] {
				slots = append(slots, slot{mtime: e.Mtime, sessionID: e.SessionID})
			}
		}
	}

	// Paginate before per-session Load so gap-fill Load count is bounded by
	// page size.
	sort.SliceStable(slots, func(i, j int) bool { return slots[i].mtime > slots[j].mtime })
	page := slots
	if offset > 0 {
		if offset >= len(page) {
			page = nil
		} else {
			page = page[offset:]
		}
	}
	if limit > 0 && len(page) > limit {
		page = page[:limit]
	}

	var toFill []SessionStoreListEntry
	for _, sl := range page {
		if sl.info == nil {
			toFill = append(toFill, SessionStoreListEntry{SessionID: sl.sessionID, Mtime: sl.mtime})
		}
	}
	if len(toFill) > 0 {
		filled := deriveInfosViaLoad(ctx, store, toFill, directory, projectPath)
		bySID := make(map[string]*SDKSessionInfo, len(filled))
		for _, f := range filled {
			bySID[f.SessionID] = f
		}
		for i := range page {
			if page[i].info == nil {
				page[i].info = bySID[page[i].sessionID]
			}
		}
	}

	var out []*SDKSessionInfo
	for _, sl := range page {
		if sl.info != nil {
			out = append(out, sl.info)
		}
	}
	return out, nil
}

// GetSessionInfoFromStore reads metadata for a single session from a
// SessionStore. Returns nil if the session is not found, the sessionID is
// not a valid UUID, the session is a sidechain session, or it has no
// extractable summary.
func GetSessionInfoFromStore(ctx context.Context, store SessionStore, sessionID, directory string) (*SDKSessionInfo, error) {
	if validateUUID(sessionID) == "" {
		return nil, nil
	}
	jsonl, err := loadStoreEntriesAsJSONL(ctx, store, sessionID, directory)
	if err != nil || jsonl == "" {
		return nil, err
	}
	if directory == "" {
		directory = "."
	}
	lite := jsonlToLite(jsonl, mtimeFromJSONLTail(jsonl))
	return parseSessionInfoFromLite(sessionID, lite, canonicalizePath(directory)), nil
}

// GetSessionMessagesFromStore reads a session's conversation messages from
// a SessionStore, in chronological order. limit == 0 means unlimited.
func GetSessionMessagesFromStore(ctx context.Context, store SessionStore, sessionID, directory string, limit, offset int) ([]*SessionMessage, error) {
	if validateUUID(sessionID) == "" {
		return nil, nil
	}
	key := SessionKey{ProjectKey: ProjectKeyForDirectory(directory), SessionID: sessionID}
	entries, err := store.Load(ctx, key)
	if err != nil || len(entries) == 0 {
		return nil, err
	}
	return entriesToSessionMessages(filterTranscriptEntries(entries), limit, offset), nil
}

// ListSubagentsFromStore lists subagent IDs for a session from a
// SessionStore. The store must implement SessionStoreSubkeyLister.
func ListSubagentsFromStore(ctx context.Context, store SessionStore, sessionID, directory string) ([]string, error) {
	if validateUUID(sessionID) == "" {
		return nil, nil
	}
	lister, ok := store.(SessionStoreSubkeyLister)
	if !ok {
		return nil, errors.New("SessionStore does not implement ListSubkeys; cannot list subagents")
	}
	subkeys, err := lister.ListSubkeys(ctx, SessionListSubkeysKey{ProjectKey: ProjectKeyForDirectory(directory), SessionID: sessionID})
	if err != nil {
		return nil, err
	}
	seen := map[string]bool{}
	var ids []string
	for _, subpath := range subkeys {
		if !strings.HasPrefix(subpath, "subagents/") {
			continue
		}
		last := subpath[strings.LastIndex(subpath, "/")+1:]
		if agentID, ok := strings.CutPrefix(last, "agent-"); ok && !seen[agentID] {
			seen[agentID] = true
			ids = append(ids, agentID)
		}
	}
	return ids, nil
}

// GetSubagentMessagesFromStore reads a subagent's conversation messages from
// a SessionStore. Subagents may live at subagents/agent-<id> or nested under
// subagents/workflows/<runId>/agent-<id>; subkeys are scanned when the store
// implements SessionStoreSubkeyLister, otherwise the direct path is tried.
// ParentToolUseID / ParentAgentID come from the subagent's agent_metadata
// entry. limit == 0 means unlimited.
func GetSubagentMessagesFromStore(ctx context.Context, store SessionStore, sessionID, agentID, directory string, limit, offset int) ([]*SessionMessage, error) {
	if validateUUID(sessionID) == "" || agentID == "" {
		return nil, nil
	}
	projectKey := ProjectKeyForDirectory(directory)

	subpath := "subagents/agent-" + agentID
	if lister, ok := store.(SessionStoreSubkeyLister); ok {
		subkeys, err := lister.ListSubkeys(ctx, SessionListSubkeysKey{ProjectKey: projectKey, SessionID: sessionID})
		notImplemented := errors.Is(err, ErrNotImplemented)
		if err != nil && !notImplemented {
			return nil, err
		}
		target := "agent-" + agentID
		match := ""
		if notImplemented {
			match = subpath // try the direct path
		}
		for _, sk := range subkeys {
			if strings.HasPrefix(sk, "subagents/") && sk[strings.LastIndex(sk, "/")+1:] == target {
				match = sk
				break
			}
		}
		if match == "" {
			return nil, nil
		}
		subpath = match
	}

	entries, err := store.Load(ctx, SessionKey{ProjectKey: projectKey, SessionID: sessionID, Subpath: subpath})
	if err != nil || len(entries) == 0 {
		return nil, err
	}
	meta, transcript := splitAgentMetadata(entries)
	if len(transcript) == 0 {
		return nil, nil
	}
	parentToolUseID, parentAgentID := parentIDsFromAgentMetadata(meta)
	return entriesToSubagentMessages(filterTranscriptEntries(transcript), limit, offset, parentToolUseID, parentAgentID), nil
}

// ImportSessionOptions configures ImportSessionToStore.
type ImportSessionOptions struct {
	// Directory is the project directory (same semantics as ListSessions).
	// When empty, all project directories are searched.
	Directory string
	// ExcludeSubagents skips subagent transcripts under
	// <sessionId>/subagents/** and their .meta.json sidecars.
	ExcludeSubagents bool
	// BatchSize is the maximum entries per Append call (default 500).
	BatchSize int
}

// ImportSessionToStore replays a local on-disk session transcript into a
// SessionStore.
//
// It streams the JSONL line by line and calls store.Append every BatchSize
// entries (or 1 MiB of line bytes). Useful for migrating existing local
// sessions to a remote store, or for catching a store up after a
// MirrorErrorMessage. The destination project key is the name of the on-disk
// project directory the session file was found in, so an imported session is
// indistinguishable from a live-mirrored one. Adapters should treat
// entry["uuid"] as an idempotency key so re-import is duplicate-safe.
func ImportSessionToStore(ctx context.Context, sessionID string, store SessionStore, opts *ImportSessionOptions) error {
	if opts == nil {
		opts = &ImportSessionOptions{}
	}
	if validateUUID(sessionID) == "" {
		return fmt.Errorf("invalid session_id: %s", sessionID)
	}
	resolved := resolveSessionFilePath(sessionID, opts.Directory)
	if resolved == "" {
		return errSessionNotFound("session %s not found", sessionID)
	}
	batchSize := opts.BatchSize
	if batchSize <= 0 {
		batchSize = mirrorMaxPendingEntries
	}
	projectKey := filepath.Base(filepath.Dir(resolved))

	mainKey := SessionKey{ProjectKey: projectKey, SessionID: sessionID}
	if err := appendJSONLFileInBatches(ctx, resolved, mainKey, store, batchSize); err != nil {
		return err
	}
	if opts.ExcludeSubagents {
		return nil
	}

	sessionDir := strings.TrimSuffix(resolved, ".jsonl")
	for _, filePath := range collectJSONLFiles(filepath.Join(sessionDir, "subagents")) {
		rel, err := filepath.Rel(sessionDir, filePath)
		if err != nil {
			continue
		}
		subKey := SessionKey{
			ProjectKey: projectKey,
			SessionID:  sessionID,
			Subpath:    strings.TrimSuffix(filepath.ToSlash(rel), ".jsonl"),
		}
		if err := appendJSONLFileInBatches(ctx, filePath, subKey, store, batchSize); err != nil {
			return err
		}
		// The on-disk .jsonl does not contain agent_metadata entries; import
		// the sidecar so resume can recreate it.
		meta, err := readAgentMetadataSidecar(filePath)
		if err != nil {
			return err
		}
		if meta != nil {
			entry := make(SessionStoreEntry, len(meta)+1)
			for k, v := range meta {
				entry[k] = v
			}
			entry["type"] = "agent_metadata"
			if err := store.Append(ctx, subKey, []SessionStoreEntry{entry}); err != nil {
				return err
			}
		}
	}
	return nil
}

// appendJSONLFileInBatches stream-reads a JSONL file and appends parsed
// entries to the store in batches. Skips blank lines.
func appendJSONLFileInBatches(ctx context.Context, path string, key SessionKey, store SessionStore, batchSize int) error {
	f, err := os.Open(path)
	if err != nil {
		return err
	}
	defer f.Close()

	reader := bufio.NewReader(f)
	var batch []SessionStoreEntry
	nbytes := 0
	for {
		line, readErr := reader.ReadBytes('\n')
		line = bytes.TrimRight(line, "\r\n")
		if len(line) > 0 {
			var entry SessionStoreEntry
			if err := json.Unmarshal(line, &entry); err != nil {
				return fmt.Errorf("failed to parse %s: %w", path, err)
			}
			batch = append(batch, entry)
			nbytes += len(line)
			if len(batch) >= batchSize || nbytes >= mirrorMaxPendingBytes {
				if err := store.Append(ctx, key, batch); err != nil {
					return err
				}
				batch = nil
				nbytes = 0
			}
		}
		if readErr != nil {
			if errors.Is(readErr, io.EOF) {
				break
			}
			return readErr
		}
	}
	if len(batch) > 0 {
		return store.Append(ctx, key, batch)
	}
	return nil
}

// collectJSONLFiles recursively returns all *.jsonl files under baseDir,
// sorted per directory so import order is deterministic.
func collectJSONLFiles(baseDir string) []string {
	var out []string
	entries, err := os.ReadDir(baseDir)
	if err != nil {
		return nil
	}
	for _, e := range entries {
		full := filepath.Join(baseDir, e.Name())
		if e.IsDir() {
			out = append(out, collectJSONLFiles(full)...)
		} else if e.Type().IsRegular() && strings.HasSuffix(e.Name(), ".jsonl") {
			out = append(out, full)
		}
	}
	return out
}
