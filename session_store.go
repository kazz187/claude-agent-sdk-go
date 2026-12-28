package claudeagent

// SessionStore types, the in-memory reference implementation, and helpers.
//
// Ported from claude-agent-sdk-python (types.py SessionStore Protocol,
// _internal/session_store.py, _internal/session_store_validation.py).

import (
	"context"
	"errors"
	"maps"
	"path/filepath"
	"sort"
	"strings"
	"sync"
	"time"
)

// SessionKey identifies a session transcript or subagent transcript in a
// SessionStore.
//
// Main transcripts have no Subpath; subagent transcripts include a Subpath
// like "subagents/agent-{id}" that mirrors the on-disk directory structure.
type SessionKey struct {
	// ProjectKey is a caller-defined scope. Default: the sanitized cwd (see
	// ProjectKeyForDirectory). Multi-tenant deployments should set this to a
	// tenant ID or project name.
	ProjectKey string `json:"project_key"`
	SessionID  string `json:"session_id"`
	// Subpath is empty for the main transcript and set for subagent files.
	// Opaque to the adapter — use it as a storage key suffix.
	Subpath string `json:"subpath,omitempty"`
}

// SessionStoreEntry is one JSONL transcript line as observed by a
// SessionStore adapter. Adapters should treat entries as pass-through blobs;
// a JSON round-trip is the only required invariant. Every entry has a string
// "type"; most also have "uuid" and "timestamp".
type SessionStoreEntry = map[string]any

// SessionStoreListEntry is an entry returned by SessionStoreLister.ListSessions.
type SessionStoreListEntry struct {
	SessionID string `json:"session_id"`
	// Mtime is the last-modified time in Unix epoch milliseconds.
	Mtime int64 `json:"mtime"`
}

// SessionSummaryEntry is an incrementally-maintained session summary.
//
// Stores obtain it from FoldSessionSummary inside Append and persist it
// verbatim; they return the full set from
// SessionStoreSummaryLister.ListSessionSummaries. Data is opaque SDK-owned
// state — stores must not interpret it.
type SessionSummaryEntry struct {
	SessionID string `json:"session_id"`
	// Mtime is the storage write time of the sidecar in Unix epoch
	// milliseconds. It must use the same clock as the Mtime returned by
	// ListSessions for this session; do not derive it from entry timestamps.
	// FoldSessionSummary does not set it — stamp it after persisting.
	Mtime int64 `json:"mtime"`
	// Data is opaque SDK-owned summary state. Persist verbatim.
	Data map[string]any `json:"data"`
}

// SessionListSubkeysKey is the key argument to SessionStoreSubkeyLister.ListSubkeys.
type SessionListSubkeysKey struct {
	ProjectKey string `json:"project_key"`
	SessionID  string `json:"session_id"`
}

// SessionStoreFlushMode controls when transcript-mirror entries are flushed
// to a SessionStore.
type SessionStoreFlushMode string

const (
	// SessionStoreFlushBatched (default) buffers entries and flushes once per
	// turn (on the result message) or when the pending buffer exceeds 500
	// entries / 1 MiB.
	SessionStoreFlushBatched SessionStoreFlushMode = "batched"
	// SessionStoreFlushEager triggers a background flush after every
	// transcript_mirror frame so Append sees entries in near real time.
	SessionStoreFlushEager SessionStoreFlushMode = "eager"
)

// ErrNotImplemented may be returned by optional SessionStore methods to
// signal that the method is unavailable (e.g. a wrapper around a store that
// lacks it). The SDK then behaves as if the method were not implemented.
var ErrNotImplemented = errors.New("not implemented")

// SessionStore is an adapter for mirroring session transcripts to external
// storage. The CLI subprocess still writes to local disk under
// CLAUDE_CONFIG_DIR; the adapter receives a secondary copy.
//
// The SDK never deletes from your store unless you call
// DeleteSessionViaStore with a store implementing SessionStoreDeleter.
// Retention is the adapter's responsibility.
//
// Only Append and Load are required. A store may additionally implement
// SessionStoreLister, SessionStoreSummaryLister, SessionStoreDeleter and
// SessionStoreSubkeyLister; the SDK probes for them with type assertions.
type SessionStore interface {
	// Append mirrors a batch of transcript entries. Called after the
	// subprocess's local write succeeds. Within a single process, persist
	// entries in Append-call order. Most entries carry a stable "uuid" that
	// adapters should treat as an idempotency key; entries without one
	// should be appended without dedup. Failed batches are retried (3
	// attempts total) before being dropped and surfaced as a
	// MirrorErrorMessage; timeouts are not retried.
	Append(ctx context.Context, key SessionKey, entries []SessionStoreEntry) error
	// Load loads a full session for resume. Return nil (and a nil error)
	// for a key that was never written. Returned entries must be deep-equal
	// to what was appended; byte-equal serialization is not required.
	Load(ctx context.Context, key SessionKey) ([]SessionStoreEntry, error)
}

// SessionStoreLister is an optional SessionStore extension that lists
// sessions for a project key. Result order is unspecified; the SDK sorts by
// Mtime descending. Required for ContinueConversation with a SessionStore.
type SessionStoreLister interface {
	ListSessions(ctx context.Context, projectKey string) ([]SessionStoreListEntry, error)
}

// SessionStoreSummaryLister is an optional SessionStore extension returning
// incrementally-maintained summaries (see FoldSessionSummary) for all
// sessions of a project key in one call. Results exclude subpath entries.
//
// Stores that maintain summaries inside Append must serialize sidecar writes
// if Append calls can race for the same session.
type SessionStoreSummaryLister interface {
	ListSessionSummaries(ctx context.Context, projectKey string) ([]SessionSummaryEntry, error)
}

// SessionStoreDeleter is an optional SessionStore extension. Deleting a main
// transcript key (no Subpath) must cascade to all subkeys under that
// session; a delete with an explicit Subpath removes only that entry.
type SessionStoreDeleter interface {
	Delete(ctx context.Context, key SessionKey) error
}

// SessionStoreSubkeyLister is an optional SessionStore extension that lists
// all subpath keys under a session (e.g. subagent transcripts). Used during
// resume to materialize subagent data.
type SessionStoreSubkeyLister interface {
	ListSubkeys(ctx context.Context, key SessionListSubkeysKey) ([]string, error)
}

// validateSessionStoreOptions returns an error for invalid SessionStore
// option combinations, before the subprocess is spawned.
func validateSessionStoreOptions(options *ClaudeAgentOptions) error {
	store := options.SessionStore
	if store == nil {
		return nil
	}
	if options.ContinueConversation && options.Resume == "" {
		if _, ok := store.(SessionStoreLister); !ok {
			return errors.New("ContinueConversation with SessionStore requires the store to implement SessionStoreLister (ListSessions)")
		}
	}
	if options.EnableFileCheckpointing {
		return errors.New("SessionStore cannot be combined with EnableFileCheckpointing (checkpoints are local-disk only and would diverge from the mirrored transcript)")
	}
	return nil
}

// ---------------------------------------------------------------------------
// InMemorySessionStore
// ---------------------------------------------------------------------------

type summaryKey struct {
	projectKey string
	sessionID  string
}

// InMemorySessionStore is an in-memory SessionStore for testing and
// development. It implements every optional SessionStore extension. Data is
// lost when the process exits.
type InMemorySessionStore struct {
	mu        sync.Mutex
	store     map[string][]SessionStoreEntry
	order     []string // insertion order of store keys
	mtimes    map[string]int64
	summaries map[summaryKey]SessionSummaryEntry
	lastMtime int64
}

// NewInMemorySessionStore creates an empty InMemorySessionStore.
func NewInMemorySessionStore() *InMemorySessionStore {
	return &InMemorySessionStore{
		store:     make(map[string][]SessionStoreEntry),
		mtimes:    make(map[string]int64),
		summaries: make(map[summaryKey]SessionSummaryEntry),
	}
}

var (
	_ SessionStore              = (*InMemorySessionStore)(nil)
	_ SessionStoreLister        = (*InMemorySessionStore)(nil)
	_ SessionStoreSummaryLister = (*InMemorySessionStore)(nil)
	_ SessionStoreDeleter       = (*InMemorySessionStore)(nil)
	_ SessionStoreSubkeyLister  = (*InMemorySessionStore)(nil)
)

func sessionKeyString(key SessionKey) string {
	s := key.ProjectKey + "/" + key.SessionID
	if key.Subpath != "" {
		s += "/" + key.Subpath
	}
	return s
}

func (s *InMemorySessionStore) init() {
	if s.store == nil {
		s.store = make(map[string][]SessionStoreEntry)
		s.mtimes = make(map[string]int64)
		s.summaries = make(map[summaryKey]SessionSummaryEntry)
	}
}

// nextMtime returns a strictly monotonically increasing storage write time
// in Unix epoch milliseconds.
func (s *InMemorySessionStore) nextMtime() int64 {
	now := time.Now().UnixMilli()
	if now <= s.lastMtime {
		now = s.lastMtime + 1
	}
	s.lastMtime = now
	return now
}

// Append implements SessionStore.
func (s *InMemorySessionStore) Append(_ context.Context, key SessionKey, entries []SessionStoreEntry) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.init()
	k := sessionKeyString(key)
	if _, ok := s.store[k]; !ok {
		s.order = append(s.order, k)
	}
	s.store[k] = append(s.store[k], entries...)
	now := s.nextMtime()
	// Maintain the per-session summary sidecar incrementally. Subagent
	// subpaths don't contribute to the main session's summary.
	if key.Subpath == "" {
		sk := summaryKey{key.ProjectKey, key.SessionID}
		var prev *SessionSummaryEntry
		if p, ok := s.summaries[sk]; ok {
			prev = &p
		}
		folded := FoldSessionSummary(prev, key, entries)
		folded.Mtime = now
		s.summaries[sk] = folded
	}
	s.mtimes[k] = now
	return nil
}

// Load implements SessionStore.
func (s *InMemorySessionStore) Load(_ context.Context, key SessionKey) ([]SessionStoreEntry, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	entries, ok := s.store[sessionKeyString(key)]
	if !ok {
		return nil, nil
	}
	out := make([]SessionStoreEntry, len(entries))
	copy(out, entries)
	return out, nil
}

// ListSessions implements SessionStoreLister.
func (s *InMemorySessionStore) ListSessions(_ context.Context, projectKey string) ([]SessionStoreListEntry, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	prefix := projectKey + "/"
	var results []SessionStoreListEntry
	for _, k := range s.order {
		if _, ok := s.store[k]; !ok {
			continue
		}
		rest, found := strings.CutPrefix(k, prefix)
		if !found || strings.Contains(rest, "/") {
			continue
		}
		results = append(results, SessionStoreListEntry{SessionID: rest, Mtime: s.mtimes[k]})
	}
	return results, nil
}

// ListSessionSummaries implements SessionStoreSummaryLister.
func (s *InMemorySessionStore) ListSessionSummaries(_ context.Context, projectKey string) ([]SessionSummaryEntry, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	var results []SessionSummaryEntry
	for k, v := range s.summaries {
		if k.projectKey == projectKey {
			results = append(results, cloneSummary(v))
		}
	}
	sort.Slice(results, func(i, j int) bool { return results[i].SessionID < results[j].SessionID })
	return results, nil
}

// Delete implements SessionStoreDeleter. Deleting a main transcript cascades
// to its subkeys.
func (s *InMemorySessionStore) Delete(_ context.Context, key SessionKey) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	k := sessionKeyString(key)
	delete(s.store, k)
	delete(s.mtimes, k)
	if key.Subpath == "" {
		delete(s.summaries, summaryKey{key.ProjectKey, key.SessionID})
		prefix := key.ProjectKey + "/" + key.SessionID + "/"
		for storeKey := range s.store {
			if strings.HasPrefix(storeKey, prefix) {
				delete(s.store, storeKey)
				delete(s.mtimes, storeKey)
			}
		}
	}
	s.compactOrder()
	return nil
}

func (s *InMemorySessionStore) compactOrder() {
	kept := s.order[:0]
	for _, k := range s.order {
		if _, ok := s.store[k]; ok {
			kept = append(kept, k)
		}
	}
	s.order = kept
}

// ListSubkeys implements SessionStoreSubkeyLister.
func (s *InMemorySessionStore) ListSubkeys(_ context.Context, key SessionListSubkeysKey) ([]string, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	prefix := key.ProjectKey + "/" + key.SessionID + "/"
	var results []string
	for _, k := range s.order {
		if _, ok := s.store[k]; !ok {
			continue
		}
		if rest, found := strings.CutPrefix(k, prefix); found {
			results = append(results, rest)
		}
	}
	return results, nil
}

// GetEntries returns all entries for a key (empty if absent). Test helper.
func (s *InMemorySessionStore) GetEntries(key SessionKey) []SessionStoreEntry {
	s.mu.Lock()
	defer s.mu.Unlock()
	entries := s.store[sessionKeyString(key)]
	out := make([]SessionStoreEntry, len(entries))
	copy(out, entries)
	return out
}

// Size returns the number of stored sessions (main transcripts only). Test helper.
func (s *InMemorySessionStore) Size() int {
	s.mu.Lock()
	defer s.mu.Unlock()
	count := 0
	for k := range s.store {
		if _, rest, found := strings.Cut(k, "/"); found && !strings.Contains(rest, "/") {
			count++
		}
	}
	return count
}

// Clear removes all stored data. Test helper.
func (s *InMemorySessionStore) Clear() {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.store = make(map[string][]SessionStoreEntry)
	s.mtimes = make(map[string]int64)
	s.summaries = make(map[summaryKey]SessionSummaryEntry)
	s.order = nil
	s.lastMtime = 0
}

func cloneSummary(s SessionSummaryEntry) SessionSummaryEntry {
	data := make(map[string]any, len(s.Data))
	maps.Copy(data, s.Data)
	return SessionSummaryEntry{SessionID: s.SessionID, Mtime: s.Mtime, Data: data}
}

// ---------------------------------------------------------------------------
// Path → key mapping
// ---------------------------------------------------------------------------

// ProjectKeyForDirectory derives the SessionStore project key for a
// directory (the current working directory when empty). It uses the same
// realpath + NFC normalization + hashed sanitization the CLI uses for
// project directory names, so keys match between local-disk transcripts and
// store-mirrored transcripts.
func ProjectKeyForDirectory(directory string) string {
	if directory == "" {
		directory = "."
	}
	return sanitizePath(canonicalizePath(directory))
}

// filePathToSessionKey derives a SessionKey from an absolute transcript file
// path. Main transcripts are <projectsDir>/<projectKey>/<sessionID>.jsonl;
// subagent transcripts are
// <projectsDir>/<projectKey>/<sessionID>/subagents/.../agent-<id>.jsonl.
// Returns nil if filePath is not under projectsDir or has an unrecognized
// shape.
func filePathToSessionKey(filePath, projectsDir string) *SessionKey {
	rel, err := filepath.Rel(projectsDir, filePath)
	if err != nil || filepath.IsAbs(rel) {
		return nil
	}
	parts := strings.Split(filepath.ToSlash(rel), "/")
	if len(parts) == 0 || parts[0] == ".." || parts[0] == "." || parts[0] == "" {
		return nil
	}
	if len(parts) < 2 {
		return nil
	}
	projectKey := parts[0]
	second := parts[1]

	if len(parts) == 2 && strings.HasSuffix(second, ".jsonl") {
		return &SessionKey{ProjectKey: projectKey, SessionID: strings.TrimSuffix(second, ".jsonl")}
	}
	if len(parts) >= 4 {
		sub := append([]string(nil), parts[2:]...)
		sub[len(sub)-1] = strings.TrimSuffix(sub[len(sub)-1], ".jsonl")
		return &SessionKey{ProjectKey: projectKey, SessionID: second, Subpath: strings.Join(sub, "/")}
	}
	return nil
}
