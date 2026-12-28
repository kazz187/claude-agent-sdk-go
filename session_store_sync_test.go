package claudeagent

// SessionStore tests, ported from claude-agent-sdk-python
// tests/test_session_store_conformance.py (+ testing/session_store_conformance.py),
// test_transcript_mirror.py (batcher, file_path_to_session_key),
// test_session_summary.py, test_session_helpers_store.py and
// test_session_resume.py.

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"reflect"
	"sort"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

// ---------------------------------------------------------------------------
// Shared helpers
// ---------------------------------------------------------------------------

var stProjectsDir = filepath.Join(string(filepath.Separator), "home", "user", ".claude", "projects")

func stMainPath(project, session string) string {
	return filepath.Join(stProjectsDir, project, session+".jsonl")
}

type stAppendCall struct {
	key     SessionKey
	entries []SessionStoreEntry
}

// stRecordingStore records every Append call.
type stRecordingStore struct {
	*InMemorySessionStore
	mu      sync.Mutex
	appends []stAppendCall
}

func newStRecordingStore() *stRecordingStore {
	return &stRecordingStore{InMemorySessionStore: NewInMemorySessionStore()}
}

func (s *stRecordingStore) Append(ctx context.Context, key SessionKey, entries []SessionStoreEntry) error {
	s.mu.Lock()
	s.appends = append(s.appends, stAppendCall{key: key, entries: append([]SessionStoreEntry(nil), entries...)})
	s.mu.Unlock()
	return s.InMemorySessionStore.Append(ctx, key, entries)
}

func (s *stRecordingStore) calls() []stAppendCall {
	s.mu.Lock()
	defer s.mu.Unlock()
	return append([]stAppendCall(nil), s.appends...)
}

// stFailingStore fails every Append (failUntil == 0) or only the first
// failUntil attempts.
type stFailingStore struct {
	*InMemorySessionStore
	err       error
	failUntil int
	mu        sync.Mutex
	attempts  int
}

func (s *stFailingStore) Append(ctx context.Context, key SessionKey, entries []SessionStoreEntry) error {
	s.mu.Lock()
	s.attempts++
	n := s.attempts
	s.mu.Unlock()
	if s.failUntil == 0 || n <= s.failUntil {
		return s.err
	}
	return s.InMemorySessionStore.Append(ctx, key, entries)
}

func (s *stFailingStore) attemptCount() int {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.attempts
}

// stFastBackoff removes the batcher's retry backoff for the test.
func stFastBackoff(t *testing.T) {
	t.Helper()
	prev := mirrorAppendBackoff
	mirrorAppendBackoff = []time.Duration{0, 0}
	t.Cleanup(func() { mirrorAppendBackoff = prev })
}

// stMinimalStore implements only the required Append/Load.
type stMinimalStore struct {
	mu   sync.Mutex
	data map[string][]SessionStoreEntry
}

func (s *stMinimalStore) Append(_ context.Context, key SessionKey, entries []SessionStoreEntry) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.data == nil {
		s.data = map[string][]SessionStoreEntry{}
	}
	k := sessionKeyString(key)
	s.data[k] = append(s.data[k], entries...)
	return nil
}

func (s *stMinimalStore) Load(_ context.Context, key SessionKey) ([]SessionStoreEntry, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	entries, ok := s.data[sessionKeyString(key)]
	if !ok {
		return nil, nil
	}
	return append([]SessionStoreEntry{}, entries...), nil
}

// stListOnlyStore implements Append, Load and ListSessions only.
type stListOnlyStore struct {
	inner   *InMemorySessionStore
	listing func(ctx context.Context, projectKey string) ([]SessionStoreListEntry, error)
}

func (s *stListOnlyStore) Append(ctx context.Context, key SessionKey, entries []SessionStoreEntry) error {
	return s.inner.Append(ctx, key, entries)
}

func (s *stListOnlyStore) Load(ctx context.Context, key SessionKey) ([]SessionStoreEntry, error) {
	return s.inner.Load(ctx, key)
}

func (s *stListOnlyStore) ListSessions(ctx context.Context, projectKey string) ([]SessionStoreListEntry, error) {
	if s.listing != nil {
		return s.listing(ctx, projectKey)
	}
	return s.inner.ListSessions(ctx, projectKey)
}

// stHookStore wraps InMemorySessionStore with overridable methods and
// records Load calls.
type stHookStore struct {
	*InMemorySessionStore
	load         func(ctx context.Context, key SessionKey) ([]SessionStoreEntry, error)
	summaries    func(ctx context.Context, projectKey string) ([]SessionSummaryEntry, error)
	listSessions func(ctx context.Context, projectKey string) ([]SessionStoreListEntry, error)
	listSubkeys  func(ctx context.Context, key SessionListSubkeysKey) ([]string, error)

	mu        sync.Mutex
	loadCalls []string
}

func newStHookStore() *stHookStore {
	return &stHookStore{InMemorySessionStore: NewInMemorySessionStore()}
}

func (s *stHookStore) Load(ctx context.Context, key SessionKey) ([]SessionStoreEntry, error) {
	s.mu.Lock()
	s.loadCalls = append(s.loadCalls, key.SessionID+subpathSuffix(key.Subpath))
	s.mu.Unlock()
	if s.load != nil {
		return s.load(ctx, key)
	}
	return s.InMemorySessionStore.Load(ctx, key)
}

func subpathSuffix(sp string) string {
	if sp == "" {
		return ""
	}
	return "/" + sp
}

func (s *stHookStore) ListSessionSummaries(ctx context.Context, projectKey string) ([]SessionSummaryEntry, error) {
	if s.summaries != nil {
		return s.summaries(ctx, projectKey)
	}
	return s.InMemorySessionStore.ListSessionSummaries(ctx, projectKey)
}

func (s *stHookStore) ListSessions(ctx context.Context, projectKey string) ([]SessionStoreListEntry, error) {
	if s.listSessions != nil {
		return s.listSessions(ctx, projectKey)
	}
	return s.InMemorySessionStore.ListSessions(ctx, projectKey)
}

func (s *stHookStore) ListSubkeys(ctx context.Context, key SessionListSubkeysKey) ([]string, error) {
	if s.listSubkeys != nil {
		return s.listSubkeys(ctx, key)
	}
	return s.InMemorySessionStore.ListSubkeys(ctx, key)
}

func (s *stHookStore) loads() []string {
	s.mu.Lock()
	defer s.mu.Unlock()
	return append([]string(nil), s.loadCalls...)
}

func stMustAppend(t *testing.T, store SessionStore, key SessionKey, entries ...SessionStoreEntry) {
	t.Helper()
	if err := store.Append(context.Background(), key, entries); err != nil {
		t.Fatalf("Append(%+v): %v", key, err)
	}
}

func stMustLoad(t *testing.T, store SessionStore, key SessionKey) []SessionStoreEntry {
	t.Helper()
	entries, err := store.Load(context.Background(), key)
	if err != nil {
		t.Fatalf("Load(%+v): %v", key, err)
	}
	return entries
}

func stE(kv ...any) SessionStoreEntry {
	m := SessionStoreEntry{"type": "x"}
	for i := 0; i+1 < len(kv); i += 2 {
		m[kv[i].(string)] = kv[i+1]
	}
	return m
}

func stJSONEqual(t *testing.T, what string, got, want any) {
	t.Helper()
	qtAssertJSONEqual(t, what, got, want)
}

// ---------------------------------------------------------------------------
// SessionStore conformance (testing/session_store_conformance.py)
// ---------------------------------------------------------------------------

// stRunConformance asserts the SessionStore behavioral contracts. Contracts
// for optional interfaces are skipped when the store doesn't implement them.
func stRunConformance(t *testing.T, fresh func() SessionStore) {
	ctx := context.Background()
	key := SessionKey{ProjectKey: "proj", SessionID: "sess"}
	probe := fresh()
	_, hasList := probe.(SessionStoreLister)
	_, hasSummaries := probe.(SessionStoreSummaryLister)
	_, hasDelete := probe.(SessionStoreDeleter)
	_, hasSubkeys := probe.(SessionStoreSubkeyLister)
	listSessions := func(s SessionStore, pk string) []SessionStoreListEntry {
		t.Helper()
		out, err := s.(SessionStoreLister).ListSessions(ctx, pk)
		if err != nil {
			t.Fatal(err)
		}
		return out
	}
	listSubkeys := func(s SessionStore, k SessionKey) []string {
		t.Helper()
		out, err := s.(SessionStoreSubkeyLister).ListSubkeys(ctx, SessionListSubkeysKey{ProjectKey: k.ProjectKey, SessionID: k.SessionID})
		if err != nil {
			t.Fatal(err)
		}
		return out
	}
	eq := func(what string, got, want []SessionStoreEntry) {
		t.Helper()
		if !reflect.DeepEqual(got, want) {
			t.Errorf("%s: got %v, want %v", what, got, want)
		}
	}

	t.Run("01 append then load returns same entries in order", func(t *testing.T) {
		s := fresh()
		stMustAppend(t, s, key, stE("uuid", "b", "n", 1), stE("uuid", "a", "n", 2))
		eq("load", stMustLoad(t, s, key), []SessionStoreEntry{stE("uuid", "b", "n", 1), stE("uuid", "a", "n", 2)})
	})
	t.Run("02 load unknown key returns nil", func(t *testing.T) {
		s := fresh()
		if got := stMustLoad(t, s, SessionKey{ProjectKey: "proj", SessionID: "nope"}); got != nil {
			t.Errorf("unknown key = %v, want nil", got)
		}
		stMustAppend(t, s, key, stE("uuid", "x", "n", 1))
		if got := stMustLoad(t, s, SessionKey{ProjectKey: "proj", SessionID: "sess", Subpath: "nope"}); got != nil {
			t.Errorf("unknown subpath = %v, want nil", got)
		}
	})
	t.Run("03 multiple appends preserve call order", func(t *testing.T) {
		s := fresh()
		stMustAppend(t, s, key, stE("uuid", "z", "n", 1))
		stMustAppend(t, s, key, stE("uuid", "a", "n", 2), stE("uuid", "m", "n", 3))
		stMustAppend(t, s, key, stE("uuid", "b", "n", 4))
		eq("load", stMustLoad(t, s, key), []SessionStoreEntry{
			stE("uuid", "z", "n", 1), stE("uuid", "a", "n", 2), stE("uuid", "m", "n", 3), stE("uuid", "b", "n", 4),
		})
	})
	t.Run("04 append of nothing is a no-op", func(t *testing.T) {
		s := fresh()
		stMustAppend(t, s, key, stE("uuid", "a", "n", 1))
		stMustAppend(t, s, key)
		eq("load", stMustLoad(t, s, key), []SessionStoreEntry{stE("uuid", "a", "n", 1)})
	})
	t.Run("05 subpath keys are independent of main", func(t *testing.T) {
		s := fresh()
		sub := SessionKey{ProjectKey: "proj", SessionID: "sess", Subpath: "subagents/agent-1"}
		stMustAppend(t, s, key, stE("uuid", "m", "n", 1))
		stMustAppend(t, s, sub, stE("uuid", "s", "n", 1))
		eq("main", stMustLoad(t, s, key), []SessionStoreEntry{stE("uuid", "m", "n", 1)})
		eq("sub", stMustLoad(t, s, sub), []SessionStoreEntry{stE("uuid", "s", "n", 1)})
	})
	t.Run("06 project key isolation", func(t *testing.T) {
		s := fresh()
		a, b := SessionKey{ProjectKey: "A", SessionID: "s1"}, SessionKey{ProjectKey: "B", SessionID: "s1"}
		stMustAppend(t, s, a, stE("from", "A"))
		stMustAppend(t, s, b, stE("from", "B"))
		eq("A", stMustLoad(t, s, a), []SessionStoreEntry{stE("from", "A")})
		eq("B", stMustLoad(t, s, b), []SessionStoreEntry{stE("from", "B")})
		if hasList {
			if len(listSessions(s, "A")) != 1 || len(listSessions(s, "B")) != 1 {
				t.Error("ListSessions leaks across project keys")
			}
		}
	})
	if hasList {
		t.Run("07 ListSessions returns the project's sessions with epoch-ms mtimes", func(t *testing.T) {
			s := fresh()
			stMustAppend(t, s, SessionKey{ProjectKey: "proj", SessionID: "a"}, stE("n", 1))
			stMustAppend(t, s, SessionKey{ProjectKey: "proj", SessionID: "b"}, stE("n", 1))
			stMustAppend(t, s, SessionKey{ProjectKey: "other", SessionID: "c"}, stE("n", 1))
			got := listSessions(s, "proj")
			var ids []string
			for _, e := range got {
				ids = append(ids, e.SessionID)
				if e.Mtime <= 1e12 {
					t.Errorf("mtime %d is not epoch milliseconds", e.Mtime)
				}
			}
			sort.Strings(ids)
			if !reflect.DeepEqual(ids, []string{"a", "b"}) {
				t.Errorf("ids = %v", ids)
			}
			if got := listSessions(s, "never-appended-project"); len(got) != 0 {
				t.Errorf("unknown project = %v", got)
			}
		})
		t.Run("08 ListSessions excludes subagent subpaths", func(t *testing.T) {
			s := fresh()
			stMustAppend(t, s, SessionKey{ProjectKey: "proj", SessionID: "main"}, stE("n", 1))
			stMustAppend(t, s, SessionKey{ProjectKey: "proj", SessionID: "main", Subpath: "subagents/agent-1"}, stE("n", 1))
			got := listSessions(s, "proj")
			if len(got) != 1 || got[0].SessionID != "main" {
				t.Errorf("sessions = %+v", got)
			}
		})
	}
	if hasSummaries {
		t.Run("14 ListSessionSummaries round-trips through FoldSessionSummary", func(t *testing.T) {
			s := fresh()
			k := SessionKey{ProjectKey: "proj", SessionID: "summ-sess"}
			stMustAppend(t, s, k, stE("timestamp", "2024-01-01T00:00:00.000Z", "customTitle", "first"), stE("timestamp", "2024-01-01T00:00:01.000Z"))
			stMustAppend(t, s, k, stE("timestamp", "2024-01-01T00:00:02.000Z", "customTitle", "second"))
			stMustAppend(t, s, SessionKey{ProjectKey: "other", SessionID: "elsewhere"}, stE("timestamp", "2024-01-01T00:00:00.000Z"))
			sl := s.(SessionStoreSummaryLister)
			summaries, err := sl.ListSessionSummaries(ctx, "proj")
			if err != nil {
				t.Fatal(err)
			}
			if len(summaries) != 1 || summaries[0].SessionID != "summ-sess" {
				t.Fatalf("summaries = %+v", summaries)
			}
			summ := summaries[0]
			if summ.Mtime <= 1e12 {
				t.Errorf("summary mtime %d is not epoch milliseconds", summ.Mtime)
			}
			if hasList {
				for _, e := range listSessions(s, "proj") {
					if e.SessionID == "summ-sess" && summ.Mtime < e.Mtime {
						t.Errorf("summary mtime %d older than ListSessions mtime %d (clocks differ)", summ.Mtime, e.Mtime)
					}
				}
			}
			if summ.Data == nil {
				t.Fatal("summary data is nil")
			}
			refolded := FoldSessionSummary(&summ, k, []SessionStoreEntry{stE("timestamp", "2024-01-01T00:00:03.000Z")})
			if refolded.SessionID != "summ-sess" || refolded.Mtime != summ.Mtime {
				t.Errorf("refolded = %+v", refolded)
			}
			// Subagent appends must not affect the main summary.
			stMustAppend(t, s, SessionKey{ProjectKey: "proj", SessionID: "summ-sess", Subpath: "subagents/agent-1"},
				stE("timestamp", "2024-01-01T00:00:09.000Z", "customTitle", "subagent"))
			after, _ := sl.ListSessionSummaries(ctx, "proj")
			if len(after) != 1 || !reflect.DeepEqual(after[0].Data, summ.Data) {
				t.Errorf("summary after subagent append = %+v, want %+v", after, summ)
			}
			if got, _ := sl.ListSessionSummaries(ctx, "never-appended-project"); len(got) != 0 {
				t.Errorf("unknown project summaries = %v", got)
			}
			if hasDelete {
				if err := s.(SessionStoreDeleter).Delete(ctx, k); err != nil {
					t.Fatal(err)
				}
				if got, _ := sl.ListSessionSummaries(ctx, "proj"); len(got) != 0 {
					t.Errorf("summaries after delete = %v", got)
				}
			}
		})
	}
	if hasDelete {
		sub1 := SessionKey{ProjectKey: "proj", SessionID: "sess", Subpath: "subagents/agent-1"}
		sub2 := SessionKey{ProjectKey: "proj", SessionID: "sess", Subpath: "subagents/agent-2"}
		t.Run("09 delete main then load returns nil", func(t *testing.T) {
			s := fresh()
			del := s.(SessionStoreDeleter)
			if err := del.Delete(ctx, SessionKey{ProjectKey: "proj", SessionID: "never-written"}); err != nil {
				t.Errorf("delete of unknown key: %v", err)
			}
			stMustAppend(t, s, key, stE("n", 1))
			if err := del.Delete(ctx, key); err != nil {
				t.Fatal(err)
			}
			if got := stMustLoad(t, s, key); got != nil {
				t.Errorf("load after delete = %v", got)
			}
		})
		t.Run("10 delete main cascades to subkeys", func(t *testing.T) {
			s := fresh()
			other := SessionKey{ProjectKey: "proj", SessionID: "sess2"}
			otherProj := SessionKey{ProjectKey: "other-proj", SessionID: "sess"}
			for _, k := range []SessionKey{key, sub1, sub2, other, otherProj} {
				stMustAppend(t, s, k, stE("n", 1))
			}
			if err := s.(SessionStoreDeleter).Delete(ctx, key); err != nil {
				t.Fatal(err)
			}
			for _, k := range []SessionKey{key, sub1, sub2} {
				if got := stMustLoad(t, s, k); got != nil {
					t.Errorf("load %+v after cascade = %v", k, got)
				}
			}
			for _, k := range []SessionKey{other, otherProj} {
				if got := stMustLoad(t, s, k); len(got) != 1 {
					t.Errorf("unrelated key %+v = %v", k, got)
				}
			}
			if hasSubkeys {
				if got := listSubkeys(s, key); len(got) != 0 {
					t.Errorf("subkeys after cascade = %v", got)
				}
			}
			if hasList {
				for _, e := range listSessions(s, "proj") {
					if e.SessionID == "sess" {
						t.Error("deleted session still listed")
					}
				}
			}
		})
		t.Run("11 delete with subpath removes only that subkey", func(t *testing.T) {
			s := fresh()
			for _, k := range []SessionKey{key, sub1, sub2} {
				stMustAppend(t, s, k, stE("n", 1))
			}
			if err := s.(SessionStoreDeleter).Delete(ctx, sub1); err != nil {
				t.Fatal(err)
			}
			if got := stMustLoad(t, s, sub1); got != nil {
				t.Errorf("deleted subkey = %v", got)
			}
			if len(stMustLoad(t, s, sub2)) != 1 || len(stMustLoad(t, s, key)) != 1 {
				t.Error("targeted delete removed other keys")
			}
			if hasSubkeys {
				if got := listSubkeys(s, key); !reflect.DeepEqual(got, []string{"subagents/agent-2"}) {
					t.Errorf("subkeys = %v", got)
				}
			}
		})
	}
	if hasSubkeys {
		t.Run("12 ListSubkeys returns subpaths", func(t *testing.T) {
			s := fresh()
			stMustAppend(t, s, key, stE("n", 1))
			stMustAppend(t, s, SessionKey{ProjectKey: "proj", SessionID: "sess", Subpath: "subagents/agent-1"}, stE("n", 1))
			stMustAppend(t, s, SessionKey{ProjectKey: "proj", SessionID: "sess", Subpath: "subagents/agent-2"}, stE("n", 1))
			stMustAppend(t, s, SessionKey{ProjectKey: "proj", SessionID: "other-sess", Subpath: "subagents/agent-x"}, stE("n", 1))
			got := listSubkeys(s, key)
			sort.Strings(got)
			if !reflect.DeepEqual(got, []string{"subagents/agent-1", "subagents/agent-2"}) {
				t.Errorf("subkeys = %v", got)
			}
		})
		t.Run("13 ListSubkeys excludes the main transcript", func(t *testing.T) {
			s := fresh()
			stMustAppend(t, s, key, stE("n", 1))
			if got := listSubkeys(s, key); len(got) != 0 {
				t.Errorf("subkeys = %v", got)
			}
			if got := listSubkeys(s, SessionKey{ProjectKey: "proj", SessionID: "never-appended"}); len(got) != 0 {
				t.Errorf("subkeys of unknown session = %v", got)
			}
		})
	}
}

func TestStoreInMemoryConformance(t *testing.T) {
	stRunConformance(t, func() SessionStore { return NewInMemorySessionStore() })
}

func TestStoreInMemoryZeroValueConformance(t *testing.T) {
	// The zero value must be usable as well (init() lazily allocates).
	stRunConformance(t, func() SessionStore { return &InMemorySessionStore{} })
}

func TestStoreMinimalStoreConformance(t *testing.T) {
	// Optional contracts are skipped for a store with only Append/Load.
	stRunConformance(t, func() SessionStore { return &stMinimalStore{} })
}

func TestStoreInMemoryHelpers(t *testing.T) {
	s := NewInMemorySessionStore()
	key := SessionKey{ProjectKey: "proj", SessionID: "sess"}
	if got := s.GetEntries(key); len(got) != 0 {
		t.Errorf("GetEntries of unknown key = %v", got)
	}
	stMustAppend(t, s, key, SessionStoreEntry{"n": 1}, SessionStoreEntry{"n": 2})
	got := s.GetEntries(key)
	_ = append(got, SessionStoreEntry{"n": 999})
	got[0] = SessionStoreEntry{"n": -1}
	if !reflect.DeepEqual(s.GetEntries(key), []SessionStoreEntry{{"n": 1}, {"n": 2}}) {
		t.Errorf("GetEntries does not return a copy: %v", s.GetEntries(key))
	}
	loaded := stMustLoad(t, s, key)
	loaded[0] = SessionStoreEntry{"n": -1}
	if stMustLoad(t, s, key)[0]["n"] != 1 {
		t.Error("Load does not return a copy")
	}

	if s.Size() != 1 {
		t.Errorf("Size = %d", s.Size())
	}
	stMustAppend(t, s, SessionKey{ProjectKey: "p", SessionID: "a"}, SessionStoreEntry{"n": 1})
	stMustAppend(t, s, SessionKey{ProjectKey: "p", SessionID: "a", Subpath: "sub/x"}, SessionStoreEntry{"n": 1})
	if s.Size() != 2 {
		t.Errorf("Size counts subpaths: %d", s.Size())
	}
	s.Clear()
	if s.Size() != 0 || stMustLoad(t, s, key) != nil {
		t.Error("Clear left data behind")
	}
	if got, _ := s.ListSessions(context.Background(), "proj"); len(got) != 0 {
		t.Errorf("ListSessions after Clear = %v", got)
	}

	// Mtimes are strictly increasing even for back-to-back appends.
	var last int64
	for i := range 5 {
		k := SessionKey{ProjectKey: "m", SessionID: fmt.Sprintf("s%d", i)}
		stMustAppend(t, s, k, SessionStoreEntry{"n": i})
		listing, _ := s.ListSessions(context.Background(), "m")
		mt := listing[len(listing)-1].Mtime
		if mt <= last {
			t.Errorf("mtime %d not after %d", mt, last)
		}
		last = mt
	}
}

func TestStoreValidateSessionStoreOptions(t *testing.T) {
	cases := []struct {
		name    string
		opts    ClaudeAgentOptions
		wantErr string
	}{
		{"no store is always valid", ClaudeAgentOptions{ContinueConversation: true, EnableFileCheckpointing: true}, ""},
		{"valid store", ClaudeAgentOptions{SessionStore: NewInMemorySessionStore()}, ""},
		{"continue needs ListSessions", ClaudeAgentOptions{SessionStore: &stMinimalStore{}, ContinueConversation: true}, "ListSessions"},
		{"continue with a lister", ClaudeAgentOptions{SessionStore: NewInMemorySessionStore(), ContinueConversation: true}, ""},
		{"resume wins over continue", ClaudeAgentOptions{SessionStore: &stMinimalStore{}, ContinueConversation: true, Resume: "00000000-0000-4000-8000-000000000000"}, ""},
		{"file checkpointing", ClaudeAgentOptions{SessionStore: NewInMemorySessionStore(), EnableFileCheckpointing: true}, "EnableFileCheckpointing"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			err := validateSessionStoreOptions(&tc.opts)
			if tc.wantErr == "" {
				if err != nil {
					t.Errorf("err = %v", err)
				}
			} else if err == nil || !strings.Contains(err.Error(), tc.wantErr) {
				t.Errorf("err = %v, want it to mention %q", err, tc.wantErr)
			}
		})
	}
}

// ---------------------------------------------------------------------------
// Project keys and file path to key mapping
// ---------------------------------------------------------------------------

func TestStoreProjectKeyForDirectory(t *testing.T) {
	cwd, err := os.Getwd()
	if err != nil {
		t.Fatal(err)
	}
	dot := ProjectKeyForDirectory(".")
	if want := sanitizePath(canonicalizePath(cwd)); dot != want {
		t.Errorf("ProjectKeyForDirectory(\".\") = %q, want %q (absolute)", dot, want)
	}
	if dot == sanitizePath(".") {
		t.Error("relative dir was not resolved to an absolute path")
	}
	if ProjectKeyForDirectory("") != dot {
		t.Error("empty directory does not default to the cwd")
	}
	key := ProjectKeyForDirectory("/tmp/my project!")
	if strings.ContainsAny(key, "/ !") {
		t.Errorf("key %q not sanitized", key)
	}
	if ProjectKeyForDirectory("/a/b/c") != ProjectKeyForDirectory("/a/b/c") {
		t.Error("key not stable")
	}
	for _, d := range []string{t.TempDir(), "/a/b/c", "relative/dir"} {
		if got, want := ProjectKeyForDirectory(d), sanitizePath(canonicalizePath(d)); got != want {
			t.Errorf("ProjectKeyForDirectory(%q) = %q, want %q", d, got, want)
		}
	}

	// Symlinks resolve to the real path, like the CLI's realpath.
	real := t.TempDir()
	link := filepath.Join(t.TempDir(), "link")
	if err := os.Symlink(real, link); err == nil {
		if ProjectKeyForDirectory(link) != ProjectKeyForDirectory(real) {
			t.Errorf("symlinked dir key %q != real dir key %q", ProjectKeyForDirectory(link), ProjectKeyForDirectory(real))
		}
	}

	// Long paths get the portable djb2 hash suffix.
	long := "/" + strings.Repeat("a", maxSanitizedLength+50)
	lk := ProjectKeyForDirectory(long)
	if !strings.HasSuffix(lk, "-"+simpleHash(canonicalizePath(long))) || len(lk) <= maxSanitizedLength {
		t.Errorf("long key = %q", lk)
	}
}

func TestStoreProjectKeyForDirectoryNFC(t *testing.T) {
	// Python's project_key_for_directory NFC-normalizes (realpath + NFC) so a
	// decomposed path (as macOS HFS+ reports it) maps to the same key as the
	// composed one (test_session_store_conformance.py
	// test_nfc_normalizes_decomposed_unicode).
	base := t.TempDir()
	nfc := filepath.Join(base, "caf\u00e9")
	nfd := filepath.Join(base, "cafe\u0301")
	if err := os.Mkdir(nfc, 0o755); err != nil {
		t.Fatal(err)
	}
	if a, b := ProjectKeyForDirectory(nfc), ProjectKeyForDirectory(nfd); a != b {
		t.Errorf("NFC key %q != NFD key %q", a, b)
	}
}

func TestStoreFilePathToSessionKey(t *testing.T) {
	p := func(parts ...string) string { return filepath.Join(append([]string{stProjectsDir}, parts...)...) }
	cases := []struct {
		name        string
		path        string
		projectsDir string
		want        *SessionKey
	}{
		{"main transcript", p("-home-user-repo", "abc-123.jsonl"), stProjectsDir, &SessionKey{ProjectKey: "-home-user-repo", SessionID: "abc-123"}},
		{"subagent transcript", p("-home-user-repo", "abc-123", "subagents", "agent-xyz.jsonl"), stProjectsDir,
			&SessionKey{ProjectKey: "-home-user-repo", SessionID: "abc-123", Subpath: "subagents/agent-xyz"}},
		{"nested subagent", p("proj", "sess", "subagents", "nested", "agent-1.jsonl"), stProjectsDir,
			&SessionKey{ProjectKey: "proj", SessionID: "sess", Subpath: "subagents/nested/agent-1"}},
		{"outside projects dir", filepath.Join(string(filepath.Separator), "elsewhere", "proj", "sess.jsonl"), stProjectsDir, nil},
		{"too few parts", p("proj-only.jsonl"), stProjectsDir, nil},
		{"three parts", p("proj", "sess", "weird.jsonl"), stProjectsDir, nil},
		{"main without .jsonl", p("proj", "sess.txt"), stProjectsDir, nil},
		{"projects dir itself", stProjectsDir, stProjectsDir, nil},
		{"trailing separator main", p("-home-user-repo", "abc-123.jsonl"), stProjectsDir + string(filepath.Separator),
			&SessionKey{ProjectKey: "-home-user-repo", SessionID: "abc-123"}},
		{"trailing separator subagent", p("-home-user-repo", "abc-123", "subagents", "agent-xyz.jsonl"), stProjectsDir + string(filepath.Separator),
			&SessionKey{ProjectKey: "-home-user-repo", SessionID: "abc-123", Subpath: "subagents/agent-xyz"}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got := filePathToSessionKey(tc.path, tc.projectsDir)
			if !reflect.DeepEqual(got, tc.want) {
				t.Errorf("filePathToSessionKey(%q) = %+v, want %+v", tc.path, got, tc.want)
			}
		})
	}
}

func TestStoreGetProjectsDirFor(t *testing.T) {
	ambient := filepath.Join(t.TempDir(), "ambient")
	custom := filepath.Join(t.TempDir(), "custom")
	t.Setenv("CLAUDE_CONFIG_DIR", ambient)
	if got := getProjectsDirFor(map[string]string{"CLAUDE_CONFIG_DIR": custom}); got != filepath.Join(custom, "projects") {
		t.Errorf("override = %q", got)
	}
	for _, env := range []map[string]string{nil, {}, {"CLAUDE_CONFIG_DIR": ""}} {
		if got := getProjectsDirFor(env); got != filepath.Join(ambient, "projects") {
			t.Errorf("getProjectsDirFor(%v) = %q", env, got)
		}
	}
}

// ---------------------------------------------------------------------------
// transcriptMirrorBatcher
// ---------------------------------------------------------------------------

type stMirrorErrors struct {
	mu   sync.Mutex
	keys []*SessionKey
	errs []string
}

func (e *stMirrorErrors) onError(key *SessionKey, err string) {
	e.mu.Lock()
	defer e.mu.Unlock()
	e.keys = append(e.keys, key)
	e.errs = append(e.errs, err)
}

func (e *stMirrorErrors) snapshot() ([]*SessionKey, []string) {
	e.mu.Lock()
	defer e.mu.Unlock()
	return append([]*SessionKey(nil), e.keys...), append([]string(nil), e.errs...)
}

func stBatcher(store SessionStore, errs *stMirrorErrors) *transcriptMirrorBatcher {
	var onError func(*SessionKey, string)
	if errs != nil {
		onError = errs.onError
	}
	return newTranscriptMirrorBatcher(store, stProjectsDir, onError, SessionStoreFlushBatched)
}

func TestMirrorBatcherEnqueueThenFlush(t *testing.T) {
	store := newStRecordingStore()
	b := stBatcher(store, nil)
	b.enqueue(stMainPath("proj", "sess"), []SessionStoreEntry{{"type": "user", "n": 1}})
	b.enqueue(stMainPath("proj", "sess"), []SessionStoreEntry{{"type": "assistant", "n": 2}})
	if len(store.calls()) != 0 {
		t.Fatal("flushed before flush()")
	}
	b.flush()
	calls := store.calls()
	if len(calls) != 1 {
		t.Fatalf("append calls = %d, want 1 (coalesced)", len(calls))
	}
	if calls[0].key != (SessionKey{ProjectKey: "proj", SessionID: "sess"}) {
		t.Errorf("key = %+v", calls[0].key)
	}
	if !reflect.DeepEqual(calls[0].entries, []SessionStoreEntry{{"type": "user", "n": 1}, {"type": "assistant", "n": 2}}) {
		t.Errorf("entries = %v", calls[0].entries)
	}
	b.flush()
	if len(store.calls()) != 1 {
		t.Error("second flush with nothing pending appended")
	}
}

func TestMirrorBatcherEmptyEntriesSkipAppend(t *testing.T) {
	store := newStRecordingStore()
	b := stBatcher(store, nil)
	b.enqueue(stMainPath("proj", "sess"), nil)
	b.enqueue(stMainPath("proj", "sess"), []SessionStoreEntry{})
	b.flush()
	if len(store.calls()) != 0 {
		t.Errorf("append for an empty batch: %+v", store.calls())
	}
}

func TestMirrorBatcherCoalescesPerFilePathInOrder(t *testing.T) {
	store := newStRecordingStore()
	b := stBatcher(store, nil)
	b.enqueue(stMainPath("p", "a"), []SessionStoreEntry{{"type": "x", "n": 1}})
	b.enqueue(stMainPath("p", "b"), []SessionStoreEntry{{"type": "x", "n": 2}})
	b.enqueue(stMainPath("p", "a"), []SessionStoreEntry{{"type": "x", "n": 3}})
	b.enqueue(filepath.Join(stProjectsDir, "p", "a", "subagents", "agent-1.jsonl"), []SessionStoreEntry{{"type": "x", "n": 4}})
	b.flush()
	calls := store.calls()
	if len(calls) != 3 {
		t.Fatalf("calls = %+v", calls)
	}
	ns := func(c stAppendCall) []any {
		var out []any
		for _, e := range c.entries {
			out = append(out, e["n"])
		}
		return out
	}
	if calls[0].key.SessionID != "a" || !reflect.DeepEqual(ns(calls[0]), []any{1, 3}) {
		t.Errorf("first call = %+v", calls[0])
	}
	if calls[1].key.SessionID != "b" || !reflect.DeepEqual(ns(calls[1]), []any{2}) {
		t.Errorf("second call = %+v", calls[1])
	}
	if calls[2].key != (SessionKey{ProjectKey: "p", SessionID: "a", Subpath: "subagents/agent-1"}) {
		t.Errorf("third call key = %+v", calls[2].key)
	}
}

func TestMirrorBatcherThresholdTriggersBackgroundFlush(t *testing.T) {
	t.Run("entries", func(t *testing.T) {
		store := newStRecordingStore()
		b := stBatcher(store, nil)
		b.maxPendingEntries = 5
		b.enqueue(stMainPath("proj", "sess"), make([]SessionStoreEntry, 5))
		time.Sleep(20 * time.Millisecond)
		if len(store.calls()) != 0 {
			t.Fatal("flushed at the threshold, want only above it")
		}
		b.enqueue(stMainPath("proj", "sess"), []SessionStoreEntry{{"type": "x"}})
		qtEventually(t, "background flush", func() bool { return len(store.calls()) == 1 })
		if n := len(store.calls()[0].entries); n != 6 {
			t.Errorf("flushed %d entries, want 6", n)
		}
		b.close()
	})
	t.Run("bytes", func(t *testing.T) {
		store := newStRecordingStore()
		b := stBatcher(store, nil)
		b.maxPendingBytes = 100
		b.enqueue(stMainPath("proj", "sess"), []SessionStoreEntry{{"type": "x", "blob": strings.Repeat("a", 200)}})
		qtEventually(t, "background flush", func() bool { return len(store.calls()) == 1 })
		b.close()
	})
}

func TestMirrorBatcherFlushModesAndDefaults(t *testing.T) {
	if mirrorMaxPendingEntries != 500 || mirrorMaxPendingBytes != 1<<20 || mirrorAppendMaxAttempts != 3 || mirrorSendTimeout != 60*time.Second {
		t.Errorf("defaults = %d entries, %d bytes, %d attempts, %v timeout", mirrorMaxPendingEntries, mirrorMaxPendingBytes, mirrorAppendMaxAttempts, mirrorSendTimeout)
	}
	if !reflect.DeepEqual(mirrorAppendBackoff, []time.Duration{200 * time.Millisecond, 800 * time.Millisecond}) {
		t.Errorf("backoff = %v, want [200ms 800ms]", mirrorAppendBackoff)
	}
	env := map[string]string{"CLAUDE_CONFIG_DIR": filepath.Dir(stProjectsDir)}
	for _, tc := range []struct {
		mode           SessionStoreFlushMode
		entries, bytes int
	}{
		{"", mirrorMaxPendingEntries, mirrorMaxPendingBytes},
		{SessionStoreFlushBatched, mirrorMaxPendingEntries, mirrorMaxPendingBytes},
		{SessionStoreFlushEager, 0, 0},
	} {
		b := buildMirrorBatcher(NewInMemorySessionStore(), nil, env, nil, tc.mode)
		if b.maxPendingEntries != tc.entries || b.maxPendingBytes != tc.bytes {
			t.Errorf("mode %q: thresholds %d/%d", tc.mode, b.maxPendingEntries, b.maxPendingBytes)
		}
		if b.projectsDir != stProjectsDir {
			t.Errorf("mode %q: projectsDir = %q, want %q", tc.mode, b.projectsDir, stProjectsDir)
		}
	}
	m := &materializedResume{configDir: filepath.Join(t.TempDir(), "cfg"), resumeSessionID: "x"}
	if b := buildMirrorBatcher(NewInMemorySessionStore(), m, env, nil, ""); b.projectsDir != filepath.Join(m.configDir, "projects") {
		t.Errorf("materialized projectsDir = %q", b.projectsDir)
	}
}

func TestMirrorBatcherEagerFlushesPerFrame(t *testing.T) {
	store := newStRecordingStore()
	b := buildMirrorBatcher(store, nil, map[string]string{"CLAUDE_CONFIG_DIR": filepath.Dir(stProjectsDir)}, nil, SessionStoreFlushEager)
	b.enqueue(stMainPath("proj", "sess"), []SessionStoreEntry{{"type": "user", "n": 1}})
	qtEventually(t, "first eager flush", func() bool { return len(store.calls()) == 1 })
	b.enqueue(stMainPath("proj", "sess"), []SessionStoreEntry{{"type": "assistant", "n": 2}})
	qtEventually(t, "second eager flush", func() bool { return len(store.calls()) == 2 })
	b.close()
	calls := store.calls()
	if calls[0].entries[0]["n"] != 1 || calls[1].entries[0]["n"] != 2 {
		t.Errorf("calls = %+v", calls)
	}
}

func TestMirrorBatcherRetriesThenSucceeds(t *testing.T) {
	stFastBackoff(t)
	store := &stFailingStore{InMemorySessionStore: NewInMemorySessionStore(), err: errors.New("transient"), failUntil: 2}
	errs := &stMirrorErrors{}
	b := stBatcher(store, errs)
	b.enqueue(stMainPath("proj", "sess"), []SessionStoreEntry{{"type": "x"}})
	b.flush()
	if store.attemptCount() != 3 {
		t.Errorf("attempts = %d, want 3", store.attemptCount())
	}
	if _, e := errs.snapshot(); len(e) != 0 {
		t.Errorf("mirror errors reported: %v", e)
	}
	if got := stMustLoad(t, store.InMemorySessionStore, SessionKey{ProjectKey: "proj", SessionID: "sess"}); !reflect.DeepEqual(got, []SessionStoreEntry{{"type": "x"}}) {
		t.Errorf("stored = %v", got)
	}
}

func TestMirrorBatcherRetriesExhaustedReportsOnce(t *testing.T) {
	stFastBackoff(t)
	store := &stFailingStore{InMemorySessionStore: NewInMemorySessionStore(), err: errors.New("boom")}
	errs := &stMirrorErrors{}
	b := stBatcher(store, errs)
	b.enqueue(stMainPath("proj", "sess"), []SessionStoreEntry{{"type": "x"}})
	b.flush() // must not panic or return an error
	if store.attemptCount() != 3 {
		t.Errorf("attempts = %d, want 3", store.attemptCount())
	}
	keys, e := errs.snapshot()
	if len(e) != 1 || !strings.Contains(e[0], "boom") {
		t.Fatalf("mirror errors = %v", e)
	}
	if keys[0] == nil || *keys[0] != (SessionKey{ProjectKey: "proj", SessionID: "sess"}) {
		t.Errorf("error key = %+v", keys[0])
	}
}

// stBlockingStore's Append blocks until released (ignoring ctx, like an
// adapter wrapping non-cancellable I/O) or, with honorCtx, until ctx ends.
type stBlockingStore struct {
	*InMemorySessionStore
	release  chan struct{}
	honorCtx bool
	calls    atomic.Int32
	inFlight atomic.Int32
	maxIn    atomic.Int32
}

func (s *stBlockingStore) Append(ctx context.Context, _ SessionKey, _ []SessionStoreEntry) error {
	s.calls.Add(1)
	n := s.inFlight.Add(1)
	defer s.inFlight.Add(-1)
	for {
		m := s.maxIn.Load()
		if n <= m || s.maxIn.CompareAndSwap(m, n) {
			break
		}
	}
	if s.honorCtx {
		select {
		case <-ctx.Done():
			return ctx.Err()
		case <-s.release:
			return nil
		}
	}
	<-s.release
	return nil
}

func TestMirrorBatcherTimeoutIsNotRetried(t *testing.T) {
	for _, honorCtx := range []bool{false, true} {
		t.Run(fmt.Sprintf("honorCtx=%v", honorCtx), func(t *testing.T) {
			prev := mirrorAppendBackoff
			// A retry would sleep this long, making the flush overrun the check below.
			mirrorAppendBackoff = []time.Duration{5 * time.Second, 5 * time.Second}
			t.Cleanup(func() { mirrorAppendBackoff = prev })

			store := &stBlockingStore{InMemorySessionStore: NewInMemorySessionStore(), release: make(chan struct{}), honorCtx: honorCtx}
			t.Cleanup(func() { close(store.release) })
			errs := &stMirrorErrors{}
			b := stBatcher(store, errs)
			b.sendTimeout = 50 * time.Millisecond
			b.enqueue(stMainPath("proj", "sess"), []SessionStoreEntry{{"type": "x"}})

			start := time.Now()
			b.flush()
			if elapsed := time.Since(start); elapsed > 2*time.Second {
				t.Errorf("flush took %v; a timed-out append was retried", elapsed)
			}
			if store.calls.Load() != 1 || store.maxIn.Load() != 1 {
				t.Errorf("append calls = %d (max in flight %d), want 1", store.calls.Load(), store.maxIn.Load())
			}
			if _, e := errs.snapshot(); len(e) != 1 || !strings.Contains(e[0], "timed out") {
				t.Errorf("mirror errors = %v", e)
			}
		})
	}
}

func TestMirrorBatcherAppendPanicIsContained(t *testing.T) {
	stFastBackoff(t)
	store := &stPanicStore{InMemorySessionStore: NewInMemorySessionStore()}
	errs := &stMirrorErrors{}
	b := stBatcher(store, errs)
	b.enqueue(stMainPath("proj", "sess"), []SessionStoreEntry{{"type": "x"}})
	b.flush()
	if _, e := errs.snapshot(); len(e) != 1 || !strings.Contains(e[0], "panicked") {
		t.Errorf("mirror errors = %v", e)
	}

	// A panicking onError callback does not escape drain either.
	b2 := newTranscriptMirrorBatcher(store, stProjectsDir, func(*SessionKey, string) { panic("callback boom") }, SessionStoreFlushBatched)
	b2.enqueue(stMainPath("proj", "sess"), []SessionStoreEntry{{"type": "x"}})
	b2.flush()
}

type stPanicStore struct{ *InMemorySessionStore }

func (s *stPanicStore) Append(context.Context, SessionKey, []SessionStoreEntry) error {
	panic("adapter boom")
}

func TestMirrorBatcherUnknownPathDropped(t *testing.T) {
	store := newStRecordingStore()
	errs := &stMirrorErrors{}
	b := stBatcher(store, errs)
	b.enqueue(filepath.Join(string(filepath.Separator), "elsewhere", "x.jsonl"), []SessionStoreEntry{{"type": "x"}})
	b.flush()
	if len(store.calls()) != 0 {
		t.Errorf("appended for an unmapped path: %+v", store.calls())
	}
	if _, e := errs.snapshot(); len(e) != 0 {
		t.Errorf("errors for an unmapped path: %v", e)
	}
}

func TestMirrorBatcherCloseFlushesPending(t *testing.T) {
	store := newStRecordingStore()
	b := stBatcher(store, nil)
	b.enqueue(stMainPath("proj", "sess"), []SessionStoreEntry{{"type": "x"}})
	b.close()
	if len(store.calls()) != 1 {
		t.Errorf("calls after close = %d", len(store.calls()))
	}
}

// stGateStore blocks every Append until gate is closed and records the
// "n" of each entry in append order.
type stGateStore struct {
	*InMemorySessionStore
	gate    chan struct{}
	entered chan struct{}
	mu      sync.Mutex
	order   []any
}

func (s *stGateStore) Append(_ context.Context, _ SessionKey, entries []SessionStoreEntry) error {
	select {
	case s.entered <- struct{}{}:
	default:
	}
	<-s.gate
	s.mu.Lock()
	defer s.mu.Unlock()
	for _, e := range entries {
		s.order = append(s.order, e["n"])
	}
	return nil
}

func (s *stGateStore) appended() []any {
	s.mu.Lock()
	defer s.mu.Unlock()
	return append([]any(nil), s.order...)
}

func TestMirrorBatcherEagerFlushesDoNotInterleave(t *testing.T) {
	store := &stGateStore{InMemorySessionStore: NewInMemorySessionStore(), gate: make(chan struct{}), entered: make(chan struct{}, 4)}
	b := stBatcher(store, nil)
	b.maxPendingEntries = 0 // every enqueue triggers a background flush
	b.enqueue(stMainPath("proj", "sess"), []SessionStoreEntry{{"type": "x", "n": 1}})
	select {
	case <-store.entered:
	case <-time.After(qtWait):
		t.Fatal("first flush never reached Append")
	}
	b.enqueue(stMainPath("proj", "sess"), []SessionStoreEntry{{"type": "x", "n": 2}})
	close(store.gate)
	b.close()
	if got := store.appended(); !reflect.DeepEqual(got, []any{1, 2}) {
		t.Errorf("appended = %v, want [1 2] (no duplicates, enqueue order)", got)
	}
}

func TestMirrorBatcherFlushWaitsForInflightEagerFlush(t *testing.T) {
	store := &stGateStore{InMemorySessionStore: NewInMemorySessionStore(), gate: make(chan struct{}), entered: make(chan struct{}, 4)}
	b := stBatcher(store, nil)
	b.maxPendingEntries = 1
	b.enqueue(stMainPath("proj", "sess"), []SessionStoreEntry{{"type": "x", "n": 1}, {"type": "x", "n": 2}})
	<-store.entered
	b.enqueue(stMainPath("proj", "sess"), []SessionStoreEntry{{"type": "x", "n": 3}})
	done := make(chan struct{})
	go func() { b.flush(); close(done) }()
	time.Sleep(10 * time.Millisecond)
	close(store.gate)
	select {
	case <-done:
	case <-time.After(qtWait):
		t.Fatal("flush did not return")
	}
	b.close()
	if got := store.appended(); !reflect.DeepEqual(got, []any{1, 2, 3}) {
		t.Errorf("append order = %v, want [1 2 3]", got)
	}
}

// ---------------------------------------------------------------------------
// FoldSessionSummary / summaryEntryToSDKInfo (test_session_summary.py)
// ---------------------------------------------------------------------------

const stDir = "/workspace/project"

var stSummaryKey = SessionKey{ProjectKey: ProjectKeyForDirectory(stDir), SessionID: "11111111-1111-4111-8111-111111111111"}

func stSumUser(content any, ts string, extra ...any) SessionStoreEntry {
	if ts == "" {
		ts = "2024-01-01T00:00:00.000Z"
	}
	e := SessionStoreEntry{"type": "user", "timestamp": ts, "message": map[string]any{"role": "user", "content": content}}
	for i := 0; i+1 < len(extra); i += 2 {
		e[extra[i].(string)] = extra[i+1]
	}
	return e
}

func TestFoldSessionSummaryInitFromNil(t *testing.T) {
	s := FoldSessionSummary(nil, stSummaryKey, nil)
	if s.SessionID != stSummaryKey.SessionID || s.Mtime != 0 || s.Data == nil || len(s.Data) != 0 {
		t.Errorf("summary = %+v", s)
	}
}

func TestFoldSessionSummarySetOnceFields(t *testing.T) {
	s := FoldSessionSummary(nil, stSummaryKey, []SessionStoreEntry{
		{"type": "x", "timestamp": "2024-01-01T00:00:00.000Z", "cwd": "/a", "isSidechain": false},
		{"type": "x", "timestamp": "2024-01-01T00:00:05.000Z", "cwd": "/b"},
	})
	check := func(s SessionSummaryEntry) {
		t.Helper()
		if ms, _ := summaryInt64(s.Data, "created_at"); ms != 1704067200000 {
			t.Errorf("created_at = %v", s.Data["created_at"])
		}
		if s.Data["cwd"] != "/a" || s.Data["is_sidechain"] != false {
			t.Errorf("data = %v", s.Data)
		}
	}
	check(s)
	s2 := FoldSessionSummary(&s, stSummaryKey, []SessionStoreEntry{
		{"type": "x", "timestamp": "2024-01-02T00:00:00.000Z", "cwd": "/c", "isSidechain": true},
	})
	check(s2)
}

func TestFoldSessionSummaryLastWins(t *testing.T) {
	s := FoldSessionSummary(nil, stSummaryKey, []SessionStoreEntry{
		{"type": "x", "timestamp": "2024-01-01T00:00:00Z", "customTitle": "t1", "gitBranch": "main"},
		{"type": "x", "timestamp": "2024-01-01T00:00:01Z", "customTitle": "t2"},
	})
	if s.Data["custom_title"] != "t2" || s.Data["git_branch"] != "main" {
		t.Errorf("data = %v", s.Data)
	}
	s2 := FoldSessionSummary(&s, stSummaryKey, []SessionStoreEntry{
		{"type": "x", "aiTitle": "ai", "lastPrompt": "lp", "summary": "sm", "gitBranch": "dev"},
	})
	want := map[string]any{"custom_title": "t2", "ai_title": "ai", "last_prompt": "lp", "summary_hint": "sm", "git_branch": "dev"}
	for k, v := range want {
		if s2.Data[k] != v {
			t.Errorf("%s = %v, want %v", k, s2.Data[k], v)
		}
	}
}

func TestFoldSessionSummaryMtimeNotDerivedFromEntries(t *testing.T) {
	s := FoldSessionSummary(nil, stSummaryKey, []SessionStoreEntry{
		{"type": "x", "timestamp": "2024-01-01T00:00:05.000Z"},
		{"type": "x", "timestamp": "2024-01-01T00:00:01.000Z"},
	})
	if s.Mtime != 0 {
		t.Errorf("new summary mtime = %d, want 0", s.Mtime)
	}
	prev := SessionSummaryEntry{SessionID: stSummaryKey.SessionID, Mtime: 42, Data: map[string]any{}}
	if s2 := FoldSessionSummary(&prev, stSummaryKey, []SessionStoreEntry{{"type": "x", "timestamp": "2024-01-01T00:00:10.000Z"}}); s2.Mtime != 42 {
		t.Errorf("carried mtime = %d, want 42", s2.Mtime)
	}
}

func TestFoldSessionSummaryTagSetAndClear(t *testing.T) {
	s := FoldSessionSummary(nil, stSummaryKey, []SessionStoreEntry{{"type": "tag", "tag": "wip"}})
	if s.Data["tag"] != "wip" {
		t.Fatalf("tag = %v", s.Data["tag"])
	}
	if s2 := FoldSessionSummary(&s, stSummaryKey, []SessionStoreEntry{{"type": "tag", "tag": ""}}); s2.Data["tag"] != nil {
		t.Errorf("cleared tag = %v", s2.Data["tag"])
	}
	// Non-tag entries with a "tag" key (tool_use input) are ignored.
	if s3 := FoldSessionSummary(&s, stSummaryKey, []SessionStoreEntry{{"type": "user", "tag": "ignored"}}); s3.Data["tag"] != "wip" {
		t.Errorf("tag = %v, want wip", s3.Data["tag"])
	}
}

func TestFoldSessionSummarySidechain(t *testing.T) {
	s := FoldSessionSummary(nil, stSummaryKey, []SessionStoreEntry{{"type": "x", "timestamp": "2024-01-01T00:00:00Z", "isSidechain": true}})
	if s.Data["is_sidechain"] != true {
		t.Errorf("is_sidechain = %v", s.Data["is_sidechain"])
	}
	// Latched on entry 0 even when it has no timestamp.
	s = FoldSessionSummary(nil, stSummaryKey, []SessionStoreEntry{
		{"type": "user", "isSidechain": true},
		{"type": "x", "timestamp": "2024-01-01T00:00:00Z"},
	})
	if s.Data["is_sidechain"] != true {
		t.Errorf("is_sidechain = %v", s.Data["is_sidechain"])
	}
	if ms, _ := summaryInt64(s.Data, "created_at"); ms != 1704067200000 {
		t.Errorf("created_at = %v", s.Data["created_at"])
	}
}

func TestFoldSessionSummaryFirstPrompt(t *testing.T) {
	s := FoldSessionSummary(nil, stSummaryKey, []SessionStoreEntry{
		stSumUser("ignored meta", "", "isMeta", true),
		stSumUser("ignored compact", "", "isCompactSummary", true),
		stSumUser([]any{map[string]any{"type": "tool_result", "tool_use_id": "x", "content": "res"}}, ""),
		stSumUser("real first", ""),
		stSumUser("not me", ""),
	})
	if s.Data["first_prompt"] != "real first" || s.Data["first_prompt_locked"] != true {
		t.Errorf("data = %v", s.Data)
	}

	s = FoldSessionSummary(nil, stSummaryKey, []SessionStoreEntry{
		stSumUser("<command-name>/init</command-name> stuff", ""),
		stSumUser("<command-name>/second</command-name>", ""),
	})
	if s.Data["first_prompt_locked"] == true || s.Data["command_fallback"] != "/init" {
		t.Errorf("command fallback data = %v", s.Data)
	}
	s2 := FoldSessionSummary(&s, stSummaryKey, []SessionStoreEntry{stSumUser("now real", "")})
	if s2.Data["first_prompt"] != "now real" || s2.Data["first_prompt_locked"] != true {
		t.Errorf("locked later = %v", s2.Data)
	}

	s = FoldSessionSummary(nil, stSummaryKey, []SessionStoreEntry{stSumUser("<local-command-stdout> some output", ""), stSumUser("hello", "")})
	if s.Data["first_prompt"] != "hello" {
		t.Errorf("skip pattern: first_prompt = %v", s.Data["first_prompt"])
	}

	s = FoldSessionSummary(nil, stSummaryKey, []SessionStoreEntry{stSumUser(strings.Repeat("x", 300), "")})
	fp, _ := s.Data["first_prompt"].(string)
	if len([]rune(fp)) > 201 || !strings.HasSuffix(fp, "\u2026") {
		t.Errorf("truncated first prompt = %q", fp)
	}
}

func TestFoldSessionSummaryPrevNotMutated(t *testing.T) {
	prev := SessionSummaryEntry{SessionID: "a", Mtime: 5, Data: map[string]any{}}
	FoldSessionSummary(&prev, stSummaryKey, []SessionStoreEntry{{"type": "x", "customTitle": "t"}})
	if prev.SessionID != "a" || prev.Mtime != 5 || len(prev.Data) != 0 {
		t.Errorf("prev mutated: %+v", prev)
	}
}

func TestFoldSummaryEntryToSDKInfo(t *testing.T) {
	if summaryEntryToSDKInfo(SessionSummaryEntry{SessionID: "s", Mtime: 1, Data: map[string]any{"is_sidechain": true, "custom_title": "t"}}, "") != nil {
		t.Error("sidechain summary produced info")
	}
	if summaryEntryToSDKInfo(SessionSummaryEntry{SessionID: "s", Mtime: 1, Data: map[string]any{}}, "") != nil {
		t.Error("empty summary produced info")
	}

	data := map[string]any{
		"first_prompt": "fp", "first_prompt_locked": true, "command_fallback": "/cmd",
		"summary_hint": "sh", "last_prompt": "lp", "ai_title": "ai", "custom_title": "ct",
	}
	base := SessionSummaryEntry{SessionID: "s", Mtime: 1, Data: data}
	steps := []struct {
		remove, wantSummary, wantTitle, wantFirst string
		unlock                                    bool
	}{
		{"", "ct", "ct", "fp", false},
		{"custom_title", "ai", "ai", "fp", false},
		{"ai_title", "lp", "", "fp", false},
		{"last_prompt", "sh", "", "fp", false},
		{"summary_hint", "fp", "", "fp", false},
		{"", "/cmd", "", "/cmd", true},
	}
	for _, st := range steps {
		if st.remove != "" {
			delete(data, st.remove)
		}
		if st.unlock {
			data["first_prompt_locked"] = false
		}
		info := summaryEntryToSDKInfo(base, "")
		if info == nil || info.Summary != st.wantSummary || info.CustomTitle != st.wantTitle || info.FirstPrompt != st.wantFirst {
			t.Errorf("after removing %q: info = %+v", st.remove, info)
		}
	}

	if info := summaryEntryToSDKInfo(SessionSummaryEntry{SessionID: "s", Mtime: 1, Data: map[string]any{"custom_title": "t"}}, "/proj"); info == nil || info.Cwd != "/proj" {
		t.Errorf("cwd fallback = %+v", info)
	}
	if info := summaryEntryToSDKInfo(SessionSummaryEntry{SessionID: "s", Mtime: 1, Data: map[string]any{"custom_title": "t", "cwd": "/own"}}, "/proj"); info == nil || info.Cwd != "/own" {
		t.Errorf("own cwd = %+v", info)
	}

	info := summaryEntryToSDKInfo(SessionSummaryEntry{SessionID: "s", Mtime: 99, Data: map[string]any{
		"custom_title": "t", "git_branch": "main", "tag": "wip", "created_at": float64(50),
	}}, "")
	if info == nil || info.SessionID != "s" || info.LastModified != 99 || info.GitBranch != "main" || info.Tag != "wip" ||
		info.CreatedAt == nil || *info.CreatedAt != 50 || info.FileSize != nil {
		t.Errorf("passthrough info = %+v", info)
	}
}

func TestFoldInMemoryListSessionSummaries(t *testing.T) {
	ctx := context.Background()
	pk := stSummaryKey.ProjectKey
	s := NewInMemorySessionStore()
	stMustAppend(t, s, SessionKey{ProjectKey: pk, SessionID: "a"}, stSumUser("hello a", "2024-01-01T00:00:00Z"))
	stMustAppend(t, s, SessionKey{ProjectKey: pk, SessionID: "a"}, SessionStoreEntry{"type": "x", "customTitle": "Title A"})
	stMustAppend(t, s, SessionKey{ProjectKey: pk, SessionID: "b"}, stSumUser("hello b", "2024-01-02T00:00:00Z"))
	stMustAppend(t, s, SessionKey{ProjectKey: pk, SessionID: "a", Subpath: "subagents/agent-1"}, stSumUser("sub prompt", ""), SessionStoreEntry{"type": "x", "customTitle": "sub"})
	summaries, _ := s.ListSessionSummaries(ctx, pk)
	by := map[string]SessionSummaryEntry{}
	for _, sm := range summaries {
		by[sm.SessionID] = sm
	}
	if len(by) != 2 || by["a"].Data["custom_title"] != "Title A" || by["a"].Data["first_prompt"] != "hello a" || by["b"].Data["first_prompt"] != "hello b" {
		t.Errorf("summaries = %+v", summaries)
	}
	if err := s.Delete(ctx, SessionKey{ProjectKey: pk, SessionID: "a"}); err != nil {
		t.Fatal(err)
	}
	if got, _ := s.ListSessionSummaries(ctx, pk); len(got) != 1 {
		t.Errorf("after delete = %+v", got)
	}
	stMustAppend(t, s, SessionKey{ProjectKey: "A", SessionID: "s"}, stSumUser("a", ""))
	stMustAppend(t, s, SessionKey{ProjectKey: "B", SessionID: "s"}, stSumUser("b", ""))
	for pk, want := range map[string]int{"A": 1, "B": 1, "C": 0} {
		if got, _ := s.ListSessionSummaries(ctx, pk); len(got) != want {
			t.Errorf("project %s summaries = %d, want %d", pk, len(got), want)
		}
	}
}

func TestFoldParityWithLiteParse(t *testing.T) {
	cases := map[string]struct {
		split   int
		entries []SessionStoreEntry
		cwd     string
	}{
		"full": {3, []SessionStoreEntry{
			stSumUser("<command-name>/clear</command-name>", "2024-01-01T00:00:00.000Z", "cwd", "/work", "gitBranch", "main"),
			stSumUser("ignored", "2024-01-01T00:00:01.000Z", "isMeta", true),
			stSumUser("real prompt here", "2024-01-01T00:00:02.000Z"),
			{"type": "assistant", "timestamp": "2024-01-01T00:00:03.000Z", "message": map[string]any{"content": []any{map[string]any{"type": "text", "text": "ok"}}}},
			{"type": "x", "timestamp": "2024-01-01T00:00:04.000Z", "aiTitle": "AI Named"},
			{"type": "tag", "timestamp": "2024-01-01T00:00:05.000Z", "tag": "wip"},
			{"type": "x", "timestamp": "2024-01-01T00:00:06.000Z", "customTitle": "User Named", "gitBranch": "feature"},
		}, "/work"},
		"first prompt only": {1, []SessionStoreEntry{stSumUser("just a prompt", "2024-02-01T00:00:00.000Z", "cwd", "/w")}, "/w"},
	}
	for name, tc := range cases {
		t.Run(name, func(t *testing.T) {
			sid := "22222222-2222-4222-8222-222222222222"
			k := SessionKey{ProjectKey: stSummaryKey.ProjectKey, SessionID: sid}
			folded := FoldSessionSummary(nil, k, tc.entries[:tc.split])
			folded = FoldSessionSummary(&folded, k, tc.entries[tc.split:])
			incremental := summaryEntryToSDKInfo(folded, tc.cwd)
			batch := parseSessionInfoFromLite(sid, jsonlToLite(entriesToJSONL(tc.entries), folded.Mtime), tc.cwd)
			if incremental == nil || batch == nil {
				t.Fatalf("incremental = %+v, batch = %+v", incremental, batch)
			}
			batch.FileSize = nil
			if !reflect.DeepEqual(incremental, batch) {
				t.Errorf("incremental = %s\nbatch       = %s", qtJSON(t, incremental), qtJSON(t, batch))
			}
		})
	}
}

// ---------------------------------------------------------------------------
// Store-backed session helpers (test_session_helpers_store.py,
// test_session_summary.py fast path)
// ---------------------------------------------------------------------------

func stPK() string { return ProjectKeyForDirectory(stDir) }

func stUser(text, uid string, parent any, sid string) SessionStoreEntry {
	return SessionStoreEntry{
		"type": "user", "uuid": uid, "parentUuid": parent, "sessionId": sid,
		"timestamp": "2024-01-01T00:00:00.000Z", "message": map[string]any{"role": "user", "content": text},
	}
}

func stAssistant(text, uid string, parent any, sid string) SessionStoreEntry {
	return SessionStoreEntry{
		"type": "assistant", "uuid": uid, "parentUuid": parent, "sessionId": sid,
		"timestamp": "2024-01-01T00:00:01.000Z", "message": map[string]any{"role": "assistant", "content": []any{map[string]any{"type": "text", "text": text}}},
	}
}

// stSeedChain appends n user/assistant pairs and returns their uuids.
func stSeedChain(t *testing.T, store SessionStore, sid string, n int) []string {
	t.Helper()
	var uuids []string
	var parent any
	var entries []SessionStoreEntry
	for i := range n {
		u, a := newUUID(), newUUID()
		entries = append(entries, stUser(fmt.Sprintf("prompt %d", i), u, parent, sid), stAssistant(fmt.Sprintf("reply %d", i), a, u, sid))
		uuids = append(uuids, u, a)
		parent = a
	}
	stMustAppend(t, store, SessionKey{ProjectKey: stPK(), SessionID: sid}, entries...)
	return uuids
}

func stIDs(infos []*SDKSessionInfo) []string {
	var ids []string
	for _, i := range infos {
		ids = append(ids, i.SessionID)
	}
	return ids
}

func stSet(ids ...string) map[string]bool {
	m := map[string]bool{}
	for _, id := range ids {
		m[id] = true
	}
	return m
}

func stList(t *testing.T, store SessionStore, limit, offset int) []*SDKSessionInfo {
	t.Helper()
	out, err := ListSessionsFromStore(context.Background(), store, stDir, limit, offset)
	if err != nil {
		t.Fatalf("ListSessionsFromStore: %v", err)
	}
	return out
}

func TestStoreListSessionsSeededSortedByMtime(t *testing.T) {
	store := NewInMemorySessionStore()
	a, b := newUUID(), newUUID()
	stSeedChain(t, store, a, 2)
	stSeedChain(t, store, b, 2)
	sessions := stList(t, store, 0, 0)
	if !reflect.DeepEqual(stSet(stIDs(sessions)...), stSet(a, b)) || len(sessions) != 2 {
		t.Fatalf("ids = %v", stIDs(sessions))
	}
	for _, s := range sessions {
		if s.Summary != "prompt 0" || s.FirstPrompt != "prompt 0" || s.Cwd != canonicalizePath(stDir) {
			t.Errorf("session = %+v", s)
		}
	}
	if sessions[0].LastModified < sessions[1].LastModified || sessions[0].SessionID != b {
		t.Errorf("not sorted by mtime desc: %+v", sessions)
	}
	if page := stList(t, store, 1, 1); len(page) != 1 || page[0].SessionID != a {
		t.Errorf("page = %v", stIDs(page))
	}
}

func TestStoreListSessionsLimitOffset(t *testing.T) {
	store := NewInMemorySessionStore()
	for range 3 {
		stSeedChain(t, store, newUUID(), 2)
	}
	if page := stList(t, store, 2, 1); len(page) != 2 {
		t.Errorf("page = %v", stIDs(page))
	}
	if page := stList(t, store, 0, 5); len(page) != 0 {
		t.Errorf("offset past end = %v", stIDs(page))
	}
}

func TestStoreListSessionsRequiresALister(t *testing.T) {
	if _, err := ListSessionsFromStore(context.Background(), &stMinimalStore{}, stDir, 0, 0); err == nil || !strings.Contains(err.Error(), "ListSessions") {
		t.Errorf("err = %v", err)
	}
}

func TestStoreListSessionsDropsSidechains(t *testing.T) {
	for name, mk := range map[string]func() SessionStore{
		"fast path": func() SessionStore { return NewInMemorySessionStore() },
		"slow path": func() SessionStore { return &stListOnlyStore{inner: NewInMemorySessionStore()} },
	} {
		t.Run(name, func(t *testing.T) {
			store := mk()
			normal, side := newUUID(), newUUID()
			stMustAppend(t, store, SessionKey{ProjectKey: stPK(), SessionID: normal}, stUser("hello world", newUUID(), nil, normal))
			e := stUser("internal", newUUID(), nil, side)
			e["isSidechain"] = true
			stMustAppend(t, store, SessionKey{ProjectKey: stPK(), SessionID: side}, e)
			sessions := stList(t, store, 0, 0)
			if !reflect.DeepEqual(stIDs(sessions), []string{normal}) {
				t.Errorf("ids = %v, want only %s", stIDs(sessions), normal)
			}
		})
	}
}

func TestStoreListSessionsSlowPathFiltersBeforePaging(t *testing.T) {
	store := newStHookStore()
	store.summaries = func(context.Context, string) ([]SessionSummaryEntry, error) { return nil, ErrNotImplemented }
	var valid []string
	for range 5 {
		sid := newUUID()
		stSeedChain(t, store, sid, 1)
		valid = append(valid, sid)
	}
	for range 3 {
		sc := newUUID()
		e := stUser("sidechain", newUUID(), nil, sc)
		e["isSidechain"] = true
		stMustAppend(t, store, SessionKey{ProjectKey: stPK(), SessionID: sc}, e)
	}
	page := stList(t, store, 5, 0)
	if !reflect.DeepEqual(stSet(stIDs(page)...), stSet(valid...)) {
		t.Errorf("page = %v, want the 5 valid sessions", stIDs(page))
	}
	page2 := stList(t, store, 5, 2)
	if len(page2) != 3 {
		t.Errorf("page2 = %v", stIDs(page2))
	}
	for _, id := range stIDs(page2) {
		if !stSet(valid...)[id] {
			t.Errorf("sidechain %s in page2", id)
		}
	}
}

func TestStoreListSessionsDoesNotMutateAdapterList(t *testing.T) {
	internal := []SessionStoreListEntry{{SessionID: "a", Mtime: 1}, {SessionID: "b", Mtime: 2}}
	store := &stListOnlyStore{inner: NewInMemorySessionStore(), listing: func(context.Context, string) ([]SessionStoreListEntry, error) {
		return internal, nil
	}}
	stList(t, store, 0, 0)
	if internal[0].SessionID != "a" || internal[1].SessionID != "b" {
		t.Errorf("adapter list reordered: %+v", internal)
	}
}

func TestStoreListSessionsLoadErrorDegradesRow(t *testing.T) {
	good, bad := newUUID(), newUUID()
	store := newStHookStore()
	store.summaries = func(context.Context, string) ([]SessionSummaryEntry, error) { return nil, ErrNotImplemented }
	store.load = func(ctx context.Context, key SessionKey) ([]SessionStoreEntry, error) {
		if key.SessionID == bad {
			return nil, errors.New("backend down")
		}
		return store.InMemorySessionStore.Load(ctx, key)
	}
	stSeedChain(t, store, good, 2)
	stSeedChain(t, store, bad, 2)
	by := map[string]*SDKSessionInfo{}
	for _, s := range stList(t, store, 0, 0) {
		by[s.SessionID] = s
	}
	if by[good] == nil || by[good].Summary != "prompt 0" {
		t.Errorf("good row = %+v", by[good])
	}
	if by[bad] == nil || by[bad].Summary != "" || by[bad].LastModified == 0 {
		t.Errorf("degraded row = %+v, want empty summary with mtime", by[bad])
	}
}

func TestStoreListSessionsLoadConcurrencyIsBounded(t *testing.T) {
	for _, mode := range []string{"slow path", "gap fill"} {
		t.Run(mode, func(t *testing.T) {
			var inFlight, peak atomic.Int32
			gate := make(chan struct{})
			store := newStHookStore()
			if mode == "slow path" {
				store.summaries = func(context.Context, string) ([]SessionSummaryEntry, error) { return nil, ErrNotImplemented }
			} else {
				store.summaries = func(context.Context, string) ([]SessionSummaryEntry, error) { return nil, nil }
			}
			store.load = func(ctx context.Context, key SessionKey) ([]SessionStoreEntry, error) {
				n := inFlight.Add(1)
				for {
					p := peak.Load()
					if n <= p || peak.CompareAndSwap(p, n) {
						break
					}
				}
				<-gate
				inFlight.Add(-1)
				return store.InMemorySessionStore.Load(ctx, key)
			}
			n := storeListLoadConcurrency * 3
			for i := range n {
				stMustAppend(t, store.InMemorySessionStore, SessionKey{ProjectKey: stPK(), SessionID: newUUID()}, SessionStoreEntry{"type": "user", "uuid": fmt.Sprintf("u%d", i)})
			}
			done := make(chan []*SDKSessionInfo, 1)
			go func() {
				out, _ := ListSessionsFromStore(context.Background(), store, stDir, 0, 0)
				done <- out
			}()
			qtEventually(t, "loader saturated", func() bool { return inFlight.Load() == storeListLoadConcurrency })
			time.Sleep(20 * time.Millisecond)
			if p := peak.Load(); p != storeListLoadConcurrency {
				t.Errorf("peak concurrent loads = %d, want %d", p, storeListLoadConcurrency)
			}
			close(gate)
			select {
			case <-done:
			case <-time.After(qtWait):
				t.Fatal("ListSessionsFromStore did not finish")
			}
			if p := peak.Load(); p > storeListLoadConcurrency {
				t.Errorf("peak concurrent loads = %d > %d", p, storeListLoadConcurrency)
			}
		})
	}
}

func TestStoreListSessionsFastPathSkipsLoad(t *testing.T) {
	store := newStHookStore()
	store.load = func(context.Context, SessionKey) ([]SessionStoreEntry, error) {
		t.Error("Load called on the fast path")
		return nil, nil
	}
	a, b := newUUID(), newUUID()
	stMustAppend(t, store.InMemorySessionStore, SessionKey{ProjectKey: stPK(), SessionID: a}, stSumUser("first a", "2024-01-01T00:00:00Z", "cwd", stDir))
	stMustAppend(t, store.InMemorySessionStore, SessionKey{ProjectKey: stPK(), SessionID: b}, stSumUser("first b", "2024-01-02T00:00:00Z", "cwd", stDir))
	sessions := stList(t, store, 0, 0)
	if len(sessions) != 2 || sessions[0].SessionID != b || sessions[0].Summary != "first b" || sessions[1].FirstPrompt != "first a" {
		t.Errorf("sessions = %+v", sessions)
	}
	if len(store.loads()) != 0 {
		t.Errorf("loads = %v", store.loads())
	}
}

func TestStoreListSessionsFastPathFiltersSidechainAndEmpty(t *testing.T) {
	store := NewInMemorySessionStore()
	main, side, empty := newUUID(), newUUID(), newUUID()
	stMustAppend(t, store, SessionKey{ProjectKey: stPK(), SessionID: main}, stSumUser("hello", "2024-01-01T00:00:00Z"))
	stMustAppend(t, store, SessionKey{ProjectKey: stPK(), SessionID: side}, SessionStoreEntry{"type": "user", "timestamp": "2024-01-01T00:00:00Z", "isSidechain": true, "message": map[string]any{"content": "x"}})
	stMustAppend(t, store, SessionKey{ProjectKey: stPK(), SessionID: empty}, SessionStoreEntry{"type": "x", "timestamp": "2024-01-01T00:00:00Z"})
	if ids := stIDs(stList(t, store, 0, 0)); !reflect.DeepEqual(ids, []string{main}) {
		t.Errorf("ids = %v", ids)
	}
}

func TestStoreListSessionsFastPathLimitOffset(t *testing.T) {
	store := NewInMemorySessionStore()
	var sids []string
	for i := range 5 {
		sid := newUUID()
		sids = append(sids, sid)
		stMustAppend(t, store, SessionKey{ProjectKey: stPK(), SessionID: sid}, stSumUser(fmt.Sprintf("p%d", i), fmt.Sprintf("2024-01-0%dT00:00:00Z", i+1)))
	}
	page := stList(t, store, 2, 1)
	if ids := stIDs(page); !reflect.DeepEqual(ids, []string{sids[3], sids[2]}) {
		t.Errorf("page = %v, want [%s %s]", ids, sids[3], sids[2])
	}
}

func TestStoreListSessionsNotImplementedFallsBackToLoad(t *testing.T) {
	store := newStHookStore()
	store.summaries = func(context.Context, string) ([]SessionSummaryEntry, error) {
		return nil, fmt.Errorf("wrapped: %w", ErrNotImplemented)
	}
	sid := newUUID()
	stMustAppend(t, store, SessionKey{ProjectKey: stPK(), SessionID: sid}, stSumUser("hi", "2024-01-01T00:00:00Z"))
	sessions := stList(t, store, 0, 0)
	if len(sessions) != 1 || sessions[0].Summary != "hi" {
		t.Errorf("sessions = %+v", sessions)
	}
	if len(store.loads()) != 1 {
		t.Errorf("loads = %v, want one per session", store.loads())
	}

	// Any other summary error is returned as is.
	store.summaries = func(context.Context, string) ([]SessionSummaryEntry, error) {
		return nil, errors.New("summary backend down")
	}
	if _, err := ListSessionsFromStore(context.Background(), store, stDir, 0, 0); err == nil || !strings.Contains(err.Error(), "summary backend down") {
		t.Errorf("err = %v", err)
	}
}

func TestStoreListSessionsMixedSessionsGapFilled(t *testing.T) {
	with, without := newUUID(), newUUID()
	store := newStHookStore()
	store.summaries = func(ctx context.Context, pk string) ([]SessionSummaryEntry, error) {
		full, _ := store.InMemorySessionStore.ListSessionSummaries(ctx, pk)
		var out []SessionSummaryEntry
		for _, s := range full {
			if s.SessionID == with {
				out = append(out, s)
			}
		}
		return out, nil
	}
	stMustAppend(t, store, SessionKey{ProjectKey: stPK(), SessionID: with}, stSumUser("has sidecar", "2024-01-02T00:00:00Z"))
	stMustAppend(t, store, SessionKey{ProjectKey: stPK(), SessionID: without}, stSumUser("no sidecar", "2024-01-01T00:00:00Z"))
	sessions := stList(t, store, 0, 0)
	by := map[string]*SDKSessionInfo{}
	for _, s := range sessions {
		by[s.SessionID] = s
	}
	if len(by) != 2 || by[with].Summary != "has sidecar" || by[without].Summary != "no sidecar" {
		t.Errorf("sessions = %+v", sessions)
	}
	if !reflect.DeepEqual(store.loads(), []string{without}) {
		t.Errorf("loads = %v, want only the session without a sidecar", store.loads())
	}
	if sessions[0].SessionID != without {
		t.Errorf("newest = %s, want %s (appended last)", sessions[0].SessionID, without)
	}
}

func TestStoreListSessionsGapFillBoundedByLimit(t *testing.T) {
	with := newUUID()
	store := newStHookStore()
	store.summaries = func(ctx context.Context, pk string) ([]SessionSummaryEntry, error) {
		full, _ := store.InMemorySessionStore.ListSessionSummaries(ctx, pk)
		var out []SessionSummaryEntry
		for _, s := range full {
			if s.SessionID == with {
				out = append(out, s)
			}
		}
		return out, nil
	}
	for i := range 5 {
		stMustAppend(t, store, SessionKey{ProjectKey: stPK(), SessionID: newUUID()}, stSumUser(fmt.Sprintf("without %d", i), fmt.Sprintf("2024-01-0%dT00:00:00Z", i+1)))
	}
	stMustAppend(t, store, SessionKey{ProjectKey: stPK(), SessionID: with}, stSumUser("with", "2024-01-10T00:00:00Z"))
	page := stList(t, store, 2, 0)
	if len(page) != 2 || page[0].SessionID != with {
		t.Errorf("page = %v", stIDs(page))
	}
	if n := len(store.loads()); n != 1 {
		t.Errorf("loads = %d, want 1 (only the placeholder on the page)", n)
	}
}

func TestStoreListSessionsSidechainSummaryDoesNotTakePageSlot(t *testing.T) {
	store := NewInMemorySessionStore()
	sids := []string{newUUID(), newUUID(), newUUID()}
	stMustAppend(t, store, SessionKey{ProjectKey: stPK(), SessionID: sids[2]}, stSumUser("real 2", "2024-01-01T00:00:00Z"))
	stMustAppend(t, store, SessionKey{ProjectKey: stPK(), SessionID: sids[1]}, stSumUser("real 1", "2024-01-02T00:00:00Z"))
	stMustAppend(t, store, SessionKey{ProjectKey: stPK(), SessionID: sids[0]}, SessionStoreEntry{"type": "user", "timestamp": "2024-01-03T00:00:00Z", "isSidechain": true, "message": map[string]any{"content": "x"}})
	if ids := stIDs(stList(t, store, 2, 0)); !reflect.DeepEqual(ids, []string{sids[1], sids[2]}) {
		t.Errorf("page = %v", ids)
	}
}

func TestStoreListSessionsStaleSidecarGapFilled(t *testing.T) {
	sid := newUUID()
	const stale, fresh = int64(1_704_067_260_000), int64(1_704_153_660_000)
	store := newStHookStore()
	store.summaries = func(_ context.Context, pk string) ([]SessionSummaryEntry, error) {
		if pk != stPK() {
			return nil, nil
		}
		return []SessionSummaryEntry{{SessionID: sid, Mtime: stale, Data: map[string]any{
			"custom_title": "old", "first_prompt": "old prompt", "first_prompt_locked": true, "created_at": stale,
		}}}, nil
	}
	stMustAppend(t, store, SessionKey{ProjectKey: stPK(), SessionID: sid},
		stSumUser("fresh prompt", "2024-01-02T00:00:00Z"), SessionStoreEntry{"type": "x", "timestamp": "2024-01-02T00:01:00Z", "customTitle": "fresh"})
	sessions := stList(t, store, 0, 0)
	if len(sessions) != 1 {
		t.Fatalf("sessions = %+v", sessions)
	}
	info := sessions[0]
	if info.SessionID != sid || info.CustomTitle != "fresh" || info.Summary != "fresh" || info.LastModified < fresh {
		t.Errorf("info = %+v", info)
	}
	if !reflect.DeepEqual(store.loads(), []string{sid}) {
		t.Errorf("loads = %v", store.loads())
	}
}

func TestStoreListSessionsFreshSidecarNotGapFilled(t *testing.T) {
	sid := newUUID()
	const t2 = int64(1_704_067_200_250)
	store := newStHookStore()
	store.listSessions = func(ctx context.Context, pk string) ([]SessionStoreListEntry, error) {
		full, _ := store.InMemorySessionStore.ListSessions(ctx, pk)
		for i := range full {
			full[i].Mtime = t2
		}
		return full, nil
	}
	store.summaries = func(ctx context.Context, pk string) ([]SessionSummaryEntry, error) {
		full, _ := store.InMemorySessionStore.ListSessionSummaries(ctx, pk)
		for i := range full {
			full[i].Mtime = t2
		}
		return full, nil
	}
	stMustAppend(t, store, SessionKey{ProjectKey: stPK(), SessionID: sid},
		stSumUser("fresh prompt", "2024-01-01T00:00:00.000Z"), SessionStoreEntry{"type": "x", "timestamp": "2024-01-01T00:00:00.000Z", "customTitle": "fresh"})
	sessions := stList(t, store, 0, 0)
	if len(sessions) != 1 || sessions[0].Summary != "fresh" || sessions[0].LastModified != t2 {
		t.Errorf("sessions = %+v", sessions)
	}
	if len(store.loads()) != 0 {
		t.Errorf("loads = %v, want none for a fresh sidecar", store.loads())
	}
}

func TestStoreListSessionsSummaryWithoutListingDropped(t *testing.T) {
	real, ghost := newUUID(), newUUID()
	store := newStHookStore()
	store.listSessions = func(ctx context.Context, pk string) ([]SessionStoreListEntry, error) {
		full, _ := store.InMemorySessionStore.ListSessions(ctx, pk)
		var out []SessionStoreListEntry
		for _, e := range full {
			if e.SessionID != ghost {
				out = append(out, e)
			}
		}
		return out, nil
	}
	stMustAppend(t, store, SessionKey{ProjectKey: stPK(), SessionID: real}, stSumUser("real", "2024-01-02T00:00:00Z"))
	stMustAppend(t, store, SessionKey{ProjectKey: stPK(), SessionID: ghost}, stSumUser("ghost", "2024-01-01T00:00:00Z"))
	if ids := stIDs(stList(t, store, 0, 0)); !reflect.DeepEqual(ids, []string{real}) {
		t.Errorf("ids = %v", ids)
	}
}

func TestStoreGetSessionInfoFromStore(t *testing.T) {
	ctx := context.Background()
	store := NewInMemorySessionStore()
	sid := newUUID()
	stSeedChain(t, store, sid, 2)

	info, err := GetSessionInfoFromStore(ctx, store, sid, stDir)
	if err != nil || info == nil {
		t.Fatalf("info = %+v, err = %v", info, err)
	}
	if info.SessionID != sid || info.Summary != "prompt 0" || info.CreatedAt == nil || *info.CreatedAt != 1704067200000 || info.Cwd != canonicalizePath(stDir) {
		t.Errorf("info = %+v", info)
	}
	if info, err := GetSessionInfoFromStore(ctx, store, newUUID(), stDir); info != nil || err != nil {
		t.Errorf("unknown session = %+v, %v", info, err)
	}
	if info, err := GetSessionInfoFromStore(ctx, store, "not-a-uuid", stDir); info != nil || err != nil {
		t.Errorf("non-uuid = %+v, %v", info, err)
	}

	if err := RenameSessionViaStore(ctx, store, sid, "My Title", stDir); err != nil {
		t.Fatal(err)
	}
	if err := TagSessionViaStore(ctx, store, sid, "exp", stDir); err != nil {
		t.Fatal(err)
	}
	info, _ = GetSessionInfoFromStore(ctx, store, sid, stDir)
	if info == nil || info.CustomTitle != "My Title" || info.Summary != "My Title" || info.Tag != "exp" {
		t.Errorf("after rename+tag = %+v", info)
	}
	// Load errors are returned.
	bad := newStHookStore()
	bad.load = func(context.Context, SessionKey) ([]SessionStoreEntry, error) { return nil, errors.New("backend down") }
	if _, err := GetSessionInfoFromStore(ctx, bad, sid, stDir); err == nil {
		t.Error("Load error swallowed")
	}
}

func TestStoreGetSessionMessagesFromStore(t *testing.T) {
	ctx := context.Background()
	store := NewInMemorySessionStore()
	sid := newUUID()
	uuids := stSeedChain(t, store, sid, 2)

	msgs, err := GetSessionMessagesFromStore(ctx, store, sid, stDir, 0, 0)
	if err != nil {
		t.Fatal(err)
	}
	if got := ssUUIDs(msgs); !reflect.DeepEqual(got, uuids) {
		t.Errorf("uuids = %v, want %v", got, uuids)
	}
	if msgs[0].Type != "user" || msgs[1].Type != "assistant" || msgs[0].SessionID != sid || msgs[0].ParentToolUseID != "" || msgs[0].ParentAgentID != "" {
		t.Errorf("messages = %+v %+v", msgs[0], msgs[1])
	}
	// Metadata entries from rename/tag are not messages.
	_ = RenameSessionViaStore(ctx, store, sid, "Title", stDir)
	_ = TagSessionViaStore(ctx, store, sid, "exp", stDir)
	if msgs, _ := GetSessionMessagesFromStore(ctx, store, sid, stDir, 0, 0); len(msgs) != 4 {
		t.Errorf("messages after rename/tag = %d", len(msgs))
	}
	if page, _ := GetSessionMessagesFromStore(ctx, store, sid, stDir, 2, 2); !reflect.DeepEqual(ssUUIDs(page), uuids[2:4]) {
		t.Errorf("page = %v", ssUUIDs(page))
	}
	if msgs, err := GetSessionMessagesFromStore(ctx, store, newUUID(), stDir, 0, 0); len(msgs) != 0 || err != nil {
		t.Errorf("unknown session = %v, %v", msgs, err)
	}
}

func TestStoreGetSessionMessagesParallelToolCalls(t *testing.T) {
	store := NewInMemorySessionStore()
	sid := newUUID()
	entries := []SessionStoreEntry{stUser("read them", "prompt", nil, sid)}
	for i := range 3 {
		call := stAssistant("", fmt.Sprintf("call-%d", i), entries[len(entries)-1]["uuid"], sid)
		call["message"] = map[string]any{"id": "msg_parallel", "role": "assistant", "content": []any{
			map[string]any{"type": "tool_use", "id": fmt.Sprintf("toolu_%d", i), "name": "Read", "input": map[string]any{}},
		}}
		entries = append(entries, call)
	}
	for i := range 3 {
		r := stUser("", fmt.Sprintf("result-%d", i), fmt.Sprintf("call-%d", i), sid)
		r["message"] = map[string]any{"role": "user", "content": []any{map[string]any{"type": "tool_result", "tool_use_id": fmt.Sprintf("toolu_%d", i), "content": "ok"}}}
		entries = append(entries, r)
	}
	entries = append(entries, stAssistant("done", "answer", "result-0", sid))
	stMustAppend(t, store, SessionKey{ProjectKey: stPK(), SessionID: sid}, entries...)
	msgs, _ := GetSessionMessagesFromStore(context.Background(), store, sid, stDir, 0, 0)
	want := []string{"prompt", "call-0", "call-1", "call-2", "result-1", "result-2", "result-0", "answer"}
	if got := ssUUIDs(msgs); !reflect.DeepEqual(got, want) {
		t.Errorf("uuids = %v, want %v", got, want)
	}
}

func TestStoreSubagentsFromStore(t *testing.T) {
	ctx := context.Background()
	store := NewInMemorySessionStore()
	sid := newUUID()
	stSeedChain(t, store, sid, 1)
	subKey := func(sp string) SessionKey { return SessionKey{ProjectKey: stPK(), SessionID: sid, Subpath: sp} }
	u, a := newUUID(), newUUID()
	stMustAppend(t, store, subKey("subagents/agent-abc123"), stUser("sub prompt", u, nil, sid), stAssistant("sub reply", a, u, sid))
	stMustAppend(t, store, subKey("subagents/workflows/run-1/agent-nested"), stUser("hi", newUUID(), nil, sid))
	stMustAppend(t, store, subKey("subagents/workflows/run-1/agent-abc123"), stUser("dup", newUUID(), nil, sid))
	stMustAppend(t, store, subKey("other/agent-ignored"), stUser("x", newUUID(), nil, sid))

	ids, err := ListSubagentsFromStore(ctx, store, sid, stDir)
	if err != nil {
		t.Fatal(err)
	}
	sort.Strings(ids)
	if !reflect.DeepEqual(ids, []string{"abc123", "nested"}) {
		t.Errorf("ids = %v (deduped, subagents/ only)", ids)
	}
	msgs, err := GetSubagentMessagesFromStore(ctx, store, sid, "abc123", stDir, 0, 0)
	if err != nil || !reflect.DeepEqual(ssUUIDs(msgs), []string{u, a}) {
		t.Errorf("abc123 messages = %v, %v", ssUUIDs(msgs), err)
	}
	if msgs, _ := GetSubagentMessagesFromStore(ctx, store, sid, "nested", stDir, 0, 0); len(msgs) != 1 {
		t.Errorf("nested messages = %d", len(msgs))
	}
	if msgs, _ := GetSubagentMessagesFromStore(ctx, store, sid, "missing", stDir, 0, 0); len(msgs) != 0 {
		t.Errorf("missing agent messages = %v", msgs)
	}
	if page, _ := GetSubagentMessagesFromStore(ctx, store, sid, "abc123", stDir, 1, 1); !reflect.DeepEqual(ssUUIDs(page), []string{a}) {
		t.Errorf("page = %v", ssUUIDs(page))
	}
	if ids, err := ListSubagentsFromStore(ctx, store, "not-a-uuid", stDir); len(ids) != 0 || err != nil {
		t.Errorf("non-uuid list = %v, %v", ids, err)
	}
	if msgs, err := GetSubagentMessagesFromStore(ctx, store, "not-a-uuid", "x", stDir, 0, 0); len(msgs) != 0 || err != nil {
		t.Errorf("non-uuid get = %v, %v", msgs, err)
	}
	if msgs, err := GetSubagentMessagesFromStore(ctx, store, sid, "", stDir, 0, 0); len(msgs) != 0 || err != nil {
		t.Errorf("empty agent id = %v, %v", msgs, err)
	}
}

func TestStoreSubagentParentIDsFromAgentMetadata(t *testing.T) {
	ctx := context.Background()
	cases := []struct {
		name               string
		entries            func(sid, u, a string) []SessionStoreEntry
		wantTool, wantAgnt string
		wantN              int
	}{
		{"metadata filtered, no ids", func(sid, u, _ string) []SessionStoreEntry {
			return []SessionStoreEntry{{"type": "agent_metadata", "name": "x"}, stUser("hi", u, nil, sid)}
		}, "", "", 1},
		{"last metadata wins", func(sid, u, a string) []SessionStoreEntry {
			return []SessionStoreEntry{
				{"type": "agent_metadata", "agentType": "gp", "toolUseId": "toolu_old"},
				stUser("hi", u, nil, sid), stAssistant("hello", a, u, sid),
				{"type": "agent_metadata", "agentType": "gp", "toolUseId": "toolu_new", "parentAgentId": "a-parent"},
			}
		}, "toolu_new", "a-parent", 2},
		{"non-string metadata ignored", func(sid, u, _ string) []SessionStoreEntry {
			return []SessionStoreEntry{{"type": "agent_metadata", "toolUseId": 7, "parentAgentId": nil}, stUser("hi", u, nil, sid)}
		}, "", "", 1},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			store := NewInMemorySessionStore()
			sid, u, a := newUUID(), newUUID(), newUUID()
			stMustAppend(t, store, SessionKey{ProjectKey: stPK(), SessionID: sid, Subpath: "subagents/agent-x"}, tc.entries(sid, u, a)...)
			msgs, err := GetSubagentMessagesFromStore(ctx, store, sid, "x", stDir, 0, 0)
			if err != nil || len(msgs) != tc.wantN {
				t.Fatalf("messages = %v, %v", ssUUIDs(msgs), err)
			}
			for _, m := range msgs {
				if m.ParentToolUseID != tc.wantTool || m.ParentAgentID != tc.wantAgnt {
					t.Errorf("parent ids = %q/%q, want %q/%q", m.ParentToolUseID, m.ParentAgentID, tc.wantTool, tc.wantAgnt)
				}
			}
		})
	}
}

func TestStoreSubagentsWithoutListSubkeys(t *testing.T) {
	ctx := context.Background()
	store := &stMinimalStore{}
	sid := newUUID()
	if _, err := ListSubagentsFromStore(ctx, store, sid, stDir); err == nil || !strings.Contains(err.Error(), "ListSubkeys") {
		t.Errorf("err = %v", err)
	}
	stMustAppend(t, store, SessionKey{ProjectKey: stPK(), SessionID: sid, Subpath: "subagents/agent-direct"}, stUser("hi", newUUID(), nil, sid))
	if msgs, err := GetSubagentMessagesFromStore(ctx, store, sid, "direct", stDir, 0, 0); err != nil || len(msgs) != 1 {
		t.Errorf("direct path = %v, %v", msgs, err)
	}
}

func TestStoreRenameTagDeleteViaStore(t *testing.T) {
	ctx := context.Background()
	store := NewInMemorySessionStore()
	sid := newUUID()
	key := SessionKey{ProjectKey: stPK(), SessionID: sid}
	stSeedChain(t, store, sid, 1)

	if err := RenameSessionViaStore(ctx, store, sid, "  New Title  ", stDir); err != nil {
		t.Fatal(err)
	}
	last := store.GetEntries(key)[len(store.GetEntries(key))-1]
	if last["type"] != "custom-title" || last["customTitle"] != "New Title" || last["sessionId"] != sid {
		t.Errorf("rename entry = %v", last)
	}
	if u, _ := last["uuid"].(string); validateUUID(u) == "" {
		t.Errorf("rename entry uuid = %v", last["uuid"])
	}
	if ts, _ := last["timestamp"].(string); ts == "" {
		t.Errorf("rename entry timestamp = %v", last["timestamp"])
	}
	if err := RenameSessionViaStore(ctx, store, "not-a-uuid", "t", stDir); err == nil {
		t.Error("rename accepted a non-uuid")
	}
	if err := RenameSessionViaStore(ctx, store, sid, "  ", stDir); err == nil {
		t.Error("rename accepted a blank title")
	}

	if err := TagSessionViaStore(ctx, store, sid, "experiment", stDir); err != nil {
		t.Fatal(err)
	}
	entries := store.GetEntries(key)
	if last := entries[len(entries)-1]; last["type"] != "tag" || last["tag"] != "experiment" || last["sessionId"] != sid {
		t.Errorf("tag entry = %v", last)
	}
	if err := TagSessionViaStore(ctx, store, sid, "", stDir); err != nil {
		t.Fatal(err)
	}
	entries = store.GetEntries(key)
	if last := entries[len(entries)-1]; last["type"] != "tag" || last["tag"] != "" {
		t.Errorf("clearing tag entry = %v", last)
	}

	// Non-uuid ids are rejected without touching the store.
	spy := newStRecordingStore()
	if err := DeleteSessionViaStore(ctx, spy, "not-a-uuid", stDir); err == nil || !strings.Contains(err.Error(), "not-a-uuid") {
		t.Errorf("delete err = %v", err)
	}
	if err := TagSessionViaStore(ctx, spy, "not-a-uuid", "tag", stDir); err == nil || !strings.Contains(err.Error(), "not-a-uuid") {
		t.Errorf("tag err = %v", err)
	}
	if len(spy.calls()) != 0 {
		t.Error("store touched for a non-uuid id")
	}

	if store.Size() != 1 {
		t.Fatalf("Size = %d", store.Size())
	}
	if err := DeleteSessionViaStore(ctx, store, sid, stDir); err != nil {
		t.Fatal(err)
	}
	if store.Size() != 0 || stMustLoad(t, store, key) != nil {
		t.Error("session not deleted")
	}
	// A store without Delete is a no-op.
	if err := DeleteSessionViaStore(ctx, &stMinimalStore{}, sid, stDir); err != nil {
		t.Errorf("delete without Deleter = %v", err)
	}
}

type stNotImplDeleter struct{ *stMinimalStore }

func (stNotImplDeleter) Delete(context.Context, SessionKey) error { return ErrNotImplemented }

func TestStoreDeleteViaStoreNotImplemented(t *testing.T) {
	if err := DeleteSessionViaStore(context.Background(), stNotImplDeleter{&stMinimalStore{}}, newUUID(), stDir); err != nil {
		t.Errorf("err = %v, want nil for ErrNotImplemented", err)
	}
}

func TestStoreForkSessionViaStore(t *testing.T) {
	ctx := context.Background()
	t.Run("round trips with new uuids", func(t *testing.T) {
		store := NewInMemorySessionStore()
		sid := newUUID()
		src := stSeedChain(t, store, sid, 2)
		res, err := ForkSessionViaStore(ctx, store, sid, stDir, "", "")
		if err != nil || res.SessionID == sid || validateUUID(res.SessionID) == "" {
			t.Fatalf("fork = %+v, %v", res, err)
		}
		forked := store.GetEntries(SessionKey{ProjectKey: stPK(), SessionID: res.SessionID})
		var msgs []SessionStoreEntry
		for _, e := range forked {
			if e["type"] == "user" || e["type"] == "assistant" {
				msgs = append(msgs, e)
			}
		}
		if len(msgs) != 4 {
			t.Fatalf("forked messages = %d", len(msgs))
		}
		for i, e := range msgs {
			if e["sessionId"] != res.SessionID || stSet(src...)[e["uuid"].(string)] {
				t.Errorf("entry %d = %v", i, e)
			}
			if ff, _ := e["forkedFrom"].(map[string]any); ff["sessionId"] != sid || ff["messageUuid"] != src[i] {
				t.Errorf("forkedFrom = %v", e["forkedFrom"])
			}
			if i == 0 && e["parentUuid"] != nil {
				t.Errorf("root parentUuid = %v", e["parentUuid"])
			}
			if i > 0 && e["parentUuid"] != msgs[i-1]["uuid"] {
				t.Errorf("entry %d parentUuid = %v, want %v", i, e["parentUuid"], msgs[i-1]["uuid"])
			}
		}
		trailer := forked[len(forked)-1]
		if trailer["type"] != "custom-title" || trailer["customTitle"] != "prompt 0 (fork)" || trailer["uuid"] == "" || trailer["timestamp"] == "" {
			t.Errorf("trailer = %v", trailer)
		}
		if msgs, _ := GetSessionMessagesFromStore(ctx, store, res.SessionID, stDir, 0, 0); len(msgs) != 4 {
			t.Errorf("forked session readable messages = %d", len(msgs))
		}
	})
	t.Run("title from original custom title then ai title", func(t *testing.T) {
		for _, tc := range []struct {
			entry SessionStoreEntry
			want  string
		}{
			{SessionStoreEntry{"type": "custom-title", "customTitle": "My Title"}, "My Title (fork)"},
			{SessionStoreEntry{"type": "ai-title", "aiTitle": "Generated"}, "Generated (fork)"},
		} {
			store := NewInMemorySessionStore()
			sid := newUUID()
			stSeedChain(t, store, sid, 1)
			tc.entry["sessionId"] = sid
			stMustAppend(t, store, SessionKey{ProjectKey: stPK(), SessionID: sid}, tc.entry)
			res, err := ForkSessionViaStore(ctx, store, sid, stDir, "", "")
			if err != nil {
				t.Fatal(err)
			}
			forked := store.GetEntries(SessionKey{ProjectKey: stPK(), SessionID: res.SessionID})
			if got := forked[len(forked)-1]["customTitle"]; got != tc.want {
				t.Errorf("title = %v, want %q", got, tc.want)
			}
		}
	})
	t.Run("up to message, content replacement and explicit title", func(t *testing.T) {
		store := NewInMemorySessionStore()
		sid := newUUID()
		u1 := stUser("one", newUUID(), nil, sid)
		a1 := stAssistant("two", newUUID(), u1["uuid"], sid)
		u2 := stUser("three", newUUID(), a1["uuid"], sid)
		cr := SessionStoreEntry{"type": "content-replacement", "sessionId": sid, "replacements": []any{map[string]any{"toolUseId": "tu_1", "newContent": "x"}}}
		stMustAppend(t, store, SessionKey{ProjectKey: stPK(), SessionID: sid}, u1, a1, u2, cr)
		res, err := ForkSessionViaStore(ctx, store, sid, stDir, a1["uuid"].(string), "My Fork")
		if err != nil {
			t.Fatal(err)
		}
		forked := store.GetEntries(SessionKey{ProjectKey: stPK(), SessionID: res.SessionID})
		if len(forked) != 4 {
			t.Fatalf("forked = %v", forked)
		}
		f0, f1, crOut, title := forked[0], forked[1], forked[2], forked[3]
		if f0["uuid"] == u1["uuid"] || f0["parentUuid"] != nil || f1["parentUuid"] != f0["uuid"] || f0["sessionId"] != res.SessionID {
			t.Errorf("chain = %v / %v", f0, f1)
		}
		if ff, _ := f0["forkedFrom"].(map[string]any); ff["messageUuid"] != u1["uuid"] {
			t.Errorf("forkedFrom = %v", f0["forkedFrom"])
		}
		if title["type"] != "custom-title" || title["customTitle"] != "My Fork" {
			t.Errorf("title = %v", title)
		}
		for _, e := range []SessionStoreEntry{crOut, title} {
			if u, _ := e["uuid"].(string); u == "" {
				t.Errorf("synthetic entry without uuid: %v", e)
			}
			if ts, _ := e["timestamp"].(string); ts == "" {
				t.Errorf("synthetic entry without timestamp: %v", e)
			}
		}
		if crOut["type"] != "content-replacement" || crOut["sessionId"] != res.SessionID {
			t.Errorf("content replacement = %v", crOut)
		}
		stJSONEqual(t, "replacements", crOut["replacements"], []any{map[string]any{"toolUseId": "tu_1", "newContent": "x"}})
	})
	t.Run("errors", func(t *testing.T) {
		store := NewInMemorySessionStore()
		if _, err := ForkSessionViaStore(ctx, store, newUUID(), stDir, "", ""); !errors.Is(err, ErrSessionNotFound) || !errors.Is(err, fs.ErrNotExist) {
			t.Errorf("missing session err = %v", err)
		}
		if _, err := ForkSessionViaStore(ctx, store, "not-a-uuid", stDir, "", ""); err == nil || !strings.Contains(err.Error(), "session_id") {
			t.Errorf("non-uuid err = %v", err)
		}
		sid := newUUID()
		stSeedChain(t, store, sid, 1)
		if _, err := ForkSessionViaStore(ctx, store, sid, stDir, "not-a-uuid", ""); err == nil || !strings.Contains(err.Error(), "up_to_message_id") {
			t.Errorf("non-uuid up-to err = %v", err)
		}
		if _, err := ForkSessionViaStore(ctx, store, sid, stDir, newUUID(), ""); err == nil || !strings.Contains(err.Error(), "not found in session") {
			t.Errorf("unknown up-to err = %v", err)
		}
	})
}

// ---------------------------------------------------------------------------
// Resume materialization (test_session_resume.py)
// ---------------------------------------------------------------------------

const (
	stSessionID  = "550e8400-e29b-41d4-a716-446655440000"
	stSessionID2 = "660e8400-e29b-41d4-a716-446655440000"
)

type stResumeEnv struct {
	home    string
	cwd     string
	pk      string
	tempDir string // where resume temp dirs are created (TMPDIR)
}

// stIsolate redirects HOME and TMPDIR and clears auth env vars.
func stIsolate(t *testing.T) stResumeEnv {
	t.Helper()
	root := t.TempDir()
	env := stResumeEnv{home: filepath.Join(root, "home"), cwd: filepath.Join(root, "project"), tempDir: filepath.Join(root, "tmp")}
	for _, d := range []string{env.home, env.cwd, env.tempDir} {
		if err := os.MkdirAll(d, 0o755); err != nil {
			t.Fatal(err)
		}
	}
	t.Setenv("HOME", env.home)
	t.Setenv("TMPDIR", env.tempDir)
	for _, k := range []string{"CLAUDE_CONFIG_DIR", "ANTHROPIC_API_KEY", "CLAUDE_CODE_OAUTH_TOKEN"} {
		qtUnsetenv(t, k)
	}
	env.pk = ProjectKeyForDirectory(env.cwd)
	return env
}

func (e stResumeEnv) resumeDirs(t *testing.T) []string {
	t.Helper()
	entries, err := os.ReadDir(e.tempDir)
	if err != nil {
		t.Fatal(err)
	}
	var out []string
	for _, d := range entries {
		if strings.HasPrefix(d.Name(), "claude-resume-") {
			out = append(out, filepath.Join(e.tempDir, d.Name()))
		}
	}
	return out
}

func stMaterialize(t *testing.T, opts ClaudeAgentOptions) (*materializedResume, error) {
	t.Helper()
	m, err := materializeResumeSession(context.Background(), &opts)
	if m != nil {
		t.Cleanup(m.cleanup)
	}
	return m, err
}

func stReadJSONL(t *testing.T, path string) []map[string]any {
	t.Helper()
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	var out []map[string]any
	for _, line := range strings.Split(strings.TrimRight(string(data), "\n"), "\n") {
		var m map[string]any
		if err := json.Unmarshal([]byte(line), &m); err != nil {
			t.Fatalf("line %q: %v", line, err)
		}
		out = append(out, m)
	}
	return out
}

func stWriteFile(t *testing.T, path string, data []byte) {
	t.Helper()
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, data, 0o644); err != nil {
		t.Fatal(err)
	}
}

func TestResumeNoMaterialization(t *testing.T) {
	env := stIsolate(t)
	emptyAppended := NewInMemorySessionStore()
	stMustAppend(t, emptyAppended, SessionKey{ProjectKey: env.pk, SessionID: stSessionID})
	sidechainOnly := NewInMemorySessionStore()
	stMustAppend(t, sidechainOnly, SessionKey{ProjectKey: env.pk, SessionID: newUUID()}, SessionStoreEntry{"type": "user", "isSidechain": true})
	cases := map[string]ClaudeAgentOptions{
		"no store":                 {Cwd: env.cwd, Resume: stSessionID},
		"no resume or continue":    {Cwd: env.cwd, SessionStore: NewInMemorySessionStore()},
		"non-uuid session id":      {Cwd: env.cwd, SessionStore: NewInMemorySessionStore(), Resume: "../../etc/passwd"},
		"load returns nil":         {Cwd: env.cwd, SessionStore: NewInMemorySessionStore(), Resume: stSessionID},
		"load returns empty":       {Cwd: env.cwd, SessionStore: emptyAppended, Resume: stSessionID},
		"continue with no listing": {Cwd: env.cwd, SessionStore: NewInMemorySessionStore(), ContinueConversation: true},
		"continue only sidechains": {Cwd: env.cwd, SessionStore: sidechainOnly, ContinueConversation: true},
	}
	for name, opts := range cases {
		t.Run(name, func(t *testing.T) {
			m, err := stMaterialize(t, opts)
			if m != nil || err != nil {
				t.Errorf("materialize = %+v, %v; want nil, nil", m, err)
			}
		})
	}
	if dirs := env.resumeDirs(t); len(dirs) != 0 {
		t.Errorf("temp dirs created: %v", dirs)
	}
}

func TestResumeWritesJSONLAndCleanupRemovesDir(t *testing.T) {
	env := stIsolate(t)
	store := NewInMemorySessionStore()
	entries := []SessionStoreEntry{
		{"type": "user", "uuid": "u1", "message": map[string]any{"role": "user", "content": "hi"}},
		{"type": "assistant", "uuid": "a1"},
	}
	stMustAppend(t, store, SessionKey{ProjectKey: env.pk, SessionID: stSessionID}, entries...)
	m, err := stMaterialize(t, ClaudeAgentOptions{Cwd: env.cwd, SessionStore: store, Resume: stSessionID})
	if err != nil || m == nil {
		t.Fatalf("materialize = %+v, %v", m, err)
	}
	if m.resumeSessionID != stSessionID || !strings.HasPrefix(m.configDir, env.tempDir) {
		t.Errorf("materialized = %+v", m)
	}
	info, err := os.Stat(m.configDir)
	if err != nil || !info.IsDir() || info.Mode().Perm() != 0o700 {
		t.Errorf("config dir = %v, %v", info, err)
	}
	jsonl := filepath.Join(m.configDir, "projects", env.pk, stSessionID+".jsonl")
	stJSONEqual(t, "transcript", stReadJSONL(t, jsonl), entries)
	if fi, _ := os.Stat(jsonl); fi.Mode().Perm() != 0o600 {
		t.Errorf("transcript mode = %v", fi.Mode().Perm())
	}
	m.cleanup()
	if _, err := os.Stat(m.configDir); !errors.Is(err, fs.ErrNotExist) {
		t.Errorf("config dir still exists after cleanup: %v", err)
	}
	(*materializedResume)(nil).cleanup() // nil-safe
}

func TestResumeCredentialsRedacted(t *testing.T) {
	env := stIsolate(t)
	stWriteFile(t, filepath.Join(env.home, ".claude", ".credentials.json"), []byte(`{"claudeAiOauth":{"accessToken":"at","refreshToken":"SECRET"}}`))
	stWriteFile(t, filepath.Join(env.home, ".claude.json"), []byte(`{"theme":"dark"}`))
	store := NewInMemorySessionStore()
	stMustAppend(t, store, SessionKey{ProjectKey: env.pk, SessionID: stSessionID}, SessionStoreEntry{"type": "user", "uuid": "u1"})
	m, err := stMaterialize(t, ClaudeAgentOptions{Cwd: env.cwd, SessionStore: store, Resume: stSessionID})
	if err != nil || m == nil {
		t.Fatalf("materialize = %+v, %v", m, err)
	}
	var creds map[string]map[string]any
	data, _ := os.ReadFile(filepath.Join(m.configDir, ".credentials.json"))
	if err := json.Unmarshal(data, &creds); err != nil {
		t.Fatalf("credentials %q: %v", data, err)
	}
	if creds["claudeAiOauth"]["accessToken"] != "at" {
		t.Errorf("accessToken = %v", creds["claudeAiOauth"]["accessToken"])
	}
	if _, ok := creds["claudeAiOauth"]["refreshToken"]; ok {
		t.Error("refreshToken not redacted")
	}
	if got, _ := os.ReadFile(filepath.Join(m.configDir, ".claude.json")); string(got) != `{"theme":"dark"}` {
		t.Errorf(".claude.json = %q", got)
	}
	for _, name := range []string{".credentials.json", ".claude.json"} {
		if fi, err := os.Stat(filepath.Join(m.configDir, name)); err != nil || fi.Mode().Perm() != 0o600 {
			t.Errorf("%s mode = %v, %v", name, fi, err)
		}
	}
}

func TestResumeCallerConfigDirWins(t *testing.T) {
	for _, via := range []string{"options env", "process env"} {
		t.Run(via, func(t *testing.T) {
			env := stIsolate(t)
			custom := filepath.Join(t.TempDir(), "custom-config")
			stWriteFile(t, filepath.Join(custom, ".credentials.json"), []byte(`{"claudeAiOauth":{"accessToken":"fromenv"}}`))
			stWriteFile(t, filepath.Join(custom, "settings.json"), []byte(`{"apiKeyHelper":"/from/env"}`))
			stWriteFile(t, filepath.Join(custom, ".claude.json"), []byte(`{"from":"custom"}`))
			// ~/.claude must not win over CLAUDE_CONFIG_DIR.
			stWriteFile(t, filepath.Join(env.home, ".claude", "settings.json"), []byte(`{"x":1}`))
			stWriteFile(t, filepath.Join(env.home, ".claude", ".credentials.json"), []byte(`{"claudeAiOauth":{"accessToken":"home"}}`))
			store := NewInMemorySessionStore()
			stMustAppend(t, store, SessionKey{ProjectKey: env.pk, SessionID: stSessionID}, SessionStoreEntry{"type": "user", "uuid": "u1"})
			opts := ClaudeAgentOptions{Cwd: env.cwd, SessionStore: store, Resume: stSessionID}
			if via == "options env" {
				opts.Env = map[string]string{"CLAUDE_CONFIG_DIR": custom}
			} else {
				t.Setenv("CLAUDE_CONFIG_DIR", custom)
			}
			m, err := stMaterialize(t, opts)
			if err != nil || m == nil {
				t.Fatalf("materialize = %+v, %v", m, err)
			}
			for name, want := range map[string]string{
				".credentials.json": `{"claudeAiOauth":{"accessToken":"fromenv"}}`,
				"settings.json":     `{"apiKeyHelper":"/from/env"}`,
				".claude.json":      `{"from":"custom"}`,
			} {
				got, _ := os.ReadFile(filepath.Join(m.configDir, name))
				stJSONEqual(t, name, json.RawMessage(got), json.RawMessage(want))
			}
		})
	}
}

func TestResumeUserSettings(t *testing.T) {
	materialize := func(t *testing.T, env stResumeEnv) *materializedResume {
		t.Helper()
		store := NewInMemorySessionStore()
		stMustAppend(t, store, SessionKey{ProjectKey: env.pk, SessionID: stSessionID}, SessionStoreEntry{"type": "user", "uuid": "u1"})
		m, err := stMaterialize(t, ClaudeAgentOptions{Cwd: env.cwd, SessionStore: store, Resume: stSessionID})
		if err != nil || m == nil {
			t.Fatalf("materialize = %+v, %v", m, err)
		}
		return m
	}
	t.Run("copied verbatim when nothing to strip", func(t *testing.T) {
		env := stIsolate(t)
		settings := []byte(`{"apiKeyHelper": "/bin/print-key", "env": {"FOO": "bar"}}`)
		for _, n := range []string{"settings.json", "cowork_settings.json"} {
			stWriteFile(t, filepath.Join(env.home, ".claude", n), settings)
		}
		m := materialize(t, env)
		for _, n := range []string{"settings.json", "cowork_settings.json"} {
			got, _ := os.ReadFile(filepath.Join(m.configDir, n))
			if string(got) != string(settings) {
				t.Errorf("%s = %q", n, got)
			}
			if fi, _ := os.Stat(filepath.Join(m.configDir, n)); fi.Mode().Perm() != 0o600 {
				t.Errorf("%s mode = %v", n, fi.Mode().Perm())
			}
		}
	})
	t.Run("absent writes nothing", func(t *testing.T) {
		m := materialize(t, stIsolate(t))
		for _, n := range []string{"settings.json", "cowork_settings.json", ".claude.json", ".credentials.json"} {
			if _, err := os.Stat(filepath.Join(m.configDir, n)); !errors.Is(err, fs.ErrNotExist) {
				t.Errorf("%s exists: %v", n, err)
			}
		}
	})
	t.Run("strips plugins and env CLAUDE_CONFIG_DIR, tolerates BOM", func(t *testing.T) {
		env := stIsolate(t)
		original := map[string]any{
			"apiKeyHelper":           "/bin/print-key",
			"enabledPlugins":         map[string]any{"p@m": true},
			"extraKnownMarketplaces": map[string]any{"m": map[string]any{"source": "github", "repo": "o/r"}},
			"env":                    map[string]any{"CLAUDE_CONFIG_DIR": "/elsewhere", "KEEP": "1"},
			"permissions":            map[string]any{"allow": []any{"Bash(ls)"}},
		}
		raw := append([]byte("\xef\xbb\xbf"), qtJSON(t, original)...)
		for _, n := range []string{"settings.json", "cowork_settings.json"} {
			stWriteFile(t, filepath.Join(env.home, ".claude", n), raw)
		}
		m := materialize(t, env)
		for _, n := range []string{"settings.json", "cowork_settings.json"} {
			got, _ := os.ReadFile(filepath.Join(m.configDir, n))
			stJSONEqual(t, n, json.RawMessage(got), map[string]any{
				"apiKeyHelper": "/bin/print-key", "env": map[string]any{"KEEP": "1"}, "permissions": map[string]any{"allow": []any{"Bash(ls)"}},
			})
		}
	})
	t.Run("malformed and overflowing settings copied through", func(t *testing.T) {
		env := stIsolate(t)
		files := map[string][]byte{
			filepath.Join(".claude", "settings.json"):        []byte(`{not json`),
			filepath.Join(".claude", "cowork_settings.json"): []byte(`{"env": "nope", "a": 1}`),
			".claude.json": []byte(`[1, 2]`),
		}
		for rel, data := range files {
			stWriteFile(t, filepath.Join(env.home, rel), data)
		}
		m := materialize(t, env)
		for rel, data := range files {
			got, _ := os.ReadFile(filepath.Join(m.configDir, filepath.Base(rel)))
			if string(got) != string(data) {
				t.Errorf("%s = %q, want %q", rel, got, data)
			}
		}

		env = stIsolate(t)
		overflow := []byte(`{"enabledPlugins": {"p@m": true}, "threshold": 1e999}`)
		stWriteFile(t, filepath.Join(env.home, ".claude", "settings.json"), overflow)
		m = materialize(t, env)
		if got, _ := os.ReadFile(filepath.Join(m.configDir, "settings.json")); string(got) != string(overflow) {
			t.Errorf("overflow settings = %q", got)
		}
	})
	t.Run("unreadable seed files do not abort", func(t *testing.T) {
		env := stIsolate(t)
		for _, p := range []string{filepath.Join(env.home, ".claude", "settings.json"), filepath.Join(env.home, ".claude", ".credentials.json"), filepath.Join(env.home, ".claude.json")} {
			if err := os.MkdirAll(p, 0o755); err != nil {
				t.Fatal(err)
			}
		}
		m := materialize(t, env)
		for _, n := range []string{"settings.json", ".credentials.json", ".claude.json"} {
			if _, err := os.Stat(filepath.Join(m.configDir, n)); !errors.Is(err, fs.ErrNotExist) {
				t.Errorf("%s materialized from a directory: %v", n, err)
			}
		}
		if _, err := os.Stat(filepath.Join(m.configDir, "projects", env.pk, stSessionID+".jsonl")); err != nil {
			t.Errorf("transcript missing: %v", err)
		}
	})
}

func TestResumeContinueConversation(t *testing.T) {
	setMtime := func(s *InMemorySessionStore, pk, sid string, mtime int64) {
		s.mu.Lock()
		defer s.mu.Unlock()
		s.mtimes[pk+"/"+sid] = mtime
	}
	t.Run("picks most recent", func(t *testing.T) {
		env := stIsolate(t)
		store := NewInMemorySessionStore()
		stMustAppend(t, store, SessionKey{ProjectKey: env.pk, SessionID: stSessionID}, SessionStoreEntry{"type": "user", "uuid": "old"})
		setMtime(store, env.pk, stSessionID, 1000)
		stMustAppend(t, store, SessionKey{ProjectKey: env.pk, SessionID: stSessionID2}, SessionStoreEntry{"type": "user", "uuid": "new"})
		setMtime(store, env.pk, stSessionID2, 2000)
		m, err := stMaterialize(t, ClaudeAgentOptions{Cwd: env.cwd, SessionStore: store, ContinueConversation: true})
		if err != nil || m == nil || m.resumeSessionID != stSessionID2 {
			t.Errorf("materialized = %+v, %v; want %s", m, err, stSessionID2)
		}
	})
	t.Run("skips sidechain sessions", func(t *testing.T) {
		env := stIsolate(t)
		store := NewInMemorySessionStore()
		side := newUUID()
		stMustAppend(t, store, SessionKey{ProjectKey: env.pk, SessionID: stSessionID}, SessionStoreEntry{"type": "user", "uuid": "main"})
		setMtime(store, env.pk, stSessionID, 1000)
		stMustAppend(t, store, SessionKey{ProjectKey: env.pk, SessionID: side}, SessionStoreEntry{"type": "user", "uuid": "sc", "isSidechain": true})
		setMtime(store, env.pk, side, 2000)
		stMustAppend(t, store, SessionKey{ProjectKey: env.pk, SessionID: "not-a-uuid"}, SessionStoreEntry{"type": "user", "uuid": "bad"})
		setMtime(store, env.pk, "not-a-uuid", 3000)
		m, err := stMaterialize(t, ClaudeAgentOptions{Cwd: env.cwd, SessionStore: store, ContinueConversation: true})
		if err != nil || m == nil || m.resumeSessionID != stSessionID {
			t.Errorf("materialized = %+v, %v; want %s", m, err, stSessionID)
		}
	})
	t.Run("tie break is deterministic", func(t *testing.T) {
		env := stIsolate(t)
		store := NewInMemorySessionStore()
		for _, sid := range []string{stSessionID, stSessionID2} {
			stMustAppend(t, store, SessionKey{ProjectKey: env.pk, SessionID: sid}, SessionStoreEntry{"type": "user", "uuid": "u-" + sid})
			setMtime(store, env.pk, sid, 5000)
		}
		opts := ClaudeAgentOptions{Cwd: env.cwd, SessionStore: store, ContinueConversation: true}
		first, _ := stMaterialize(t, opts)
		second, _ := stMaterialize(t, opts)
		if first == nil || second == nil || first.resumeSessionID != second.resumeSessionID {
			t.Errorf("first = %+v, second = %+v", first, second)
		}
	})
}

func TestResumeWriteJSONLRoundTrip(t *testing.T) {
	var entries []SessionStoreEntry
	for i := range 100 {
		typ := "user"
		if i%2 == 1 {
			typ = "assistant"
		}
		entries = append(entries, SessionStoreEntry{
			"type": typ, "uuid": fmt.Sprintf("uuid-%d", i),
			"message": map[string]any{"role": "user", "content": fmt.Sprintf("line %d \"q\" \n nl <&>", i)},
			"nested":  map[string]any{"a": []any{float64(i), float64(i + 1)}, "b": nil},
		})
	}
	out := filepath.Join(t.TempDir(), "sub", "stream.jsonl")
	if err := writeJSONL(out, entries); err != nil {
		t.Fatal(err)
	}
	data, _ := os.ReadFile(out)
	text := string(data)
	if !strings.HasSuffix(text, "\n") {
		t.Error("no trailing newline")
	}
	lines := strings.Split(strings.TrimSuffix(text, "\n"), "\n")
	if len(lines) != 100 {
		t.Fatalf("lines = %d", len(lines))
	}
	for i, line := range lines {
		if !strings.HasPrefix(line, `{"type":`) || strings.Contains(line, `": `) {
			t.Errorf("line %d not compact/type-first: %s", i, line)
		}
		var got SessionStoreEntry
		if err := json.Unmarshal([]byte(line), &got); err != nil {
			t.Fatal(err)
		}
		if !reflect.DeepEqual(got, entries[i]) {
			t.Errorf("line %d = %v, want %v", i, got, entries[i])
		}
	}
	if !strings.Contains(lines[0], `<&>`) {
		t.Errorf("HTML characters escaped: %s", lines[0])
	}
}

func TestResumeSubkeysMaterialized(t *testing.T) {
	env := stIsolate(t)
	store := NewInMemorySessionStore()
	stMustAppend(t, store, SessionKey{ProjectKey: env.pk, SessionID: stSessionID}, SessionStoreEntry{"type": "user", "uuid": "u1"})
	stMustAppend(t, store, SessionKey{ProjectKey: env.pk, SessionID: stSessionID, Subpath: "subagents/agent-abc"},
		SessionStoreEntry{"type": "user", "uuid": "su1"},
		SessionStoreEntry{"type": "assistant", "uuid": "sa1"},
		SessionStoreEntry{"type": "agent_metadata", "agentType": "general", "ver": 0},
		SessionStoreEntry{"type": "agent_metadata", "agentType": "general", "ver": 1})
	stMustAppend(t, store, SessionKey{ProjectKey: env.pk, SessionID: stSessionID, Subpath: "subagents/workflows/run-1/agent-deep"},
		SessionStoreEntry{"type": "user", "uuid": "d1"})
	m, err := stMaterialize(t, ClaudeAgentOptions{Cwd: env.cwd, SessionStore: store, Resume: stSessionID})
	if err != nil || m == nil {
		t.Fatalf("materialize = %+v, %v", m, err)
	}
	sessionDir := filepath.Join(m.configDir, "projects", env.pk, stSessionID)
	stJSONEqual(t, "subagent transcript", stReadJSONL(t, filepath.Join(sessionDir, "subagents", "agent-abc.jsonl")), []any{
		map[string]any{"type": "user", "uuid": "su1"}, map[string]any{"type": "assistant", "uuid": "sa1"},
	})
	meta, err := os.ReadFile(filepath.Join(sessionDir, "subagents", "agent-abc.meta.json"))
	if err != nil {
		t.Fatal(err)
	}
	// The last agent_metadata wins and its type field is stripped.
	stJSONEqual(t, "meta", json.RawMessage(meta), map[string]any{"agentType": "general", "ver": 1})
	if _, err := os.Stat(filepath.Join(sessionDir, "subagents", "workflows", "run-1", "agent-deep.jsonl")); err != nil {
		t.Errorf("nested subagent not materialized: %v", err)
	}

	// Materialized subagents are readable by the local helpers.
	t.Setenv("CLAUDE_CONFIG_DIR", m.configDir)
	ids := ListSubagents(stSessionID, env.cwd)
	sort.Strings(ids)
	if !reflect.DeepEqual(ids, []string{"abc", "deep"}) {
		t.Errorf("ListSubagents = %v", ids)
	}
}

func TestResumeIsSafeSubpath(t *testing.T) {
	sessionDir := filepath.Join(t.TempDir(), "proj", stSessionID)
	for _, sp := range []string{"", ".", "./", "a/.", "subagents/.", "/etc/passwd", "../escape", "a/../b", "C:escape", `C:\abs`, `\abs`, "subagents/agent\x00x", "subagents/../../x"} {
		if isSafeSubpath(sp, sessionDir) {
			t.Errorf("isSafeSubpath(%q) = true", sp)
		}
	}
	for _, sp := range []string{"subagents/agent-ok", "subagents/workflows/run-1/agent-x", "agent-1"} {
		if !isSafeSubpath(sp, sessionDir) {
			t.Errorf("isSafeSubpath(%q) = false", sp)
		}
	}
}

func TestResumeUnsafeSubpathsSkipped(t *testing.T) {
	env := stIsolate(t)
	store := newStHookStore()
	var mu sync.Mutex
	var unsafeLoads []string
	store.listSubkeys = func(context.Context, SessionListSubkeysKey) ([]string, error) {
		return []string{"", ".", "./", "a/.", "subagents/.", "/etc/passwd", "../escape", "a/../b", "C:escape", `C:\abs`, "subagents/agent\x00x", "subagents/agent-ok"}, nil
	}
	store.load = func(_ context.Context, key SessionKey) ([]SessionStoreEntry, error) {
		switch key.Subpath {
		case "":
			return []SessionStoreEntry{{"type": "user", "uuid": "main"}}, nil
		case "subagents/agent-ok":
			return []SessionStoreEntry{{"type": "user", "uuid": "ok"}}, nil
		}
		mu.Lock()
		unsafeLoads = append(unsafeLoads, key.Subpath)
		mu.Unlock()
		return nil, nil
	}
	m, err := stMaterialize(t, ClaudeAgentOptions{Cwd: env.cwd, SessionStore: store, Resume: stSessionID})
	if err != nil || m == nil {
		t.Fatalf("materialize = %+v, %v", m, err)
	}
	if len(unsafeLoads) != 0 {
		t.Errorf("unsafe subpaths loaded: %q", unsafeLoads)
	}
	projectDir := filepath.Join(m.configDir, "projects", env.pk)
	if _, err := os.Stat(filepath.Join(projectDir, stSessionID, "subagents", "agent-ok.jsonl")); err != nil {
		t.Errorf("safe subpath not written: %v", err)
	}
	stJSONEqual(t, "main transcript", stReadJSONL(t, filepath.Join(projectDir, stSessionID+".jsonl")), []any{map[string]any{"type": "user", "uuid": "main"}})
	_ = filepath.WalkDir(m.configDir, func(p string, d fs.DirEntry, err error) error {
		if err == nil && !strings.HasPrefix(p, m.configDir) {
			t.Errorf("file escaped the temp dir: %s", p)
		}
		return nil
	})
}

func TestResumeStoreWithoutListSubkeys(t *testing.T) {
	env := stIsolate(t)
	store := &stMinimalStore{}
	stMustAppend(t, store, SessionKey{ProjectKey: env.pk, SessionID: stSessionID}, SessionStoreEntry{"type": "user", "uuid": "u1"})
	m, err := stMaterialize(t, ClaudeAgentOptions{Cwd: env.cwd, SessionStore: store, Resume: stSessionID})
	if err != nil || m == nil {
		t.Fatalf("materialize = %+v, %v", m, err)
	}
	projectDir := filepath.Join(m.configDir, "projects", env.pk)
	if _, err := os.Stat(filepath.Join(projectDir, stSessionID+".jsonl")); err != nil {
		t.Error(err)
	}
	if _, err := os.Stat(filepath.Join(projectDir, stSessionID)); !errors.Is(err, fs.ErrNotExist) {
		t.Errorf("subagent dir created: %v", err)
	}
}

func TestResumeTimeoutsAndErrors(t *testing.T) {
	release := make(chan struct{})
	t.Cleanup(func() { close(release) })
	block := func() { <-release } // ignores ctx, like a hung adapter

	t.Run("load timeout", func(t *testing.T) {
		env := stIsolate(t)
		store := newStHookStore()
		store.load = func(context.Context, SessionKey) ([]SessionStoreEntry, error) { block(); return nil, nil }
		start := time.Now()
		_, err := stMaterialize(t, ClaudeAgentOptions{Cwd: env.cwd, SessionStore: store, Resume: stSessionID, LoadTimeout: 50 * time.Millisecond})
		if err == nil || !strings.Contains(err.Error(), "Load()") || !strings.Contains(err.Error(), "timed out") {
			t.Errorf("err = %v", err)
		}
		if time.Since(start) > 2*time.Second {
			t.Errorf("LoadTimeout not honored: took %v", time.Since(start))
		}
	})
	t.Run("list sessions timeout on continue", func(t *testing.T) {
		env := stIsolate(t)
		store := newStHookStore()
		store.listSessions = func(context.Context, string) ([]SessionStoreListEntry, error) { block(); return nil, nil }
		_, err := stMaterialize(t, ClaudeAgentOptions{Cwd: env.cwd, SessionStore: store, ContinueConversation: true, LoadTimeout: 50 * time.Millisecond})
		if err == nil || !strings.Contains(err.Error(), "ListSessions()") || !strings.Contains(err.Error(), "timed out") {
			t.Errorf("err = %v", err)
		}
	})
	t.Run("list subkeys timeout cleans the temp dir", func(t *testing.T) {
		env := stIsolate(t)
		stWriteFile(t, filepath.Join(env.home, ".claude", ".credentials.json"), []byte(`{"claudeAiOauth":{"accessToken":"at"}}`))
		store := newStHookStore()
		store.listSubkeys = func(context.Context, SessionListSubkeysKey) ([]string, error) { block(); return nil, nil }
		stMustAppend(t, store, SessionKey{ProjectKey: env.pk, SessionID: stSessionID}, SessionStoreEntry{"type": "user", "uuid": "u1"})
		_, err := stMaterialize(t, ClaudeAgentOptions{Cwd: env.cwd, SessionStore: store, Resume: stSessionID, LoadTimeout: 50 * time.Millisecond})
		if err == nil || !strings.Contains(err.Error(), "ListSubkeys()") || !strings.Contains(err.Error(), "timed out") {
			t.Errorf("err = %v", err)
		}
		if dirs := env.resumeDirs(t); len(dirs) != 0 {
			t.Errorf("temp dir leaked: %v", dirs)
		}
	})
	t.Run("load error wrapped", func(t *testing.T) {
		env := stIsolate(t)
		store := newStHookStore()
		store.load = func(context.Context, SessionKey) ([]SessionStoreEntry, error) { return nil, errors.New("network down") }
		_, err := stMaterialize(t, ClaudeAgentOptions{Cwd: env.cwd, SessionStore: store, Resume: stSessionID})
		if err == nil || !strings.Contains(err.Error(), "network down") {
			t.Errorf("err = %v", err)
		}
	})
	t.Run("list subkeys error cleans the temp dir", func(t *testing.T) {
		env := stIsolate(t)
		store := newStHookStore()
		store.listSubkeys = func(context.Context, SessionListSubkeysKey) ([]string, error) { return nil, errors.New("boom") }
		stMustAppend(t, store, SessionKey{ProjectKey: env.pk, SessionID: stSessionID}, SessionStoreEntry{"type": "user", "uuid": "u1"})
		_, err := stMaterialize(t, ClaudeAgentOptions{Cwd: env.cwd, SessionStore: store, Resume: stSessionID})
		if err == nil || !strings.Contains(err.Error(), "boom") {
			t.Errorf("err = %v", err)
		}
		if dirs := env.resumeDirs(t); len(dirs) != 0 {
			t.Errorf("temp dir leaked: %v", dirs)
		}
	})
	t.Run("unencodable entry surfaces and cleans the temp dir", func(t *testing.T) {
		env := stIsolate(t)
		store := newStHookStore()
		store.load = func(context.Context, SessionKey) ([]SessionStoreEntry, error) {
			return []SessionStoreEntry{{"type": "user", "uuid": "u1", "blob": make(chan int)}}, nil
		}
		m, err := stMaterialize(t, ClaudeAgentOptions{Cwd: env.cwd, SessionStore: store, Resume: stSessionID})
		if err == nil || m != nil {
			t.Errorf("materialize = %+v, %v; want an error", m, err)
		}
		if dirs := env.resumeDirs(t); len(dirs) != 0 {
			t.Errorf("temp dir leaked: %v", dirs)
		}
	})
	t.Run("load panic is contained", func(t *testing.T) {
		env := stIsolate(t)
		store := newStHookStore()
		store.load = func(context.Context, SessionKey) ([]SessionStoreEntry, error) { panic("adapter bug") }
		if _, err := stMaterialize(t, ClaudeAgentOptions{Cwd: env.cwd, SessionStore: store, Resume: stSessionID}); err == nil || !strings.Contains(err.Error(), "panic") {
			t.Errorf("err = %v", err)
		}
	})
}

func TestResumeApplyMaterializedOptions(t *testing.T) {
	m := &materializedResume{configDir: "/tmp/claude-resume-x", resumeSessionID: stSessionID}
	orig := ClaudeAgentOptions{ContinueConversation: true, Env: map[string]string{"KEEP": "1"}}
	got := applyMaterializedOptions(orig, m)
	if got.Resume != stSessionID || got.ContinueConversation || got.Env["CLAUDE_CONFIG_DIR"] != m.configDir || got.Env["KEEP"] != "1" {
		t.Errorf("applied = %+v", got)
	}
	if _, ok := orig.Env["CLAUDE_CONFIG_DIR"]; ok || !orig.ContinueConversation || orig.Resume != "" {
		t.Errorf("original options mutated: %+v", orig)
	}
	if got := applyMaterializedOptions(ClaudeAgentOptions{}, m); got.Env["CLAUDE_CONFIG_DIR"] != m.configDir {
		t.Errorf("nil env = %v", got.Env)
	}
}

func TestResumePrepareSession(t *testing.T) {
	ctx := context.Background()
	t.Run("materializes and repoints the options", func(t *testing.T) {
		env := stIsolate(t)
		store := NewInMemorySessionStore()
		stMustAppend(t, store, SessionKey{ProjectKey: env.pk, SessionID: stSessionID}, SessionStoreEntry{"type": "user", "uuid": "u1"})
		opts := ClaudeAgentOptions{Cwd: env.cwd, SessionStore: store, ContinueConversation: true}
		got, m, err := prepareSession(ctx, opts, false)
		if err != nil || m == nil {
			t.Fatalf("prepareSession = %+v, %v", m, err)
		}
		defer m.cleanup()
		if got.Resume != stSessionID || got.ContinueConversation || got.Env["CLAUDE_CONFIG_DIR"] != m.configDir {
			t.Errorf("options = resume %q continue %v env %v", got.Resume, got.ContinueConversation, got.Env)
		}
		if _, err := os.Stat(filepath.Join(m.configDir, "projects", env.pk, stSessionID+".jsonl")); err != nil {
			t.Error(err)
		}
		if opts.Env != nil || !opts.ContinueConversation {
			t.Errorf("caller options mutated: %+v", opts)
		}
		b := buildMirrorBatcher(store, m, got.Env, nil, "")
		if b.projectsDir != filepath.Join(m.configDir, "projects") {
			t.Errorf("batcher projectsDir = %q", b.projectsDir)
		}
	})
	t.Run("continue with nothing in the store starts fresh", func(t *testing.T) {
		env := stIsolate(t)
		got, m, err := prepareSession(ctx, ClaudeAgentOptions{Cwd: env.cwd, SessionStore: NewInMemorySessionStore(), ContinueConversation: true}, false)
		if err != nil || m != nil {
			t.Fatalf("prepareSession = %+v, %v", m, err)
		}
		if got.Resume != "" || got.Env["CLAUDE_CONFIG_DIR"] != "" {
			t.Errorf("options = %+v", got)
		}
	})
	t.Run("custom transport skips materialization", func(t *testing.T) {
		env := stIsolate(t)
		store := newStHookStore()
		stMustAppend(t, store, SessionKey{ProjectKey: env.pk, SessionID: stSessionID}, SessionStoreEntry{"type": "user", "uuid": "u1"})
		_, m, err := prepareSession(ctx, ClaudeAgentOptions{Cwd: env.cwd, SessionStore: store, Resume: stSessionID}, true)
		if err != nil || m != nil || len(store.loads()) != 0 {
			t.Errorf("prepareSession = %+v, %v, loads %v", m, err, store.loads())
		}
	})
	t.Run("invalid store options fail before materializing", func(t *testing.T) {
		env := stIsolate(t)
		store := newStHookStore()
		if _, _, err := prepareSession(ctx, ClaudeAgentOptions{Cwd: env.cwd, SessionStore: store, Resume: stSessionID, EnableFileCheckpointing: true}, false); err == nil {
			t.Error("EnableFileCheckpointing accepted with SessionStore")
		}
		if len(store.loads()) != 0 || len(env.resumeDirs(t)) != 0 {
			t.Error("materialized despite invalid options")
		}
	})
	t.Run("can_use_tool conflict cleans up the materialized dir", func(t *testing.T) {
		env := stIsolate(t)
		store := NewInMemorySessionStore()
		stMustAppend(t, store, SessionKey{ProjectKey: env.pk, SessionID: stSessionID}, SessionStoreEntry{"type": "user", "uuid": "u1"})
		_, _, err := prepareSession(ctx, ClaudeAgentOptions{Cwd: env.cwd, SessionStore: store, Resume: stSessionID,
			CanUseTool: func(string, map[string]any, ToolPermissionContext) (PermissionResult, error) {
				return PermissionResultAllow{}, nil
			},
			PermissionPromptToolName: "mcp__x"}, false)
		if err == nil {
			t.Fatal("CanUseTool with PermissionPromptToolName accepted")
		}
		if dirs := env.resumeDirs(t); len(dirs) != 0 {
			t.Errorf("temp dir leaked: %v", dirs)
		}
	})
}

func TestResumeClientWithCustomTransportSkipsMaterialization(t *testing.T) {
	env := stIsolate(t)
	store := newStHookStore()
	stMustAppend(t, store, SessionKey{ProjectKey: env.pk, SessionID: stSessionID}, SessionStoreEntry{"type": "user", "uuid": "u1"})
	c, _ := qtConnectClient(t, &ClaudeAgentOptions{Cwd: env.cwd, SessionStore: store, Resume: stSessionID})
	if len(store.loads()) != 0 {
		t.Errorf("store loaded with a custom transport: %v", store.loads())
	}
	if c.materialized != nil || len(env.resumeDirs(t)) != 0 {
		t.Error("resume materialized for a custom transport")
	}
	// The mirror batcher is still attached.
	if c.query.mirror == nil {
		t.Error("no transcript mirror batcher attached")
	}
}
