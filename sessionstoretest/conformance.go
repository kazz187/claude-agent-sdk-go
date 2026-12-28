// Package sessionstoretest provides a shared conformance test suite for
// claudeagent.SessionStore adapters.
//
// Call Run from a test to assert the behavioral contracts every adapter
// must satisfy:
//
//	func TestMyStoreConformance(t *testing.T) {
//	    sessionstoretest.Run(t, func(t *testing.T) claudeagent.SessionStore {
//	        return newMyStore(t)
//	    }, nil)
//	}
//
// Contracts for optional extensions (ListSessions, ListSessionSummaries,
// Delete, ListSubkeys) run only when the store implements the corresponding
// interface and the method is not listed in Options.SkipOptional.
//
// Ported from claude-agent-sdk-python's
// claude_agent_sdk.testing.run_session_store_conformance.
package sessionstoretest

import (
	"context"
	"encoding/json"
	"math"
	"reflect"
	"slices"
	"sort"
	"testing"

	claudeagent "github.com/kazz187/claude-agent-sdk-go"
)

// Optional method names accepted by Options.SkipOptional.
const (
	ListSessions         = "ListSessions"
	ListSessionSummaries = "ListSessionSummaries"
	Delete               = "Delete"
	ListSubkeys          = "ListSubkeys"
)

// Options configures Run.
type Options struct {
	// SkipOptional lists optional methods whose contracts are skipped even
	// if the store implements them (ListSessions, ListSessionSummaries,
	// Delete, ListSubkeys).
	SkipOptional []string
}

var testKey = claudeagent.SessionKey{ProjectKey: "proj", SessionID: "sess"}

// e builds a test entry; the value of "type" is irrelevant to the contracts.
func e(fields map[string]any) claudeagent.SessionStoreEntry {
	out := claudeagent.SessionStoreEntry{"type": "x"}
	for k, v := range fields {
		out[k] = v
	}
	return out
}

// normalize round-trips v through JSON so deep-equality ignores
// representation differences (e.g. int vs float64) introduced by adapters
// that serialize entries. Byte-equal serialization is not part of the
// contract.
func normalize(t *testing.T, v any) any {
	t.Helper()
	raw, err := json.Marshal(v)
	if err != nil {
		t.Fatalf("marshal: %v", err)
	}
	var out any
	if err := json.Unmarshal(raw, &out); err != nil {
		t.Fatalf("unmarshal: %v", err)
	}
	return out
}

func assertEntries(t *testing.T, got []claudeagent.SessionStoreEntry, want []claudeagent.SessionStoreEntry, msg string) {
	t.Helper()
	if got == nil {
		t.Fatalf("%s: Load returned nil, want %d entries", msg, len(want))
	}
	if !reflect.DeepEqual(normalize(t, got), normalize(t, want)) {
		t.Fatalf("%s: got %v, want %v", msg, got, want)
	}
}

// Run asserts the SessionStore behavioral contracts against stores created
// by makeStore, which is invoked once per contract to provide isolation.
func Run(t *testing.T, makeStore func(t *testing.T) claudeagent.SessionStore, opts *Options) {
	t.Helper()
	if opts == nil {
		opts = &Options{}
	}
	for _, m := range opts.SkipOptional {
		if !slices.Contains([]string{ListSessions, ListSessionSummaries, Delete, ListSubkeys}, m) {
			t.Fatalf("unknown optional method in SkipOptional: %q", m)
		}
	}
	skip := func(m string) bool { return slices.Contains(opts.SkipOptional, m) }

	probe := makeStore(t)
	_, hasListSessions := probe.(claudeagent.SessionStoreLister)
	_, hasSummaries := probe.(claudeagent.SessionStoreSummaryLister)
	_, hasDelete := probe.(claudeagent.SessionStoreDeleter)
	_, hasSubkeys := probe.(claudeagent.SessionStoreSubkeyLister)
	hasListSessions = hasListSessions && !skip(ListSessions)
	hasSummaries = hasSummaries && !skip(ListSessionSummaries)
	hasDelete = hasDelete && !skip(Delete)
	hasSubkeys = hasSubkeys && !skip(ListSubkeys)

	must := func(t *testing.T, err error) {
		t.Helper()
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
	}
	load := func(t *testing.T, s claudeagent.SessionStore, key claudeagent.SessionKey) []claudeagent.SessionStoreEntry {
		t.Helper()
		entries, err := s.Load(context.Background(), key)
		must(t, err)
		return entries
	}
	appendTo := func(t *testing.T, s claudeagent.SessionStore, key claudeagent.SessionKey, entries ...claudeagent.SessionStoreEntry) {
		t.Helper()
		if entries == nil {
			entries = []claudeagent.SessionStoreEntry{}
		}
		must(t, s.Append(context.Background(), key, entries))
	}
	listSessions := func(t *testing.T, s claudeagent.SessionStore, projectKey string) []claudeagent.SessionStoreListEntry {
		t.Helper()
		list, err := s.(claudeagent.SessionStoreLister).ListSessions(context.Background(), projectKey)
		must(t, err)
		return list
	}
	listSubkeys := func(t *testing.T, s claudeagent.SessionStore, key claudeagent.SessionKey) []string {
		t.Helper()
		keys, err := s.(claudeagent.SessionStoreSubkeyLister).ListSubkeys(context.Background(),
			claudeagent.SessionListSubkeysKey{ProjectKey: key.ProjectKey, SessionID: key.SessionID})
		must(t, err)
		return keys
	}
	del := func(t *testing.T, s claudeagent.SessionStore, key claudeagent.SessionKey) {
		t.Helper()
		must(t, s.(claudeagent.SessionStoreDeleter).Delete(context.Background(), key))
	}
	subKey := func(sub string) claudeagent.SessionKey {
		k := testKey
		k.Subpath = sub
		return k
	}

	// --- Required: Append + Load ---

	t.Run("1_append_then_load_preserves_entries_and_order", func(t *testing.T) {
		s := makeStore(t)
		appendTo(t, s, testKey, e(map[string]any{"uuid": "b", "n": 1}), e(map[string]any{"uuid": "a", "n": 2}))
		assertEntries(t, load(t, s, testKey),
			[]claudeagent.SessionStoreEntry{e(map[string]any{"uuid": "b", "n": 1}), e(map[string]any{"uuid": "a", "n": 2})},
			"Load after Append")
	})

	t.Run("2_load_unknown_key_returns_nil", func(t *testing.T) {
		s := makeStore(t)
		if got := load(t, s, claudeagent.SessionKey{ProjectKey: "proj", SessionID: "nope"}); got != nil {
			t.Fatalf("Load of unknown key = %v, want nil", got)
		}
		appendTo(t, s, testKey, e(map[string]any{"uuid": "x", "n": 1}))
		if got := load(t, s, subKey("nope")); got != nil {
			t.Fatalf("Load of unknown subpath = %v, want nil", got)
		}
	})

	t.Run("3_multiple_appends_preserve_call_order", func(t *testing.T) {
		s := makeStore(t)
		appendTo(t, s, testKey, e(map[string]any{"uuid": "z", "n": 1}))
		appendTo(t, s, testKey, e(map[string]any{"uuid": "a", "n": 2}), e(map[string]any{"uuid": "m", "n": 3}))
		appendTo(t, s, testKey, e(map[string]any{"uuid": "b", "n": 4}))
		assertEntries(t, load(t, s, testKey), []claudeagent.SessionStoreEntry{
			e(map[string]any{"uuid": "z", "n": 1}),
			e(map[string]any{"uuid": "a", "n": 2}),
			e(map[string]any{"uuid": "m", "n": 3}),
			e(map[string]any{"uuid": "b", "n": 4}),
		}, "Load after three Appends")
	})

	t.Run("4_append_empty_is_noop", func(t *testing.T) {
		s := makeStore(t)
		appendTo(t, s, testKey, e(map[string]any{"uuid": "a", "n": 1}))
		appendTo(t, s, testKey)
		assertEntries(t, load(t, s, testKey),
			[]claudeagent.SessionStoreEntry{e(map[string]any{"uuid": "a", "n": 1})}, "Load after empty Append")
	})

	t.Run("5_subpath_keys_independent_of_main", func(t *testing.T) {
		s := makeStore(t)
		sub := subKey("subagents/agent-1")
		appendTo(t, s, testKey, e(map[string]any{"uuid": "m", "n": 1}))
		appendTo(t, s, sub, e(map[string]any{"uuid": "s", "n": 1}))
		assertEntries(t, load(t, s, testKey), []claudeagent.SessionStoreEntry{e(map[string]any{"uuid": "m", "n": 1})}, "main")
		assertEntries(t, load(t, s, sub), []claudeagent.SessionStoreEntry{e(map[string]any{"uuid": "s", "n": 1})}, "subpath")
	})

	t.Run("6_project_key_isolation", func(t *testing.T) {
		s := makeStore(t)
		a := claudeagent.SessionKey{ProjectKey: "A", SessionID: "s1"}
		b := claudeagent.SessionKey{ProjectKey: "B", SessionID: "s1"}
		appendTo(t, s, a, e(map[string]any{"from": "A"}))
		appendTo(t, s, b, e(map[string]any{"from": "B"}))
		assertEntries(t, load(t, s, a), []claudeagent.SessionStoreEntry{e(map[string]any{"from": "A"})}, "project A")
		assertEntries(t, load(t, s, b), []claudeagent.SessionStoreEntry{e(map[string]any{"from": "B"})}, "project B")
		if hasListSessions {
			if n := len(listSessions(t, s, "A")); n != 1 {
				t.Fatalf("ListSessions(A) returned %d sessions, want 1", n)
			}
			if n := len(listSessions(t, s, "B")); n != 1 {
				t.Fatalf("ListSessions(B) returned %d sessions, want 1", n)
			}
		}
	})

	// --- Optional: ListSessions ---

	if hasListSessions {
		t.Run("7_list_sessions_returns_project_sessions", func(t *testing.T) {
			s := makeStore(t)
			appendTo(t, s, claudeagent.SessionKey{ProjectKey: "proj", SessionID: "a"}, e(map[string]any{"n": 1}))
			appendTo(t, s, claudeagent.SessionKey{ProjectKey: "proj", SessionID: "b"}, e(map[string]any{"n": 1}))
			appendTo(t, s, claudeagent.SessionKey{ProjectKey: "other", SessionID: "c"}, e(map[string]any{"n": 1}))
			sessions := listSessions(t, s, "proj")
			var ids []string
			for _, sess := range sessions {
				ids = append(ids, sess.SessionID)
				// mtime must be epoch-ms; >1e12 rules out epoch-seconds.
				if float64(sess.Mtime) <= 1e12 || math.IsInf(float64(sess.Mtime), 0) {
					t.Fatalf("session %s mtime %d is not epoch milliseconds", sess.SessionID, sess.Mtime)
				}
			}
			sort.Strings(ids)
			if !reflect.DeepEqual(ids, []string{"a", "b"}) {
				t.Fatalf("ListSessions(proj) = %v, want [a b]", ids)
			}
			if got := listSessions(t, s, "never-appended-project"); len(got) != 0 {
				t.Fatalf("ListSessions(never-appended-project) = %v, want empty", got)
			}
		})

		t.Run("8_list_sessions_excludes_subpaths", func(t *testing.T) {
			s := makeStore(t)
			main := claudeagent.SessionKey{ProjectKey: "proj", SessionID: "main"}
			appendTo(t, s, main, e(map[string]any{"n": 1}))
			sub := main
			sub.Subpath = "subagents/agent-1"
			appendTo(t, s, sub, e(map[string]any{"n": 1}))
			sessions := listSessions(t, s, "proj")
			if len(sessions) != 1 || sessions[0].SessionID != "main" {
				t.Fatalf("ListSessions(proj) = %v, want only main", sessions)
			}
		})
	}

	// --- Optional: ListSessionSummaries ---

	if hasSummaries {
		t.Run("14_list_session_summaries_round_trip_fold", func(t *testing.T) {
			s := makeStore(t)
			summarizer := s.(claudeagent.SessionStoreSummaryLister)
			key := claudeagent.SessionKey{ProjectKey: "proj", SessionID: "summ-sess"}
			appendTo(t, s, key,
				e(map[string]any{"timestamp": "2024-01-01T00:00:00.000Z", "customTitle": "first"}),
				e(map[string]any{"timestamp": "2024-01-01T00:00:01.000Z"}))
			appendTo(t, s, key, e(map[string]any{"timestamp": "2024-01-01T00:00:02.000Z", "customTitle": "second"}))
			appendTo(t, s, claudeagent.SessionKey{ProjectKey: "other", SessionID: "elsewhere"},
				e(map[string]any{"timestamp": "2024-01-01T00:00:00.000Z"}))

			summaries, err := summarizer.ListSessionSummaries(context.Background(), "proj")
			must(t, err)
			if len(summaries) != 1 || summaries[0].SessionID != "summ-sess" {
				t.Fatalf("ListSessionSummaries(proj) = %v, want only summ-sess", summaries)
			}
			summ := summaries[0]
			if float64(summ.Mtime) <= 1e12 {
				t.Fatalf("summary mtime %d is not epoch milliseconds", summ.Mtime)
			}
			// The sidecar mtime is storage write time and must share a clock
			// with ListSessions' mtime for the same session.
			if hasListSessions {
				for _, ls := range listSessions(t, s, "proj") {
					if ls.SessionID == "summ-sess" && summ.Mtime < ls.Mtime {
						t.Fatalf("summary mtime %d is older than ListSessions mtime %d", summ.Mtime, ls.Mtime)
					}
				}
			}
			if summ.Data == nil {
				t.Fatalf("summary data is nil")
			}
			refolded := claudeagent.FoldSessionSummary(&summ, key,
				[]claudeagent.SessionStoreEntry{e(map[string]any{"timestamp": "2024-01-01T00:00:03.000Z"})})
			if refolded.SessionID != "summ-sess" {
				t.Fatalf("refolded session id = %q", refolded.SessionID)
			}
			if refolded.Mtime != summ.Mtime {
				t.Fatalf("fold changed mtime: %d != %d", refolded.Mtime, summ.Mtime)
			}
			// Subagent appends must not affect the main session's summary.
			sub := key
			sub.Subpath = "subagents/agent-1"
			appendTo(t, s, sub, e(map[string]any{"timestamp": "2024-01-01T00:00:09.000Z", "customTitle": "subagent"}))
			after, err := summarizer.ListSessionSummaries(context.Background(), "proj")
			must(t, err)
			var afterData any
			for _, a := range after {
				if a.SessionID == "summ-sess" {
					afterData = a.Data
				}
			}
			if !reflect.DeepEqual(normalize(t, afterData), normalize(t, summ.Data)) {
				t.Fatalf("subagent append changed main summary: %v != %v", afterData, summ.Data)
			}
			if got, err := summarizer.ListSessionSummaries(context.Background(), "never-appended-project"); err != nil || len(got) != 0 {
				t.Fatalf("ListSessionSummaries(never-appended-project) = %v, %v; want empty", got, err)
			}
			if hasDelete {
				del(t, s, key)
				if got, err := summarizer.ListSessionSummaries(context.Background(), "proj"); err != nil || len(got) != 0 {
					t.Fatalf("ListSessionSummaries after Delete = %v, %v; want empty", got, err)
				}
			}
		})
	}

	// --- Optional: Delete ---

	if hasDelete {
		t.Run("9_delete_main_then_load_returns_nil", func(t *testing.T) {
			s := makeStore(t)
			del(t, s, claudeagent.SessionKey{ProjectKey: "proj", SessionID: "never-written"})
			appendTo(t, s, testKey, e(map[string]any{"n": 1}))
			del(t, s, testKey)
			if got := load(t, s, testKey); got != nil {
				t.Fatalf("Load after Delete = %v, want nil", got)
			}
		})

		t.Run("10_delete_main_cascades_to_subkeys", func(t *testing.T) {
			s := makeStore(t)
			sub1, sub2 := subKey("subagents/agent-1"), subKey("subagents/agent-2")
			other := claudeagent.SessionKey{ProjectKey: "proj", SessionID: "sess2"}
			otherProj := claudeagent.SessionKey{ProjectKey: "other-proj", SessionID: testKey.SessionID}
			for _, k := range []claudeagent.SessionKey{testKey, sub1, sub2, other, otherProj} {
				appendTo(t, s, k, e(map[string]any{"n": 1}))
			}
			del(t, s, testKey)
			for _, k := range []claudeagent.SessionKey{testKey, sub1, sub2} {
				if got := load(t, s, k); got != nil {
					t.Fatalf("Load(%+v) after cascading Delete = %v, want nil", k, got)
				}
			}
			if got := load(t, s, other); len(got) != 1 {
				t.Fatalf("Delete removed another session: %v", got)
			}
			if got := load(t, s, otherProj); len(got) != 1 {
				t.Fatalf("Delete removed a session of another project: %v", got)
			}
			if hasSubkeys {
				if got := listSubkeys(t, s, testKey); len(got) != 0 {
					t.Fatalf("ListSubkeys after Delete = %v, want empty", got)
				}
			}
			if hasListSessions {
				for _, ls := range listSessions(t, s, testKey.ProjectKey) {
					if ls.SessionID == testKey.SessionID {
						t.Fatalf("ListSessions still lists deleted session")
					}
				}
			}
		})

		t.Run("11_delete_subpath_removes_only_that_subkey", func(t *testing.T) {
			s := makeStore(t)
			sub1, sub2 := subKey("subagents/agent-1"), subKey("subagents/agent-2")
			appendTo(t, s, testKey, e(map[string]any{"n": 1}))
			appendTo(t, s, sub1, e(map[string]any{"n": 1}))
			appendTo(t, s, sub2, e(map[string]any{"n": 1}))
			del(t, s, sub1)
			if got := load(t, s, sub1); got != nil {
				t.Fatalf("Load(sub1) after Delete = %v, want nil", got)
			}
			if got := load(t, s, sub2); len(got) != 1 {
				t.Fatalf("Delete(sub1) removed sub2: %v", got)
			}
			if got := load(t, s, testKey); len(got) != 1 {
				t.Fatalf("Delete(sub1) removed the main transcript: %v", got)
			}
			if hasSubkeys {
				if got := listSubkeys(t, s, testKey); !reflect.DeepEqual(got, []string{"subagents/agent-2"}) {
					t.Fatalf("ListSubkeys = %v, want [subagents/agent-2]", got)
				}
			}
		})
	}

	// --- Optional: ListSubkeys ---

	if hasSubkeys {
		t.Run("12_list_subkeys_returns_subpaths", func(t *testing.T) {
			s := makeStore(t)
			appendTo(t, s, testKey, e(map[string]any{"n": 1}))
			appendTo(t, s, subKey("subagents/agent-1"), e(map[string]any{"n": 1}))
			appendTo(t, s, subKey("subagents/agent-2"), e(map[string]any{"n": 1}))
			appendTo(t, s, claudeagent.SessionKey{ProjectKey: testKey.ProjectKey, SessionID: "other-sess", Subpath: "subagents/agent-x"}, e(map[string]any{"n": 1}))
			got := listSubkeys(t, s, testKey)
			sort.Strings(got)
			if !reflect.DeepEqual(got, []string{"subagents/agent-1", "subagents/agent-2"}) {
				t.Fatalf("ListSubkeys = %v, want [subagents/agent-1 subagents/agent-2]", got)
			}
		})

		t.Run("13_list_subkeys_excludes_main_transcript", func(t *testing.T) {
			s := makeStore(t)
			appendTo(t, s, testKey, e(map[string]any{"n": 1}))
			if got := listSubkeys(t, s, testKey); len(got) != 0 {
				t.Fatalf("ListSubkeys = %v, want empty", got)
			}
			if got := listSubkeys(t, s, claudeagent.SessionKey{ProjectKey: "proj", SessionID: "never-appended"}); len(got) != 0 {
				t.Fatalf("ListSubkeys(never-appended) = %v, want empty", got)
			}
		})
	}
}
