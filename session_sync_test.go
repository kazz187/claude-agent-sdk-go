package claudeagent

// Local (on-disk) session tests, ported from claude-agent-sdk-python
// tests/test_sessions.py, test_session_mutations.py and
// test_session_import.py. Every test points CLAUDE_CONFIG_DIR at a temp dir.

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
	"testing"
	"time"
)

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

// ssConfigDir creates <tmp>/.claude/projects and points CLAUDE_CONFIG_DIR at it.
func ssConfigDir(t *testing.T) string {
	t.Helper()
	dir := filepath.Join(t.TempDir(), ".claude")
	if err := os.MkdirAll(filepath.Join(dir, "projects"), 0o755); err != nil {
		t.Fatal(err)
	}
	t.Setenv("CLAUDE_CONFIG_DIR", dir)
	return dir
}

// ssProjectDirFor creates the sanitized project dir for projectPath.
func ssProjectDirFor(t *testing.T, configDir, projectPath string) string {
	t.Helper()
	d := filepath.Join(configDir, "projects", sanitizePath(projectPath))
	if err := os.MkdirAll(d, 0o755); err != nil {
		t.Fatal(err)
	}
	return d
}

// ssProject creates a real project directory and its sanitized session dir.
func ssProject(t *testing.T, configDir string) (projectPath, projectDir string) {
	t.Helper()
	projectPath = filepath.Join(t.TempDir(), "proj")
	if err := os.MkdirAll(projectPath, 0o755); err != nil {
		t.Fatal(err)
	}
	return projectPath, ssProjectDirFor(t, configDir, canonicalizePath(projectPath))
}

// ssWriteLines writes each value as one JSONL line (strings are written
// verbatim, anything else is JSON-encoded).
func ssWriteLines(t *testing.T, path string, lines ...any) {
	t.Helper()
	var b strings.Builder
	for _, l := range lines {
		if s, ok := l.(string); ok {
			b.WriteString(s)
		} else {
			raw, err := json.Marshal(l)
			if err != nil {
				t.Fatal(err)
			}
			b.Write(raw)
		}
		b.WriteByte('\n')
	}
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, []byte(b.String()), 0o644); err != nil {
		t.Fatal(err)
	}
}

func ssReadLines(t *testing.T, path string) []string {
	t.Helper()
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	return strings.Split(strings.TrimSpace(string(data)), "\n")
}

// ssMakeSessionFile mirrors the Python fixture: a user line, an assistant
// line and a summary/metadata tail line.
func ssMakeSessionFile(t *testing.T, projectDir, sid, firstPrompt string, first map[string]any, tail map[string]any) (string, string) {
	t.Helper()
	if sid == "" {
		sid = newUUID()
	}
	if firstPrompt == "" {
		firstPrompt = "Hello Claude"
	}
	firstEntry := map[string]any{"type": "user", "message": map[string]any{"role": "user", "content": firstPrompt}}
	for k, v := range first {
		firstEntry[k] = v
	}
	tailEntry := map[string]any{"type": "summary"}
	for k, v := range tail {
		tailEntry[k] = v
	}
	path := filepath.Join(projectDir, sid+".jsonl")
	ssWriteLines(t, path, firstEntry, map[string]any{"type": "assistant", "message": map[string]any{"role": "assistant", "content": "Hi there!"}}, tailEntry)
	return sid, path
}

func ssEntry(typ, uid string, parent any, sid string, content any, extras map[string]any) map[string]any {
	e := map[string]any{"type": typ, "uuid": uid, "parentUuid": parent, "sessionId": sid}
	if content != nil {
		role := typ
		if typ != "user" && typ != "assistant" {
			role = "user"
		}
		e["message"] = map[string]any{"role": role, "content": content}
	}
	for k, v := range extras {
		e[k] = v
	}
	return e
}

// ssParallelTurn builds one assistant turn with `tools` parallel calls, as
// the CLI writes it: one assistant entry per tool_use (sharing message.id)
// chained one after another, and one tool_result entry per call parented
// to its own call. resultOrder is the order results are written in.
func ssParallelTurn(sid, parent string, tools int, resultOrder []int) (calls, results []map[string]any) {
	for i := range tools {
		p := parent
		if len(calls) > 0 {
			p = calls[len(calls)-1]["uuid"].(string)
		}
		call := ssEntry("assistant", fmt.Sprintf("call-%d", i), p, sid,
			[]any{map[string]any{"type": "tool_use", "id": fmt.Sprintf("toolu_%d", i), "name": "Read", "input": map[string]any{}}},
			map[string]any{"timestamp": fmt.Sprintf("2026-01-01T00:00:01.%03dZ", i)})
		call["message"].(map[string]any)["id"] = "msg_parallel"
		calls = append(calls, call)
	}
	for pos, i := range resultOrder {
		results = append(results, ssEntry("user", fmt.Sprintf("result-%d", i), fmt.Sprintf("call-%d", i), sid,
			[]any{map[string]any{"type": "tool_result", "tool_use_id": fmt.Sprintf("toolu_%d", i), "content": "ok"}},
			map[string]any{"sourceToolAssistantUUID": fmt.Sprintf("call-%d", i), "timestamp": fmt.Sprintf("2026-01-01T00:00:02.%03dZ", pos)}))
	}
	return calls, results
}

func ssUUIDs(msgs []*SessionMessage) []string {
	var out []string
	for _, m := range msgs {
		out = append(out, m.UUID)
	}
	return out
}

func ssBlockIDs(msgs []*SessionMessage, blockType, field string) []string {
	var out []string
	for _, m := range msgs {
		content, ok := m.Message["content"].([]any)
		if !ok {
			continue
		}
		for _, b := range content {
			if block, ok := b.(map[string]any); ok && block["type"] == blockType {
				out = append(out, fmt.Sprint(block[field]))
			}
		}
	}
	return out
}

// ssChain runs buildConversationChain on entries after a JSON round trip
// (so values have the shapes json.Unmarshal produces).
func ssChain(t *testing.T, entries ...map[string]any) []string {
	t.Helper()
	var parsed []transcriptEntry
	for _, e := range entries {
		var te transcriptEntry
		if err := json.Unmarshal(qtJSON(t, e), &te); err != nil {
			t.Fatal(err)
		}
		parsed = append(parsed, te)
	}
	var out []string
	for _, e := range buildConversationChain(parsed) {
		out = append(out, fmt.Sprint(e["uuid"]))
	}
	return out
}

func ssPrompt() map[string]any {
	return map[string]any{"type": "user", "uuid": "prompt", "parentUuid": nil}
}

func ssJoin(parts ...[]map[string]any) []map[string]any {
	var out []map[string]any
	for _, p := range parts {
		out = append(out, p...)
	}
	return out
}

// ---------------------------------------------------------------------------
// GetSessionMessages: parallel tool calls
// ---------------------------------------------------------------------------

func TestSessionGetSessionMessagesParallelToolCalls(t *testing.T) {
	for _, order := range [][]int{{0, 1, 2}, {2, 1, 0}, {1, 2, 0}, {0, 2, 1}} {
		t.Run(fmt.Sprint(order), func(t *testing.T) {
			cfg := ssConfigDir(t)
			projectPath, projectDir := ssProject(t, cfg)
			sid := newUUID()
			calls, results := ssParallelTurn(sid, "prompt", 3, order)
			entries := ssJoin(
				[]map[string]any{ssEntry("user", "prompt", nil, sid, "read them", nil)},
				calls, results,
				[]map[string]any{ssEntry("assistant", "answer", results[len(results)-1]["uuid"], sid, "done", nil)},
			)
			lines := make([]any, len(entries))
			for i, e := range entries {
				lines[i] = e
			}
			ssWriteLines(t, filepath.Join(projectDir, sid+".jsonl"), lines...)

			msgs := GetSessionMessages(sid, projectPath, 0, 0)
			if got := ssBlockIDs(msgs, "tool_use", "id"); !reflect.DeepEqual(got, []string{"toolu_0", "toolu_1", "toolu_2"}) {
				t.Errorf("call ids = %v", got)
			}
			resultIDs := ssBlockIDs(msgs, "tool_result", "tool_use_id")
			sort.Strings(resultIDs)
			if !reflect.DeepEqual(resultIDs, []string{"toolu_0", "toolu_1", "toolu_2"}) {
				t.Errorf("result ids = %v", resultIDs)
			}
			uuids := ssUUIDs(msgs)
			if len(msgs) != 8 || len(stSet(uuids...)) != 8 {
				t.Fatalf("uuids = %v, want 8 distinct", uuids)
			}
			var types []string
			for _, m := range msgs[1:7] {
				types = append(types, m.Type)
			}
			if uuids[0] != "prompt" || uuids[7] != "answer" || !reflect.DeepEqual(types, []string{"assistant", "assistant", "assistant", "user", "user", "user"}) {
				t.Errorf("turn not kept whole: %v (%v)", uuids, types)
			}
			if msgs[0].SessionID != sid {
				t.Errorf("session id = %q", msgs[0].SessionID)
			}
		})
	}
}

func TestSessionGetSessionMessagesParallelToolCallsAsLastTurn(t *testing.T) {
	cfg := ssConfigDir(t)
	projectPath, projectDir := ssProject(t, cfg)
	sid := newUUID()
	calls, results := ssParallelTurn(sid, "prompt", 2, []int{1, 0})
	ssWriteLines(t, filepath.Join(projectDir, sid+".jsonl"), ssEntry("user", "prompt", nil, sid, "read them", nil), calls[0], calls[1], results[0], results[1])
	if got := ssUUIDs(GetSessionMessages(sid, projectPath, 0, 0)); !reflect.DeepEqual(got, []string{"prompt", "call-0", "call-1", "result-1", "result-0"}) {
		t.Errorf("uuids = %v", got)
	}
}

func TestSessionGetSessionMessagesParallelLimitOffset(t *testing.T) {
	cfg := ssConfigDir(t)
	projectPath, projectDir := ssProject(t, cfg)
	sid := newUUID()
	calls, results := ssParallelTurn(sid, "prompt", 3, []int{0, 1, 2})
	lines := []any{ssEntry("user", "prompt", nil, sid, "read them", nil)}
	for _, e := range ssJoin(calls, results) {
		lines = append(lines, e)
	}
	lines = append(lines, ssEntry("assistant", "answer", "result-2", sid, "k", nil))
	ssWriteLines(t, filepath.Join(projectDir, sid+".jsonl"), lines...)
	if got := ssUUIDs(GetSessionMessages(sid, projectPath, 3, 4)); !reflect.DeepEqual(got, []string{"result-0", "result-1", "result-2"}) {
		t.Errorf("page = %v", got)
	}
}

func TestSessionBuildConversationChainBasics(t *testing.T) {
	if got := buildConversationChain(nil); len(got) != 0 {
		t.Errorf("empty = %v", got)
	}
	if got := ssChain(t, map[string]any{"type": "user", "uuid": "a", "parentUuid": nil}); !reflect.DeepEqual(got, []string{"a"}) {
		t.Errorf("single = %v", got)
	}
	if got := ssChain(t,
		map[string]any{"type": "user", "uuid": "a", "parentUuid": nil},
		map[string]any{"type": "assistant", "uuid": "b", "parentUuid": "a"},
		map[string]any{"type": "user", "uuid": "c", "parentUuid": "b"},
	); !reflect.DeepEqual(got, []string{"a", "b", "c"}) {
		t.Errorf("linear = %v", got)
	}
	if got := ssChain(t,
		map[string]any{"type": "progress", "uuid": "a", "parentUuid": nil},
		map[string]any{"type": "progress", "uuid": "b", "parentUuid": "a"},
	); len(got) != 0 {
		t.Errorf("only progress = %v", got)
	}
}

func TestSessionBuildConversationChainParallelRecovery(t *testing.T) {
	t.Run("recovers sibling calls dropped by the walk", func(t *testing.T) {
		calls, results := ssParallelTurn("s", "prompt", 3, []int{1, 2, 0})
		got := ssChain(t, ssJoin([]map[string]any{ssPrompt()}, calls, results, []map[string]any{{"type": "assistant", "uuid": "answer", "parentUuid": "result-0"}})...)
		want := []string{"prompt", "call-0", "call-1", "call-2", "result-1", "result-2", "result-0", "answer"}
		if !reflect.DeepEqual(got, want) {
			t.Errorf("chain = %v, want %v", got, want)
		}
	})
	t.Run("recovered results in completion order", func(t *testing.T) {
		calls, results := ssParallelTurn("s", "prompt", 3, []int{1, 0, 2})
		got := ssChain(t, ssJoin([]map[string]any{ssPrompt()}, calls, results, []map[string]any{{"type": "assistant", "uuid": "answer", "parentUuid": "result-2"}})...)
		want := []string{"prompt", "call-0", "call-1", "call-2", "result-1", "result-0", "result-2", "answer"}
		if !reflect.DeepEqual(got, want) {
			t.Errorf("chain = %v, want %v", got, want)
		}
	})
	t.Run("recovered calls in timestamp order", func(t *testing.T) {
		calls, results := ssParallelTurn("s", "prompt", 3, []int{1, 2, 0})
		got := ssChain(t, ssJoin([]map[string]any{ssPrompt(), calls[0], calls[2], calls[1]}, results, []map[string]any{{"type": "assistant", "uuid": "answer", "parentUuid": "result-0"}})...)
		if len(got) < 4 || !reflect.DeepEqual(got[1:4], []string{"call-0", "call-1", "call-2"}) {
			t.Errorf("chain = %v", got)
		}
	})
	t.Run("sequential tool calls unchanged", func(t *testing.T) {
		entries := []map[string]any{
			ssPrompt(),
			{"type": "assistant", "uuid": "call-0", "parentUuid": "prompt", "message": map[string]any{"id": "msg_1", "content": []any{map[string]any{"type": "tool_use", "id": "toolu_0"}}}},
			{"type": "user", "uuid": "result-0", "parentUuid": "call-0", "message": map[string]any{"content": []any{map[string]any{"type": "tool_result", "tool_use_id": "toolu_0"}}}},
			{"type": "assistant", "uuid": "call-1", "parentUuid": "result-0", "message": map[string]any{"id": "msg_1", "content": []any{map[string]any{"type": "tool_use", "id": "toolu_1"}}}},
			{"type": "user", "uuid": "result-1", "parentUuid": "call-1", "message": map[string]any{"content": []any{map[string]any{"type": "tool_result", "tool_use_id": "toolu_1"}}}},
		}
		if got := ssChain(t, entries...); !reflect.DeepEqual(got, []string{"prompt", "call-0", "result-0", "call-1", "result-1"}) {
			t.Errorf("chain = %v", got)
		}
	})
	t.Run("abandoned branch not recovered", func(t *testing.T) {
		calls, results := ssParallelTurn("s", "prompt", 2, []int{0, 1})
		old := map[string]any{"type": "assistant", "uuid": "old-call", "parentUuid": "prompt", "message": map[string]any{"id": "msg_abandoned", "content": []any{map[string]any{"type": "tool_use", "id": "toolu_old"}}}}
		oldResult := map[string]any{"type": "user", "uuid": "old-result", "parentUuid": "old-call", "message": map[string]any{"content": []any{map[string]any{"type": "tool_result", "tool_use_id": "toolu_old"}}}}
		got := ssChain(t, ssJoin([]map[string]any{ssPrompt(), old, oldResult}, calls, results)...)
		if want := []string{"prompt", "call-0", "call-1", "result-0", "result-1"}; !reflect.DeepEqual(got, want) {
			t.Errorf("chain = %v, want %v", got, want)
		}
	})
	t.Run("result whose parent is outside the turn", func(t *testing.T) {
		calls, results := ssParallelTurn("s", "prompt", 2, []int{0, 1})
		results[0]["parentUuid"] = "missing"
		delete(results[0], "sourceToolAssistantUUID")
		got := ssChain(t, ssJoin([]map[string]any{ssPrompt()}, calls, results, []map[string]any{{"type": "assistant", "uuid": "answer", "parentUuid": "result-1"}})...)
		if want := []string{"prompt", "call-0", "call-1", "result-0", "result-1", "answer"}; !reflect.DeepEqual(got, want) {
			t.Errorf("chain = %v, want %v", got, want)
		}
	})
	t.Run("does not duplicate an answered call", func(t *testing.T) {
		calls, results := ssParallelTurn("s", "prompt", 2, []int{0, 1})
		dup := map[string]any{}
		for k, v := range results[1] {
			dup[k] = v
		}
		dup["uuid"], dup["parentUuid"] = "result-1-copy", "elsewhere"
		delete(dup, "sourceToolAssistantUUID")
		got := ssChain(t, ssJoin([]map[string]any{ssPrompt()}, calls, results, []map[string]any{dup, {"type": "assistant", "uuid": "answer", "parentUuid": "result-1"}})...)
		if want := []string{"prompt", "call-0", "call-1", "result-0", "result-1", "answer"}; !reflect.DeepEqual(got, want) {
			t.Errorf("chain = %v, want %v", got, want)
		}
	})
	t.Run("does not pull in another agent's result", func(t *testing.T) {
		calls, results := ssParallelTurn("s", "prompt", 2, []int{0, 1})
		results[0]["parentUuid"] = "sidechain-call"
		results[0]["isSidechain"] = true
		results[0]["agentId"] = "agent-1"
		delete(results[0], "sourceToolAssistantUUID")
		got := ssChain(t, ssJoin([]map[string]any{ssPrompt()}, calls, results, []map[string]any{{"type": "assistant", "uuid": "answer", "parentUuid": "result-1"}})...)
		if want := []string{"prompt", "call-0", "call-1", "result-1", "answer"}; !reflect.DeepEqual(got, want) {
			t.Errorf("chain = %v, want %v", got, want)
		}
	})
	t.Run("tolerates malformed entries", func(t *testing.T) {
		calls, results := ssParallelTurn("s", "prompt", 2, []int{0, 1})
		results[0]["timestamp"] = 12345
		got := ssChain(t, ssJoin([]map[string]any{ssPrompt()}, calls, results, []map[string]any{
			{"type": "assistant", "uuid": "no-message", "parentUuid": "result-1"},
			{"type": "assistant", "uuid": "odd", "parentUuid": "no-message", "message": map[string]any{"id": 7, "content": []any{"text", nil, map[string]any{"type": "tool_use"}}}},
			{"type": "user", "uuid": "odd-result", "parentUuid": "odd", "message": map[string]any{"content": []any{map[string]any{"type": "tool_result", "tool_use_id": 3}}}},
		})...)
		if want := []string{"prompt", "call-0", "call-1", "result-0", "result-1", "no-message", "odd", "odd-result"}; !reflect.DeepEqual(got, want) {
			t.Errorf("chain = %v, want %v", got, want)
		}
	})
}

func TestSessionGetSessionMessagesFiltersAndMissing(t *testing.T) {
	cfg := ssConfigDir(t)
	projectPath, projectDir := ssProject(t, cfg)
	sid := newUUID()
	ssWriteLines(t, filepath.Join(projectDir, sid+".jsonl"),
		ssEntry("user", "u1", nil, sid, "hi", nil),
		ssEntry("user", "meta", "u1", sid, "meta", map[string]any{"isMeta": true}),
		"not json {",
		ssEntry("progress", "p1", "meta", sid, nil, nil),
		map[string]any{"type": "custom-title", "customTitle": "x", "sessionId": sid},
		ssEntry("assistant", "a1", "p1", sid, "hello", nil),
	)
	if got := ssUUIDs(GetSessionMessages(sid, projectPath, 0, 0)); !reflect.DeepEqual(got, []string{"u1", "a1"}) {
		t.Errorf("visible messages = %v", got)
	}
	// Found without a directory too.
	if got := len(GetSessionMessages(sid, "", 0, 0)); got != 2 {
		t.Errorf("messages without directory = %d", got)
	}
	if got := GetSessionMessages(newUUID(), projectPath, 0, 0); len(got) != 0 {
		t.Errorf("unknown session = %v", got)
	}
	if got := GetSessionMessages("not-a-uuid", projectPath, 0, 0); got != nil {
		t.Errorf("non-uuid = %v", got)
	}
	empty := newUUID()
	ssWriteLines(t, filepath.Join(projectDir, empty+".jsonl"))
	if got := GetSessionMessages(empty, projectPath, 0, 0); len(got) != 0 {
		t.Errorf("empty transcript = %v", got)
	}
}

// ---------------------------------------------------------------------------
// ListSessions / GetSessionInfo metadata
// ---------------------------------------------------------------------------

func TestSessionListSessionsMetadata(t *testing.T) {
	cfg := ssConfigDir(t)
	projectPath, projectDir := ssProject(t, cfg)
	sid, path := ssMakeSessionFile(t, projectDir, "", "What is 2+2?", map[string]any{"cwd": "/work", "gitBranch": "main"}, map[string]any{"gitBranch": "feature"})
	titled, _ := ssMakeSessionFile(t, projectDir, "", "", nil, map[string]any{"customTitle": "My Title", "summary": "sum"})
	summarized, _ := ssMakeSessionFile(t, projectDir, "", "", nil, map[string]any{"summary": "A summary"})
	ssMakeSessionFile(t, projectDir, "", "", map[string]any{"isSidechain": true}, nil)
	ssWriteLines(t, filepath.Join(projectDir, "not-a-uuid.jsonl"), map[string]any{"type": "user", "message": map[string]any{"content": "x"}})
	ssWriteLines(t, filepath.Join(projectDir, newUUID()+".txt"), map[string]any{"type": "user", "message": map[string]any{"content": "x"}})
	if err := os.WriteFile(filepath.Join(projectDir, newUUID()+".jsonl"), nil, 0o644); err != nil {
		t.Fatal(err)
	}

	base := time.Now().Add(-time.Hour)
	for i, p := range []string{path, filepath.Join(projectDir, titled+".jsonl"), filepath.Join(projectDir, summarized+".jsonl")} {
		mt := base.Add(time.Duration(i) * time.Minute)
		if err := os.Chtimes(p, mt, mt); err != nil {
			t.Fatal(err)
		}
	}

	sessions := ListSessions(projectPath, 0, 0, false)
	if ids := stIDs(sessions); !reflect.DeepEqual(ids, []string{summarized, titled, sid}) {
		t.Fatalf("sessions = %v, want newest first and sidechain/non-uuid/empty filtered", ids)
	}
	by := map[string]*SDKSessionInfo{}
	for _, s := range sessions {
		by[s.SessionID] = s
	}
	if s := by[sid]; s.Summary != "What is 2+2?" || s.FirstPrompt != "What is 2+2?" || s.GitBranch != "feature" || s.Cwd != "/work" || s.FileSize == nil || *s.FileSize == 0 {
		t.Errorf("session = %+v", s)
	}
	if s := by[titled]; s.Summary != "My Title" || s.CustomTitle != "My Title" || s.Cwd != canonicalizePath(projectPath) {
		t.Errorf("titled = %+v", s)
	}
	if s := by[summarized]; s.Summary != "A summary" || s.CustomTitle != "" {
		t.Errorf("summarized = %+v", s)
	}
	if page := ListSessions(projectPath, 1, 1, false); len(page) != 1 || page[0].SessionID != titled {
		t.Errorf("page = %v", stIDs(page))
	}
	if all := ListSessions("", 0, 0, false); len(all) != 3 {
		t.Errorf("all projects = %v", stIDs(all))
	}
	if got := ListSessions(filepath.Join(t.TempDir(), "nope"), 0, 0, false); len(got) != 0 {
		t.Errorf("unknown project = %v", got)
	}

	info := GetSessionInfo(sid, projectPath)
	if info == nil || info.SessionID != sid || info.Summary != "What is 2+2?" {
		t.Errorf("GetSessionInfo = %+v", info)
	}
	if info := GetSessionInfo(sid, ""); info == nil || info.SessionID != sid {
		t.Errorf("GetSessionInfo without directory = %+v", info)
	}
	for _, id := range []string{newUUID(), "not-a-uuid"} {
		if info := GetSessionInfo(id, projectPath); info != nil {
			t.Errorf("GetSessionInfo(%q) = %+v", id, info)
		}
	}
}

func TestSessionCreatedAt(t *testing.T) {
	cfg := ssConfigDir(t)
	projectPath, projectDir := ssProject(t, cfg)
	write := func(lines ...any) string {
		sid := newUUID()
		ssWriteLines(t, filepath.Join(projectDir, sid+".jsonl"), lines...)
		return sid
	}
	user := func(ts any) map[string]any {
		e := map[string]any{"type": "user", "message": map[string]any{"content": "hello"}}
		if ts != nil {
			e["timestamp"] = ts
		}
		return e
	}
	cases := []struct {
		name string
		sid  string
		want *int64
	}{
		{"iso timestamp", write(user("2026-01-15T10:30:00.000Z"), map[string]any{"type": "assistant", "message": map[string]any{"content": "hi"}, "timestamp": "2026-01-15T10:35:00.000Z"}), ptrInt64(1768473000000)},
		{"first line lacks timestamp", write(map[string]any{"type": "permission-mode", "permissionMode": "acceptEdits"}, user("2026-01-15T10:30:00.000Z")), ptrInt64(1768473000000)},
		{"explicit offset", write(user("2026-01-15T10:30:00+00:00")), ptrInt64(1768473000000)},
		{"missing", write(user(nil)), nil},
		{"invalid", write(user("not-a-valid-iso-date")), nil},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			info := GetSessionInfo(tc.sid, projectPath)
			if info == nil {
				t.Fatal("session not found")
			}
			if !reflect.DeepEqual(info.CreatedAt, tc.want) {
				t.Errorf("CreatedAt = %v, want %v", deref(info.CreatedAt), deref(tc.want))
			}
		})
	}

	sid := write(user("2026-01-01T00:00:00.000Z"))
	feb := time.Unix(1769904000, 0)
	_ = os.Chtimes(filepath.Join(projectDir, sid+".jsonl"), feb, feb)
	if info := GetSessionInfo(sid, projectPath); info == nil || info.CreatedAt == nil || *info.CreatedAt > info.LastModified {
		t.Errorf("created_at > last_modified: %+v", info)
	}
}

func ptrInt64(v int64) *int64 { return &v }

func deref(p *int64) any {
	if p == nil {
		return nil
	}
	return *p
}

func TestSessionTagExtraction(t *testing.T) {
	cfg := ssConfigDir(t)
	projectPath, projectDir := ssProject(t, cfg)
	tagLine := func(sid, tag string) string {
		return fmt.Sprintf(`{"type":"tag","tag":%q,"sessionId":%q}`, tag, sid)
	}
	userLine := map[string]any{"type": "user", "message": map[string]any{"content": "tag this v1.0"}}
	toolUse := map[string]any{"type": "assistant", "message": map[string]any{"content": []any{
		map[string]any{"type": "tool_use", "name": "mcp__docker__build", "input": map[string]any{"tag": "myapp:v2", "context": "."}},
	}}}
	cases := []struct {
		name  string
		lines func(sid string) []any
		want  string
	}{
		{"from tail", func(sid string) []any { return []any{userLine, tagLine(sid, "my-tag")} }, "my-tag"},
		{"last wins", func(sid string) []any { return []any{userLine, tagLine(sid, "first"), tagLine(sid, "second")} }, "second"},
		{"empty clears", func(sid string) []any { return []any{userLine, tagLine(sid, "x"), tagLine(sid, "")} }, ""},
		{"absent", func(string) []any { return []any{userLine} }, ""},
		{"ignores tool_use inputs", func(sid string) []any { return []any{userLine, tagLine(sid, "real-tag"), toolUse} }, "real-tag"},
		{"only tool_use tag", func(string) []any { return []any{userLine, toolUse} }, ""},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			sid := newUUID()
			ssWriteLines(t, filepath.Join(projectDir, sid+".jsonl"), tc.lines(sid)...)
			info := GetSessionInfo(sid, projectPath)
			if info == nil || info.Tag != tc.want {
				t.Errorf("tag = %+v, want %q", info, tc.want)
			}
			for _, s := range ListSessions(projectPath, 0, 0, false) {
				if s.SessionID == sid && s.Tag != tc.want {
					t.Errorf("ListSessions tag = %q, want %q", s.Tag, tc.want)
				}
			}
		})
	}
}

// ---------------------------------------------------------------------------
// Subagents
// ---------------------------------------------------------------------------

// ssSessionWithSubagents creates a session with a subagents dir and returns
// (sessionID, subagentsDir).
func ssSessionWithSubagents(t *testing.T, projectDir string, agentIDs ...string) (string, string) {
	t.Helper()
	sid, _ := ssMakeSessionFile(t, projectDir, "", "", nil, nil)
	sub := filepath.Join(projectDir, sid, "subagents")
	if err := os.MkdirAll(sub, 0o755); err != nil {
		t.Fatal(err)
	}
	for _, id := range agentIDs {
		ssWriteLines(t, filepath.Join(sub, "agent-"+id+".jsonl"), map[string]any{"type": "user", "uuid": "u", "parentUuid": nil})
	}
	return sid, sub
}

// ssWriteAgent writes a two-message subagent transcript and an optional
// .meta.json sidecar (a string is written verbatim).
func ssWriteAgent(t *testing.T, dir, agentID, sid string, meta any) (string, string) {
	t.Helper()
	u, a := newUUID(), newUUID()
	ssWriteLines(t, filepath.Join(dir, "agent-"+agentID+".jsonl"),
		ssEntry("user", u, nil, sid, "hi", nil), ssEntry("assistant", a, u, sid, "hello", nil))
	switch m := meta.(type) {
	case nil:
	case string:
		_ = os.WriteFile(filepath.Join(dir, "agent-"+agentID+".meta.json"), []byte(m), 0o644)
	default:
		_ = os.WriteFile(filepath.Join(dir, "agent-"+agentID+".meta.json"), qtJSON(t, m), 0o644)
	}
	return u, a
}

func TestSessionListSubagents(t *testing.T) {
	cfg := ssConfigDir(t)
	projectPath, projectDir := ssProject(t, cfg)

	sid, sub := ssSessionWithSubagents(t, projectDir, "top", "b-agent")
	nested := filepath.Join(sub, "workflows", "run-1")
	ssWriteLines(t, filepath.Join(nested, "agent-nested.jsonl"), map[string]any{})
	ssWriteLines(t, filepath.Join(sub, "notes.jsonl"), map[string]any{})
	ssWriteLines(t, filepath.Join(sub, "agent-x.meta.json"), map[string]any{})
	got := ListSubagents(sid, projectPath)
	sort.Strings(got)
	if !reflect.DeepEqual(got, []string{"b-agent", "nested", "top"}) {
		t.Errorf("ListSubagents = %v", got)
	}

	noSub, _ := ssMakeSessionFile(t, projectDir, "", "", nil, nil)
	emptySub, _ := ssSessionWithSubagents(t, projectDir)
	for name, id := range map[string]string{"invalid": "not-a-uuid", "nonexistent": newUUID(), "no subagents dir": noSub, "empty subagents dir": emptySub} {
		if got := ListSubagents(id, projectPath); len(got) != 0 {
			t.Errorf("%s: ListSubagents = %v", name, got)
		}
	}

	// Without a directory every project is searched.
	other := ssProjectDirFor(t, cfg, "/some/project")
	osid, _ := ssSessionWithSubagents(t, other, "x")
	if got := ListSubagents(osid, ""); !reflect.DeepEqual(got, []string{"x"}) {
		t.Errorf("ListSubagents without directory = %v", got)
	}
}

func TestSessionGetSubagentMessages(t *testing.T) {
	cfg := ssConfigDir(t)
	projectPath, projectDir := ssProject(t, cfg)
	sid, sub := ssSessionWithSubagents(t, projectDir)

	u, a := ssWriteAgent(t, sub, "abc", sid, map[string]any{"agentType": "general-purpose", "toolUseId": "toolu_01ABC", "parentAgentId": "a-parent", "spawnDepth": 2})
	msgs := GetSubagentMessages(sid, "abc", projectPath, 0, 0)
	if !reflect.DeepEqual(ssUUIDs(msgs), []string{u, a}) {
		t.Fatalf("messages = %v", ssUUIDs(msgs))
	}
	for _, m := range msgs {
		if m.ParentToolUseID != "toolu_01ABC" || m.ParentAgentID != "a-parent" || m.SessionID != sid {
			t.Errorf("message = %+v", m)
		}
	}
	if page := GetSubagentMessages(sid, "abc", projectPath, 1, 1); !reflect.DeepEqual(ssUUIDs(page), []string{a}) {
		t.Errorf("page = %v", ssUUIDs(page))
	}

	nested := filepath.Join(sub, "workflows", "run-1")
	ssWriteAgent(t, nested, "deep", sid, map[string]any{"toolUseId": "toolu_nested"})
	deep := GetSubagentMessages(sid, "deep", projectPath, 0, 0)
	if len(deep) != 2 || deep[0].ParentToolUseID != "toolu_nested" || deep[0].ParentAgentID != "" {
		t.Errorf("nested messages = %+v", deep)
	}

	for name, meta := range map[string]any{
		"no sidecar":    nil,
		"invalid json":  "not json {",
		"no ids":        map[string]any{"agentType": "general-purpose"},
		"wrong types":   map[string]any{"toolUseId": 42, "parentAgentId": []any{"x"}},
		"not an object": "[1, 2]",
	} {
		t.Run(name, func(t *testing.T) {
			id := strings.ReplaceAll(name, " ", "-")
			ssWriteAgent(t, sub, id, sid, meta)
			msgs := GetSubagentMessages(sid, id, projectPath, 0, 0)
			if len(msgs) != 2 {
				t.Fatalf("messages = %d", len(msgs))
			}
			for _, m := range msgs {
				if m.ParentToolUseID != "" || m.ParentAgentID != "" {
					t.Errorf("parent ids = %q/%q", m.ParentToolUseID, m.ParentAgentID)
				}
			}
		})
	}
	t.Run("sidecar is a directory", func(t *testing.T) {
		ssWriteAgent(t, sub, "dirmeta", sid, nil)
		_ = os.Mkdir(filepath.Join(sub, "agent-dirmeta.meta.json"), 0o755)
		if msgs := GetSubagentMessages(sid, "dirmeta", projectPath, 0, 0); len(msgs) != 2 || msgs[0].ParentToolUseID != "" {
			t.Errorf("messages = %+v", msgs)
		}
	})

	u1 := newUUID()
	ssWriteLines(t, filepath.Join(sub, "agent-corrupt.jsonl"), ssEntry("user", u1, nil, sid, "hi", nil), "not json", ssEntry("assistant", newUUID(), u1, sid, "ok", nil))
	if msgs := GetSubagentMessages(sid, "corrupt", projectPath, 0, 0); len(msgs) != 2 {
		t.Errorf("corrupt-line messages = %d", len(msgs))
	}
	_ = os.WriteFile(filepath.Join(sub, "agent-empty.jsonl"), nil, 0o644)
	for name, args := range map[string][2]string{
		"empty agent file": {sid, "empty"}, "unknown agent": {sid, "nope"},
		"empty agent id": {sid, ""}, "invalid session": {"not-a-uuid", "abc"}, "unknown session": {newUUID(), "abc"},
	} {
		if msgs := GetSubagentMessages(args[0], args[1], projectPath, 0, 0); len(msgs) != 0 {
			t.Errorf("%s: messages = %v", name, msgs)
		}
	}
}

// ---------------------------------------------------------------------------
// Mutations: delete / rename / tag / fork
// ---------------------------------------------------------------------------

func ssAssertNotFound(t *testing.T, what string, err error) {
	t.Helper()
	if !errors.Is(err, ErrSessionNotFound) || !errors.Is(err, fs.ErrNotExist) {
		t.Errorf("%s: err = %v, want ErrSessionNotFound / fs.ErrNotExist", what, err)
	}
}

func TestSessionDeleteSession(t *testing.T) {
	cfg := ssConfigDir(t)
	projectPath, projectDir := ssProject(t, cfg)

	sid, path := ssMakeSessionFile(t, projectDir, "", "", nil, nil)
	subDir := filepath.Join(projectDir, sid)
	ssWriteLines(t, filepath.Join(subDir, "subagents", "agent-a.jsonl"), map[string]any{})
	keep, _ := ssMakeSessionFile(t, projectDir, "", "", nil, nil)
	if err := DeleteSession(sid, projectPath); err != nil {
		t.Fatal(err)
	}
	for _, p := range []string{path, subDir} {
		if _, err := os.Stat(p); !errors.Is(err, fs.ErrNotExist) {
			t.Errorf("%s still exists", p)
		}
	}
	if ids := stIDs(ListSessions(projectPath, 0, 0, false)); !reflect.DeepEqual(ids, []string{keep}) {
		t.Errorf("sessions after delete = %v", ids)
	}

	other := ssProjectDirFor(t, cfg, "/any/project")
	osid, opath := ssMakeSessionFile(t, other, "", "", nil, nil)
	if err := DeleteSession(osid, ""); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(opath); !errors.Is(err, fs.ErrNotExist) {
		t.Error("session not deleted without a directory")
	}
	ssAssertNotFound(t, "delete missing", DeleteSession(newUUID(), ""))
	ssAssertNotFound(t, "delete missing in dir", DeleteSession(newUUID(), projectPath))
	if err := DeleteSession("not-a-uuid", ""); err == nil || errors.Is(err, ErrSessionNotFound) {
		t.Errorf("non-uuid delete err = %v", err)
	}
}

func TestSessionRenameSession(t *testing.T) {
	cfg := ssConfigDir(t)
	projectPath, projectDir := ssProject(t, cfg)
	sid, path := ssMakeSessionFile(t, projectDir, "", "original", nil, nil)

	if err := RenameSession(sid, "Title", projectPath); err != nil {
		t.Fatal(err)
	}
	lines := ssReadLines(t, path)
	if want := fmt.Sprintf(`{"type":"custom-title","customTitle":"Title","sessionId":"%s"}`, sid); lines[len(lines)-1] != want {
		t.Errorf("appended line = %s, want %s", lines[len(lines)-1], want)
	}
	if err := RenameSession(sid, "  Trimmed <Title> & co  ", projectPath); err != nil {
		t.Fatal(err)
	}
	lines = ssReadLines(t, path)
	if !strings.Contains(lines[len(lines)-1], `"customTitle":"Trimmed <Title> & co"`) {
		t.Errorf("trimmed line = %s (HTML must not be escaped)", lines[len(lines)-1])
	}
	_ = RenameSession(sid, "First Title", projectPath)
	_ = RenameSession(sid, "Final Title", projectPath)
	sessions := ListSessions(projectPath, 0, 0, false)
	if len(sessions) != 1 || sessions[0].CustomTitle != "Final Title" || sessions[0].Summary != "Final Title" {
		t.Errorf("sessions = %+v", sessions)
	}
	if info := GetSessionInfo(sid, projectPath); info == nil || info.CustomTitle != "Final Title" {
		t.Errorf("info = %+v", info)
	}

	for _, title := range []string{"", "   ", "\n\t"} {
		if err := RenameSession(sid, title, projectPath); err == nil || !strings.Contains(err.Error(), "title must be non-empty") {
			t.Errorf("RenameSession(%q) err = %v", title, err)
		}
	}
	for _, id := range []string{"not-a-uuid", ""} {
		if err := RenameSession(id, "title", ""); err == nil || !strings.Contains(err.Error(), "session_id") {
			t.Errorf("RenameSession(%q) err = %v", id, err)
		}
	}
	ssAssertNotFound(t, "rename missing", RenameSession(newUUID(), "title", projectPath))

	// Searches all projects, skipping a 0-byte stub in an earlier dir.
	a := ssProjectDirFor(t, cfg, "/aaa/project")
	z := ssProjectDirFor(t, cfg, "/zzz/project")
	stubSID := newUUID()
	_ = os.WriteFile(filepath.Join(a, stubSID+".jsonl"), nil, 0o644)
	_, real := ssMakeSessionFile(t, z, stubSID, "real", nil, nil)
	if err := RenameSession(stubSID, "New Title", ""); err != nil {
		t.Fatal(err)
	}
	if data, _ := os.ReadFile(filepath.Join(a, stubSID+".jsonl")); len(data) != 0 {
		t.Error("0-byte stub was written")
	}
	if data, _ := os.ReadFile(real); !strings.Contains(string(data), `"customTitle":"New Title"`) {
		t.Error("real file not renamed")
	}
}

func TestSessionRenameWithoutProjectsDir(t *testing.T) {
	t.Setenv("CLAUDE_CONFIG_DIR", filepath.Join(t.TempDir(), "nonexistent"))
	err := RenameSession(newUUID(), "title", "")
	ssAssertNotFound(t, "rename without projects dir", err)
	if err == nil || !strings.Contains(err.Error(), "no projects directory") {
		t.Errorf("err = %v", err)
	}
	ssAssertNotFound(t, "fork without projects dir", func() error { _, err := ForkSession(newUUID(), "", "", ""); return err }())
}

func TestSessionTagSession(t *testing.T) {
	cfg := ssConfigDir(t)
	projectPath, projectDir := ssProject(t, cfg)
	sid, path := ssMakeSessionFile(t, projectDir, "", "", nil, nil)
	last := func() map[string]any {
		lines := ssReadLines(t, path)
		var m map[string]any
		if err := json.Unmarshal([]byte(lines[len(lines)-1]), &m); err != nil {
			t.Fatal(err)
		}
		return m
	}

	if err := TagSession(sid, "mytag", projectPath); err != nil {
		t.Fatal(err)
	}
	lines := ssReadLines(t, path)
	if want := fmt.Sprintf(`{"type":"tag","tag":"mytag","sessionId":"%s"}`, sid); lines[len(lines)-1] != want {
		t.Errorf("appended line = %s, want %s", lines[len(lines)-1], want)
	}
	if info := GetSessionInfo(sid, projectPath); info == nil || info.Tag != "mytag" {
		t.Errorf("info = %+v", info)
	}
	_ = TagSession(sid, "  trimmed  ", projectPath)
	if m := last(); m["tag"] != "trimmed" {
		t.Errorf("trimmed tag = %v", m["tag"])
	}
	_ = TagSession(sid, "first", projectPath)
	_ = TagSession(sid, "second", projectPath)
	if s := ListSessions(projectPath, 0, 0, false); len(s) != 1 || s[0].Tag != "second" {
		t.Errorf("sessions = %+v", s)
	}
	if err := TagSession(sid, "", projectPath); err != nil {
		t.Fatal(err)
	}
	if m := last(); m["type"] != "tag" || m["tag"] != "" {
		t.Errorf("clearing entry = %v", m)
	}
	if info := GetSessionInfo(sid, projectPath); info == nil || info.Tag != "" {
		t.Errorf("tag after clear = %+v", info)
	}
	if err := TagSession(sid, "clean\u200btag\ufeff", projectPath); err != nil {
		t.Fatal(err)
	}
	if m := last(); m["tag"] != "cleantag" {
		t.Errorf("sanitized tag = %q", m["tag"])
	}
	if err := TagSession(sid, "\u200b\u200c\ufeff", projectPath); err == nil || !strings.Contains(err.Error(), "tag must be non-empty") {
		t.Errorf("invisible-only tag err = %v", err)
	}
	if err := TagSession("not-a-uuid", "x", projectPath); err == nil || !strings.Contains(err.Error(), "session_id") {
		t.Errorf("non-uuid err = %v", err)
	}
	ssAssertNotFound(t, "tag missing", TagSession(newUUID(), "x", projectPath))
}

func TestSessionSanitizeUnicode(t *testing.T) {
	cases := map[string]string{
		"hello":                                  "hello",
		"tag-with-dashes_123":                    "tag-with-dashes_123",
		"a\u200bb":                               "ab",
		"a\u200cb":                               "ab",
		"a\u200db":                               "ab",
		"\ufeffhello":                            "hello",
		"a\u202ab\u202cc":                        "abc",
		"a\u2066b\u2069c":                        "abc",
		"a\ue000b":                               "ab",
		"a\uf8ffb":                               "ab",
		"a" + strings.Repeat("\u200b", 20) + "b": "ab",
	}
	for in, want := range cases {
		if got := sanitizeUnicode(in); got != want {
			t.Errorf("sanitizeUnicode(%q) = %q, want %q", in, got, want)
		}
	}
}

func TestSessionSanitizeUnicodeNFKC(t *testing.T) {
	// Python's _sanitize_unicode applies NFKC (test_session_mutations.py
	// test_nfkc_normalization): fullwidth A (U+FF21) becomes 'A'.
	if got := sanitizeUnicode("\uff21"); got != "A" {
		t.Errorf("sanitizeUnicode(%q) = %q, want %q", "\uff21", got, "A")
	}
}

// ssTranscriptSession writes num turns of user/assistant entries chained by
// parentUuid and returns (sid, path, uuids).
func ssTranscriptSession(t *testing.T, projectDir string, turns int, extraLines ...any) (string, string, []string) {
	t.Helper()
	sid := newUUID()
	var lines []any
	var uuids []string
	var parent any
	for i := range turns {
		u, a := newUUID(), newUUID()
		lines = append(lines,
			ssEntry("user", u, parent, sid, fmt.Sprintf("Turn %d question", i+1), map[string]any{"timestamp": "2026-03-01T00:00:00Z"}),
			ssEntry("assistant", a, u, sid, []any{map[string]any{"type": "text", "text": fmt.Sprintf("Turn %d answer", i+1)}}, map[string]any{"timestamp": "2026-03-01T00:00:00Z"}))
		uuids = append(uuids, u, a)
		parent = a
	}
	lines = append(lines, extraLines...)
	path := filepath.Join(projectDir, sid+".jsonl")
	ssWriteLines(t, path, lines...)
	return sid, path, uuids
}

func ssParseLines(t *testing.T, path string) []map[string]any {
	t.Helper()
	var out []map[string]any
	for _, l := range ssReadLines(t, path) {
		var m map[string]any
		if err := json.Unmarshal([]byte(l), &m); err != nil {
			t.Fatalf("line %q: %v", l, err)
		}
		out = append(out, m)
	}
	return out
}

func TestSessionForkSession(t *testing.T) {
	cfg := ssConfigDir(t)
	projectPath, projectDir := ssProject(t, cfg)

	sid, _, orig := ssTranscriptSession(t, projectDir, 3)
	res, err := ForkSession(sid, projectPath, "", "")
	if err != nil || res == nil || res.SessionID == sid || validateUUID(res.SessionID) == "" {
		t.Fatalf("fork = %+v, %v", res, err)
	}
	forkPath := filepath.Join(projectDir, res.SessionID+".jsonl")
	forked := ssParseLines(t, forkPath)
	origSet := stSet(orig...)
	var msgCount int
	for _, e := range forked {
		if e["sessionId"] != res.SessionID {
			t.Errorf("entry sessionId = %v", e["sessionId"])
		}
		if e["type"] == "user" || e["type"] == "assistant" {
			msgCount++
			if origSet[e["uuid"].(string)] {
				t.Errorf("uuid %v not remapped", e["uuid"])
			}
			if p, ok := e["parentUuid"].(string); ok && origSet[p] {
				t.Errorf("parentUuid %v not remapped", p)
			}
			if ff, _ := e["forkedFrom"].(map[string]any); ff["sessionId"] != sid {
				t.Errorf("forkedFrom = %v", e["forkedFrom"])
			}
		}
	}
	if msgCount != 6 || len(GetSessionMessages(res.SessionID, projectPath, 0, 0)) != len(GetSessionMessages(sid, projectPath, 0, 0)) {
		t.Errorf("forked message count = %d", msgCount)
	}
	title := forked[len(forked)-1]
	if title["type"] != "custom-title" || title["customTitle"] != "Turn 1 question (fork)" {
		t.Errorf("title entry = %v", title)
	}
	if u, _ := title["uuid"].(string); validateUUID(u) == "" {
		t.Errorf("title entry uuid = %v", title["uuid"])
	}
	if ts, _ := title["timestamp"].(string); ts == "" {
		t.Errorf("title entry timestamp = %v", title["timestamp"])
	}
	var info *SDKSessionInfo
	for _, s := range ListSessions(projectPath, 0, 0, false) {
		if s.SessionID == res.SessionID {
			info = s
		}
	}
	if info == nil || !strings.HasSuffix(info.CustomTitle, "(fork)") {
		t.Errorf("forked session info = %+v", info)
	}

	// Slice at a message; explicit title.
	res2, err := ForkSession(sid, projectPath, orig[1], "My Fork")
	if err != nil {
		t.Fatal(err)
	}
	if n := len(GetSessionMessages(res2.SessionID, projectPath, 0, 0)); n != 2 {
		t.Errorf("sliced fork messages = %d, want 2", n)
	}
	if info := GetSessionInfo(res2.SessionID, projectPath); info == nil || info.CustomTitle != "My Fork" {
		t.Errorf("titled fork = %+v", info)
	}

	// Errors.
	if _, err := ForkSession(sid, projectPath, newUUID(), ""); err == nil || !strings.Contains(err.Error(), "not found in session") {
		t.Errorf("unknown up-to err = %v", err)
	}
	if _, err := ForkSession("not-a-uuid", "", "", ""); err == nil || !strings.Contains(err.Error(), "session_id") {
		t.Errorf("non-uuid err = %v", err)
	}
	if _, err := ForkSession(newUUID(), "", "not-valid", ""); err == nil || !strings.Contains(err.Error(), "up_to_message_id") {
		t.Errorf("non-uuid up-to err = %v", err)
	}
	_, err = ForkSession(newUUID(), "", "", "")
	ssAssertNotFound(t, "fork missing", err)
}

func TestSessionForkSessionSyntheticEntriesAndStaleFields(t *testing.T) {
	cfg := ssConfigDir(t)
	other := ssProjectDirFor(t, cfg, "/any/project")
	sid := newUUID()
	u1, a1 := newUUID(), newUUID()
	ssWriteLines(t, filepath.Join(other, sid+".jsonl"),
		ssEntry("user", u1, nil, sid, "Hello", map[string]any{"timestamp": "2026-03-01T00:00:00Z", "teamName": "test-team", "agentName": "test-agent", "slug": "test-slug", "sourceToolAssistantUUID": "x"}),
		ssEntry("progress", newUUID(), u1, sid, nil, nil),
		ssEntry("assistant", a1, u1, sid, "Hi", map[string]any{"timestamp": "2026-03-01T00:00:01Z"}),
		ssEntry("user", newUUID(), nil, sid, "side", map[string]any{"isSidechain": true}),
		map[string]any{"type": "content-replacement", "sessionId": sid, "replacements": []any{map[string]any{"toolUseId": "tu_1", "value": "redacted"}}},
		map[string]any{"type": "content-replacement", "sessionId": "other", "replacements": []any{map[string]any{"toolUseId": "tu_2"}}},
		map[string]any{"type": "custom-title", "customTitle": "Named", "sessionId": sid},
	)
	res, err := ForkSession(sid, "", "", "")
	if err != nil {
		t.Fatal(err)
	}
	forked := ssParseLines(t, filepath.Join(other, res.SessionID+".jsonl"))
	types := []string{}
	for _, e := range forked {
		types = append(types, e["type"].(string))
	}
	if !reflect.DeepEqual(types, []string{"user", "assistant", "content-replacement", "custom-title"}) {
		t.Fatalf("forked types = %v (progress/sidechain must be dropped)", types)
	}
	user, asst, cr, title := forked[0], forked[1], forked[2], forked[3]
	for _, k := range []string{"teamName", "agentName", "slug", "sourceToolAssistantUUID"} {
		if _, ok := user[k]; ok {
			t.Errorf("stale field %s kept", k)
		}
	}
	// The progress ancestor is skipped when remapping parentUuid.
	if asst["parentUuid"] != user["uuid"] || user["isSidechain"] != false {
		t.Errorf("assistant parentUuid = %v, want %v", asst["parentUuid"], user["uuid"])
	}
	if user["timestamp"] != "2026-03-01T00:00:00Z" || asst["timestamp"] == "2026-03-01T00:00:01Z" {
		t.Errorf("timestamps: only the last message is restamped: %v / %v", user["timestamp"], asst["timestamp"])
	}
	stJSONEqual(t, "replacements", cr["replacements"], []any{map[string]any{"toolUseId": "tu_1", "value": "redacted"}})
	for _, e := range []map[string]any{cr, title} {
		if u, _ := e["uuid"].(string); validateUUID(u) == "" {
			t.Errorf("%v entry uuid = %v", e["type"], e["uuid"])
		}
		if ts, _ := e["timestamp"].(string); ts == "" {
			t.Errorf("%v entry timestamp = %v", e["type"], e["timestamp"])
		}
	}
	if title["customTitle"] != "Named (fork)" {
		t.Errorf("derived title = %v", title["customTitle"])
	}
	// The fork's lines keep "type" first (session listing relies on it).
	for _, l := range ssReadLines(t, filepath.Join(other, res.SessionID+".jsonl")) {
		if !strings.HasPrefix(l, `{"type":`) {
			t.Errorf("line not type-first: %s", l)
		}
	}
}

// ---------------------------------------------------------------------------
// ImportSessionToStore (test_session_import.py)
// ---------------------------------------------------------------------------

const ssImportSID = "550e8400-e29b-41d4-a716-446655440000"

type ssImportEnv struct {
	cwd, projectKey, projectDir string
}

func ssImportSetup(t *testing.T) ssImportEnv {
	t.Helper()
	root := t.TempDir()
	cwd := filepath.Join(root, "project")
	if err := os.MkdirAll(cwd, 0o755); err != nil {
		t.Fatal(err)
	}
	pk := ProjectKeyForDirectory(cwd)
	config := filepath.Join(root, "claude_config")
	projectDir := filepath.Join(config, "projects", pk)
	if err := os.MkdirAll(projectDir, 0o755); err != nil {
		t.Fatal(err)
	}
	t.Setenv("CLAUDE_CONFIG_DIR", config)
	return ssImportEnv{cwd: cwd, projectKey: pk, projectDir: projectDir}
}

func ssImportEntry(i int) SessionStoreEntry {
	return SessionStoreEntry{"type": "user", "uuid": fmt.Sprintf("u%d", i), "timestamp": fmt.Sprintf("2026-01-01T00:00:%02dZ", i)}
}

func ssWriteEntries(t *testing.T, path string, entries ...SessionStoreEntry) {
	t.Helper()
	lines := make([]any, len(entries))
	for i, e := range entries {
		lines[i] = e
	}
	ssWriteLines(t, path, lines...)
}

func ssImport(t *testing.T, store SessionStore, opts *ImportSessionOptions) {
	t.Helper()
	if err := ImportSessionToStore(context.Background(), ssImportSID, store, opts); err != nil {
		t.Fatalf("ImportSessionToStore: %v", err)
	}
}

func TestImportMainTranscript(t *testing.T) {
	env := ssImportSetup(t)
	var entries []SessionStoreEntry
	for i := range 7 {
		entries = append(entries, ssImportEntry(i))
	}
	ssWriteEntries(t, filepath.Join(env.projectDir, ssImportSID+".jsonl"), entries...)
	store := NewInMemorySessionStore()
	ssImport(t, store, &ImportSessionOptions{Directory: env.cwd})
	if got := store.GetEntries(SessionKey{ProjectKey: env.projectKey, SessionID: ssImportSID}); !reflect.DeepEqual(got, entries) {
		t.Errorf("entries = %v", got)
	}
}

func TestImportBatching(t *testing.T) {
	env := ssImportSetup(t)
	var entries []SessionStoreEntry
	for i := range 5 {
		entries = append(entries, ssImportEntry(i))
	}
	ssWriteEntries(t, filepath.Join(env.projectDir, ssImportSID+".jsonl"), entries...)
	key := SessionKey{ProjectKey: env.projectKey, SessionID: ssImportSID}

	store := newStRecordingStore()
	ssImport(t, store, &ImportSessionOptions{Directory: env.cwd, BatchSize: 2})
	calls := store.calls()
	if len(calls) != 3 {
		t.Fatalf("append calls = %d, want 3 (2+2+1)", len(calls))
	}
	for i, want := range [][]SessionStoreEntry{entries[0:2], entries[2:4], entries[4:5]} {
		if calls[i].key != key || !reflect.DeepEqual(calls[i].entries, want) {
			t.Errorf("call %d = %+v", i, calls[i])
		}
	}
	if got := store.GetEntries(key); !reflect.DeepEqual(got, entries) {
		t.Errorf("entries = %v", got)
	}

	for _, bs := range []int{0, -1} {
		store := newStRecordingStore()
		ssImport(t, store, &ImportSessionOptions{Directory: env.cwd, BatchSize: bs})
		if n := len(store.calls()); n != 1 {
			t.Errorf("batch size %d: append calls = %d, want 1 (default 500)", bs, n)
		}
	}
	store = newStRecordingStore()
	ssImport(t, store, nil)
	if n := len(store.calls()); n != 1 {
		t.Errorf("nil options: append calls = %d", n)
	}
}

func TestImportSkipsBlankLinesAndRejectsCorruptLines(t *testing.T) {
	env := ssImportSetup(t)
	path := filepath.Join(env.projectDir, ssImportSID+".jsonl")
	if err := os.WriteFile(path, []byte(string(qtJSON(t, ssImportEntry(0)))+"\n\n\r\n"+string(qtJSON(t, ssImportEntry(1)))), 0o644); err != nil {
		t.Fatal(err)
	}
	store := NewInMemorySessionStore()
	ssImport(t, store, &ImportSessionOptions{Directory: env.cwd})
	if got := store.GetEntries(SessionKey{ProjectKey: env.projectKey, SessionID: ssImportSID}); !reflect.DeepEqual(got, []SessionStoreEntry{ssImportEntry(0), ssImportEntry(1)}) {
		t.Errorf("entries = %v", got)
	}
}

func TestImportSubagents(t *testing.T) {
	env := ssImportSetup(t)
	ssWriteEntries(t, filepath.Join(env.projectDir, ssImportSID+".jsonl"), ssImportEntry(0))
	subDir := filepath.Join(env.projectDir, ssImportSID, "subagents")
	ssWriteEntries(t, filepath.Join(subDir, "agent-abc.jsonl"), ssImportEntry(10), ssImportEntry(11))
	_ = os.WriteFile(filepath.Join(subDir, "agent-abc.meta.json"), []byte(`{"agentType": "coder", "worktreePath": "/tmp/wt"}`), 0o644)
	ssWriteEntries(t, filepath.Join(subDir, "workflows", "run-1", "agent-def.jsonl"), ssImportEntry(20))
	ssWriteEntries(t, filepath.Join(subDir, "agent-typed.jsonl"), ssImportEntry(30))
	_ = os.WriteFile(filepath.Join(subDir, "agent-typed.meta.json"), []byte(`{"type": "something-else", "toolUseId": "toolu_1"}`), 0o644)

	store := NewInMemorySessionStore()
	ssImport(t, store, &ImportSessionOptions{Directory: env.cwd})
	sub := func(sp string) SessionKey {
		return SessionKey{ProjectKey: env.projectKey, SessionID: ssImportSID, Subpath: sp}
	}
	if got := store.GetEntries(sub("subagents/agent-abc")); !reflect.DeepEqual(got, []SessionStoreEntry{
		ssImportEntry(10), ssImportEntry(11), {"type": "agent_metadata", "agentType": "coder", "worktreePath": "/tmp/wt"},
	}) {
		t.Errorf("agent-abc = %v", got)
	}
	if got := store.GetEntries(sub("subagents/workflows/run-1/agent-def")); !reflect.DeepEqual(got, []SessionStoreEntry{ssImportEntry(20)}) {
		t.Errorf("nested agent = %v", got)
	}
	if got := store.GetEntries(sub("subagents/agent-typed")); len(got) != 2 || !reflect.DeepEqual(got[1], SessionStoreEntry{"type": "agent_metadata", "toolUseId": "toolu_1"}) {
		t.Errorf("sidecar type key shadowed the marker: %v", got)
	}
	subkeys, _ := store.ListSubkeys(context.Background(), SessionListSubkeysKey{ProjectKey: env.projectKey, SessionID: ssImportSID})
	sort.Strings(subkeys)
	if !reflect.DeepEqual(subkeys, []string{"subagents/agent-abc", "subagents/agent-typed", "subagents/workflows/run-1/agent-def"}) {
		t.Errorf("subkeys = %v", subkeys)
	}

	// Imported subagents read back like live-mirrored ones.
	if msgs, err := GetSubagentMessagesFromStore(context.Background(), store, ssImportSID, "def", env.cwd, 0, 0); err != nil || len(msgs) != 1 {
		t.Errorf("GetSubagentMessagesFromStore = %v, %v", msgs, err)
	}

	store = NewInMemorySessionStore()
	ssImport(t, store, &ImportSessionOptions{Directory: env.cwd, ExcludeSubagents: true})
	if subkeys, _ := store.ListSubkeys(context.Background(), SessionListSubkeysKey{ProjectKey: env.projectKey, SessionID: ssImportSID}); len(subkeys) != 0 {
		t.Errorf("ExcludeSubagents imported %v", subkeys)
	}
}

func TestImportUnusableSidecarTreatedAsAbsent(t *testing.T) {
	for _, sidecar := range []string{"not json {", "[1, 2]", "42"} {
		t.Run(sidecar, func(t *testing.T) {
			env := ssImportSetup(t)
			ssWriteEntries(t, filepath.Join(env.projectDir, ssImportSID+".jsonl"), ssImportEntry(0))
			subDir := filepath.Join(env.projectDir, ssImportSID, "subagents")
			ssWriteEntries(t, filepath.Join(subDir, "agent-abc.jsonl"), ssImportEntry(10))
			_ = os.WriteFile(filepath.Join(subDir, "agent-abc.meta.json"), []byte(sidecar), 0o644)
			store := NewInMemorySessionStore()
			ssImport(t, store, &ImportSessionOptions{Directory: env.cwd})
			if got := store.GetEntries(SessionKey{ProjectKey: env.projectKey, SessionID: ssImportSID, Subpath: "subagents/agent-abc"}); !reflect.DeepEqual(got, []SessionStoreEntry{ssImportEntry(10)}) {
				t.Errorf("entries = %v", got)
			}
		})
	}
}

func TestImportNoSubagentsDirAndErrors(t *testing.T) {
	env := ssImportSetup(t)
	if err := ImportSessionToStore(context.Background(), "../../etc/passwd", NewInMemorySessionStore(), nil); err == nil || !strings.Contains(err.Error(), "session_id") {
		t.Errorf("invalid id err = %v", err)
	}
	err := ImportSessionToStore(context.Background(), ssImportSID, NewInMemorySessionStore(), &ImportSessionOptions{Directory: env.cwd})
	ssAssertNotFound(t, "import missing", err)

	ssWriteEntries(t, filepath.Join(env.projectDir, ssImportSID+".jsonl"), ssImportEntry(0))
	store := NewInMemorySessionStore()
	ssImport(t, store, &ImportSessionOptions{Directory: env.cwd})
	if got := store.GetEntries(SessionKey{ProjectKey: env.projectKey, SessionID: ssImportSID}); !reflect.DeepEqual(got, []SessionStoreEntry{ssImportEntry(0)}) {
		t.Errorf("entries = %v", got)
	}

	// Append errors are returned.
	failing := &stFailingStore{InMemorySessionStore: NewInMemorySessionStore(), err: errors.New("store down")}
	if err := ImportSessionToStore(context.Background(), ssImportSID, failing, &ImportSessionOptions{Directory: env.cwd}); err == nil || !strings.Contains(err.Error(), "store down") {
		t.Errorf("append error = %v", err)
	}
}

func TestImportKeysMatchMirrorKeys(t *testing.T) {
	env := ssImportSetup(t)
	ssWriteEntries(t, filepath.Join(env.projectDir, ssImportSID+".jsonl"), ssImportEntry(0))
	subFile := filepath.Join(env.projectDir, ssImportSID, "subagents", "agent-xyz.jsonl")
	ssWriteEntries(t, subFile, ssImportEntry(1))
	store := NewInMemorySessionStore()
	ssImport(t, store, &ImportSessionOptions{Directory: env.cwd})
	projectsDir := filepath.Dir(env.projectDir)
	mainKey := filePathToSessionKey(filepath.Join(env.projectDir, ssImportSID+".jsonl"), projectsDir)
	subKey := filePathToSessionKey(subFile, projectsDir)
	if mainKey == nil || subKey == nil {
		t.Fatal("filePathToSessionKey returned nil")
	}
	if got := store.GetEntries(*mainKey); !reflect.DeepEqual(got, []SessionStoreEntry{ssImportEntry(0)}) {
		t.Errorf("main = %v", got)
	}
	if got := store.GetEntries(*subKey); !reflect.DeepEqual(got, []SessionStoreEntry{ssImportEntry(1)}) {
		t.Errorf("sub = %v", got)
	}
}

func TestImportWithoutDirectoryKeysFromResolvedPath(t *testing.T) {
	env := ssImportSetup(t)
	ssWriteEntries(t, filepath.Join(env.projectDir, ssImportSID+".jsonl"), ssImportEntry(0))
	elsewhere := filepath.Join(t.TempDir(), "elsewhere")
	if err := os.MkdirAll(elsewhere, 0o755); err != nil {
		t.Fatal(err)
	}
	t.Chdir(elsewhere)
	if ProjectKeyForDirectory("") == env.projectKey {
		t.Fatal("precondition: cwd key must differ")
	}
	store := NewInMemorySessionStore()
	ssImport(t, store, &ImportSessionOptions{})
	if got := store.GetEntries(SessionKey{ProjectKey: env.projectKey, SessionID: ssImportSID}); !reflect.DeepEqual(got, []SessionStoreEntry{ssImportEntry(0)}) {
		t.Errorf("entries = %v", got)
	}
}

// ssConcurrentAppendStore checks that concurrent readers of the local
// helpers do not race (run under -race).
func TestSessionConcurrentReads(t *testing.T) {
	cfg := ssConfigDir(t)
	projectPath, projectDir := ssProject(t, cfg)
	sid, _, _ := ssTranscriptSession(t, projectDir, 2)
	var wg sync.WaitGroup
	for range 8 {
		wg.Go(func() {
			_ = ListSessions(projectPath, 0, 0, false)
			_ = GetSessionMessages(sid, projectPath, 0, 0)
			_ = GetSessionInfo(sid, projectPath)
		})
	}
	wg.Wait()
}
