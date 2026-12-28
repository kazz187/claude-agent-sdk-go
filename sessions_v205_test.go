package claudeagent

// Session changes of claude-agent-sdk-python v0.2.191 - v0.2.205: long project
// paths, forks of compacted sessions, and the login of a store-backed resume.

import (
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"strings"
	"testing"
)

var (
	longBase  = "/" + strings.Repeat("x", 210)
	longAlpha = longBase + "/alpha"
	longBeta  = longBase + "/beta"
)

// longDir creates the project directory an older CLI would use for a long
// path: same prefix, different hash.
func longDir(t *testing.T, configDir, projectPath, hash string) string {
	t.Helper()
	name := sanitizeRE.ReplaceAllString(projectPath, "-")[:maxSanitizedLength] + "-" + hash
	dir := filepath.Join(configDir, "projects", name)
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	return dir
}

func longSession(t *testing.T, dir string, lines ...string) string {
	t.Helper()
	sid := newUUID()
	if err := os.WriteFile(filepath.Join(dir, sid+".jsonl"), []byte(strings.Join(lines, "\n")+"\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	return sid
}

func longUser(cwd string) string {
	return `{"type":"user","message":{"role":"user","content":"hello"},"cwd":"` + cwd + `"}`
}

func listIDs(t *testing.T, dir string, worktrees bool) []string {
	t.Helper()
	ids := []string{}
	for _, s := range ListSessions(dir, 0, 0, worktrees) {
		ids = append(ids, s.SessionID)
	}
	slices.Sort(ids)
	return ids
}

func TestLongPathFallback(t *testing.T) {
	tests := []struct {
		name  string
		lines []string
		found bool // as longAlpha; never as longBeta
	}{
		{"hash mismatch", []string{longUser(longAlpha)}, true},
		{"no recorded path", []string{`{"type":"user","message":{"content":"hello"}}`}, false},
		{"relocated outranks cwd", []string{longUser("/else"), `{"type":"relocated","relocatedCwd":"` + longAlpha + `"}`}, true},
		{"nested relocated ignored", []string{longUser(longAlpha),
			`{"type":"assistant","message":{"content":[{"type":"tool_use","input":{"type":"relocated","relocatedCwd":"` + longBeta + `"}}]}}`}, true},
		{"nested cwd before top-level", []string{`{"type":"user","message":{"content":"hi"},"toolUseResult":{"cwd":"` + longBeta + `"},"cwd":"` + longAlpha + `"}`}, true},
		{"nested-only line skipped", []string{`{"type":"summary","summary":"s","toolUseResult":{"cwd":"` + longBeta + `"}}`, longUser(longAlpha)}, true},
		{"cwd past the head window", []string{`{"type":"user","message":{"content":"` + strings.Repeat("x", 100_000) + `"},"cwd":"` + longAlpha + `"}`}, true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			dir := longDir(t, ssConfigDir(t), longAlpha, "bunh4sh")
			sid := longSession(t, dir, tt.lines...)
			if got := findProjectDir(longAlpha); (got == dir) != tt.found {
				t.Errorf("findProjectDir(own) = %q", got)
			}
			if got := findProjectDir(longBeta); got != "" {
				t.Errorf("findProjectDir(other) = %q", got)
			}
			if tt.found && !strings.HasPrefix(tt.name, "cwd past") {
				if got := listIDs(t, longAlpha, false); !reflect.DeepEqual(got, []string{sid}) {
					t.Errorf("listed %v", got)
				}
			}
			if got := listIDs(t, longBeta, false); len(got) != 0 {
				t.Errorf("other project lists %v", got)
			}
		})
	}
}

func TestLongPathFallbackSkipsUnreadableSiblings(t *testing.T) {
	config := ssConfigDir(t)
	other := longDir(t, config, longBeta, "aaa")
	longSession(t, other, `{"cwd":`+strings.Repeat("[", 200_000))
	_ = os.Mkdir(filepath.Join(other, "dir.jsonl"), 0o755)
	dir := longDir(t, config, longAlpha, "bbb")
	longSession(t, dir, longUser(longAlpha))
	if got := findProjectDir(longAlpha); got != dir {
		t.Errorf("findProjectDir = %q", got)
	}
}

func TestDeleteSessionDoesNotTouchPrefixSharingProject(t *testing.T) {
	dir := longDir(t, ssConfigDir(t), longAlpha, "bunh4sh")
	sid := longSession(t, dir, longUser(longAlpha))
	if err := DeleteSession(sid, longBeta); !errors.Is(err, os.ErrNotExist) {
		t.Errorf("err = %v", err)
	}
	path := filepath.Join(dir, sid+".jsonl")
	if _, err := os.Stat(path); err != nil {
		t.Fatal("the other project's session was deleted")
	}
	if err := DeleteSession(sid, longAlpha); err != nil {
		t.Errorf("own session: %v", err)
	}
	if _, err := os.Stat(path); err == nil {
		t.Error("own session not deleted")
	}
}

func TestWorktreeScanVerifiesPrefixMatches(t *testing.T) {
	config := ssConfigDir(t)
	main := filepath.Join(sbDir(t), "repo")
	mainDir := filepath.Join(config, "projects", sanitizePath(main))
	_ = os.MkdirAll(mainDir, 0o755)
	want := []string{
		longSession(t, mainDir, longUser(main)),
		longSession(t, longDir(t, config, longAlpha, "bunh4sh"), longUser(longAlpha)),
	}
	slices.Sort(want)
	longSession(t, longDir(t, config, longBeta, "bunzzz"), longUser(longBeta))

	orig := getWorktreePaths
	getWorktreePaths = func(string) []string { return []string{main, longAlpha} }
	defer func() { getWorktreePaths = orig }()
	if got := listIDs(t, main, true); !reflect.DeepEqual(got, want) {
		t.Errorf("listed %v, want %v", got, want)
	}
}

func TestForkRemapsMessagesKeptByCompaction(t *testing.T) {
	kept, boundary, summary, after := newUUID(), newUUID(), newUUID(), newUUID()
	meta := func(kept, anchor string) map[string]any {
		return map[string]any{
			"trigger":           "manual",
			"preservedMessages": map[string]any{"anchorUuid": anchor, "uuids": []any{kept}, "allUuids": []any{kept}},
			"preservedSegment":  map[string]any{"headUuid": kept, "anchorUuid": anchor, "tailUuid": kept},
		}
	}
	for _, tt := range []struct {
		upTo     string
		remapped bool
	}{{"", true}, {after, true}, {summary, false}, {boundary, false}} {
		projectPath, projectDir := ssProject(t, ssConfigDir(t))
		sid := newUUID()
		ssWriteLines(t, filepath.Join(projectDir, sid+".jsonl"),
			map[string]any{"type": "user", "uuid": kept, "parentUuid": nil, "message": map[string]any{"role": "user", "content": "hi"}},
			map[string]any{"type": "system", "subtype": "compact_boundary", "uuid": boundary, "parentUuid": nil, "compactMetadata": meta(kept, summary)},
			map[string]any{"type": "user", "uuid": summary, "parentUuid": boundary, "message": map[string]any{"role": "user", "content": "s"}},
			map[string]any{"type": "user", "uuid": after, "parentUuid": summary, "message": map[string]any{"role": "user", "content": "a"}},
		)
		fork, err := ForkSession(sid, projectPath, tt.upTo, "")
		if err != nil {
			t.Fatal(err)
		}
		var entries []map[string]any
		for _, line := range ssReadLines(t, filepath.Join(projectDir, fork.SessionID+".jsonl")) {
			var e map[string]any
			_ = json.Unmarshal([]byte(line), &e)
			entries = append(entries, e)
		}
		want := meta(kept, summary)
		if tt.remapped {
			want = meta(entries[0]["uuid"].(string), entries[2]["uuid"].(string))
		}
		if got := entries[1]["compactMetadata"]; !reflect.DeepEqual(got, any(want)) {
			t.Errorf("up to %q: compactMetadata = %v, want %v", tt.upTo, got, want)
		}
	}
}

func TestSecureStorageDirPointsAtCallerConfigDir(t *testing.T) {
	const cfg, sec = "CLAUDE_CONFIG_DIR", secureStorageDirEnv
	type env = map[string]string
	for i, tt := range []struct {
		opt, proc env
		want      *string // nil: left out, so the subprocess inherits it
	}{
		{env{}, env{}, tsyncPtr("")},
		{env{}, env{cfg: "/proc"}, tsyncPtr("/proc")},
		{env{cfg: "/opt"}, env{cfg: "/proc"}, tsyncPtr("/opt")},
		{env{cfg: "/opt", sec: ""}, env{}, tsyncPtr("")},
		{env{cfg: "/opt"}, env{sec: "/proc"}, tsyncPtr("/opt")},
		{env{cfg: ""}, env{sec: "/proc"}, tsyncPtr("")},
		{env{sec: "/opt"}, env{sec: "/proc"}, tsyncPtr("/opt")},
		{env{}, env{sec: "/proc"}, nil},
		{env{}, env{sec: ""}, nil},
		{env{}, env{cfg: "/opt", sec: "/proc"}, nil},
	} {
		tsyncUnsetenv(t, cfg)
		tsyncUnsetenv(t, sec)
		for k, v := range tt.proc {
			os.Setenv(k, v)
		}
		got := applyMaterializedOptions(ClaudeAgentOptions{Env: tt.opt}, &materializedResume{configDir: "/tmp/m"}).Env
		v, ok := got[sec]
		if got[cfg] != "/tmp/m" || ok != (tt.want != nil) || ok && v != *tt.want {
			t.Errorf("case %d: env = %v", i, got)
		}
	}
}
