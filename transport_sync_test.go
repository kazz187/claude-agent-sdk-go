package claudeagent

// Tests for SubprocessTransport ported from the Python SDK
// (tests/test_transport.py, tests/test_subprocess_buffering.py,
// tests/test_verbatim_prompts.py, tests/test_client_app.py).

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log"
	"log/slog"
	"os"
	"path/filepath"
	"reflect"
	"runtime"
	"slices"
	"sort"
	"strings"
	"sync"
	"testing"
	"time"
)

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

func tsyncPtr[T any](v T) *T { return &v }

// tsyncTransport returns a transport for opts, with CLIPath pointing at a
// temporary file unless set.
func tsyncTransport(t *testing.T, opts ClaudeAgentOptions) *SubprocessTransport {
	t.Helper()
	if opts.CLIPath == "" {
		opts.CLIPath = createFakeCLI(t)
	}
	return &SubprocessTransport{options: opts, maxBufferSize: defaultMaxBufferSize}
}

func tsyncBuild(t *testing.T, opts ClaudeAgentOptions) []string {
	t.Helper()
	cmd, err := tsyncTransport(t, opts).buildCommand()
	if err != nil {
		t.Fatalf("buildCommand: %v", err)
	}
	return cmd
}

func tsyncBuildErr(t *testing.T, opts ClaudeAgentOptions) error {
	t.Helper()
	cmd, err := tsyncTransport(t, opts).buildCommand()
	if err == nil {
		t.Fatalf("buildCommand = %q, want an error", cmd)
	}
	return err
}

// tsyncFlagValues returns the values passed for flag as "--flag=value"
// arguments. The flag standing on its own is an error: its value would be a
// separate argument.
func tsyncFlagValues(t *testing.T, cmd []string, flag string) []string {
	t.Helper()
	var out []string
	for _, arg := range cmd {
		if arg == flag {
			t.Errorf("%s was passed without its value attached: %q", flag, cmd)
		}
		if v, ok := strings.CutPrefix(arg, flag+"="); ok {
			out = append(out, v)
		}
	}
	return out
}

// tsyncFlagValue returns the single value passed as "--flag=value".
func tsyncFlagValue(t *testing.T, cmd []string, flag string) string {
	t.Helper()
	values := tsyncFlagValues(t, cmd, flag)
	if len(values) != 1 {
		t.Fatalf("expected one %s=..., got %q in %q", flag, values, cmd)
	}
	return values[0]
}

// tsyncTwoArgValue returns the value passed as two arguments: flag, value.
func tsyncTwoArgValue(t *testing.T, cmd []string, flag string) string {
	t.Helper()
	count, idx := 0, -1
	for i, arg := range cmd {
		if strings.HasPrefix(arg, flag+"=") {
			t.Fatalf("%s was passed as %s=..., expected two arguments: %q", flag, flag, cmd)
		}
		if arg == flag {
			count++
			idx = i
		}
	}
	if count != 1 || idx+1 >= len(cmd) {
		t.Fatalf("expected %s once followed by a value, got %q", flag, cmd)
	}
	return cmd[idx+1]
}

func tsyncNoFlag(t *testing.T, cmd []string, flag string) {
	t.Helper()
	for _, arg := range cmd {
		if arg == flag || strings.HasPrefix(arg, flag+"=") {
			t.Errorf("%s should not be passed: %q", flag, cmd)
		}
	}
}

// tsyncUnsetenv unsets key for the duration of the test.
func tsyncUnsetenv(t *testing.T, key string) {
	t.Helper()
	t.Setenv(key, "")
	os.Unsetenv(key)
}

// tsyncLogBuffer collects slog output.
type tsyncLogBuffer struct {
	mu  sync.Mutex
	buf bytes.Buffer
}

func (b *tsyncLogBuffer) Write(p []byte) (int, error) {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.buf.Write(p)
}

func (b *tsyncLogBuffer) String() string {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.buf.String()
}

func (b *tsyncLogBuffer) warnings() int { return strings.Count(b.String(), "level=WARN") }

// tsyncCaptureLogs routes the default slog logger to a buffer for the test.
func tsyncCaptureLogs(t *testing.T) *tsyncLogBuffer {
	t.Helper()
	buf := &tsyncLogBuffer{}
	prev := slog.Default()
	prevW, prevF := log.Writer(), log.Flags()
	slog.SetDefault(slog.New(slog.NewTextHandler(buf, &slog.HandlerOptions{Level: slog.LevelWarn})))
	t.Cleanup(func() {
		slog.SetDefault(prev)
		log.SetOutput(prevW)
		log.SetFlags(prevF)
	})
	return buf
}

func tsyncJSONEqual(t *testing.T, got, want string) {
	t.Helper()
	var g, w any
	if err := json.Unmarshal([]byte(got), &g); err != nil {
		t.Fatalf("not JSON: %q: %v", got, err)
	}
	if err := json.Unmarshal([]byte(want), &w); err != nil {
		t.Fatalf("bad want JSON: %v", err)
	}
	if !reflect.DeepEqual(g, w) {
		t.Errorf("JSON = %s, want %s", got, want)
	}
}

// ---------------------------------------------------------------------------
// buildCommand
// ---------------------------------------------------------------------------

func TestBuildCommand2Basic(t *testing.T) {
	cliPath := createFakeCLI(t)
	cmd := tsyncBuild(t, ClaudeAgentOptions{CLIPath: cliPath})
	if cmd[0] != cliPath {
		t.Errorf("cmd[0] = %q, want %q", cmd[0], cliPath)
	}
	if !slices.Equal(cmd[1:4], []string{"--output-format", "stream-json", "--verbose"}) {
		t.Errorf("prefix = %q", cmd[1:4])
	}
	if !slices.Equal(cmd[len(cmd)-2:], []string{"--input-format", "stream-json"}) {
		t.Errorf("suffix = %q", cmd[len(cmd)-2:])
	}
	if got := tsyncFlagValue(t, cmd, "--system-prompt"); got != "" {
		t.Errorf("--system-prompt = %q, want empty", got)
	}
	for _, absent := range []string{
		"--print", "--continue", "--session-mirror", "--include-hook-events", "--strict-mcp-config",
		"--include-partial-messages", "--fork-session", "--worktree", "--agent", "--allowedTools",
		"--setting-sources", "--settings", "--mcp-config", "--resume", "--session-id", "--thinking",
		"--max-thinking-tokens", "--task-budget", "--resume-drops-turn", "--resume-session-at",
	} {
		tsyncNoFlag(t, cmd, absent)
	}
}

func TestBuildCommand2SystemPrompt(t *testing.T) {
	tests := []struct {
		name       string
		prompt     any
		system     *string // nil: --system-prompt absent
		appendText *string
		file       *string
	}{
		{"nil", nil, tsyncPtr(""), nil, nil},
		{"string", "Be helpful", tsyncPtr("Be helpful"), nil, nil},
		{"empty string", "", tsyncPtr(""), nil, nil},
		{"custom pointer", &SystemPromptCustom{Type: "custom", Prompt: "Be helpful", Snapshot: tsyncPtr(false)}, tsyncPtr("Be helpful"), nil, nil},
		{"custom pointer empty", &SystemPromptCustom{Type: "custom", Prompt: ""}, tsyncPtr(""), nil, nil},
		{"custom pointer dash", &SystemPromptCustom{Type: "custom", Prompt: "--help"}, tsyncPtr("--help"), nil, nil},
		{"custom value", SystemPromptCustom{Type: "custom", Prompt: "Be brief"}, tsyncPtr("Be brief"), nil, nil},
		{"file pointer", &SystemPromptFile{Type: "file", Path: "/path/to/prompt.md"}, nil, nil, tsyncPtr("/path/to/prompt.md")},
		{"file value", SystemPromptFile{Type: "file", Path: "/p.md"}, nil, nil, tsyncPtr("/p.md")},
		{"preset pointer", &SystemPromptPreset{Type: "preset", Preset: "claude_code"}, nil, nil, nil},
		{"preset value", SystemPromptPreset{Type: "preset", Preset: "claude_code"}, nil, nil, nil},
		{"preset pointer append", &SystemPromptPreset{Type: "preset", Preset: "claude_code", Append: "Be concise."}, nil, tsyncPtr("Be concise."), nil},
		{"preset value append", SystemPromptPreset{Type: "preset", Preset: "claude_code", Append: "Be concise."}, nil, tsyncPtr("Be concise."), nil},
		{"preset append dash", &SystemPromptPreset{Type: "preset", Preset: "claude_code", Append: "-p"}, nil, tsyncPtr("-p"), nil},
		{"preset exclude dynamic sections", &SystemPromptPreset{Type: "preset", Preset: "claude_code", ExcludeDynamicSections: true, Snapshot: tsyncPtr(true)}, nil, nil, nil},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			cmd := tsyncBuild(t, ClaudeAgentOptions{SystemPrompt: tt.prompt})
			check := func(flag string, want *string) {
				t.Helper()
				if want == nil {
					tsyncNoFlag(t, cmd, flag)
					return
				}
				if got := tsyncFlagValue(t, cmd, flag); got != *want {
					t.Errorf("%s = %q, want %q", flag, got, *want)
				}
			}
			check("--system-prompt", tt.system)
			check("--append-system-prompt", tt.appendText)
			check("--system-prompt-file", tt.file)
			for _, arg := range cmd {
				if strings.Contains(arg, "snapshot") || strings.Contains(arg, "exclude-dynamic") {
					t.Errorf("snapshot/exclude options travel via initialize, not argv: %q", arg)
				}
			}
		})
	}
}

func TestBuildCommand2Agent(t *testing.T) {
	cmd := tsyncBuild(t, ClaudeAgentOptions{
		Agent:        "reviewer",
		SystemPrompt: &SystemPromptPreset{Type: "preset", Preset: "claude_code", Append: "extra"},
	})
	if got := tsyncFlagValue(t, cmd, "--agent"); got != "reviewer" {
		t.Errorf("--agent = %q", got)
	}
	if got := tsyncFlagValue(t, cmd, "--append-system-prompt"); got != "extra" {
		t.Errorf("--append-system-prompt = %q", got)
	}
	tsyncNoFlag(t, cmd, "--system-prompt")

	cmd = tsyncBuild(t, ClaudeAgentOptions{Agent: "reviewer", SystemPrompt: "ignored"})
	tsyncNoFlag(t, cmd, "--system-prompt")
	tsyncNoFlag(t, cmd, "--append-system-prompt")
}

func TestBuildCommand2ResumeAndSessionID(t *testing.T) {
	sessionID := "8f8b1c0e-2b1e-4a3f-9c2d-5e6f7a8b9c0d"
	cmd := tsyncBuild(t, ClaudeAgentOptions{Resume: "abc123", SessionID: sessionID})
	for _, want := range []string{"--resume=abc123", "--session-id=" + sessionID} {
		if !slices.Contains(cmd, want) {
			t.Errorf("missing %q in %q", want, cmd)
		}
	}
	for _, standalone := range []string{"--resume", "--session-id", "abc123", sessionID} {
		if slices.Contains(cmd, standalone) {
			t.Errorf("%q must not be a standalone argument: %q", standalone, cmd)
		}
	}

	// Dash-leading values never become flags of their own.
	cmd = tsyncBuild(t, ClaudeAgentOptions{Resume: "--evil", SessionID: "-r"})
	for _, want := range []string{"--resume=--evil", "--session-id=-r"} {
		if !slices.Contains(cmd, want) {
			t.Errorf("missing %q in %q", want, cmd)
		}
	}
	for _, standalone := range []string{"--evil", "-r", "--resume", "--session-id"} {
		if slices.Contains(cmd, standalone) {
			t.Errorf("%q must not be a standalone argument: %q", standalone, cmd)
		}
	}

	// Metacharacters are only rejected on Windows.
	if runtime.GOOS != "windows" {
		cmd = tsyncBuild(t, ClaudeAgentOptions{Resume: "title & % | notes", SessionID: "a>b"})
		if !slices.Contains(cmd, "--resume=title & % | notes") || !slices.Contains(cmd, "--session-id=a>b") {
			t.Errorf("POSIX should pass metacharacters through: %q", cmd)
		}
	}
}

func TestBuildCommand2TruncatingResume(t *testing.T) {
	at := "0d78eb23-2d48-4741-b970-4ed0a3356cce"
	drops := "ce0a8011-2c8d-40f2-86e5-d6e1b0c041c0"
	cmd := tsyncBuild(t, ClaudeAgentOptions{Resume: "abc123", ForkSession: true, ResumeSessionAt: at, ResumeDropsTurn: &drops})
	if got := tsyncFlagValue(t, cmd, "--resume-session-at"); got != at {
		t.Errorf("--resume-session-at = %q", got)
	}
	if got := tsyncFlagValue(t, cmd, "--resume-drops-turn"); got != drops {
		t.Errorf("--resume-drops-turn = %q", got)
	}
	if !slices.Contains(cmd, "--fork-session") {
		t.Errorf("--fork-session missing: %q", cmd)
	}
	if slices.Contains(cmd, at) || slices.Contains(cmd, drops) {
		t.Errorf("values must be attached: %q", cmd)
	}

	cmd = tsyncBuild(t, ClaudeAgentOptions{Resume: "abc123", ResumeSessionAt: "x"})
	if !slices.Contains(cmd, "--resume-session-at=x") {
		t.Errorf("missing --resume-session-at=x: %q", cmd)
	}
	tsyncNoFlag(t, cmd, "--resume-drops-turn")

	// An empty declaration is forwarded (the CLI rejects it) rather than
	// silently disarming the guard.
	cmd = tsyncBuild(t, ClaudeAgentOptions{Resume: "abc123", ResumeSessionAt: "x", ResumeDropsTurn: tsyncPtr("")})
	if !slices.Contains(cmd, "--resume-drops-turn=") {
		t.Errorf("empty ResumeDropsTurn should be forwarded: %q", cmd)
	}
}

func TestBuildCommand2ContinueAndSessionStore(t *testing.T) {
	cmd := tsyncBuild(t, ClaudeAgentOptions{ContinueConversation: true, Resume: "session-123"})
	if !slices.Contains(cmd, "--continue") || !slices.Contains(cmd, "--resume=session-123") {
		t.Errorf("continue/resume missing: %q", cmd)
	}
	tsyncNoFlag(t, cmd, "--session-mirror")

	cmd = tsyncBuild(t, ClaudeAgentOptions{ContinueConversation: true, SessionStore: NewInMemorySessionStore()})
	if slices.Contains(cmd, "--continue") {
		t.Errorf("--continue must not be forwarded with a SessionStore: %q", cmd)
	}
	if !slices.Contains(cmd, "--session-mirror") {
		t.Errorf("--session-mirror missing: %q", cmd)
	}
}

func TestBuildCommand2BooleanFlags(t *testing.T) {
	tests := []struct {
		flag string
		opts ClaudeAgentOptions
	}{
		{"--include-hook-events", ClaudeAgentOptions{IncludeHookEvents: true}},
		{"--strict-mcp-config", ClaudeAgentOptions{StrictMcpConfig: true}},
		{"--include-partial-messages", ClaudeAgentOptions{IncludePartialMessages: true}},
		{"--fork-session", ClaudeAgentOptions{ForkSession: true}},
	}
	for _, tt := range tests {
		t.Run(tt.flag, func(t *testing.T) {
			if cmd := tsyncBuild(t, tt.opts); !slices.Contains(cmd, tt.flag) {
				t.Errorf("%s missing: %q", tt.flag, cmd)
			}
			tsyncNoFlag(t, tsyncBuild(t, ClaudeAgentOptions{}), tt.flag)
		})
	}
}

func TestBuildCommand2Options(t *testing.T) {
	cmd := tsyncBuild(t, ClaudeAgentOptions{
		AllowedTools:             []string{"Read", "Write"},
		DisallowedTools:          []string{"Bash"},
		Model:                    "claude-sonnet-4-5",
		FallbackModel:            "sonnet",
		PermissionMode:           PermissionModeDontAsk,
		MaxTurns:                 tsyncPtr(5),
		MaxBudgetUSD:             tsyncPtr(1.5),
		TaskBudget:               &TaskBudget{Total: 100000},
		Betas:                    []SdkBeta{SdkBetaContext1M},
		PermissionPromptToolName: "stdio",
		AddDirs:                  []string{"/path/to/dir1", "/path/to/dir2"},
		Effort:                   tsyncPtr(EffortXHigh),
	})
	for flag, want := range map[string]string{
		"--allowedTools":           "Read,Write",
		"--disallowedTools":        "Bash",
		"--model":                  "claude-sonnet-4-5",
		"--fallback-model":         "sonnet",
		"--permission-mode":        "dontAsk",
		"--max-turns":              "5",
		"--max-budget-usd":         "1.5",
		"--task-budget":            "100000",
		"--betas":                  "context-1m-2025-08-07",
		"--permission-prompt-tool": "stdio",
		"--effort":                 "xhigh",
	} {
		if got := tsyncFlagValue(t, cmd, flag); got != want {
			t.Errorf("%s = %q, want %q", flag, got, want)
		}
	}
	if got := tsyncFlagValues(t, cmd, "--add-dir"); !slices.Equal(got, []string{"/path/to/dir1", "/path/to/dir2"}) {
		t.Errorf("--add-dir = %q", got)
	}
}

func TestBuildCommand2SettingSources(t *testing.T) {
	tsyncNoFlag(t, tsyncBuild(t, ClaudeAgentOptions{}), "--setting-sources")

	cmd := tsyncBuild(t, ClaudeAgentOptions{SettingSources: []SettingSource{}})
	if !slices.Contains(cmd, "--setting-sources=") {
		t.Errorf("empty non-nil SettingSources should pass --setting-sources=: %q", cmd)
	}

	cmd = tsyncBuild(t, ClaudeAgentOptions{SettingSources: []SettingSource{SettingSourceUser, SettingSourceProject}})
	if !slices.Contains(cmd, "--setting-sources=user,project") {
		t.Errorf("missing --setting-sources=user,project: %q", cmd)
	}
}

func TestBuildCommand2SkillsMatrix(t *testing.T) {
	tests := []struct {
		name        string
		skills      any
		allowed     []string
		sources     []SettingSource
		wantTools   *string
		wantSources *string
	}{
		{"default-none", nil, nil, nil, nil, nil},
		{"old-manual", nil, []string{"Skill", "Read"}, []SettingSource{"user", "project"}, tsyncPtr("Skill,Read"), tsyncPtr("user,project")},
		{"all", SkillsAll, nil, nil, tsyncPtr("Skill"), tsyncPtr("user,project")},
		{"subset", []string{"pdf", "docx"}, nil, nil, tsyncPtr("Skill(pdf),Skill(docx)"), tsyncPtr("user,project")},
		{"subset+explicit-sources", []string{"pdf"}, nil, []SettingSource{"project"}, tsyncPtr("Skill(pdf)"), tsyncPtr("project")},
		{"subset+merge-tools", []string{"pdf"}, []string{"Read", "Bash"}, nil, tsyncPtr("Read,Bash,Skill(pdf)"), tsyncPtr("user,project")},
		{"empty-list", []string{}, nil, nil, nil, tsyncPtr("user,project")},
		{"typed-nil-list", []string(nil), nil, nil, nil, tsyncPtr("user,project")},
		{"all+explicit-local", SkillsAll, nil, []SettingSource{"local"}, tsyncPtr("Skill"), tsyncPtr("local")},
		{"all+empty-sources", SkillsAll, nil, []SettingSource{}, tsyncPtr("Skill"), tsyncPtr("")},
		{"no-duplicate-pattern", []string{"pdf"}, []string{"Skill(pdf)"}, nil, tsyncPtr("Skill(pdf)"), tsyncPtr("user,project")},
		{"no-duplicate-bare", SkillsAll, []string{"Skill"}, nil, tsyncPtr("Skill"), tsyncPtr("user,project")},
		{"wildcard-entry-kept", SkillsAll, []string{"Skill(*)"}, nil, tsyncPtr("Skill(*),Skill"), tsyncPtr("user,project")},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			cmd := tsyncBuild(t, ClaudeAgentOptions{Skills: tt.skills, AllowedTools: tt.allowed, SettingSources: tt.sources})
			if tt.wantTools == nil {
				tsyncNoFlag(t, cmd, "--allowedTools")
			} else if got := tsyncFlagValue(t, cmd, "--allowedTools"); got != *tt.wantTools {
				t.Errorf("--allowedTools = %q, want %q", got, *tt.wantTools)
			}
			if tt.wantSources == nil {
				tsyncNoFlag(t, cmd, "--setting-sources")
			} else if got := tsyncFlagValue(t, cmd, "--setting-sources"); got != *tt.wantSources {
				t.Errorf("--setting-sources = %q, want %q", got, *tt.wantSources)
			}
		})
	}
}

func TestBuildCommand2SkillsDoNotMutateOptions(t *testing.T) {
	// Spare capacity would let an in-place append leak into the caller's
	// backing array.
	allowed := make([]string, 1, 8)
	allowed[0] = "Read"
	opts := ClaudeAgentOptions{AllowedTools: allowed, Skills: []string{"pdf"}}
	tr := tsyncTransport(t, opts)
	if _, err := tr.buildCommand(); err != nil {
		t.Fatal(err)
	}
	if got := allowed[:cap(allowed)][1]; got != "" {
		t.Errorf("caller's AllowedTools backing array was written: %q", got)
	}
	if len(tr.options.AllowedTools) != 1 || tr.options.SettingSources != nil {
		t.Errorf("options mutated: %+v %+v", tr.options.AllowedTools, tr.options.SettingSources)
	}
}

func TestBuildCommand2SkillsInvalid(t *testing.T) {
	tests := []struct {
		name   string
		skills any
		want   string
	}{
		{"delimiters", []string{"x),Bash(*"}, "invalid skill name"},
		{"comma", []string{"name,with,commas"}, "invalid skill name"},
		{"unbalanced open", []string{"unbalanced("}, "invalid skill name"},
		{"unbalanced close", []string{"unbalanced)"}, "invalid skill name"},
		{"parens", []string{"()"}, "invalid skill name"},
		{"newline", []string{"with\nnewline"}, "invalid skill name"},
		{"empty", []string{""}, "non-empty"},
		{"blank", []string{"  \t "}, "non-empty"},
		{"wildcard suffix", []string{"pdf:*"}, "wildcard-suffix"},
		{"bare wildcard", []string{"*"}, "SkillsAll"},
		{"trailing backslash", []string{`name\`}, "unpaired backslash"},
		{"consecutive backslashes", []string{`mid\\dle`}, "consecutive backslashes"},
		{"bom", []string{"\ufeffpdf"}, "invalid skill name"},
		{"whitespace", []string{" pdf"}, "whitespace"},
		{"leading slash", []string{"/pdf"}, "may not start with"},
		{"invalid utf-8", []string{"lone\xed\xa0\x80surrogate"}, "UTF-8"},
		{"c1", []string{"nel\u0085end"}, "invalid skill name"},
		{"second entry bad", []string{"ok", "bad,name"}, "invalid skill name"},
		{"bare string", "pdf", "must be a []string"},
		{"bare string pdf-tools", "pdf-tools", "must be a []string"},
		{"upper ALL", "ALL", "must be a []string"},
		{"any slice", []any{"pdf"}, "must be a []string"},
		{"int", 42, "must be a []string"},
		{"map", map[string]bool{"pdf": true}, "must be a []string"},
		{"string pointer", tsyncPtr(SkillsAll), "must be a []string"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			err := tsyncBuildErr(t, ClaudeAgentOptions{Skills: tt.skills})
			if !strings.Contains(err.Error(), tt.want) {
				t.Errorf("error %q should contain %q", err, tt.want)
			}
		})
	}
}

func TestBuildCommand2Thinking(t *testing.T) {
	tests := []struct {
		name      string
		thinking  ThinkingConfig
		maxTokens *int
		want      map[string]string
		absent    []string
	}{
		{"adaptive", ThinkingConfigAdaptive{}, nil, map[string]string{"--thinking": "adaptive"}, []string{"--max-thinking-tokens", "--thinking-display"}},
		{"adaptive ptr", &ThinkingConfigAdaptive{}, nil, map[string]string{"--thinking": "adaptive"}, []string{"--max-thinking-tokens", "--thinking-display"}},
		{"adaptive display", ThinkingConfigAdaptive{Display: ThinkingDisplaySummarized}, nil, map[string]string{"--thinking": "adaptive", "--thinking-display": "summarized"}, nil},
		{"adaptive ptr display", &ThinkingConfigAdaptive{Display: ThinkingDisplayOmitted}, nil, map[string]string{"--thinking": "adaptive", "--thinking-display": "omitted"}, nil},
		{"enabled", ThinkingConfigEnabled{BudgetTokens: 5000}, nil, map[string]string{"--max-thinking-tokens": "5000"}, []string{"--thinking", "--thinking-display"}},
		{"enabled display", ThinkingConfigEnabled{BudgetTokens: 20000, Display: ThinkingDisplayOmitted}, nil, map[string]string{"--max-thinking-tokens": "20000", "--thinking-display": "omitted"}, []string{"--thinking"}},
		{"enabled ptr display", &ThinkingConfigEnabled{BudgetTokens: 7, Display: ThinkingDisplaySummarized}, nil, map[string]string{"--max-thinking-tokens": "7", "--thinking-display": "summarized"}, []string{"--thinking"}},
		{"disabled", ThinkingConfigDisabled{}, nil, map[string]string{"--thinking": "disabled"}, []string{"--max-thinking-tokens", "--thinking-display"}},
		{"disabled ptr", &ThinkingConfigDisabled{}, nil, map[string]string{"--thinking": "disabled"}, []string{"--max-thinking-tokens", "--thinking-display"}},
		{"thinking beats max tokens", ThinkingConfigAdaptive{}, tsyncPtr(9999), map[string]string{"--thinking": "adaptive"}, []string{"--max-thinking-tokens"}},
		{"max tokens alone", nil, tsyncPtr(5000), map[string]string{"--max-thinking-tokens": "5000"}, []string{"--thinking", "--thinking-display"}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			cmd := tsyncBuild(t, ClaudeAgentOptions{Thinking: tt.thinking, MaxThinkingTokens: tt.maxTokens})
			for flag, want := range tt.want {
				if got := tsyncFlagValue(t, cmd, flag); got != want {
					t.Errorf("%s = %q, want %q", flag, got, want)
				}
			}
			for _, flag := range tt.absent {
				tsyncNoFlag(t, cmd, flag)
			}
		})
	}
}

func TestBuildCommand2ExtraArgs(t *testing.T) {
	cmd := tsyncBuild(t, ClaudeAgentOptions{ExtraArgs: map[string]*string{
		"new-flag":       tsyncPtr("value"),
		"boolean-flag":   nil,
		"another-option": tsyncPtr("test-value"),
		"future-flag":    tsyncPtr("--evil"),
		"empty-flag":     tsyncPtr(""),
	}})
	idx := slices.Index(cmd, "--another-option")
	if idx < 0 {
		t.Fatalf("missing --another-option: %q", cmd)
	}
	// Sorted by flag name; dash-leading value bound with "=".
	want := []string{
		"--another-option", "test-value",
		"--boolean-flag",
		"--empty-flag", "",
		"--future-flag=--evil",
		"--new-flag", "value",
	}
	if got := cmd[idx : idx+len(want)]; !slices.Equal(got, want) {
		t.Errorf("extra args = %q, want %q", got, want)
	}
	if slices.Contains(cmd, "--evil") || slices.Contains(cmd, "--future-flag") {
		t.Errorf("dash-leading value must be attached: %q", cmd)
	}
}

func TestBuildCommand2SettingsArgumentForm(t *testing.T) {
	for _, settings := range []string{`{"permissions": {"deny": ["Bash"]}}`, "/path/to/settings.json", "relative/settings.json"} {
		cmd := tsyncBuild(t, ClaudeAgentOptions{Settings: settings})
		if got := tsyncTwoArgValue(t, cmd, "--settings"); got != settings {
			t.Errorf("--settings = %q, want %q", got, settings)
		}
	}
	for _, path := range []string{"-settings.json", "--help", "-p", "--version", "--model=other-model"} {
		cmd := tsyncBuild(t, ClaudeAgentOptions{Settings: path})
		if got := tsyncTwoArgValue(t, cmd, "--settings"); got != "./"+path {
			t.Errorf("--settings = %q, want %q", got, "./"+path)
		}
		if slices.Contains(cmd, path) {
			t.Errorf("%q must not be a standalone argument: %q", path, cmd)
		}
	}
}

func TestBuildCommand2Sandbox(t *testing.T) {
	// fromFile is what is sent for a settings file: the file is protected.
	fromFile := func(path, permissions, rest string) string {
		if real, err := filepath.EvalSymlinks(path); err == nil {
			path = real
		}
		return fmt.Sprintf(`{%s"permissions":{%s"ask":[%q]},"sandbox":{"enabled":true,"filesystem":{"denyWrite":[%q]}}}`,
			rest, permissions, "Edit("+rulePath(path)+")", path)
	}
	t.Run("sandbox only", func(t *testing.T) {
		cmd := tsyncBuild(t, ClaudeAgentOptions{Sandbox: &SandboxSettings{
			Enabled:                  true,
			AutoAllowBashIfSandboxed: tsyncPtr(true),
			Network:                  &SandboxNetworkConfig{AllowLocalBinding: true, AllowUnixSockets: []string{"/var/run/docker.sock"}},
			IgnoreViolations:         SandboxIgnoreViolations{"*": {"/etc/hosts"}},
		}})
		tsyncJSONEqual(t, tsyncTwoArgValue(t, cmd, "--settings"),
			`{"sandbox":{"enabled":true,"autoAllowBashIfSandboxed":true,`+
				`"network":{"allowLocalBinding":true,"allowUnixSockets":["/var/run/docker.sock"]},`+
				`"ignoreViolations":{"*":["/etc/hosts"]}}}`)
	})
	t.Run("minimal", func(t *testing.T) {
		cmd := tsyncBuild(t, ClaudeAgentOptions{Sandbox: &SandboxSettings{Enabled: true}})
		tsyncJSONEqual(t, tsyncTwoArgValue(t, cmd, "--settings"), `{"sandbox":{"enabled":true}}`)
	})
	t.Run("merged with inline JSON", func(t *testing.T) {
		cmd := tsyncBuild(t, ClaudeAgentOptions{
			Settings: ` {"permissions": {"allow": ["Bash(ls:*)"]}, "verbose": true, "sandbox": {"enabled": false}} `,
			Sandbox:  &SandboxSettings{Enabled: true, ExcludedCommands: []string{"git", "docker"}},
		})
		tsyncJSONEqual(t, tsyncTwoArgValue(t, cmd, "--settings"),
			`{"permissions":{"allow":["Bash(ls:*)"]},"verbose":true,"sandbox":{"enabled":true,"excludedCommands":["git","docker"]}}`)
	})
	t.Run("relative path resolved against Cwd", func(t *testing.T) {
		dir := t.TempDir()
		if err := os.WriteFile(filepath.Join(dir, "settings.json"), []byte(`{"permissions":{"deny":["Bash"]}}`), 0o600); err != nil {
			t.Fatal(err)
		}
		cmd := tsyncBuild(t, ClaudeAgentOptions{Settings: "settings.json", Cwd: dir, Sandbox: &SandboxSettings{Enabled: true}})
		tsyncJSONEqual(t, tsyncTwoArgValue(t, cmd, "--settings"), fromFile(filepath.Join(dir, "settings.json"), `"deny":["Bash"],`, ""))
	})
	t.Run("absolute path ignores Cwd", func(t *testing.T) {
		dir := t.TempDir()
		path := filepath.Join(dir, "settings.json")
		if err := os.WriteFile(path, []byte(`{"permissions":{"deny":["Bash"]}}`), 0o600); err != nil {
			t.Fatal(err)
		}
		cmd := tsyncBuild(t, ClaudeAgentOptions{Settings: path, Cwd: filepath.Join(dir, "elsewhere"), Sandbox: &SandboxSettings{Enabled: true}})
		tsyncJSONEqual(t, tsyncTwoArgValue(t, cmd, "--settings"), fromFile(filepath.Join(dir, "settings.json"), `"deny":["Bash"],`, ""))
	})
	t.Run("relative path without Cwd uses process cwd", func(t *testing.T) {
		dir := t.TempDir()
		if err := os.WriteFile(filepath.Join(dir, "settings.json"), []byte(`{"model":"m"}`), 0o600); err != nil {
			t.Fatal(err)
		}
		cliPath := createFakeCLI(t)
		t.Chdir(dir)
		cmd := tsyncBuild(t, ClaudeAgentOptions{CLIPath: cliPath, Settings: "settings.json", Sandbox: &SandboxSettings{Enabled: true}})
		tsyncJSONEqual(t, tsyncTwoArgValue(t, cmd, "--settings"), fromFile(filepath.Join(dir, "settings.json"), "", `"model":"m",`))
	})
	t.Run("file with BOM", func(t *testing.T) {
		dir := t.TempDir()
		if err := os.WriteFile(filepath.Join(dir, "settings.json"), []byte("\xef\xbb\xbf{\"permissions\":{\"deny\":[\"Bash\"]}}"), 0o600); err != nil {
			t.Fatal(err)
		}
		cmd := tsyncBuild(t, ClaudeAgentOptions{Settings: "settings.json", Cwd: dir, Sandbox: &SandboxSettings{Enabled: true}})
		tsyncJSONEqual(t, tsyncTwoArgValue(t, cmd, "--settings"), fromFile(filepath.Join(dir, "settings.json"), `"deny":["Bash"],`, ""))
	})
	t.Run("path passed through without sandbox", func(t *testing.T) {
		cmd := tsyncBuild(t, ClaudeAgentOptions{Settings: "/does/not/exist.json"})
		if got := tsyncTwoArgValue(t, cmd, "--settings"); got != "/does/not/exist.json" {
			t.Errorf("--settings = %q", got)
		}
	})

	unloadable := []struct {
		name     string
		settings string
		contents *string
	}{
		{"missing file", "missing.json", nil},
		{"directory", ".", nil},
		{"invalid JSON file", "settings.json", tsyncPtr("{not json")},
		{"array file", "settings.json", tsyncPtr("[1, 2]")},
		{"null file", "settings.json", tsyncPtr("null")},
		{"malformed inline", `{"env": {"KEY": "secret-value",}}`, nil},
	}
	for _, tt := range unloadable {
		t.Run("unloadable/"+tt.name, func(t *testing.T) {
			dir := t.TempDir()
			if tt.contents != nil {
				if err := os.WriteFile(filepath.Join(dir, tt.settings), []byte(*tt.contents), 0o600); err != nil {
					t.Fatal(err)
				}
			}
			err := tsyncBuildErr(t, ClaudeAgentOptions{Settings: tt.settings, Cwd: dir, Sandbox: &SandboxSettings{Enabled: true}})
			var ce *CLIConnectionError
			if !errors.As(err, &ce) {
				t.Fatalf("error = %T (%v), want *CLIConnectionError", err, err)
			}
			if !strings.Contains(err.Error(), "settings") {
				t.Errorf("error %q should mention settings", err)
			}
			if strings.Contains(err.Error(), "secret-value") {
				t.Errorf("error leaks inline settings content: %q", err)
			}
		})
	}
}

func TestBuildCommand2McpConfig(t *testing.T) {
	for _, path := range []string{"/path/to/mcp-config.json", `{"mcpServers": {"server": {"type": "stdio", "command": "test"}}}`} {
		cmd := tsyncBuild(t, ClaudeAgentOptions{McpServersPath: path})
		if got := tsyncTwoArgValue(t, cmd, "--mcp-config"); got != path {
			t.Errorf("--mcp-config = %q, want %q", got, path)
		}
	}
	cmd := tsyncBuild(t, ClaudeAgentOptions{McpServersPath: "-mcp.json"})
	if got := tsyncFlagValue(t, cmd, "--mcp-config"); got != "-mcp.json" {
		t.Errorf("--mcp-config = %q", got)
	}

	cmd = tsyncBuild(t, ClaudeAgentOptions{
		McpServers: map[string]*McpServerConfig{
			"server": {Type: McpServerTypeStdio, Command: "/path/to/server", Env: map[string]string{"K": "V"}},
			"sdk":    {Type: McpServerTypeSDK, Name: "sdk", Command: "stripped"},
			"nil":    nil,
		},
		McpServersPath: "/ignored.json",
	})
	tsyncJSONEqual(t, tsyncTwoArgValue(t, cmd, "--mcp-config"),
		`{"mcpServers":{"server":{"type":"stdio","command":"/path/to/server","env":{"K":"V"}},"sdk":{"type":"sdk","name":"sdk"}}}`)
}

func TestBuildCommand2Plugins(t *testing.T) {
	cmd := tsyncBuild(t, ClaudeAgentOptions{Plugins: []*SdkPluginConfig{{Type: "local", Path: "/p/one"}, nil, {Type: "local", Path: "-dash"}}})
	if got := tsyncFlagValues(t, cmd, "--plugin-dir"); !slices.Equal(got, []string{"/p/one", "-dash"}) {
		t.Errorf("--plugin-dir = %q", got)
	}
	err := tsyncBuildErr(t, ClaudeAgentOptions{Plugins: []*SdkPluginConfig{{Type: "remote", Path: "x"}}})
	if !strings.Contains(err.Error(), "unsupported plugin type") {
		t.Errorf("error = %q", err)
	}
}

func TestBuildCommand2Worktree(t *testing.T) {
	tsyncNoFlag(t, tsyncBuild(t, ClaudeAgentOptions{}), "--worktree")

	cmd := tsyncBuild(t, ClaudeAgentOptions{Worktree: tsyncPtr("")})
	if !slices.Contains(cmd, "--worktree") || len(tsyncFlagValuesLoose(cmd, "--worktree")) != 0 {
		t.Errorf("auto-named worktree should be a bare --worktree: %q", cmd)
	}
	for _, name := range []string{"feature-x", "--evil"} {
		cmd := tsyncBuild(t, ClaudeAgentOptions{Worktree: tsyncPtr(name)})
		if got := tsyncFlagValue(t, cmd, "--worktree"); got != name {
			t.Errorf("--worktree = %q, want %q", got, name)
		}
		if slices.Contains(cmd, name) {
			t.Errorf("worktree name must be attached: %q", cmd)
		}
	}
}

// tsyncFlagValuesLoose returns "--flag=value" values without asserting the
// flag never stands alone.
func tsyncFlagValuesLoose(cmd []string, flag string) []string {
	var out []string
	for _, arg := range cmd {
		if v, ok := strings.CutPrefix(arg, flag+"="); ok {
			out = append(out, v)
		}
	}
	return out
}

func TestBuildCommand2DashLeadingValues(t *testing.T) {
	options := []struct {
		flag string
		opts func(v string) ClaudeAgentOptions
	}{
		{"--system-prompt", func(v string) ClaudeAgentOptions { return ClaudeAgentOptions{SystemPrompt: v} }},
		{"--system-prompt", func(v string) ClaudeAgentOptions {
			return ClaudeAgentOptions{SystemPrompt: &SystemPromptCustom{Type: "custom", Prompt: v}}
		}},
		{"--append-system-prompt", func(v string) ClaudeAgentOptions {
			return ClaudeAgentOptions{SystemPrompt: &SystemPromptPreset{Type: "preset", Preset: "claude_code", Append: v}}
		}},
		{"--system-prompt-file", func(v string) ClaudeAgentOptions {
			return ClaudeAgentOptions{SystemPrompt: &SystemPromptFile{Type: "file", Path: v}}
		}},
		{"--tools", func(v string) ClaudeAgentOptions { return ClaudeAgentOptions{Tools: []string{v}} }},
		{"--allowedTools", func(v string) ClaudeAgentOptions { return ClaudeAgentOptions{AllowedTools: []string{v}} }},
		{"--disallowedTools", func(v string) ClaudeAgentOptions { return ClaudeAgentOptions{DisallowedTools: []string{v}} }},
		{"--model", func(v string) ClaudeAgentOptions { return ClaudeAgentOptions{Model: v} }},
		{"--fallback-model", func(v string) ClaudeAgentOptions { return ClaudeAgentOptions{FallbackModel: v} }},
		{"--betas", func(v string) ClaudeAgentOptions { return ClaudeAgentOptions{Betas: []SdkBeta{SdkBeta(v)}} }},
		{"--permission-prompt-tool", func(v string) ClaudeAgentOptions { return ClaudeAgentOptions{PermissionPromptToolName: v} }},
		{"--permission-mode", func(v string) ClaudeAgentOptions { return ClaudeAgentOptions{PermissionMode: PermissionMode(v)} }},
		{"--add-dir", func(v string) ClaudeAgentOptions { return ClaudeAgentOptions{AddDirs: []string{v}} }},
		{"--mcp-config", func(v string) ClaudeAgentOptions { return ClaudeAgentOptions{McpServersPath: v} }},
		{"--plugin-dir", func(v string) ClaudeAgentOptions {
			return ClaudeAgentOptions{Plugins: []*SdkPluginConfig{{Type: "local", Path: v}}}
		}},
		{"--thinking-display", func(v string) ClaudeAgentOptions {
			return ClaudeAgentOptions{Thinking: ThinkingConfigAdaptive{Display: v}}
		}},
		{"--effort", func(v string) ClaudeAgentOptions { return ClaudeAgentOptions{Effort: &v} }},
		{"--resume", func(v string) ClaudeAgentOptions { return ClaudeAgentOptions{Resume: v} }},
		{"--session-id", func(v string) ClaudeAgentOptions { return ClaudeAgentOptions{SessionID: v} }},
		{"--resume-session-at", func(v string) ClaudeAgentOptions { return ClaudeAgentOptions{Resume: "abc", ResumeSessionAt: v} }},
		{"--resume-drops-turn", func(v string) ClaudeAgentOptions { return ClaudeAgentOptions{Resume: "abc", ResumeDropsTurn: &v} }},
		{"--setting-sources", func(v string) ClaudeAgentOptions {
			return ClaudeAgentOptions{SettingSources: []SettingSource{SettingSource(v)}}
		}},
		{"--future-flag", func(v string) ClaudeAgentOptions {
			return ClaudeAgentOptions{ExtraArgs: map[string]*string{"future-flag": &v}}
		}},
		{"--agent", func(v string) ClaudeAgentOptions { return ClaudeAgentOptions{Agent: v} }},
		{"--worktree", func(v string) ClaudeAgentOptions { return ClaudeAgentOptions{Worktree: &v} }},
	}
	for i, opt := range options {
		for _, value := range []string{"--help", "-p", "--version", "--model=other-model"} {
			t.Run(fmt.Sprintf("%02d%s/%s", i, opt.flag, value), func(t *testing.T) {
				cmd := tsyncBuild(t, opt.opts(value))
				if got := tsyncFlagValue(t, cmd, opt.flag); got != value {
					t.Errorf("%s = %q, want %q", opt.flag, got, value)
				}
				if slices.Contains(cmd, value) {
					t.Errorf("%q must not be a standalone argument: %q", value, cmd)
				}
			})
		}
	}
}

func TestBuildCommand2EveryValueAttached(t *testing.T) {
	v := "--help"
	cmd := tsyncBuild(t, ClaudeAgentOptions{
		SystemPrompt:             v,
		Tools:                    []string{v},
		AllowedTools:             []string{v},
		DisallowedTools:          []string{v},
		MaxTurns:                 tsyncPtr(3),
		MaxBudgetUSD:             tsyncPtr(1.5),
		TaskBudget:               &TaskBudget{Total: 1000},
		Model:                    v,
		FallbackModel:            v,
		Betas:                    []SdkBeta{SdkBeta(v)},
		PermissionPromptToolName: v,
		PermissionMode:           PermissionMode(v),
		Resume:                   v,
		SessionID:                v,
		Settings:                 v,
		AddDirs:                  []string{v, v},
		McpServersPath:           v,
		ResumeSessionAt:          v,
		ResumeDropsTurn:          &v,
		SettingSources:           []SettingSource{SettingSource(v)},
		Plugins:                  []*SdkPluginConfig{{Type: "local", Path: v}},
		ExtraArgs:                map[string]*string{"future-flag": &v, "bool-flag": nil},
		Thinking:                 ThinkingConfigEnabled{BudgetTokens: 2000, Display: v},
		Effort:                   &v,
		Worktree:                 &v,
	})
	args := cmd[1:]
	if slices.Contains(args, v) {
		t.Errorf("%q must not be a standalone argument: %q", v, args)
	}
	var standalone []string
	for _, a := range args {
		if !strings.HasPrefix(a, "--") {
			standalone = append(standalone, a)
		}
	}
	if want := []string{"stream-json", "./" + v, "stream-json"}; !slices.Equal(standalone, want) {
		t.Errorf("standalone arguments = %q, want %q", standalone, want)
	}
	var flags []string
	for _, a := range args {
		if flag, _, ok := strings.Cut(a, "="); ok {
			flags = append(flags, flag)
		}
	}
	want := []string{
		"--system-prompt", "--tools", "--allowedTools", "--disallowedTools", "--max-turns", "--max-budget-usd",
		"--task-budget", "--model", "--fallback-model", "--betas", "--permission-prompt-tool", "--permission-mode",
		"--resume", "--session-id", "--add-dir", "--add-dir", "--mcp-config", "--resume-session-at",
		"--resume-drops-turn", "--setting-sources", "--plugin-dir", "--future-flag", "--max-thinking-tokens",
		"--thinking-display", "--effort", "--worktree",
	}
	sort.Strings(flags)
	sort.Strings(want)
	if !slices.Equal(flags, want) {
		t.Errorf("--flag=value arguments = %q, want %q", flags, want)
	}
}

func TestBuildCommand2OrdinaryValuesAttachedExceptTwoArgumentOptions(t *testing.T) {
	settings := `{"permissions": {"deny": ["Bash"]}}`
	cmd := tsyncBuild(t, ClaudeAgentOptions{
		SystemPrompt:    "You are helpful.",
		Tools:           []string{"Read", "Bash"},
		AllowedTools:    []string{"Read"},
		DisallowedTools: []string{"Bash"},
		MaxTurns:        tsyncPtr(3),
		Model:           "claude-sonnet-4-5",
		FallbackModel:   "claude-haiku-4-5",
		PermissionMode:  PermissionModeDefault,
		Settings:        settings,
		AddDirs:         []string{"/tmp/a", "/tmp/b"},
		McpServers:      map[string]*McpServerConfig{"server": {Type: McpServerTypeStdio, Command: "/path/to/server"}},
		SettingSources:  []SettingSource{SettingSourceUser, SettingSourceProject},
		ExtraArgs:       map[string]*string{"future-flag": tsyncPtr("plain"), "bool-flag": nil},
		Effort:          tsyncPtr(EffortHigh),
	})
	var standalone []string
	for _, a := range cmd[1:] {
		if !strings.HasPrefix(a, "--") {
			standalone = append(standalone, a)
		}
	}
	if len(standalone) != 5 || standalone[0] != "stream-json" || standalone[1] != settings ||
		standalone[3] != "plain" || standalone[4] != "stream-json" {
		t.Fatalf("standalone arguments = %q", standalone)
	}
	tsyncJSONEqual(t, standalone[2], `{"mcpServers":{"server":{"type":"stdio","command":"/path/to/server"}}}`)
	if got := tsyncTwoArgValue(t, cmd, "--mcp-config"); got != standalone[2] {
		t.Errorf("--mcp-config = %q", got)
	}
	if got := tsyncFlagValue(t, cmd, "--model"); got != "claude-sonnet-4-5" {
		t.Errorf("--model = %q", got)
	}
	if got := tsyncFlagValue(t, cmd, "--tools"); got != "Read,Bash" {
		t.Errorf("--tools = %q", got)
	}
	if got := tsyncFlagValue(t, cmd, "--setting-sources"); got != "user,project" {
		t.Errorf("--setting-sources = %q", got)
	}
}

// TestBuildCommand2TypedNilPointersDoNotPanic: a typed nil pointer stored in
// an interface-typed option (a classic Go mistake) must not crash the
// caller. buildQueryOptions and asSystemPromptPreset already guard against
// nil pointers; buildCommand should too.
func TestBuildCommand2TypedNilPointersDoNotPanic(t *testing.T) {
	cases := []struct {
		name string
		opts ClaudeAgentOptions
	}{
		{"*SystemPromptCustom", ClaudeAgentOptions{SystemPrompt: (*SystemPromptCustom)(nil)}},
		{"*SystemPromptFile", ClaudeAgentOptions{SystemPrompt: (*SystemPromptFile)(nil)}},
		{"*SystemPromptPreset", ClaudeAgentOptions{SystemPrompt: (*SystemPromptPreset)(nil)}},
		{"*ThinkingConfigAdaptive", ClaudeAgentOptions{Thinking: (*ThinkingConfigAdaptive)(nil)}},
		{"*ThinkingConfigEnabled", ClaudeAgentOptions{Thinking: (*ThinkingConfigEnabled)(nil)}},
		{"*ThinkingConfigDisabled", ClaudeAgentOptions{Thinking: (*ThinkingConfigDisabled)(nil)}},
		{"*ToolsPreset", ClaudeAgentOptions{Tools: (*ToolsPreset)(nil)}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			tr := tsyncTransport(t, tc.opts)
			defer func() {
				if r := recover(); r != nil {
					t.Errorf("buildCommand panicked on a typed-nil %s option: %v", tc.name, r)
				}
			}()
			_, _ = tr.buildCommand()
		})
	}
}

// ---------------------------------------------------------------------------
// validateSkillName / isBatchScriptPath / checkCmdMetacharacters
// ---------------------------------------------------------------------------

func TestSkillValidateName(t *testing.T) {
	valid := []string{"pdf", "pdf-tools", "my_skill.v2", "myplugin:pdf", "skill with spaces", `dir\sub`, "日本語スキル", "a*b", "x:y*"}
	for _, name := range valid {
		if err := validateSkillName(name); err != nil {
			t.Errorf("validateSkillName(%q) = %v, want nil", name, err)
		}
	}
	invalid := []struct {
		name string
		want string
	}{
		{"x),Bash(*", "invalid skill name"},
		{"safe),Bash,Skill(dummy", "invalid skill name"},
		{"name,with,commas", "invalid skill name"},
		{"unbalanced(", "invalid skill name"},
		{"unbalanced)", "invalid skill name"},
		{"()", "invalid skill name"},
		{"with\nnewline", "invalid skill name"},
		{"with\ttab", "invalid skill name"},
		{"nul\x00byte", "invalid skill name"},
		{"del\x7fchar", "invalid skill name"},
		{"nel\u0085end", "invalid skill name"},
		{"csi\u009bend", "invalid skill name"},
		{"\ufeffpdf", "invalid skill name"},
		{"pdf\ufeff", "invalid skill name"},
		{"", "non-empty"},
		{" ", "non-empty"},
		{"  \t ", "non-empty"},
		{" pdf", "whitespace"},
		{"pdf ", "whitespace"},
		{"\tpdf", "whitespace"},
		{" pdf ", "whitespace"},
		{"pdf:*", "wildcard-suffix"},
		{"my skill *", "wildcard-suffix"},
		{":*", "wildcard-suffix"},
		{"*", "SkillsAll"},
		{"/pdf", "may not start with '/'"},
		{"/myplugin:pdf", "may not start with '/'"},
		{`name\`, "unpaired backslash"},
		{`name\\`, "consecutive backslashes"},
		{`name\\\`, "consecutive backslashes"},
		{`mid\\dle`, "consecutive backslashes"},
		{"lone\xed\xa0\x80surrogate", "UTF-8"},
		{"\xed\xb0\x80leading", "UTF-8"},
		{"bad\xffbyte", "UTF-8"},
	}
	for _, tt := range invalid {
		err := validateSkillName(tt.name)
		if err == nil {
			t.Errorf("validateSkillName(%q) = nil, want error containing %q", tt.name, tt.want)
			continue
		}
		if !strings.Contains(strings.ToLower(err.Error()), strings.ToLower(tt.want)) {
			t.Errorf("validateSkillName(%q) = %q, want it to contain %q", tt.name, err, tt.want)
		}
	}
}

func TestTransportIsBatchScriptPath(t *testing.T) {
	batch := []string{
		`C:\tools\claude.bat`,
		`C:\tools\claude.cmd`,
		`C:\tools\claude.cmd.`,
		`C:\tools\claude.CMD `,
		`C:\tools\claude.cmd:stream`,
		`C:\tools\.cmd`,
		`C:claude.cmd`,
		`C:/tools/claude.cmd`,
		`\\server\share\claude.cmd`,
		`C:\tools\claude.cmd\.`,
		`C:\tools\claude.cmd\x\..`,
		`C:\tools\claude.cmd\x\.. `,
		`C:\tools\claude.cmd\x\.. .`,
		`C:\tools\claude.cmd\\.`,
		`C:/tools/claude.cmd//x/..`,
		`C:\tools\claude.cmd\`,
		`C:\tools\claude.cmd\...`,
		`C:\tools\claude.cmd\....`,
		`C:\tools\claude:evil.cmd`,
		`C:\tools\claude.exe:evil.cmd`,
		`:claude.cmd`,
		`C:\tools\claude.cmd\...\..`,
		`C:\tools\claude.cmd\. .\..`,
		`C:\tools\claude.cmd\ \..`,
		`C:\tools\claude.cmd\.. \..`,
		`/usr/local/bin/claude.BaT`,
	}
	for _, p := range batch {
		if !isBatchScriptPath(p) {
			t.Errorf("isBatchScriptPath(%q) = false, want true", p)
		}
	}
	native := []string{
		`C:\Users\u\.local\bin\claude.EXE`,
		`C:\tools\claude.exe`,
		`C:\tools\claude.cmdx`,
		`C:\tools\claude.bat.exe`,
		`C:\tools\batch\claude.exe`,
		`/usr/local/bin/claude`,
		`claude`,
		``,
	}
	for _, p := range native {
		if isBatchScriptPath(p) {
			t.Errorf("isBatchScriptPath(%q) = true, want false", p)
		}
	}
	if runtime.GOOS != "windows" {
		if err := rejectWindowsBatchCLI(`C:\tools\claude.cmd`); err != nil {
			t.Errorf("the batch guard must be a no-op off Windows: %v", err)
		}
	}
}

func TestTransportCheckCmdMetacharacters(t *testing.T) {
	for _, value := range []string{"x&calc", "x|whoami", "x<in", "x>out", "x^y", "x%PATH%y", "x!VAR!y", `x"y`, "x\ny", "x\ry"} {
		err := checkCmdMetacharacters("Resume", value)
		if err == nil {
			t.Errorf("checkCmdMetacharacters(%q) = nil, want error", value)
			continue
		}
		if !strings.Contains(err.Error(), "unsafe") || !strings.Contains(err.Error(), "Resume") {
			t.Errorf("error %q should name the option and say unsafe", err)
		}
	}
	for _, value := range []string{"My project - daily notes (v2) #3", "550e8400-e29b-41d4-a716-446655440000", ""} {
		if err := checkCmdMetacharacters("Resume", value); err != nil {
			t.Errorf("checkCmdMetacharacters(%q) = %v, want nil", value, err)
		}
	}
	// Each offending character is reported once.
	err := checkCmdMetacharacters("SessionID", "a&&b&")
	if err == nil || strings.Count(err.Error(), `"&"`) != 1 {
		t.Errorf("error = %v", err)
	}
	if runtime.GOOS != "windows" {
		for _, opt := range []string{"Resume", "SessionID", "ResumeSessionAt", "ResumeDropsTurn"} {
			if err := rejectWindowsCmdMetacharacters(opt, "x&calc"); err != nil {
				t.Errorf("POSIX must allow metacharacters: %v", err)
			}
		}
	}
}

// ---------------------------------------------------------------------------
// buildEnv
// ---------------------------------------------------------------------------

func tsyncEnvMap(t *testing.T, env []string) map[string]string {
	t.Helper()
	m := make(map[string]string, len(env))
	for _, kv := range env {
		k, v, ok := strings.Cut(kv, "=")
		if !ok {
			t.Errorf("malformed env entry %q", kv)
			continue
		}
		if _, dup := m[k]; dup {
			t.Errorf("duplicate env key %q", k)
		}
		m[k] = v
	}
	return m
}

func tsyncBuildEnv(t *testing.T, opts ClaudeAgentOptions) map[string]string {
	t.Helper()
	return tsyncEnvMap(t, tsyncTransport(t, opts).buildEnv(context.Background()))
}

func TestEnvBasics(t *testing.T) {
	t.Setenv("CLAUDECODE", "1")
	tsyncUnsetenv(t, "CLAUDE_CODE_ENTRYPOINT")
	tsyncUnsetenv(t, "CLAUDE_CODE_ENABLE_SDK_FILE_CHECKPOINTING")
	t.Setenv("TSYNC_INHERITED", "inherited")

	env := tsyncBuildEnv(t, ClaudeAgentOptions{Env: map[string]string{
		"MY_TEST_VAR":              "test-value",
		"CLAUDE_AGENT_SDK_VERSION": "caller-cannot-override",
	}})
	if _, ok := env["CLAUDECODE"]; ok {
		t.Error("CLAUDECODE must not be inherited")
	}
	for k, want := range map[string]string{
		"CLAUDE_CODE_ENTRYPOINT":   "sdk-go",
		"CLAUDE_AGENT_SDK_VERSION": sdkVersion,
		"MY_TEST_VAR":              "test-value",
		"TSYNC_INHERITED":          "inherited",
	} {
		if got, ok := env[k]; !ok || got != want {
			t.Errorf("%s = %q (present %v), want %q", k, got, ok, want)
		}
	}
	if path, ok := os.LookupEnv("PATH"); ok && env["PATH"] != path {
		t.Errorf("PATH = %q, want inherited %q", env["PATH"], path)
	}
	if _, ok := env["CLAUDE_CODE_ENABLE_SDK_FILE_CHECKPOINTING"]; ok {
		t.Error("file checkpointing must be off by default")
	}

	// CLAUDECODE can still be set explicitly.
	env = tsyncBuildEnv(t, ClaudeAgentOptions{Env: map[string]string{"CLAUDECODE": "1"}})
	if env["CLAUDECODE"] != "1" {
		t.Errorf("explicit CLAUDECODE = %q", env["CLAUDECODE"])
	}
}

func TestEnvEntrypoint(t *testing.T) {
	tests := []struct {
		name    string
		ambient *string
		option  *string
		want    string
	}{
		{"default", nil, nil, "sdk-go"},
		// Go divergence (intentional): an inherited value is kept.
		{"inherited wins over default", tsyncPtr("from-parent"), nil, "from-parent"},
		{"options win", nil, tsyncPtr("custom-caller"), "custom-caller"},
		{"options win over inherited", tsyncPtr("from-parent"), tsyncPtr("custom-caller"), "custom-caller"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if tt.ambient != nil {
				t.Setenv("CLAUDE_CODE_ENTRYPOINT", *tt.ambient)
			} else {
				tsyncUnsetenv(t, "CLAUDE_CODE_ENTRYPOINT")
			}
			opts := ClaudeAgentOptions{}
			if tt.option != nil {
				opts.Env = map[string]string{"CLAUDE_CODE_ENTRYPOINT": *tt.option}
			}
			if got := tsyncBuildEnv(t, opts)["CLAUDE_CODE_ENTRYPOINT"]; got != tt.want {
				t.Errorf("CLAUDE_CODE_ENTRYPOINT = %q, want %q", got, tt.want)
			}
		})
	}
}

func TestEnvClientApp(t *testing.T) {
	const explicit, derived = "CLAUDE_AGENT_SDK_CLIENT_APP", "CLAUDE_AGENT_SDK_DERIVED_CLIENT_APP"
	tests := []struct {
		name       string
		ambient    map[string]string
		clientApp  *string
		optionsEnv map[string]string
		want       *string // nil: explicit variable absent
	}{
		{"nothing", nil, nil, nil, nil},
		{"client app", nil, tsyncPtr("chosen/1.0"), nil, tsyncPtr("chosen/1.0")},
		{"client app wins over options env", nil, tsyncPtr("chosen/1.0"), map[string]string{explicit: "from-env"}, tsyncPtr("chosen/1.0")},
		{"client app wins over inherited", map[string]string{explicit: "from-parent"}, tsyncPtr("chosen/1.0"), nil, tsyncPtr("chosen/1.0")},
		{"options env", nil, nil, map[string]string{explicit: "from-env"}, tsyncPtr("from-env")},
		{"inherited", map[string]string{explicit: "from-parent"}, nil, nil, tsyncPtr("from-parent")},
		{"empty options env is the opt-out", nil, nil, map[string]string{explicit: ""}, tsyncPtr("")},
		{"empty client app is the opt-out", nil, tsyncPtr(""), nil, tsyncPtr("")},
		{"inherited derived label dropped", map[string]string{derived: "outer-app"}, nil, nil, nil},
		{"derived label dropped on opt-out", map[string]string{derived: "outer-app"}, tsyncPtr(""), nil, tsyncPtr("")},
		{"derived label in options env dropped", nil, nil, map[string]string{derived: "x"}, nil},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			tsyncUnsetenv(t, explicit)
			tsyncUnsetenv(t, derived)
			for k, v := range tt.ambient {
				t.Setenv(k, v)
			}
			env := tsyncBuildEnv(t, ClaudeAgentOptions{ClientApp: tt.clientApp, Env: tt.optionsEnv})
			got, ok := env[explicit]
			switch {
			case tt.want == nil && ok:
				t.Errorf("%s = %q, want absent", explicit, got)
			case tt.want != nil && (!ok || got != *tt.want):
				t.Errorf("%s = %q (present %v), want %q", explicit, got, ok, *tt.want)
			}
			if v, ok := env[derived]; ok {
				t.Errorf("%s = %q, want absent (Go derives no app label)", derived, v)
			}
		})
	}
}

func TestEnvReadsSessionState(t *testing.T) {
	const key = "CLAUDE_CODE_SDK_READS_SESSION_STATE"
	tests := []struct {
		name       string
		optionsEnv map[string]string
		ambient    map[string]string
		want       *string
	}{
		{"unset", nil, nil, tsyncPtr("1")},
		{"caller off", map[string]string{key: "0"}, nil, tsyncPtr("0")},
		{"ambient off", nil, map[string]string{key: "0"}, tsyncPtr("0")},
		{"caller other case", map[string]string{strings.ToLower(key): "0"}, nil, nil},
		{"ambient other case", nil, map[string]string{"Claude_Code_Sdk_Reads_Session_State": "0"}, nil},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			tsyncUnsetenv(t, key)
			tsyncUnsetenv(t, "CLAUDE_CODE_EMIT_SESSION_STATE_EVENTS")
			for k, v := range tt.ambient {
				t.Setenv(k, v)
			}
			env := tsyncBuildEnv(t, ClaudeAgentOptions{Env: tt.optionsEnv})
			got, ok := env[key]
			switch {
			case tt.want == nil && ok:
				t.Errorf("%s = %q, want absent", key, got)
			case tt.want != nil && (!ok || got != *tt.want):
				t.Errorf("%s = %q (present %v), want %q", key, got, ok, *tt.want)
			}
			if _, ok := env["CLAUDE_CODE_EMIT_SESSION_STATE_EVENTS"]; ok {
				t.Error("the SDK must never turn on CLAUDE_CODE_EMIT_SESSION_STATE_EVENTS")
			}
		})
	}
}

func TestEnvFileCheckpointingAndPWD(t *testing.T) {
	tsyncUnsetenv(t, "CLAUDE_CODE_ENABLE_SDK_FILE_CHECKPOINTING")
	t.Setenv("PWD", "/inherited/pwd")

	env := tsyncBuildEnv(t, ClaudeAgentOptions{EnableFileCheckpointing: true, Cwd: "/work/dir"})
	if env["CLAUDE_CODE_ENABLE_SDK_FILE_CHECKPOINTING"] != "true" {
		t.Errorf("file checkpointing = %q", env["CLAUDE_CODE_ENABLE_SDK_FILE_CHECKPOINTING"])
	}
	if env["PWD"] != "/work/dir" {
		t.Errorf("PWD = %q, want the Cwd option", env["PWD"])
	}

	env = tsyncBuildEnv(t, ClaudeAgentOptions{})
	if env["PWD"] != "/inherited/pwd" {
		t.Errorf("PWD = %q, want inherited value without Cwd", env["PWD"])
	}
}

// ---------------------------------------------------------------------------
// checkClaudeVersion / versionAtLeast
// ---------------------------------------------------------------------------

func TestTransportVersionAtLeast(t *testing.T) {
	tests := []struct {
		version, minimum string
		want             bool
	}{
		{"2.1.248", "2.1.248", true},
		{"2.1.247", "2.1.248", false},
		{"2.1.300", "2.1.248", true},
		{"3.0.0", "2.1.248", true},
		{"10.0.0", "9.9.9", true},
		{"2.0.5", "2.1.248", false},
		{"v2.1.300-beta.1", "2.1.248", true},
		{"2.1.284 (Claude Code)", "2.1.248", true},
		{"garbage", "2.0.0", false},
		{"", "0.0.0", false},
		{"2.1", "2.0.0", false},
	}
	for _, tt := range tests {
		if got := versionAtLeast(tt.version, tt.minimum); got != tt.want {
			t.Errorf("versionAtLeast(%q, %q) = %v, want %v", tt.version, tt.minimum, got, tt.want)
		}
	}
}

func TestTransportCheckClaudeVersion(t *testing.T) {
	const cliPath = "/usr/bin/claude"
	newTransport := func(verbatim bool) *SubprocessTransport {
		return &SubprocessTransport{
			options:       ClaudeAgentOptions{CLIPath: cliPath, VerbatimPrompts: verbatim},
			maxBufferSize: defaultMaxBufferSize,
			cliPath:       cliPath,
		}
	}
	initFrame := func(version any) json.RawMessage {
		m := map[string]any{"type": "system", "subtype": "init"}
		if version != nil {
			m["claude_code_version"] = version
		}
		data, _ := json.Marshal(m)
		return data
	}
	checked := func(tr *SubprocessTransport) bool {
		return tr.versionChecked.Load()
	}

	t.Run("too old to report warns once", func(t *testing.T) {
		tsyncUnsetenv(t, "CLAUDE_AGENT_SDK_SKIP_VERSION_CHECK")
		logs := tsyncCaptureLogs(t)
		tr := newTransport(false)
		tr.checkClaudeVersion(initFrame(nil))
		tr.checkClaudeVersion(initFrame(nil)) // the CLI sends an init per turn
		if n := logs.warnings(); n != 1 {
			t.Errorf("got %d warnings, want 1: %s", n, logs)
		}
		if out := logs.String(); !strings.Contains(out, cliPath) || !strings.Contains(out, minimumClaudeCodeVersion) {
			t.Errorf("warning should name the CLI path and minimum version: %s", out)
		}
		if !checked(tr) {
			t.Error("versionChecked should be set after an init message")
		}
	})
	for _, version := range []any{"2.0.20", "99.99.99", "2.0.0"} {
		t.Run(fmt.Sprintf("supported %v", version), func(t *testing.T) {
			tsyncUnsetenv(t, "CLAUDE_AGENT_SDK_SKIP_VERSION_CHECK")
			logs := tsyncCaptureLogs(t)
			tr := newTransport(false)
			tr.checkClaudeVersion(initFrame(version))
			if n := logs.warnings(); n != 0 {
				t.Errorf("unexpected warning: %s", logs)
			}
			if !checked(tr) {
				t.Error("versionChecked should be set")
			}
		})
	}
	for _, version := range []any{"1.9.9", 2.1, ""} {
		t.Run(fmt.Sprintf("old or unreadable %v", version), func(t *testing.T) {
			tsyncUnsetenv(t, "CLAUDE_AGENT_SDK_SKIP_VERSION_CHECK")
			logs := tsyncCaptureLogs(t)
			tr := newTransport(false)
			tr.checkClaudeVersion(initFrame(version))
			if n := logs.warnings(); n != 1 {
				t.Errorf("got %d warnings, want 1: %s", n, logs)
			}
		})
	}
	t.Run("skip env", func(t *testing.T) {
		// The skip switch is read when the transport is constructed.
		t.Setenv("CLAUDE_AGENT_SDK_SKIP_VERSION_CHECK", "1")
		logs := tsyncCaptureLogs(t)
		tr := NewSubprocessTransport("", ClaudeAgentOptions{CLIPath: cliPath, VerbatimPrompts: true})
		tr.cliPath = cliPath
		tr.checkClaudeVersion(initFrame(nil))
		tr.checkClaudeVersion(initFrame("1.0.0"))
		if n := logs.warnings(); n != 0 {
			t.Errorf("unexpected warning: %s", logs)
		}
	})
	t.Run("constructor without skip env", func(t *testing.T) {
		tsyncUnsetenv(t, "CLAUDE_AGENT_SDK_SKIP_VERSION_CHECK")
		logs := tsyncCaptureLogs(t)
		tr := NewSubprocessTransport("", ClaudeAgentOptions{CLIPath: cliPath})
		tr.cliPath = cliPath
		if checked(tr) {
			t.Fatal("versionChecked should start false")
		}
		tr.checkClaudeVersion(initFrame("1.0.0"))
		if !checked(tr) || logs.warnings() != 1 || !strings.Contains(logs.String(), "1.0.0 is unsupported") {
			t.Errorf("versionChecked=%v logs=%s", checked(tr), logs)
		}
	})
	t.Run("non-init messages are ignored", func(t *testing.T) {
		tsyncUnsetenv(t, "CLAUDE_AGENT_SDK_SKIP_VERSION_CHECK")
		logs := tsyncCaptureLogs(t)
		tr := newTransport(false)
		for _, raw := range []string{
			`{"type":"assistant","message":{"content":[]}}`,
			`{"type":"system","subtype":"task_started"}`,
			`not json`,
			``,
			`[1,2]`,
		} {
			tr.checkClaudeVersion(json.RawMessage(raw))
		}
		if checked(tr) || logs.warnings() != 0 {
			t.Errorf("versionChecked=%v, logs=%s", checked(tr), logs)
		}
	})
	for _, version := range []string{"2.1.247", "2.0.5"} {
		t.Run("verbatim warns "+version, func(t *testing.T) {
			tsyncUnsetenv(t, "CLAUDE_AGENT_SDK_SKIP_VERSION_CHECK")
			logs := tsyncCaptureLogs(t)
			newTransport(true).checkClaudeVersion(initFrame(version))
			out := logs.String()
			if logs.warnings() != 1 || !strings.Contains(out, "VerbatimPrompts") || !strings.Contains(out, verbatimPromptsMinimumVersion) {
				t.Errorf("want one VerbatimPrompts warning naming %s, got: %s", verbatimPromptsMinimumVersion, out)
			}
		})
	}
	for _, version := range []string{"2.1.248", "2.1.273", "3.0.0"} {
		t.Run("verbatim supported "+version, func(t *testing.T) {
			tsyncUnsetenv(t, "CLAUDE_AGENT_SDK_SKIP_VERSION_CHECK")
			logs := tsyncCaptureLogs(t)
			newTransport(true).checkClaudeVersion(initFrame(version))
			if logs.warnings() != 0 {
				t.Errorf("unexpected warning: %s", logs)
			}
		})
	}
	t.Run("verbatim off", func(t *testing.T) {
		tsyncUnsetenv(t, "CLAUDE_AGENT_SDK_SKIP_VERSION_CHECK")
		logs := tsyncCaptureLogs(t)
		newTransport(false).checkClaudeVersion(initFrame("2.1.100"))
		if logs.warnings() != 0 {
			t.Errorf("unexpected warning: %s", logs)
		}
	})
}

// ---------------------------------------------------------------------------
// stderr handling (handleStderr, driven directly)
// ---------------------------------------------------------------------------

// tsyncChunkReader returns one chunk per Read call, like a pipe delivering
// separate writes.
type tsyncChunkReader struct{ chunks []string }

func (r *tsyncChunkReader) Read(p []byte) (int, error) {
	if len(r.chunks) == 0 {
		return 0, io.EOF
	}
	n := copy(p, r.chunks[0])
	if n < len(r.chunks[0]) {
		r.chunks[0] = r.chunks[0][n:]
	} else {
		r.chunks = r.chunks[1:]
	}
	return n, nil
}

func tsyncRunStderr(t *testing.T, maxBuffer int, chunks []string, cb func(string)) {
	t.Helper()
	tr := &SubprocessTransport{options: ClaudeAgentOptions{StderrCallback: cb}, maxBufferSize: maxBuffer}
	done := make(chan struct{})
	go tr.handleStderr(&tsyncChunkReader{chunks: chunks}, done)
	select {
	case <-done:
	case <-time.After(5 * time.Second):
		t.Fatal("handleStderr did not return at EOF")
	}
}

func TestTransportStderrCallbackPanicDoesNotStopLines(t *testing.T) {
	var received []string
	tsyncRunStderr(t, defaultMaxBufferSize, []string{"line 1\nline 2\n", "\n   \n", "line 3"}, func(s string) {
		received = append(received, s)
		if len(received) == 1 {
			panic("simulated handler failure")
		}
	})
	if want := []string{"line 1", "line 2", "line 3"}; !slices.Equal(received, want) {
		t.Errorf("received %q, want %q", received, want)
	}
}

func TestTransportStderrLineSplitAcrossChunks(t *testing.T) {
	var received []string
	tsyncRunStderr(t, defaultMaxBufferSize, []string{"a warning that got ", "split across two reads\nnext line\r\n"}, func(s string) {
		received = append(received, s)
	})
	if want := []string{"a warning that got split across two reads", "next line"}; !slices.Equal(received, want) {
		t.Errorf("received %q, want %q", received, want)
	}
}

func TestTransportStderrLongLineFlushedAtBufferLimit(t *testing.T) {
	// Python: test_stderr_line_without_newline_is_flushed_at_buffer_limit.
	// 15 chars with no newline pass the 10-char limit and are flushed, then
	// "bbb" arrives as its own line.
	var received []string
	tsyncRunStderr(t, 10, []string{"aaaaa", "aaaaa", "aaaaa", "bbb\n"}, func(s string) {
		received = append(received, s)
	})
	if want := []string{strings.Repeat("a", 15), "bbb"}; !slices.Equal(received, want) {
		t.Errorf("received %q, want %q (partial line flushed once past MaxBufferSize)", received, want)
	}
}

func TestTransportStderrPendingLineFlushedOnClose(t *testing.T) {
	// The read end closing (as Close does) delivers a pending partial line.
	pr, pw := io.Pipe()
	got := make(chan string, 4)
	tr := &SubprocessTransport{options: ClaudeAgentOptions{StderrCallback: func(s string) { got <- s }}, maxBufferSize: defaultMaxBufferSize}
	done := make(chan struct{})
	go tr.handleStderr(pr, done)
	if _, err := pw.Write([]byte("Error: model overloaded")); err != nil {
		t.Fatal(err)
	}
	pr.Close()
	select {
	case <-done:
	case <-time.After(5 * time.Second):
		t.Fatal("handleStderr did not return after its reader closed")
	}
	close(got)
	var received []string
	for s := range got {
		received = append(received, s)
	}
	if want := []string{"Error: model overloaded"}; !slices.Equal(received, want) {
		t.Errorf("received %q, want %q", received, want)
	}
}

// ---------------------------------------------------------------------------
// End-to-end with a fake CLI script
// ---------------------------------------------------------------------------

// tsyncScriptCLI writes an executable shell script that ignores its
// arguments, writes stdout and stderr verbatim and exits with exitCode.
func tsyncScriptCLI(t *testing.T, stdout, stderr string, exitCode int) string {
	t.Helper()
	if runtime.GOOS == "windows" {
		t.Skip("fake CLI scripts need a POSIX shell")
	}
	dir := t.TempDir()
	outPath := filepath.Join(dir, "stdout.txt")
	errPath := filepath.Join(dir, "stderr.txt")
	if err := os.WriteFile(outPath, []byte(stdout), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(errPath, []byte(stderr), 0o600); err != nil {
		t.Fatal(err)
	}
	return tsyncWriteScript(t, dir, fmt.Sprintf("cat '%s'\ncat '%s' >&2\nexit %d\n", outPath, errPath, exitCode))
}

func tsyncWriteScript(t *testing.T, dir, body string) string {
	t.Helper()
	if runtime.GOOS == "windows" {
		t.Skip("fake CLI scripts need a POSIX shell")
	}
	path := filepath.Join(dir, "claude")
	if err := os.WriteFile(path, []byte("#!/bin/sh\n"+body), 0o755); err != nil {
		t.Fatal(err)
	}
	return path
}

// tsyncConnect connects tr, retrying the rare ETXTBSY a concurrent fork can
// cause right after the script was written.
func tsyncConnect(t *testing.T, tr *SubprocessTransport) {
	t.Helper()
	var err error
	for range 5 {
		if err = tr.Connect(context.Background()); err == nil || !strings.Contains(err.Error(), "text file busy") {
			break
		}
		time.Sleep(50 * time.Millisecond)
	}
	if err != nil {
		t.Fatalf("Connect: %v", err)
	}
	t.Cleanup(func() { tr.Close() })
}

// tsyncRead waits for the first error (or the error channel closing) and
// only then drains the messages, so every message counted was queued before
// the error was reported.
func tsyncRead(t *testing.T, tr *SubprocessTransport) ([]json.RawMessage, error) {
	t.Helper()
	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
	defer cancel()
	msgs, errs := tr.ReadMessages(ctx)
	var err error
	select {
	case err = <-errs:
	case <-ctx.Done():
		t.Fatal("timed out waiting for ReadMessages to finish")
	}
	var out []json.RawMessage
	for m := range msgs {
		out = append(out, m)
	}
	if ctx.Err() != nil {
		t.Fatal("timed out draining messages")
	}
	return out, err
}

func tsyncTypes(t *testing.T, msgs []json.RawMessage) []string {
	t.Helper()
	var types []string
	for _, m := range msgs {
		var env struct {
			Type string `json:"type"`
		}
		if err := json.Unmarshal(m, &env); err != nil {
			t.Fatalf("delivered message is not JSON: %q", m)
		}
		types = append(types, env.Type)
	}
	return types
}

const tsyncInitLine = `{"type":"system","subtype":"init","session_id":"s","claude_code_version":"2.1.300"}`

func TestTransportReadMessagesSkipsNoiseAndReportsExitCode(t *testing.T) {
	tsyncUnsetenv(t, "CLAUDE_AGENT_SDK_SKIP_VERSION_CHECK")
	stdout := "[SandboxDebug] x\n\n" + tsyncInitLine + "\n   \nWARNING: something\n" +
		`{"type":"assistant","message":{"content":[{"type":"text","text":"hi"}],"model":"m"}}` + "\n\n" +
		`{"type":"result","subtype":"error_during_execution","is_error":true,"session_id":"s"}` + "\n" +
		"plain text trailer\n"
	tr := NewSubprocessTransport("", ClaudeAgentOptions{CLIPath: tsyncScriptCLI(t, stdout, "", 3)})
	tsyncConnect(t, tr)

	msgs, err := tsyncRead(t, tr)
	if got := tsyncTypes(t, msgs); !slices.Equal(got, []string{"system", "assistant", "result"}) {
		t.Errorf("message types = %q", got)
	}
	var pe *ProcessError
	if !errors.As(err, &pe) {
		t.Fatalf("error = %T (%v), want *ProcessError", err, err)
	}
	if pe.ExitCode != 3 || !strings.Contains(pe.Error(), "exit code: 3") {
		t.Errorf("ProcessError = %v (exit %d)", pe, pe.ExitCode)
	}
	if !tr.versionChecked.Load() {
		t.Error("versionChecked should be set after the init message")
	}
	if args := tr.CommandArgs(); len(args) == 0 || args[0] != tr.options.CLIPath {
		t.Errorf("CommandArgs = %q", args)
	}
}

func TestTransportReadMessagesExitZero(t *testing.T) {
	stdout := tsyncInitLine + "\n" + `{"type":"result","subtype":"success","session_id":"s"}` + "\n"
	tr := NewSubprocessTransport("", ClaudeAgentOptions{CLIPath: tsyncScriptCLI(t, stdout, "", 0)})
	tsyncConnect(t, tr)
	msgs, err := tsyncRead(t, tr)
	if err != nil {
		t.Errorf("unexpected error: %v", err)
	}
	if got := tsyncTypes(t, msgs); !slices.Equal(got, []string{"system", "result"}) {
		t.Errorf("message types = %q", got)
	}
}

func TestTransportReadMessagesInvalidJSONLine(t *testing.T) {
	stdout := tsyncInitLine + "\n" + `{"type":"assistant","broken` + "\n" + `{"type":"result","subtype":"success","session_id":"s"}` + "\n"
	tr := NewSubprocessTransport("", ClaudeAgentOptions{CLIPath: tsyncScriptCLI(t, stdout, "", 0)})
	tsyncConnect(t, tr)
	msgs, err := tsyncRead(t, tr)
	var jde *JSONDecodeError
	if !errors.As(err, &jde) {
		t.Fatalf("error = %T (%v), want *JSONDecodeError", err, err)
	}
	if !strings.Contains(jde.RawData, `"broken`) {
		t.Errorf("RawData = %q", jde.RawData)
	}
	if got := tsyncTypes(t, msgs); !slices.Equal(got, []string{"system"}) {
		t.Errorf("message types = %q, want only the messages before the corrupt line", got)
	}
}

func TestTransportReadMessagesLineExceedsMaxBufferSize(t *testing.T) {
	tests := map[string]string{
		"complete line":   `{"type":"x","data":"` + strings.Repeat("y", 2000) + `"}` + "\n",
		"incomplete tail": `{"data": "` + strings.Repeat("x", 2000),
	}
	for name, big := range tests {
		t.Run(name, func(t *testing.T) {
			stdout := tsyncInitLine + "\n" + big
			tr := NewSubprocessTransport("", ClaudeAgentOptions{
				CLIPath:       tsyncScriptCLI(t, stdout, "", 0),
				MaxBufferSize: tsyncPtr(1024),
			})
			tsyncConnect(t, tr)
			msgs, err := tsyncRead(t, tr)
			var jde *JSONDecodeError
			if !errors.As(err, &jde) {
				t.Fatalf("error = %T (%v), want *JSONDecodeError", err, err)
			}
			if !strings.Contains(err.Error(), "maximum buffer size of 1024 bytes") {
				t.Errorf("error = %q", err)
			}
			if got := tsyncTypes(t, msgs); !slices.Equal(got, []string{"system"}) {
				t.Errorf("message types = %q", got)
			}
		})
	}
}

func TestTransportReadMessagesLongLineIntact(t *testing.T) {
	// > 64 KiB (the reader's chunk size) but < the 1 MiB default limit, with
	// whitespace runs (ASCII and Unicode) spanning every chunk boundary.
	content := "S" + strings.Repeat(" ", 200_000) + "\u00a0\u2009\u3000" + strings.Repeat("x", 100_000) + "   E"
	line, err := json.Marshal(map[string]any{"type": "assistant", "data": content})
	if err != nil {
		t.Fatal(err)
	}
	stdout := string(line) + "\n" + `{"type":"result","subtype":"success","session_id":"s"}`
	tr := NewSubprocessTransport("", ClaudeAgentOptions{CLIPath: tsyncScriptCLI(t, stdout, "", 0)})
	tsyncConnect(t, tr)
	msgs, rerr := tsyncRead(t, tr)
	if rerr != nil {
		t.Fatalf("unexpected error: %v", rerr)
	}
	if len(msgs) != 2 {
		t.Fatalf("got %d messages, want 2 (final message without trailing newline must be delivered)", len(msgs))
	}
	var got struct {
		Data string `json:"data"`
	}
	if err := json.Unmarshal(msgs[0], &got); err != nil {
		t.Fatal(err)
	}
	if got.Data != content {
		t.Errorf("long line corrupted: got %d bytes, want %d", len(got.Data), len(content))
	}
}

func TestTransportReadMessagesTruncatedTailDropped(t *testing.T) {
	stdout := `{"type":"result","subtype":"success","session_id":"s"}` + "\n" + `{"type":"assist`
	tr := NewSubprocessTransport("", ClaudeAgentOptions{CLIPath: tsyncScriptCLI(t, stdout, "", 0)})
	tsyncConnect(t, tr)
	msgs, err := tsyncRead(t, tr)
	if err != nil {
		t.Errorf("a truncated final line should be dropped quietly, got %v", err)
	}
	if got := tsyncTypes(t, msgs); !slices.Equal(got, []string{"result"}) {
		t.Errorf("message types = %q", got)
	}
}

func TestTransportReadMessagesStderrCallback(t *testing.T) {
	var mu sync.Mutex
	var received []string
	cb := func(s string) {
		mu.Lock()
		received = append(received, s)
		n := len(received)
		mu.Unlock()
		if n == 1 {
			panic("simulated handler failure")
		}
	}
	stdout := `{"type":"result","subtype":"success","session_id":"s"}` + "\n"
	stderr := "line 1\nline 2\n\nline 3 (no newline)"
	tr := NewSubprocessTransport("", ClaudeAgentOptions{CLIPath: tsyncScriptCLI(t, stdout, stderr, 0), StderrCallback: cb})
	tsyncConnect(t, tr)
	msgs, err := tsyncRead(t, tr)
	if err != nil || len(msgs) != 1 {
		t.Errorf("msgs=%d err=%v", len(msgs), err)
	}
	if err := tr.Close(); err != nil {
		t.Errorf("Close: %v", err)
	}
	mu.Lock()
	defer mu.Unlock()
	if want := []string{"line 1", "line 2", "line 3 (no newline)"}; !slices.Equal(received, want) {
		t.Errorf("stderr lines = %q, want %q", received, want)
	}
}

func TestTransportConnectErrors(t *testing.T) {
	t.Run("missing CLI", func(t *testing.T) {
		tr := NewSubprocessTransport("", ClaudeAgentOptions{CLIPath: filepath.Join(t.TempDir(), "no-such-claude")})
		err := tr.Connect(context.Background())
		var nf *CLINotFoundError
		if !errors.As(err, &nf) {
			t.Errorf("error = %T (%v), want *CLINotFoundError", err, err)
		}
	})
	t.Run("nonexistent cwd", func(t *testing.T) {
		cli := tsyncScriptCLI(t, "", "", 0)
		tr := NewSubprocessTransport("", ClaudeAgentOptions{CLIPath: cli, Cwd: filepath.Join(t.TempDir(), "missing")})
		err := tr.Connect(context.Background())
		var ce *CLIConnectionError
		if !errors.As(err, &ce) || !strings.Contains(err.Error(), "working directory does not exist") {
			t.Errorf("error = %T (%v)", err, err)
		}
	})
	t.Run("already connected", func(t *testing.T) {
		tr := NewSubprocessTransport("", ClaudeAgentOptions{CLIPath: tsyncScriptCLI(t, "", "", 0)})
		tsyncConnect(t, tr)
		if err := tr.Connect(context.Background()); !errors.Is(err, ErrAlreadyConnected) {
			t.Errorf("second Connect = %v, want ErrAlreadyConnected", err)
		}
	})
}

// tsyncFirstMessage starts ReadMessages and waits for the first message, so
// the reader is known to be running before the test closes the transport.
func tsyncFirstMessage(t *testing.T, tr *SubprocessTransport) (<-chan json.RawMessage, <-chan error) {
	t.Helper()
	msgs, errs := tr.ReadMessages(context.Background())
	select {
	case m, ok := <-msgs:
		if !ok {
			t.Fatalf("message channel closed early: %v", <-errs)
		}
		if !strings.Contains(string(m), `"init"`) {
			t.Fatalf("first message = %s", m)
		}
	case <-time.After(10 * time.Second):
		t.Fatal("no first message")
	}
	return msgs, errs
}

// tsyncDrain waits for both channels to close and returns the error, if any.
func tsyncDrain(t *testing.T, msgs <-chan json.RawMessage, errs <-chan error) error {
	t.Helper()
	drained := make(chan error, 1)
	go func() {
		for range msgs {
		}
		drained <- <-errs
	}()
	select {
	case err := <-drained:
		return err
	case <-time.After(5 * time.Second):
		t.Fatal("ReadMessages channels did not close after Close")
		return nil
	}
}

func TestTransportCloseExitsOnStdinEOF(t *testing.T) {
	// A CLI that exits when stdin closes is not made to wait for the grace
	// period.
	tr := NewSubprocessTransport("", ClaudeAgentOptions{
		CLIPath: tsyncWriteScript(t, t.TempDir(), "echo '"+tsyncInitLine+"'\ncat >/dev/null\n"),
	})
	tsyncConnect(t, tr)
	msgs, errs := tsyncFirstMessage(t, tr)
	start := time.Now()
	if err := tr.Close(); err != nil {
		t.Errorf("Close: %v", err)
	}
	if elapsed := time.Since(start); elapsed > 3*time.Second {
		t.Errorf("Close took %v for a CLI that exits on stdin EOF", elapsed)
	}
	if err := tsyncDrain(t, msgs, errs); err != nil {
		t.Errorf("Close must not surface an error, got %v", err)
	}
	if err := tr.Close(); err != nil {
		t.Errorf("second Close: %v", err)
	}
	if tr.IsReady() {
		t.Error("IsReady after Close")
	}
}

func TestTransportCloseTerminatesProcessIgnoringStdinEOF(t *testing.T) {
	t.Parallel()
	tr := NewSubprocessTransport("", ClaudeAgentOptions{
		CLIPath: tsyncWriteScript(t, t.TempDir(), "echo '"+tsyncInitLine+"'\nsleep 30\n"),
	})
	tsyncConnect(t, tr)
	msgs, errs := tsyncFirstMessage(t, tr)

	start := time.Now()
	closed := make(chan error, 1)
	go func() { closed <- tr.Close() }()
	select {
	case err := <-closed:
		if err != nil {
			t.Errorf("Close: %v", err)
		}
	case <-time.After(12 * time.Second):
		t.Fatal("Close did not return")
	}
	elapsed := time.Since(start)
	if elapsed < gracefulExitTimeout-500*time.Millisecond || elapsed > gracefulExitTimeout+2*time.Second {
		t.Errorf("Close took %v, want about the %v grace period", elapsed, gracefulExitTimeout)
	}
	if err := tsyncDrain(t, msgs, errs); err != nil {
		t.Errorf("a process terminated by Close must not be reported as an error, got %v", err)
	}
	if tr.cmd.ProcessState == nil {
		t.Error("process was not reaped")
	}
}

// TestTransportReadMessagesThenCloseReportsNoError: Close right after
// ReadMessages (before its goroutine has looked at stdout) is still a
// caller-initiated close and must not surface an error.
func TestTransportReadMessagesThenCloseReportsNoError(t *testing.T) {
	cli := tsyncWriteScript(t, t.TempDir(), "cat >/dev/null\n")
	spurious := 0
	var last error
	const runs = 10
	for range runs {
		tr := NewSubprocessTransport("", ClaudeAgentOptions{CLIPath: cli})
		tsyncConnect(t, tr)
		msgs, errs := tr.ReadMessages(context.Background())
		if err := tr.Close(); err != nil {
			t.Fatalf("Close: %v", err)
		}
		if err := tsyncDrain(t, msgs, errs); err != nil {
			spurious++
			last = err
		}
	}
	if spurious > 0 {
		t.Errorf("%d/%d runs reported an error after a caller-initiated Close, e.g. %T: %v", spurious, runs, last, last)
	}
}
