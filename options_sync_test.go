package claudeagent

// Tests for options.go ported from the Python SDK
// (tests/test_option_warnings.py, tests/test_types.py, and the
// run-end-ceiling cases of tests/test_query.py).

import (
	"errors"
	"slices"
	"strings"
	"testing"
	"time"
)

func tsyncAllowAll(string, map[string]any, ToolPermissionContext) (PermissionResult, error) {
	return PermissionResultAllow{Behavior: PermissionBehaviorAllow}, nil
}

func TestOptionsWholeToolAllowed(t *testing.T) {
	tests := []struct {
		entry string
		want  string
	}{
		// No specifier: a plain tool-wide allow.
		{"Read", "Read"},
		{"mcp__server__tool", "mcp__server__tool"},
		// Empty / lone-wildcard specifiers collapse to a tool-wide allow.
		{"Read(*)", "Read"},
		{"Read()", "Read"},
		{"mcp__server__tool(*)", "mcp__server__tool"},
		// A real specifier only allows matching invocations.
		{"Bash(ls:*)", ""},
		{"Bash(git log:*)", ""},
		{"Bash(*.py)", ""},
		// Blank entries match no tool.
		{"", ""},
		{"   ", ""},
		// Malformed entries match nothing.
		{"Bash(ls:*", ""},
		{"Bash(ls)x", ""},
		{"(foo)", ""},
		{"(*)", ""},
		{"Read(*x", ""},
	}
	for _, tt := range tests {
		if got := wholeToolAllowed(tt.entry); got != tt.want {
			t.Errorf("wholeToolAllowed(%q) = %q, want %q", tt.entry, got, tt.want)
		}
	}
}

func TestOptionsCanUseToolShadowedWarning(t *testing.T) {
	tests := []struct {
		name     string
		mode     PermissionMode
		allowed  []string
		contains []string
		excludes []string
		empty    bool
	}{
		{name: "bypass", mode: PermissionModeBypassPermissions, contains: []string{"bypassPermissions", "PreToolUse"}},
		{
			name: "bare entries", allowed: []string{"Read", "mcp__server__tool", "Bash(ls:*)"},
			contains: []string{"Read, mcp__server__tool", "PreToolUse", "settings files"}, excludes: []string{"Bash(ls:*)"},
		},
		{
			name: "bypass takes precedence", mode: PermissionModeBypassPermissions, allowed: []string{"Read", "Write"},
			contains: []string{"bypassPermissions"}, excludes: []string{"Read", "Write"},
		},
		{name: "preserves order", allowed: []string{"Write", "Read"}, contains: []string{"Write, Read"}},
		{name: "accept edits alone", mode: PermissionModeAcceptEdits, empty: true},
		{name: "accept edits with bare entry", mode: PermissionModeAcceptEdits, allowed: []string{"Read"}, contains: []string{"Read"}, excludes: []string{"bypassPermissions"}},
		{name: "wildcard and empty specifiers", allowed: []string{"Read(*)", "Write()"}, contains: []string{"invoked for: Read, Write."}},
		{name: "blank entries skipped", allowed: []string{"   ", "Read"}, contains: []string{"invoked for: Read."}},
		{name: "same tool reported once", allowed: []string{"Read", "Read()", "Read(*)"}, contains: []string{"invoked for: Read."}},
		{name: "dedupe keeps first-seen order", allowed: []string{"Write", "Read", "Write()"}, contains: []string{"invoked for: Write, Read."}},
		{name: "specifiers only", allowed: []string{"Bash(ls:*)", "Bash(git log:*)", "mcp__server__tool(param:value)", ""}, empty: true},
		{name: "nothing", empty: true},
		{name: "default mode explicit", mode: PermissionModeDefault, allowed: []string{"Bash(ls:*)"}, empty: true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			msg := canUseToolShadowedWarning(tt.mode, tt.allowed)
			if tt.empty {
				if msg != "" {
					t.Errorf("warning = %q, want none", msg)
				}
				return
			}
			if msg == "" {
				t.Fatal("expected a warning")
			}
			for _, s := range tt.contains {
				if !strings.Contains(msg, s) {
					t.Errorf("warning %q should contain %q", msg, s)
				}
			}
			for _, s := range tt.excludes {
				if strings.Contains(msg, s) {
					t.Errorf("warning %q should not contain %q", msg, s)
				}
			}
		})
	}
}

func TestOptionsConfigureCanUseTool(t *testing.T) {
	t.Run("no callback leaves options unchanged", func(t *testing.T) {
		in := ClaudeAgentOptions{AllowedTools: []string{"Read"}, PermissionPromptToolName: "mcp__x__prompt"}
		out, err := configureCanUseTool(in)
		if err != nil {
			t.Fatal(err)
		}
		if out.PermissionPromptToolName != "mcp__x__prompt" || !slices.Equal(out.AllowedTools, in.AllowedTools) {
			t.Errorf("options changed: %+v", out)
		}
	})
	t.Run("rejects PermissionPromptToolName", func(t *testing.T) {
		_, err := configureCanUseTool(ClaudeAgentOptions{CanUseTool: tsyncAllowAll, PermissionPromptToolName: "mcp__x__prompt"})
		var ce *CLIConnectionError
		if !errors.As(err, &ce) || !strings.Contains(err.Error(), "PermissionPromptToolName") {
			t.Errorf("error = %T (%v), want *CLIConnectionError", err, err)
		}
	})
	t.Run("routes prompts over stdio", func(t *testing.T) {
		tsyncCaptureLogs(t) // SkillsAll logs a shadowing warning
		t.Cleanup(warnedOnce.Clear)
		allowed := make([]string, 1, 8)
		allowed[0] = "Bash(ls:*)"
		in := ClaudeAgentOptions{CanUseTool: tsyncAllowAll, AllowedTools: allowed, Skills: SkillsAll}
		out, err := configureCanUseTool(in)
		if err != nil {
			t.Fatal(err)
		}
		if out.PermissionPromptToolName != "stdio" {
			t.Errorf("PermissionPromptToolName = %q, want stdio", out.PermissionPromptToolName)
		}
		if in.PermissionPromptToolName != "" {
			t.Error("the caller's options were modified")
		}
		if !slices.Equal(out.AllowedTools, []string{"Bash(ls:*)"}) || allowed[:cap(allowed)][1] != "" {
			t.Errorf("AllowedTools must not gain the injected Skill entry: %q / backing %q", out.AllowedTools, allowed[:2])
		}
	})
}

func TestOptionsConfigureCanUseToolWarnings(t *testing.T) {
	tests := []struct {
		name    string
		opts    ClaudeAgentOptions
		want    string // "" means no warning
		exclude string
	}{
		{"skills all shadows Skill", ClaudeAgentOptions{Skills: SkillsAll}, "invoked for: Skill.", ""},
		{"skills all with explicit Skill", ClaudeAgentOptions{Skills: SkillsAll, AllowedTools: []string{"Skill"}}, "invoked for: Skill.", "Skill, Skill"},
		{"skills all with Skill(*)", ClaudeAgentOptions{Skills: SkillsAll, AllowedTools: []string{"Skill(*)"}}, "invoked for: Skill.", "Skill, Skill"},
		{"skills all after other tools", ClaudeAgentOptions{Skills: SkillsAll, AllowedTools: []string{"Read"}}, "invoked for: Read, Skill.", ""},
		{"named skills do not shadow", ClaudeAgentOptions{Skills: []string{"reviewer"}}, "", ""},
		{"specifier entries do not shadow", ClaudeAgentOptions{PermissionMode: PermissionModeAcceptEdits, AllowedTools: []string{"Bash(ls:*)"}}, "", ""},
		{"bypass", ClaudeAgentOptions{PermissionMode: PermissionModeBypassPermissions}, "bypassPermissions", ""},
		{"wildcard specifier", ClaudeAgentOptions{AllowedTools: []string{"Read(*)"}}, "invoked for: Read.", ""},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			warnedOnce.Clear()
			t.Cleanup(warnedOnce.Clear)
			logs := tsyncCaptureLogs(t)
			opts := tt.opts
			opts.CanUseTool = tsyncAllowAll
			if _, err := configureCanUseTool(opts); err != nil {
				t.Fatal(err)
			}
			out := logs.String()
			if tt.want == "" {
				if logs.warnings() != 0 {
					t.Errorf("unexpected warning: %s", out)
				}
				return
			}
			if logs.warnings() != 1 || !strings.Contains(out, tt.want) {
				t.Errorf("want one warning containing %q, got: %s", tt.want, out)
			}
			if tt.exclude != "" && strings.Contains(out, tt.exclude) {
				t.Errorf("warning should not contain %q: %s", tt.exclude, out)
			}
		})
	}

	t.Run("same warning logged once per process", func(t *testing.T) {
		warnedOnce.Clear()
		t.Cleanup(warnedOnce.Clear)
		logs := tsyncCaptureLogs(t)
		for _, allowed := range [][]string{{"Read"}, {"Read"}, {"Write"}} {
			if _, err := configureCanUseTool(ClaudeAgentOptions{CanUseTool: tsyncAllowAll, AllowedTools: allowed}); err != nil {
				t.Fatal(err)
			}
		}
		out := logs.String()
		if logs.warnings() != 2 || !strings.Contains(out, "invoked for: Read.") || !strings.Contains(out, "invoked for: Write.") {
			t.Errorf("want one warning each for Read and Write, got: %s", out)
		}
	})
}

func TestOptionsBuildQueryOptionsSystemPrompt(t *testing.T) {
	yes, no := true, false
	tests := []struct {
		name        string
		prompt      any
		wantExclude *bool
		wantSnap    *bool
	}{
		{"nil", nil, nil, nil},
		{"string", "hi", nil, nil},
		{"preset pointer exclude+snapshot", &SystemPromptPreset{Type: "preset", Preset: "claude_code", ExcludeDynamicSections: true, Snapshot: &no}, &yes, &no},
		{"preset value exclude", SystemPromptPreset{Type: "preset", Preset: "claude_code", ExcludeDynamicSections: true}, &yes, nil},
		{"preset value snapshot", SystemPromptPreset{Type: "preset", Preset: "claude_code", Snapshot: &yes}, nil, &yes},
		{"preset without exclude", &SystemPromptPreset{Type: "preset", Preset: "claude_code"}, nil, nil},
		{"not a preset type", &SystemPromptPreset{Type: "custom", ExcludeDynamicSections: true, Snapshot: &yes}, nil, nil},
		{"nil preset pointer", (*SystemPromptPreset)(nil), nil, nil},
		{"custom pointer snapshot", &SystemPromptCustom{Type: "custom", Prompt: "p", Snapshot: &no}, nil, &no},
		{"custom value snapshot", SystemPromptCustom{Type: "custom", Prompt: "p", Snapshot: &yes}, nil, &yes},
		{"custom without snapshot", &SystemPromptCustom{Type: "custom", Prompt: "p"}, nil, nil},
		{"nil custom pointer", (*SystemPromptCustom)(nil), nil, nil},
		{"file", &SystemPromptFile{Type: "file", Path: "/p"}, nil, nil},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			qo := buildQueryOptions(ClaudeAgentOptions{SystemPrompt: tt.prompt}, time.Second)
			if !tsyncBoolPtrEqual(qo.ExcludeDynamicSections, tt.wantExclude) {
				t.Errorf("ExcludeDynamicSections = %v, want %v", tsyncFmtBool(qo.ExcludeDynamicSections), tsyncFmtBool(tt.wantExclude))
			}
			if !tsyncBoolPtrEqual(qo.SystemPromptSnapshot, tt.wantSnap) {
				t.Errorf("SystemPromptSnapshot = %v, want %v", tsyncFmtBool(qo.SystemPromptSnapshot), tsyncFmtBool(tt.wantSnap))
			}
		})
	}
}

func tsyncBoolPtrEqual(a, b *bool) bool {
	if a == nil || b == nil {
		return a == nil && b == nil
	}
	return *a == *b
}

func tsyncFmtBool(b *bool) string {
	if b == nil {
		return "nil"
	}
	if *b {
		return "true"
	}
	return "false"
}

func TestOptionsBuildQueryOptionsSkills(t *testing.T) {
	tests := []struct {
		name   string
		skills any
		want   []string // nil: field omitted from initialize
	}{
		{"unset", nil, nil},
		{"all", SkillsAll, nil},
		{"list", []string{"pdf", "docx"}, []string{"pdf", "docx"}},
		{"empty list", []string{}, []string{}},
		{"typed nil list", []string(nil), []string{}},
		{"invalid type", "pdf", nil},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := buildQueryOptions(ClaudeAgentOptions{Skills: tt.skills}, time.Second).Skills
			if (got == nil) != (tt.want == nil) || !slices.Equal(got, tt.want) {
				t.Errorf("Skills = %#v, want %#v", got, tt.want)
			}
		})
	}
}

func TestOptionsBuildQueryOptionsPassThrough(t *testing.T) {
	hooks := map[HookEvent][]*HookMatcher{HookEventPreToolUse: {{Matcher: "Bash"}}}
	agents := map[string]*AgentDefinition{"a": {Description: "d", Prompt: "p"}}
	qo := buildQueryOptions(ClaudeAgentOptions{
		CanUseTool:          tsyncAllowAll,
		Hooks:               hooks,
		Agents:              agents,
		ForwardSubagentText: true,
		VerbatimPrompts:     true,
	}, 42*time.Second)
	if qo.CanUseTool == nil || len(qo.Hooks) != 1 || qo.Agents["a"] != agents["a"] {
		t.Errorf("callbacks/hooks/agents not passed: %+v", qo)
	}
	if qo.InitializeTimeout != 42*time.Second || !qo.ForwardSubagentText || !qo.VerbatimPrompts {
		t.Errorf("unexpected QueryOptions: %+v", qo)
	}
	if qo.SdkMcpServers == nil || len(qo.SdkMcpServers) != 0 {
		t.Errorf("SdkMcpServers = %#v, want an empty map", qo.SdkMcpServers)
	}
}

func TestOptionsBuildQueryOptionsRunEndCeiling(t *testing.T) {
	const key = "CLAUDE_CODE_PRINT_BG_WAIT_CEILING_MS"
	tests := []struct {
		name       string
		optionsEnv map[string]string
		ambient    *string
		want       time.Duration // < 0: no limit
	}{
		{"default", nil, nil, DefaultRunEndCeiling},
		{"zero means no limit", map[string]string{key: "0"}, nil, -1},
		{"whitespace", map[string]string{key: " 250 "}, nil, 250 * time.Millisecond},
		{"ambient", nil, tsyncPtr("1234"), 1234 * time.Millisecond},
		{"ambient zero", nil, tsyncPtr("0"), -1},
		{"options over ambient", map[string]string{key: "250"}, tsyncPtr("1234"), 250 * time.Millisecond},
		{"not a number", map[string]string{key: "soon"}, nil, DefaultRunEndCeiling},
		{"exponent", map[string]string{key: "1e6"}, nil, DefaultRunEndCeiling},
		{"negative", map[string]string{key: "-1"}, nil, DefaultRunEndCeiling},
		{"empty option wins", map[string]string{key: ""}, tsyncPtr("1234"), DefaultRunEndCeiling},
		{"capped", map[string]string{key: "99999999999999"}, nil, maxRunEndCeiling},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if tt.ambient != nil {
				t.Setenv(key, *tt.ambient)
			} else {
				tsyncUnsetenv(t, key)
			}
			got := buildQueryOptions(ClaudeAgentOptions{Env: tt.optionsEnv}, time.Second).RunEndCeiling
			switch {
			case tt.want < 0:
				if got >= 0 {
					t.Errorf("RunEndCeiling = %v, want negative (no limit)", got)
				}
			case got != tt.want:
				t.Errorf("RunEndCeiling = %v, want %v", got, tt.want)
			}
		})
	}
}
