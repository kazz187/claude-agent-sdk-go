package claudeagent

// Ported from claude-agent-sdk-python tests/test_transport_sandbox.py and
// tests/test_transport_settings_file.py.

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
)

func sbObj(t *testing.T, s string) map[string]any {
	t.Helper()
	obj, err := decodeJSONObject([]byte(s))
	if err != nil {
		t.Fatalf("%s: %v", s, err)
	}
	return obj
}

func TestSandboxMerge(t *testing.T) {
	tests := []struct{ name, inline, option, want string }{
		{"settings-only keys kept",
			`{"enabled":true,"excludedCommands":["docker"],"network":{"allowLocalBinding":true},"filesystem":{"allowWrite":["/o"]}}`,
			`{"network":{"allowedDomains":["e"]}}`,
			`{"enabled":true,"excludedCommands":["docker"],"network":{"allowLocalBinding":true,"allowedDomains":["e"]},"filesystem":{"allowWrite":["/o"]}}`},
		{"unsandboxed false kept", `{"allowUnsandboxedCommands":false}`, `{"enabled":true}`, `{"enabled":true,"allowUnsandboxedCommands":false}`},
		{"option replaces",
			`{"excludedCommands":["docker","git"],"network":{"allowedDomains":["a"]},"filesystem":{"allowWrite":["/a"],"allowRead":["/b"]},"ignoreViolations":{"*":["/x"],"npm":["/old"]}}`,
			`{"excludedCommands":["git"],"network":{"allowedDomains":["b"]},"filesystem":{"allowWrite":["/c"],"allowRead":[]},"ignoreViolations":{"npm":["/y"]}}`,
			`{"excludedCommands":["git"],"network":{"allowedDomains":["b"]},"filesystem":{"allowWrite":["/c"],"allowRead":[]},"ignoreViolations":{"*":["/x"],"npm":["/y"]}}`},
		{"restriction lists combined",
			`{"filesystem":{"denyRead":["~/.ssh","~/.aws"],"denyWrite":["/etc"]},"network":{"deniedDomains":["a","b"]},"credentials":{"files":[{"path":"p"}],"envVars":[{"name":"T"}]}}`,
			`{"filesystem":{"denyRead":["~/.aws","~/.gnupg"],"denyWrite":["/usr"]},"network":{"deniedDomains":["a","c"]},"credentials":{"files":[{"path":"p"}],"envVars":[{"name":"K"}]}}`,
			`{"filesystem":{"denyRead":["~/.ssh","~/.aws","~/.gnupg"],"denyWrite":["/etc","/usr"]},"network":{"deniedDomains":["a","b","c"]},"credentials":{"files":[{"path":"p"},{"path":"p"}],"envVars":[{"name":"T"},{"name":"K"}]}}`},
		{"awsPairs replaced", `{"credentials":{"awsPairs":[1]}}`, `{"credentials":{"awsPairs":[2]}}`, `{"credentials":{"awsPairs":[2]}}`},
		{"non-list replaced", `{"filesystem":{"denyRead":"~/.ssh"}}`, `{"filesystem":{"denyRead":["a"]}}`, `{"filesystem":{"denyRead":["a"]}}`},
		{"replaced whole",
			`{"ripgrep":{"command":"a","args":["x"]},"network":{"tlsTerminate":{"caCertPath":"/a","caKeyPath":"/k"}}}`,
			`{"ripgrep":{"command":"b"},"network":{"tlsTerminate":{"caCertPath":"/b"}}}`,
			`{"ripgrep":{"command":"b"},"network":{"tlsTerminate":{"caCertPath":"/b"}}}`},
		{"null base", `null`, `{"enabled":true}`, `{"enabled":true}`},
		{"list base", `["enabled"]`, `{"enabled":true}`, `{"enabled":true}`},

		{"disabled dropped/denyRead", `{"filesystem":{"disabled":true}}`, `{"filesystem":{"denyRead":["a"]}}`, `{"filesystem":{"denyRead":["a"]}}`},
		{"disabled dropped/empty", `{"filesystem":{"disabled":true}}`, `{"filesystem":{}}`, `{"filesystem":{}}`},
		{"disabled dropped/files", `{"filesystem":{"disabled":true}}`, `{"credentials":{"files":[1]}}`, `{"filesystem":{},"credentials":{"files":[1]}}`},
		{"disabled dropped/preset", `{"filesystem":{"disabled":true}}`, `{"credentials":{"preset":"standard"}}`, `{"filesystem":{},"credentials":{"preset":"standard"}}`},
		{"disabled kept/none", `{"filesystem":{"disabled":true}}`, `{"credentials":{"preset":"none","files":[]}}`, `{"filesystem":{"disabled":true},"credentials":{"preset":"none","files":[]}}`},
		{"disabled kept/enabled", `{"filesystem":{"disabled":true}}`, `{"enabled":true}`, `{"enabled":true,"filesystem":{"disabled":true}}`},
		{"option disabled wins", `{"filesystem":{"disabled":true}}`, `{"filesystem":{"disabled":false}}`, `{"filesystem":{"disabled":false}}`},
		{"disabled 1 kept", `{"filesystem":{"disabled":1}}`, `{"filesystem":{}}`, `{"filesystem":{"disabled":1}}`},

		{"ports dropped/allowed", `{"network":{"httpProxyPort":1,"socksProxyPort":2}}`, `{"network":{"allowedDomains":[]}}`, `{"network":{"allowedDomains":[]}}`},
		{"ports dropped/denied", `{"network":{"httpProxyPort":1,"socksProxyPort":2}}`, `{"network":{"deniedDomains":["d"],"socksProxyPort":3}}`, `{"network":{"deniedDomains":["d"],"socksProxyPort":3}}`},
		{"ports dropped/strict", `{"network":{"httpProxyPort":1}}`, `{"network":{"strictAllowlist":true}}`, `{"network":{"strictAllowlist":true}}`},
		{"ports kept", `{"network":{"httpProxyPort":1}}`, `{"network":{"deniedDomains":[],"allowLocalBinding":true}}`, `{"network":{"httpProxyPort":1,"deniedDomains":[],"allowLocalBinding":true}}`},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var base any
			if err := json.Unmarshal([]byte(tt.inline), &base); err != nil {
				t.Fatal(err)
			}
			got, _ := json.Marshal(mergeSandboxSettings(base, sbObj(t, tt.option), "/home/u"))
			tsyncJSONEqual(t, string(got), tt.want)
		})
	}
}

func TestSandboxAllowRead(t *testing.T) {
	tests := []struct {
		deny, allow string
		kept        bool
	}{
		{"~/p/x", "~/p/x", false}, {"~/p/x/", "/home/u/p/x/a", false}, {"~/p/x/**", "~/p/x/a/**", false},
		{"/p/x", "/p/y/../x/a", false}, {"/p/x", " /P/X/a", false}, {"/p/x", "../../p/x/a", false},
		{"/p/x", "./a", false}, {"/p/x", "//p/x/a", false}, {"/p/x", "/p/*", false}, {"/p/x", "/p/*/a", false},
		{"/p/x", "/p/x/*.md", false}, {"/", "/p", false},
		{"~/p/x", "~/p", true}, {"~/p/x", "~/p/**", true}, {"~/p/x", "~/p/x-old", true}, {"~/p/x", "~/q/*.md", true},
		{"~/p", "/home/other/p/a", true},
	}
	for _, tt := range tests {
		option := map[string]any{"filesystem": map[string]any{"denyRead": []any{tt.deny}}}
		base := map[string]any{"filesystem": map[string]any{"allowRead": []any{tt.allow}}}
		got := mergeSandboxSettings(base, option, "/home/u")["filesystem"].(map[string]any)["allowRead"].([]any)
		if (len(got) == 1) != tt.kept {
			t.Errorf("deny %q allow %q: kept = %v", tt.deny, tt.allow, got)
		}
	}
	// AllowRead set by the option is kept, and HOME comes from Env.
	cmd := tsyncBuild(t, ClaudeAgentOptions{
		Settings: `{"sandbox":{"filesystem":{"allowRead":["/h/p/b"]}}}`, Env: map[string]string{"HOME": "/h", "USERPROFILE": "/h"},
		Sandbox: &SandboxSettings{Filesystem: &SandboxFilesystemConfig{DenyRead: []string{"~/p"}}},
	})
	tsyncJSONEqual(t, tsyncTwoArgValue(t, cmd, "--settings"), `{"sandbox":{"filesystem":{"allowRead":[],"denyRead":["~/p"]}}}`)
}

// Explicit false values and empty lists must reach the CLI.
func TestSandboxExplicitFalseIsSent(t *testing.T) {
	cmd := tsyncBuild(t, ClaudeAgentOptions{Sandbox: &SandboxSettings{
		Enabled: true, AutoAllowBashIfSandboxed: tsyncPtr(false), AllowUnsandboxedCommands: tsyncPtr(false),
		Network: &SandboxNetworkConfig{AllowedDomains: []string{}},
	}})
	tsyncJSONEqual(t, tsyncTwoArgValue(t, cmd, "--settings"),
		`{"sandbox":{"enabled":true,"autoAllowBashIfSandboxed":false,"allowUnsandboxedCommands":false,"network":{"allowedDomains":[]}}}`)
}

// sbSent writes content to app.json in dir and returns the --settings value.
func sbSent(t *testing.T, dir, content string, opts ClaudeAgentOptions) map[string]any {
	t.Helper()
	if err := os.WriteFile(filepath.Join(dir, "app.json"), []byte(content), 0o600); err != nil {
		t.Fatal(err)
	}
	opts.Cwd = dir
	if opts.Settings == "" && opts.ExtraArgs["settings"] == nil {
		opts.Settings = "app.json"
	}
	if opts.Sandbox == nil {
		opts.Sandbox = &SandboxSettings{}
	}
	cmd := tsyncBuild(t, opts)
	return sbObj(t, tsyncTwoArgValue(t, cmd, "--settings"))
}

func sbDir(t *testing.T) string {
	t.Helper()
	dir, err := filepath.EvalSymlinks(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	return dir
}

func sbEqual(t *testing.T, got any, want string) {
	t.Helper()
	raw, _ := json.Marshal(got)
	tsyncJSONEqual(t, string(raw), want)
}

func TestSettingsFileIsProtected(t *testing.T) {
	dir := sbDir(t)
	file := filepath.Join(dir, "app.json")
	rule := "Edit(" + rulePath(file) + ")"
	got := sbSent(t, dir, `{"permissions":{"ask":["Bash"]},"sandbox":{"filesystem":{"denyWrite":["/a"]}}}`,
		ClaudeAgentOptions{Sandbox: &SandboxSettings{Filesystem: &SandboxFilesystemConfig{DenyWrite: []string{"/b"}}}})
	sbEqual(t, got, fmt.Sprintf(`{"permissions":{"ask":["Bash",%q]},"sandbox":{"filesystem":{"denyWrite":["/a","/b",%q]}}}`, rule, file))

	sbEqual(t, sbSent(t, dir, `{"permissions":null}`, ClaudeAgentOptions{})["permissions"], fmt.Sprintf(`{"ask":[%q]}`, rule))

	// A value of the wrong type is left for Claude Code to report.
	for _, content := range []string{`{"permissions":["Bash"]}`, `{"permissions":{"ask":"Bash"}}`,
		`{"sandbox":{"filesystem":[]}}`, `{"sandbox":{"filesystem":{"denyWrite":"/a"}}}`} {
		got := sbSent(t, dir, content, ClaudeAgentOptions{})
		for key, want := range sbObj(t, content) {
			raw, _ := json.Marshal(want)
			sbEqual(t, got[key], string(raw))
		}
	}

	bypass := []struct {
		content string
		opts    ClaudeAgentOptions
		asks    bool
	}{
		{`{}`, ClaudeAgentOptions{PermissionMode: PermissionModeBypassPermissions}, false},
		{`{}`, ClaudeAgentOptions{ExtraArgs: map[string]*string{"dangerously-skip-permissions": nil}}, false},
		{`{}`, ClaudeAgentOptions{ExtraArgs: map[string]*string{"permission-mode": tsyncPtr("bypassPermissions")}}, false},
		{`{"permissions":{"defaultMode":"bypassPermissions"}}`, ClaudeAgentOptions{}, false},
		{`{"permissions":{"defaultMode":"bypassPermissions"}}`, ClaudeAgentOptions{PermissionMode: PermissionModeAcceptEdits}, true},
		{`{}`, ClaudeAgentOptions{PermissionMode: PermissionModeBypassPermissions, ExtraArgs: map[string]*string{"permission-mode": tsyncPtr("acceptEdits")}}, true},
	}
	for i, tt := range bypass {
		permissions, _ := sbSent(t, dir, tt.content, tt.opts)["permissions"].(map[string]any)
		if _, asks := permissions["ask"]; asks != tt.asks {
			t.Errorf("case %d: ask rule present = %v", i, asks)
		}
	}

	for path, want := range map[string]string{"/a b/c.json": "//a b/c.json", "/[a]/*/(b": `//[[]a]/\\*/\(b`} {
		if got := rulePath(path); got != want {
			t.Errorf("rulePath(%q) = %q, want %q", path, got, want)
		}
	}
}

func TestSettingsFileLinkIsFollowed(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("symlinks need extra privileges")
	}
	dir := sbDir(t)
	real := filepath.Join(dir, "real")
	_ = os.Mkdir(real, 0o755)
	if err := os.Symlink(filepath.Join(real, "b.json"), filepath.Join(dir, "app.json")); err != nil {
		t.Fatal(err)
	}
	got := sbSent(t, dir, `{"sandbox":{"filesystem":{"denyRead":["a"]}}}`, ClaudeAgentOptions{})
	sbEqual(t, got["sandbox"], fmt.Sprintf(`{"filesystem":{"denyRead":[%q],"denyWrite":[%q]}}`, filepath.Join(real, "a"), filepath.Join(real, "b.json")))
}

func TestSettingsFileRelativePaths(t *testing.T) {
	dir := sbDir(t)
	rp := rulePath(dir)
	got := sbSent(t, dir, `{
		"permissions":{"allow":["Edit(/a/**)"],"ask":["Read(/a)"],"deny":["Read(/a)","Read(//a)","Read(~/a)","Read(./a)","Read","Bash(/bin/ls)",1]},
		"sandbox":{"filesystem":{"allowRead":["a"],"allowWrite":["b"],"denyRead":["./a/**","/a","//a","~"," ~/a",1],"denyWrite":["~a"]},
			"credentials":{"files":[{"path":"a","mode":"deny"}]}}}`,
		ClaudeAgentOptions{PermissionMode: PermissionModeBypassPermissions})
	sbEqual(t, got["permissions"], fmt.Sprintf(`{"allow":["Edit(%s/a/**)"],"ask":["Read(%s/a)"],"deny":["Read(%s/a)","Read(//a)","Read(~/a)","Read(./a)","Read","Bash(/bin/ls)",1]}`, rp, rp, rp))
	sbEqual(t, got["sandbox"], strings.ReplaceAll(`{"filesystem":{"allowRead":["D/a"],"allowWrite":["D/b"],"denyRead":["D/./a/**","/a","//a","~"," ~/a",1],"denyWrite":["D/~a","D/app.json"]},
		"credentials":{"files":[{"path":"D/a","mode":"deny"}]}}`, "D/", dir+"/"))

	// Relative allows are dropped when the option denies reads.
	got = sbSent(t, dir, `{"permissions":{"allow":["Edit(/a)","Bash"],"deny":["Read(/b)"]},"sandbox":{"filesystem":{"allowRead":["a"],"allowWrite":["a","/c"]}}}`,
		ClaudeAgentOptions{PermissionMode: PermissionModeBypassPermissions,
			Sandbox: &SandboxSettings{Filesystem: &SandboxFilesystemConfig{DenyRead: []string{"rel"}}}})
	sbEqual(t, got["permissions"], fmt.Sprintf(`{"allow":["Bash"],"deny":["Read(%s/b)"]}`, rp))
	sbEqual(t, got["sandbox"], fmt.Sprintf(`{"filesystem":{"allowRead":[],"allowWrite":["/c"],"denyRead":["rel"],"denyWrite":[%q]}}`, filepath.Join(dir, "app.json")))
}

func TestSettingsInExtraArgs(t *testing.T) {
	on := &SandboxSettings{Enabled: true}
	extra := func(v *string) map[string]*string {
		return map[string]*string{"settings": v, "debug-to-stderr": nil}
	}
	for _, tt := range []struct {
		opts ClaudeAgentOptions
		want string
	}{
		{ClaudeAgentOptions{Sandbox: on, ExtraArgs: extra(tsyncPtr(`{"model":"a","sandbox":{"enabled":false}}`))}, `{"model":"a","sandbox":{"enabled":true}}`},
		{ClaudeAgentOptions{Sandbox: on, Settings: `{"model":"a"}`, ExtraArgs: extra(tsyncPtr(`{"model":"b"}`))}, `{"model":"a","sandbox":{"enabled":true}}`},
		{ClaudeAgentOptions{Sandbox: on, ExtraArgs: extra(nil)}, `{"sandbox":{"enabled":true}}`},
	} {
		cmd := tsyncBuild(t, tt.opts)
		count, debug := 0, false
		for _, arg := range cmd {
			if arg == "--settings" || strings.HasPrefix(arg, "--settings=") {
				count++
			}
			debug = debug || arg == "--debug-to-stderr"
		}
		if count != 1 || !debug {
			t.Errorf("command = %v", cmd)
		}
		tsyncJSONEqual(t, tsyncTwoArgValue(t, cmd, "--settings"), tt.want)
	}

	dir := sbDir(t)
	got := sbSent(t, dir, `{"model":"a"}`, ClaudeAgentOptions{ExtraArgs: map[string]*string{"settings": tsyncPtr("app.json")}})
	if got["model"] != "a" {
		t.Errorf("file from ExtraArgs not read: %v", got)
	}
	tsyncBuildErr(t, ClaudeAgentOptions{Sandbox: on, ExtraArgs: extra(tsyncPtr(filepath.Join(dir, "missing.json")))})
}

// Ultracode is merged like the sandbox option: files are read relative to Cwd,
// and ExtraArgs["settings"] is not sent as a second flag.
func TestUltracodeSettings(t *testing.T) {
	dir := sbDir(t)
	if err := os.WriteFile(filepath.Join(dir, "app.json"), []byte(`{"model":"a","sandbox":{"enabled":true}}`), 0o600); err != nil {
		t.Fatal(err)
	}
	for _, opts := range []ClaudeAgentOptions{
		{Ultracode: true, Cwd: dir, Settings: "app.json"},
		{Ultracode: true, Cwd: dir, ExtraArgs: map[string]*string{"settings": tsyncPtr("app.json")}},
	} {
		cmd := tsyncBuild(t, opts)
		if n := strings.Count(strings.Join(cmd, " "), "--settings"); n != 1 {
			t.Errorf("--settings sent %d times", n)
		}
		got := sbObj(t, tsyncTwoArgValue(t, cmd, "--settings"))
		if got["ultracode"] != true || got["model"] != "a" || got["sandbox"].(map[string]any)["enabled"] != true {
			t.Errorf("settings = %v", got)
		}
	}
	cmd := tsyncBuild(t, ClaudeAgentOptions{Ultracode: true, Sandbox: &SandboxSettings{Enabled: true}})
	tsyncJSONEqual(t, tsyncTwoArgValue(t, cmd, "--settings"), `{"ultracode":true,"sandbox":{"enabled":true}}`)
}
