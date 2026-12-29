package claudeagent

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"runtime"
	"slices"
	"sort"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"
	"unicode/utf8"
)

const (
	defaultMaxBufferSize     = 1024 * 1024 // 1MB buffer limit
	minimumClaudeCodeVersion = "2.0.0"
	// verbatimPromptsMinimumVersion is the first Claude Code version that
	// honors client_composed on user messages (ClaudeAgentOptions.VerbatimPrompts).
	verbatimPromptsMinimumVersion = "2.1.248"
	sdkVersion                    = "0.1.0"

	// sdkReadsSessionStateEnv asks the CLI for session_state_changed frames
	// marked sdk_host_only, which Query reads to tell when the run is over
	// and keeps out of the caller's stream. CLIs that predate it send none.
	sdkReadsSessionStateEnv = "CLAUDE_CODE_SDK_READS_SESSION_STATE"
	explicitClientAppEnv    = "CLAUDE_AGENT_SDK_CLIENT_APP"
	derivedClientAppEnv     = "CLAUDE_AGENT_SDK_DERIVED_CLIENT_APP"

	// cmdExeMetacharacters are rejected in resume/session id values on
	// Windows (defense in depth against a cmd.exe hop).
	cmdExeMetacharacters = "&|<>^%!\""

	// gracefulExitTimeout is how long Close waits for the CLI to exit after
	// stdin EOF before terminating it, so it can flush its session file.
	gracefulExitTimeout = 5 * time.Second
)

var versionRE = regexp.MustCompile(`(\d{1,9})\.(\d{1,9})\.(\d{1,9})`)

// SubprocessTransport implements Transport using Claude Code CLI subprocess.
type SubprocessTransport struct {
	options     ClaudeAgentOptions
	isStreaming bool
	prompt      string

	cmd           *exec.Cmd
	stdin         io.WriteCloser
	stdout        io.ReadCloser
	stderr        io.ReadCloser
	ready         bool
	exitError     error
	maxBufferSize int
	cmdArgs       []string
	cliPath       string

	// waitOnce guarantees cmd.Wait is called exactly once; waitDone is
	// closed (and waitErr set) when it returns.
	waitOnce   sync.Once
	waitDone   chan struct{}
	waitErr    error
	stderrDone chan struct{}
	// closing is set once Close starts, so the process exit it causes is not
	// reported as an error.
	closing atomic.Bool
	// versionChecked is set once the init message has been inspected.
	versionChecked atomic.Bool
	// closeCh is closed when Close starts; from then on ReadMessages discards
	// output nobody takes, so the CLI is not stuck writing to a full pipe.
	closeCh chan struct{}

	// writeMu serializes writes to stdin. It is separate from mu, because a
	// write can block for as long as the CLI does not read: Close and the
	// stdout reader must not wait for it.
	writeMu sync.Mutex
	mu      sync.Mutex
	closed  bool
}

// NewSubprocessTransport creates a new SubprocessTransport.
// Always uses streaming mode internally (matching TypeScript/Python SDK).
func NewSubprocessTransport(prompt string, options ClaudeAgentOptions) *SubprocessTransport {
	maxBufferSize := defaultMaxBufferSize
	if options.MaxBufferSize != nil {
		maxBufferSize = *options.MaxBufferSize
	}

	t := &SubprocessTransport{
		options:       options,
		isStreaming:   true, // Always streaming mode
		prompt:        prompt,
		maxBufferSize: maxBufferSize,
		closeCh:       make(chan struct{}),
	}
	t.versionChecked.Store(os.Getenv("CLAUDE_AGENT_SDK_SKIP_VERSION_CHECK") != "")
	return t
}

// CommandArgs returns the CLI command arguments used to launch the subprocess.
// Returns nil if Connect has not been called yet.
func (t *SubprocessTransport) CommandArgs() []string {
	if t.cmdArgs == nil {
		return nil
	}
	args := make([]string, len(t.cmdArgs))
	copy(args, t.cmdArgs)
	return args
}

// findCLI locates the Claude Code CLI binary.
func (t *SubprocessTransport) findCLI() (string, error) {
	// Check if cli_path is explicitly set
	if t.options.CLIPath != "" {
		if _, err := os.Stat(t.options.CLIPath); err == nil {
			return t.options.CLIPath, nil
		}
		return "", NewCLINotFoundError(fmt.Sprintf("Claude Code not found at: %s", t.options.CLIPath))
	}

	homeDir, _ := os.UserHomeDir()
	var locations []string
	if runtime.GOOS == "windows" {
		// Only a native claude.exe (CreateProcess can't run an extensionless
		// wrapper script, and npm's claude.cmd shim is refused), and only
		// in absolute PATH entries.
		for _, dir := range filepath.SplitList(os.Getenv("PATH")) {
			if !filepath.IsAbs(dir) {
				continue
			}
			exe := filepath.Join(dir, "claude.exe")
			if info, err := os.Stat(exe); err == nil && info.Mode().IsRegular() {
				return exe, nil
			}
		}
		locations = []string{filepath.Join(homeDir, ".local", "bin", "claude.exe")}
	} else {
		if path, err := exec.LookPath("claude"); err == nil {
			return path, nil
		}
		locations = []string{
			filepath.Join(homeDir, ".npm-global", "bin", "claude"),
			"/usr/local/bin/claude",
			filepath.Join(homeDir, ".local", "bin", "claude"),
			filepath.Join(homeDir, "node_modules", ".bin", "claude"),
			filepath.Join(homeDir, ".yarn", "bin", "claude"),
			filepath.Join(homeDir, ".claude", "local", "claude"),
		}
	}

	for _, loc := range locations {
		if info, err := os.Stat(loc); err == nil && !info.IsDir() {
			return loc, nil
		}
	}

	if runtime.GOOS == "windows" {
		return "", NewCLINotFoundError(
			"Claude Code not found. Install the native claude.exe with (PowerShell):\n" +
				"  irm https://claude.ai/install.ps1 | iex\n" +
				"\nOr provide the path to a claude.exe via ClaudeAgentOptions:\n" +
				"  ClaudeAgentOptions{CLIPath: `C:\\path\\to\\claude.exe`}\n" +
				"\n(npm install -g @anthropic-ai/claude-code produces a claude.cmd shim, " +
				"which this SDK refuses to run on Windows.)",
		)
	}
	return "", NewCLINotFoundError(
		"Claude Code not found. Install with:\n" +
			"  npm install -g @anthropic-ai/claude-code\n" +
			"\nIf already installed locally, try:\n" +
			"  export PATH=\"$HOME/node_modules/.bin:$PATH\"\n" +
			"\nOr provide the path via ClaudeAgentOptions:\n" +
			"  ClaudeAgentOptions{CLIPath: \"/path/to/claude\"}",
	)
}

// isBatchScriptPath reports whether any component of path carries a
// .bat/.cmd extension, using Windows path semantics on every platform.
//
// Every component is classified, not only the last: Win32 normalizes paths
// in ways (. / .. collapsing, trailing dot/space trimming, NTFS stream specs)
// that make re-deriving the effective final component unreliable, while any
// spelling of a batch script still has to spell the .bat/.cmd component
// somewhere.
func isBatchScriptPath(path string) bool {
	for _, component := range strings.Split(strings.ReplaceAll(path, `\`, "/"), "/") {
		for _, segment := range strings.Split(component, ":") {
			s := strings.ToLower(strings.TrimRight(segment, ". "))
			if strings.HasSuffix(s, ".bat") || strings.HasSuffix(s, ".cmd") {
				return true
			}
		}
	}
	return false
}

// rejectWindowsBatchCLI refuses to execute a .bat/.cmd script as the CLI on
// Windows: CreateProcess runs batch scripts via cmd.exe, which re-parses the
// whole command line, so cmd.exe metacharacters inside an argument value
// could execute injected commands (CVE-2024-27980, "BatBadBut").
func rejectWindowsBatchCLI(cliPath string) error {
	if runtime.GOOS != "windows" || !isBatchScriptPath(cliPath) {
		return nil
	}
	return NewCLIConnectionError(fmt.Sprintf(
		"refusing to execute batch script %q: Windows runs .bat/.cmd files via cmd.exe, "+
			"which can execute commands injected through CLI arguments, and no reliable "+
			"escaping for cmd.exe exists; use a native claude executable instead "+
			"(irm https://claude.ai/install.ps1 | iex, or point CLIPath at a claude.exe)",
		cliPath), nil)
}

// rejectWindowsCmdMetacharacters rejects cmd.exe metacharacters and newlines
// in values commonly taken from external input (resume, session id, ...) on
// Windows. POSIX behavior is unchanged.
func rejectWindowsCmdMetacharacters(optionName, value string) error {
	if runtime.GOOS != "windows" {
		return nil
	}
	return checkCmdMetacharacters(optionName, value)
}

func checkCmdMetacharacters(optionName, value string) error {
	var bad []string
	seen := map[rune]bool{}
	for _, r := range value {
		if (strings.ContainsRune(cmdExeMetacharacters, r) || r == '\r' || r == '\n') && !seen[r] {
			seen[r] = true
			bad = append(bad, string(r))
		}
	}
	if len(bad) == 0 {
		return nil
	}
	sort.Strings(bad)
	return fmt.Errorf("%s value %q contains characters that are unsafe to pass on a Windows command line: %q", optionName, value, bad)
}

// validateSkillName rejects skill names that cannot ride safely in a
// Skill(name) rule. Names are formatted into the --allowedTools value, which
// the CLI splits into rules on commas and spaces outside parentheses without
// honoring escapes, so a name carrying a delimiter cannot be passed through
// reliably. Names that tokenize cleanly but can never match are rejected too.
func validateSkillName(name string) error {
	if strings.TrimSpace(name) == "" {
		return errors.New("skill names must be non-empty strings")
	}
	if !utf8.ValidString(name) {
		return fmt.Errorf("invalid skill name %q: not valid UTF-8, so it can never match a skill the CLI discovered", name)
	}
	if name != strings.TrimSpace(name) {
		return fmt.Errorf("invalid skill name %q: leading or trailing whitespace can never match — the Skill tool trims the invoked name", name)
	}
	for _, r := range name {
		if r == '(' || r == ')' || r == ',' || r <= 0x1f || (r >= 0x7f && r <= 0x9f) || r == 0xfeff {
			return fmt.Errorf("invalid skill name %q: parentheses, commas, control characters, and byte-order marks are not allowed; names match the skill's directory name, or 'plugin:skill' for plugin-qualified skills", name)
		}
	}
	if name == "*" {
		return errors.New("invalid skill name '*': use Skills: SkillsAll to enable every skill")
	}
	if strings.HasSuffix(name, ":*") || strings.HasSuffix(name, " *") {
		return fmt.Errorf("invalid skill name %q: wildcard-suffix names are not allowed; list each skill by its exact name", name)
	}
	if strings.HasPrefix(name, "/") {
		return fmt.Errorf("invalid skill name %q: skill names may not start with '/'; the Skills option takes the canonical name, not the slash-command form", name)
	}
	if strings.Contains(name, `\\`) {
		return fmt.Errorf("invalid skill name %q: consecutive backslashes are not allowed — the per-rule parser collapses them, so the rule would name a different skill", name)
	}
	if strings.HasSuffix(name, `\`) {
		return fmt.Errorf("invalid skill name %q: names may not end with an unpaired backslash", name)
	}
	return nil
}

// skillsList returns the explicit skill list from options.Skills, or nil
// when Skills is unset or SkillsAll. It returns an error for values other
// than nil, SkillsAll, or []string.
func skillsList(skills any) ([]string, bool, error) {
	switch v := skills.(type) {
	case nil:
		return nil, false, nil
	case string:
		if v == SkillsAll {
			return nil, true, nil
		}
		return nil, false, fmt.Errorf("ClaudeAgentOptions.Skills must be a []string of skill names or SkillsAll (\"all\"), got %q; did you mean []string{%q}?", v, v)
	case []string:
		if v == nil {
			return []string{}, false, nil
		}
		return v, false, nil
	default:
		return nil, false, fmt.Errorf("ClaudeAgentOptions.Skills must be a []string of skill names or SkillsAll (\"all\"), got %T", skills)
	}
}

// applySkillsDefaults computes the effective allowed tools and setting
// sources for options.Skills: SkillsAll injects the bare Skill tool, a list
// injects Skill(name) for each entry, and SettingSources defaults to
// user+project when unset. Returns nil sources when they stay unset.
func (t *SubprocessTransport) applySkillsDefaults() ([]string, []string, error) {
	allowedTools := slices.Clone(t.options.AllowedTools)
	var settingSources []string
	if t.options.SettingSources != nil {
		settingSources = make([]string, len(t.options.SettingSources))
		for i, s := range t.options.SettingSources {
			settingSources[i] = string(s)
		}
	}

	if t.options.Skills == nil {
		return allowedTools, settingSources, nil
	}
	list, all, err := skillsList(t.options.Skills)
	if err != nil {
		return nil, nil, err
	}
	if all {
		if !slices.Contains(allowedTools, "Skill") {
			allowedTools = append(allowedTools, "Skill")
		}
	} else {
		for _, name := range list {
			if err := validateSkillName(name); err != nil {
				return nil, nil, err
			}
			pattern := "Skill(" + name + ")"
			if !slices.Contains(allowedTools, pattern) {
				allowedTools = append(allowedTools, pattern)
			}
		}
	}
	if settingSources == nil {
		settingSources = []string{"user", "project"}
	}
	return allowedTools, settingSources, nil
}

// formatBudget formats a float64 budget value removing trailing zeros.
func formatBudget(v float64) string {
	s := strconv.FormatFloat(v, 'f', -1, 64)
	return s
}

// flagWithValue returns flag and value as one --flag=value argument. For an
// option the CLI declares with a value, everything after the first "=" is
// that value, even when it is empty, begins with dashes or looks like
// another option.
func flagWithValue(flag, value string) string {
	return flag + "=" + value
}

// flagAndValue returns an option and its value as one argument or two: a
// value that begins with "-" goes out as one --flag=value argument so the
// CLI cannot read it as an option; any other value goes out as two.
func flagAndValue(flag, value string) []string {
	if strings.HasPrefix(value, "-") {
		return []string{flagWithValue(flag, value)}
	}
	return []string{flag, value}
}

// appendThinking appends the --thinking / --max-thinking-tokens /
// --thinking-display flags for a ThinkingConfig.
func appendThinking(cmd []string, tc ThinkingConfig) []string {
	display := ""
	switch v := tc.(type) {
	case ThinkingConfigAdaptive:
		cmd = append(cmd, flagWithValue("--thinking", "adaptive"))
		display = v.Display
	case *ThinkingConfigAdaptive:
		if v == nil {
			return cmd
		}
		cmd = append(cmd, flagWithValue("--thinking", "adaptive"))
		display = v.Display
	case ThinkingConfigEnabled:
		cmd = append(cmd, flagWithValue("--max-thinking-tokens", strconv.Itoa(v.BudgetTokens)))
		display = v.Display
	case *ThinkingConfigEnabled:
		if v == nil {
			return cmd
		}
		cmd = append(cmd, flagWithValue("--max-thinking-tokens", strconv.Itoa(v.BudgetTokens)))
		display = v.Display
	case ThinkingConfigDisabled:
		cmd = append(cmd, flagWithValue("--thinking", "disabled"))
	case *ThinkingConfigDisabled:
		if v != nil {
			cmd = append(cmd, flagWithValue("--thinking", "disabled"))
		}
	}
	if display != "" {
		cmd = append(cmd, flagWithValue("--thinking-display", display))
	}
	return cmd
}

// buildCommand builds the CLI command with arguments.
//
// Option values go out as one --flag=value argument, except the fixed
// stream-json values and where a comment says why not.
func (t *SubprocessTransport) buildCommand() ([]string, error) {
	cliPath := t.cliPath
	if cliPath == "" {
		var err error
		cliPath, err = t.findCLI()
		if err != nil {
			return nil, err
		}
	}

	cmd := []string{cliPath, "--output-format", "stream-json", "--verbose"}

	// Agent or system prompt (--agent takes precedence over --system-prompt)
	if t.options.Agent != "" {
		cmd = append(cmd, flagWithValue("--agent", t.options.Agent))
		// When using --agent, allow --append-system-prompt for additional context.
		if preset := asSystemPromptPreset(t.options.SystemPrompt); preset != nil && preset.Append != "" {
			cmd = append(cmd, flagWithValue("--append-system-prompt", preset.Append))
		}
	} else {
		switch sp := t.options.SystemPrompt.(type) {
		case nil:
			cmd = append(cmd, flagWithValue("--system-prompt", ""))
		case string:
			cmd = append(cmd, flagWithValue("--system-prompt", sp))
		case *SystemPromptFile:
			if sp == nil {
				cmd = append(cmd, flagWithValue("--system-prompt", ""))
			} else {
				cmd = append(cmd, flagWithValue("--system-prompt-file", sp.Path))
			}
		case SystemPromptFile:
			cmd = append(cmd, flagWithValue("--system-prompt-file", sp.Path))
		case *SystemPromptCustom:
			prompt := ""
			if sp != nil {
				prompt = sp.Prompt
			}
			cmd = append(cmd, flagWithValue("--system-prompt", prompt))
		case SystemPromptCustom:
			cmd = append(cmd, flagWithValue("--system-prompt", sp.Prompt))
		default:
			if preset := asSystemPromptPreset(sp); preset != nil && preset.Append != "" {
				cmd = append(cmd, flagWithValue("--append-system-prompt", preset.Append))
			}
		}
	}

	// Handle tools option (base set of tools)
	if t.options.Tools != nil {
		switch tools := t.options.Tools.(type) {
		case []string:
			// An empty list gives "--tools=", which disables all tools
			cmd = append(cmd, flagWithValue("--tools", strings.Join(tools, ",")))
		case *ToolsPreset, ToolsPreset:
			// 'claude_code' preset maps to 'default'
			cmd = append(cmd, flagWithValue("--tools", "default"))
		}
	}

	effectiveAllowedTools, effectiveSettingSources, err := t.applySkillsDefaults()
	if err != nil {
		return nil, err
	}

	if len(effectiveAllowedTools) > 0 {
		cmd = append(cmd, flagWithValue("--allowedTools", strings.Join(effectiveAllowedTools, ",")))
	}

	if t.options.MaxTurns != nil {
		cmd = append(cmd, flagWithValue("--max-turns", strconv.Itoa(*t.options.MaxTurns)))
	}

	// Max budget (formatted without trailing zeros)
	if t.options.MaxBudgetUSD != nil {
		cmd = append(cmd, flagWithValue("--max-budget-usd", formatBudget(*t.options.MaxBudgetUSD)))
	}

	if len(t.options.DisallowedTools) > 0 {
		cmd = append(cmd, flagWithValue("--disallowedTools", strings.Join(t.options.DisallowedTools, ",")))
	}

	if t.options.TaskBudget != nil {
		cmd = append(cmd, flagWithValue("--task-budget", strconv.Itoa(t.options.TaskBudget.Total)))
	}

	if t.options.Model != "" {
		cmd = append(cmd, flagWithValue("--model", t.options.Model))
	}

	if t.options.FallbackModel != "" {
		cmd = append(cmd, flagWithValue("--fallback-model", t.options.FallbackModel))
	}

	if len(t.options.Betas) > 0 {
		betaStrs := make([]string, len(t.options.Betas))
		for i, b := range t.options.Betas {
			betaStrs[i] = string(b)
		}
		cmd = append(cmd, flagWithValue("--betas", strings.Join(betaStrs, ",")))
	}

	if t.options.PermissionPromptToolName != "" {
		cmd = append(cmd, flagWithValue("--permission-prompt-tool", t.options.PermissionPromptToolName))
	}

	if t.options.PermissionMode != "" {
		cmd = append(cmd, flagWithValue("--permission-mode", string(t.options.PermissionMode)))
	}

	// With a SessionStore, the store decides what to continue: a session it
	// has was already rewritten to --resume before spawn. Otherwise start
	// fresh rather than continue a local transcript the store never saw.
	if t.options.ContinueConversation && t.options.SessionStore == nil {
		cmd = append(cmd, "--continue")
	}

	// The CLI declares --resume with an optional value, so as two arguments
	// a dash-leading value would not be bound to the flag at all; the
	// --flag=value form always binds it.
	if t.options.Resume != "" {
		if err := rejectWindowsCmdMetacharacters("Resume", t.options.Resume); err != nil {
			return nil, err
		}
		cmd = append(cmd, flagWithValue("--resume", t.options.Resume))
	}

	if t.options.SessionID != "" {
		if err := rejectWindowsCmdMetacharacters("SessionID", t.options.SessionID); err != nil {
			return nil, err
		}
		cmd = append(cmd, flagWithValue("--session-id", t.options.SessionID))
	}

	// Settings (with sandbox merged)
	settingsValue, err := t.buildSettingsValue()
	if err != nil {
		return nil, err
	}
	if settingsValue != "" {
		// Two arguments: Claude Code 2.0.69 and earlier ignore
		// "--settings=<value>". A value starting with "-" can only be a file
		// path, so "./" keeps the same file and stops it being read as an option.
		if strings.HasPrefix(settingsValue, "-") {
			settingsValue = "./" + settingsValue
		}
		cmd = append(cmd, "--settings", settingsValue)
	}

	for _, dir := range t.options.AddDirs {
		cmd = append(cmd, flagWithValue("--add-dir", dir))
	}

	// MCP servers (strip SDK server instances before passing to CLI)
	if len(t.options.McpServers) > 0 {
		serversForCLI := make(map[string]*McpServerConfig)
		for name, config := range t.options.McpServers {
			if config == nil {
				continue
			}
			if config.Type == McpServerTypeSDK {
				// For SDK servers, only pass type and name
				serversForCLI[name] = &McpServerConfig{
					Type: config.Type,
					Name: config.Name,
				}
			} else {
				serversForCLI[name] = config
			}
		}
		if len(serversForCLI) > 0 {
			data, err := json.Marshal(mcpServersConfig{McpServers: serversForCLI})
			if err != nil {
				return nil, fmt.Errorf("failed to marshal MCP config: %w", err)
			}
			// Two arguments; the JSON begins with "{", so the CLI cannot
			// read it as an option.
			cmd = append(cmd, "--mcp-config", string(data))
		}
	} else if t.options.McpServersPath != "" {
		cmd = append(cmd, flagAndValue("--mcp-config", t.options.McpServersPath)...)
	}

	if t.options.IncludePartialMessages {
		cmd = append(cmd, "--include-partial-messages")
	}

	if t.options.IncludeHookEvents {
		cmd = append(cmd, "--include-hook-events")
	}

	if t.options.StrictMcpConfig {
		cmd = append(cmd, "--strict-mcp-config")
	}

	if t.options.ForkSession {
		cmd = append(cmd, "--fork-session")
	}

	if t.options.ResumeSessionAt != "" {
		if err := rejectWindowsCmdMetacharacters("ResumeSessionAt", t.options.ResumeSessionAt); err != nil {
			return nil, err
		}
		cmd = append(cmd, flagWithValue("--resume-session-at", t.options.ResumeSessionAt))
	}

	// Pointer check, not emptiness: an empty string is forwarded so the CLI
	// rejects it as a malformed declaration instead of the SDK silently
	// disarming the guard the caller believes is armed.
	if t.options.ResumeDropsTurn != nil {
		if err := rejectWindowsCmdMetacharacters("ResumeDropsTurn", *t.options.ResumeDropsTurn); err != nil {
			return nil, err
		}
		cmd = append(cmd, flagWithValue("--resume-drops-turn", *t.options.ResumeDropsTurn))
	}

	if t.options.SessionStore != nil {
		cmd = append(cmd, "--session-mirror")
	}

	// Agents are sent via initialize request, not CLI flag

	// Setting sources: nil leaves the CLI default; an empty slice passes
	// "--setting-sources=" to disable all filesystem settings.
	if effectiveSettingSources != nil {
		cmd = append(cmd, flagWithValue("--setting-sources", strings.Join(effectiveSettingSources, ",")))
	}

	for _, plugin := range t.options.Plugins {
		if plugin == nil {
			continue
		}
		if plugin.Type != "local" {
			return nil, fmt.Errorf("unsupported plugin type: %s", plugin.Type)
		}
		cmd = append(cmd, flagWithValue("--plugin-dir", plugin.Path))
	}

	// Extra args (sorted for a deterministic command line). Two arguments
	// unless dash-leading: ExtraArgs may name a flag declared without a
	// value, and the CLI rejects "--flag=value" for those.
	extraFlags := make([]string, 0, len(t.options.ExtraArgs))
	for flag := range t.options.ExtraArgs {
		extraFlags = append(extraFlags, flag)
	}
	sort.Strings(extraFlags)
	for _, flag := range extraFlags {
		if flag == "settings" && t.mergesSettings() {
			// buildSettingsValue handles it; a second --settings flag would
			// replace its value.
			continue
		}
		value := t.options.ExtraArgs[flag]
		if value == nil {
			cmd = append(cmd, "--"+flag)
		} else {
			cmd = append(cmd, flagAndValue("--"+flag, *value)...)
		}
	}

	// Resolve thinking config → --thinking / --max-thinking-tokens.
	// Thinking takes precedence over the deprecated MaxThinkingTokens.
	if t.options.Thinking != nil {
		cmd = appendThinking(cmd, t.options.Thinking)
	} else if t.options.MaxThinkingTokens != nil {
		cmd = append(cmd, flagWithValue("--max-thinking-tokens", strconv.Itoa(*t.options.MaxThinkingTokens)))
	}

	if t.options.Effort != nil {
		cmd = append(cmd, flagWithValue("--effort", *t.options.Effort))
	}

	// Output format (JSON schema)
	if t.options.OutputFormat != nil && t.options.OutputFormat.Type == "json_schema" && t.options.OutputFormat.Schema != nil {
		schemaData, err := json.Marshal(t.options.OutputFormat.Schema)
		if err != nil {
			return nil, fmt.Errorf("failed to marshal JSON schema: %w", err)
		}
		cmd = append(cmd, flagWithValue("--json-schema", string(schemaData)))
	}

	// Worktree (Go SDK extension). --worktree takes an optional value, so
	// the name must be bound with "=".
	if t.options.Worktree != nil {
		if *t.options.Worktree != "" {
			cmd = append(cmd, flagWithValue("--worktree", *t.options.Worktree))
		} else {
			cmd = append(cmd, "--worktree")
		}
	}

	// Always use streaming mode with stdin (matching TypeScript/Python SDK)
	cmd = append(cmd, "--input-format", "stream-json")

	return cmd, nil
}

// asSystemPromptPreset returns sp as a *SystemPromptPreset if it is one.
func asSystemPromptPreset(sp any) *SystemPromptPreset {
	switch v := sp.(type) {
	case *SystemPromptPreset:
		if v != nil && v.Type == "preset" {
			return v
		}
	case SystemPromptPreset:
		if v.Type == "preset" {
			return &v
		}
	}
	return nil
}

// buildEnv builds the subprocess environment.
//
//   - CLAUDECODE is filtered out so SDK-spawned subprocesses don't think
//     they're running inside a Claude Code parent.
//   - CLAUDE_CODE_ENTRYPOINT defaults to "sdk-go" but is overridable by the
//     inherited env or options.Env.
//   - CLAUDE_AGENT_SDK_VERSION is always set by the SDK.
//   - CLAUDE_AGENT_SDK_CLIENT_APP is set from options.ClientApp (wins over
//     options.Env); an inherited derived app label is dropped.
//   - CLAUDE_CODE_SDK_READS_SESSION_STATE=1 asks for the session state frames
//     Query reads, unless the caller chose a value.
//   - TRACEPARENT / TRACESTATE carry the OpenTelemetry span active in ctx.
func (t *SubprocessTransport) buildEnv(ctx context.Context) []string {
	env := make(map[string]string, len(os.Environ())+len(t.options.Env)+6)
	var order []string
	set := func(k, v string) {
		if _, ok := env[k]; !ok {
			order = append(order, k)
		}
		env[k] = v
	}
	for _, kv := range os.Environ() {
		k, v, ok := strings.Cut(kv, "=")
		if !ok || k == "CLAUDECODE" {
			continue
		}
		set(k, v)
	}
	if _, ok := env["CLAUDE_CODE_ENTRYPOINT"]; !ok {
		set("CLAUDE_CODE_ENTRYPOINT", "sdk-go")
	}
	envKeys := make([]string, 0, len(t.options.Env))
	for k := range t.options.Env {
		envKeys = append(envKeys, k)
	}
	sort.Strings(envKeys)
	for _, k := range envKeys {
		set(k, t.options.Env[k])
	}
	set("CLAUDE_AGENT_SDK_VERSION", sdkVersion)

	// A label from an outer SDK session names that session's app.
	delete(env, derivedClientAppEnv)
	if t.options.ClientApp != nil {
		set(explicitClientAppEnv, *t.options.ClientApp)
	}

	// Without an active span, inherited values pass through. With one, the
	// inherited pair is replaced as a whole, so that a stale TRACESTATE never
	// accompanies the new TRACEPARENT.
	if tc := traceContextEnv(ctx, t.options.Env); tc != nil {
		for _, k := range []string{traceparentEnv, tracestateEnv} {
			if _, ok := t.options.Env[k]; !ok {
				delete(env, k)
			}
		}
		for k, v := range tc {
			env[k] = v
			if !slices.Contains(order, k) {
				order = append(order, k)
			}
		}
	}

	hasSessionStateKey := false
	for k := range env {
		if strings.EqualFold(k, sdkReadsSessionStateEnv) {
			hasSessionStateKey = true
			break
		}
	}
	if !hasSessionStateKey {
		set(sdkReadsSessionStateEnv, "1")
	}

	if t.options.EnableFileCheckpointing {
		set("CLAUDE_CODE_ENABLE_SDK_FILE_CHECKPOINTING", "true")
	}
	if t.options.Cwd != "" {
		set("PWD", t.options.Cwd)
	}

	out := make([]string, 0, len(order))
	for _, k := range order {
		if v, ok := env[k]; ok {
			out = append(out, k+"="+v)
		}
	}
	return out
}

// Connect starts the subprocess and prepares for communication.
func (t *SubprocessTransport) Connect(ctx context.Context) error {
	t.mu.Lock()
	defer t.mu.Unlock()

	if t.ready {
		return ErrAlreadyConnected
	}

	cliPath, err := t.findCLI()
	if err != nil {
		return err
	}
	// Validate the resolved CLI before spawning it.
	if err := rejectWindowsBatchCLI(cliPath); err != nil {
		return err
	}
	t.cliPath = cliPath

	cmdArgs, err := t.buildCommand()
	if err != nil {
		return err
	}

	// Store command args for retrieval by library consumers
	t.cmdArgs = make([]string, len(cmdArgs))
	copy(t.cmdArgs, cmdArgs)

	t.cmd = exec.CommandContext(ctx, cmdArgs[0], cmdArgs[1:]...)
	setProcGroup(t.cmd)
	t.cmd.Env = t.buildEnv(ctx)
	if t.options.Cwd != "" {
		t.cmd.Dir = t.options.Cwd
	}

	var err2 error
	t.stdin, err2 = t.cmd.StdinPipe()
	if err2 != nil {
		return NewCLIConnectionError("failed to create stdin pipe", err2)
	}

	t.stdout, err2 = t.cmd.StdoutPipe()
	if err2 != nil {
		return NewCLIConnectionError("failed to create stdout pipe", err2)
	}

	// Pipe stderr only when the caller registered a callback.
	if t.options.StderrCallback != nil {
		t.stderr, err2 = t.cmd.StderrPipe()
		if err2 != nil {
			return NewCLIConnectionError("failed to create stderr pipe", err2)
		}
	}

	if err := t.cmd.Start(); err != nil {
		if t.options.Cwd != "" {
			if _, statErr := os.Stat(t.options.Cwd); os.IsNotExist(statErr) {
				return NewCLIConnectionError(fmt.Sprintf("working directory does not exist: %s", t.options.Cwd), err)
			}
		}
		if errors.Is(err, exec.ErrNotFound) || errors.Is(err, os.ErrNotExist) {
			return NewCLINotFoundError(fmt.Sprintf("Claude Code not found at: %s", cliPath))
		}
		return NewCLIConnectionError("failed to start Claude Code", err)
	}

	t.waitDone = make(chan struct{})
	if t.stderr != nil {
		t.stderrDone = make(chan struct{})
		go t.handleStderr(t.stderr, t.stderrDone)
	}

	t.ready = true
	return nil
}

// startWait calls cmd.Wait exactly once and returns a channel closed when it
// returns. exec.Cmd.Wait must not be called concurrently.
func (t *SubprocessTransport) startWait() <-chan struct{} {
	t.waitOnce.Do(func() {
		go func() {
			t.waitErr = t.cmd.Wait()
			close(t.waitDone)
		}()
	})
	return t.waitDone
}

// exitCode returns the process exit code once waitDone is closed.
func (t *SubprocessTransport) exitCode() int {
	if t.waitErr == nil {
		return 0
	}
	var exitErr *exec.ExitError
	if errors.As(t.waitErr, &exitErr) {
		return exitErr.ExitCode()
	}
	return -1
}

// lineReader reads newline-terminated lines of any length, bounding a single
// line at maxLen bytes.
type lineReader struct {
	r      *bufio.Reader
	maxLen int
	buf    []byte
}

var errLineTooLong = errors.New("line exceeds maximum buffer size")

// next returns the next line without its trailing newline. At EOF it
// returns the trailing partial line (if any) with io.EOF. A line longer
// than maxLen is returned (truncated to the bytes read so far) with
// errLineTooLong.
func (lr *lineReader) next() ([]byte, error) {
	lr.buf = lr.buf[:0]
	for {
		chunk, err := lr.r.ReadSlice('\n')
		lr.buf = append(lr.buf, chunk...)
		if len(lr.buf) > lr.maxLen+1 {
			return lr.buf, errLineTooLong
		}
		switch {
		case err == nil:
			return bytes.TrimSuffix(lr.buf, []byte("\n")), nil
		case errors.Is(err, bufio.ErrBufferFull):
			continue
		default:
			return lr.buf, err
		}
	}
}

// handleStderr reads stderr and invokes the callback once per line. A
// callback that panics does not stop later lines from being delivered, and a
// producer that never emits a newline is flushed as a partial line once it
// exceeds the buffer limit.
func (t *SubprocessTransport) handleStderr(stderr io.Reader, done chan struct{}) {
	defer close(done)
	emit := func(line []byte) {
		s := strings.TrimRight(string(line), " \t\r\n")
		if s == "" || t.options.StderrCallback == nil {
			return
		}
		defer func() {
			if r := recover(); r != nil {
				logger().Debug("claudeagent: stderr callback panicked; continuing", "panic", r)
			}
		}()
		t.options.StderrCallback(s)
	}

	// The pipe yields chunks, not lines: frame the lines here. A pending
	// partial line is flushed once it exceeds the buffer limit, and the last
	// partial line is delivered when the stream ends.
	buf := make([]byte, 64*1024)
	var pending []byte
	for {
		n, err := stderr.Read(buf)
		chunk := buf[:n]
		for len(chunk) > 0 {
			i := bytes.IndexByte(chunk, '\n')
			if i < 0 {
				pending = append(pending, chunk...)
				break
			}
			pending = append(pending, chunk[:i]...)
			emit(pending)
			pending = pending[:0]
			chunk = chunk[i+1:]
		}
		if len(pending) > t.maxBufferSize {
			emit(pending)
			pending = pending[:0]
		}
		if err != nil {
			emit(pending)
			return
		}
	}
}

// Write sends data to the transport. Close interrupts a write that is blocked
// because the CLI does not read its input.
func (t *SubprocessTransport) Write(ctx context.Context, data string) error {
	t.writeMu.Lock()
	defer t.writeMu.Unlock()

	stdin, err := t.writableStdin()
	if err != nil {
		return err
	}
	if _, err := stdin.Write([]byte(data)); err != nil {
		t.mu.Lock()
		defer t.mu.Unlock()
		t.ready = false
		t.exitError = NewCLIConnectionError("failed to write to process stdin", err)
		return t.exitError
	}
	return nil
}

// writableStdin returns stdin, or an error if the process cannot be written to.
func (t *SubprocessTransport) writableStdin() (io.Writer, error) {
	t.mu.Lock()
	defer t.mu.Unlock()

	if !t.ready || t.stdin == nil {
		return nil, NewCLIConnectionError("transport is not ready for writing", nil)
	}

	if t.waitDone != nil {
		select {
		case <-t.waitDone:
			return nil, NewCLIConnectionError(fmt.Sprintf("cannot write to terminated process (exit code: %d)", t.exitCode()), nil)
		default:
		}
	}

	if t.exitError != nil {
		return nil, NewCLIConnectionError(fmt.Sprintf("cannot write to process that exited with error: %v", t.exitError), t.exitError)
	}

	return t.stdin, nil
}

// ReadMessages returns channels for messages and errors.
//
// The CLI writes NDJSON: one message per line. Blank lines and non-JSON lines
// (e.g. "[SandboxDebug] ...") are skipped. A line that looks like JSON but
// does not parse, or a line larger than the buffer limit, is a fatal error.
// When stdout ends, a non-zero process exit is reported as a *ProcessError
// (unless Close caused it). Errors are sent after every message before them.
func (t *SubprocessTransport) ReadMessages(ctx context.Context) (<-chan json.RawMessage, <-chan error) {
	msgChan := make(chan json.RawMessage, 100)
	errChan := make(chan error, 1)

	t.mu.Lock()
	stdout := t.stdout
	t.mu.Unlock()

	go func() {
		defer close(msgChan)
		defer close(errChan)

		if stdout == nil {
			if !t.closing.Load() {
				errChan <- NewCLIConnectionError("not connected", nil)
			}
			return
		}

		send := func(msg json.RawMessage) bool {
			select {
			case msgChan <- msg:
				return true
			default:
			}
			select {
			case msgChan <- msg:
				return true
			case <-t.closeCh:
				return true // discard, and read on until the CLI exits
			case <-ctx.Done():
				return false
			}
		}
		fail := func(err error) {
			if t.closing.Load() || ctx.Err() != nil {
				return
			}
			errChan <- err
		}

		lr := &lineReader{r: bufio.NewReaderSize(stdout, 64*1024), maxLen: t.maxBufferSize}
		for {
			line, err := lr.next()
			if errors.Is(err, errLineTooLong) {
				fail(NewJSONDecodeError(
					fmt.Sprintf("JSON message exceeded maximum buffer size of %d bytes", t.maxBufferSize),
					fmt.Errorf("buffer size %d exceeds limit %d", len(line), t.maxBufferSize),
					truncateForError(line),
				))
				return
			}
			if err != nil {
				// EOF or read error. The CLI terminates every message with
				// "\n", so a residual tail is either a producer that omits
				// the final newline (keep it) or one cut off mid-write
				// (unrecoverable — drop it).
				if data, perr := parseStdoutLine(line); perr == nil && data != nil {
					t.checkClaudeVersion(data)
					if !send(data) {
						return
					}
				}
				if !errors.Is(err, io.EOF) && !t.closing.Load() {
					fail(NewCLIConnectionError("error reading stdout", err))
					return
				}
				break
			}
			data, perr := parseStdoutLine(line)
			if perr != nil {
				fail(perr)
				return
			}
			if data == nil {
				continue
			}
			t.checkClaudeVersion(data)
			if !send(data) {
				return
			}
		}

		if t.closing.Load() || ctx.Err() != nil {
			return
		}
		// Let the stderr reader drain before Wait closes its pipe.
		if t.stderrDone != nil {
			select {
			case <-t.stderrDone:
			case <-time.After(2 * time.Second):
			}
		}
		select {
		case <-t.startWait():
		case <-ctx.Done():
			return
		}
		if code := t.exitCode(); code != 0 {
			pe := NewProcessError(fmt.Sprintf("Command failed with exit code %d", code), code, "Check stderr output for details")
			t.mu.Lock()
			t.exitError = pe
			t.mu.Unlock()
			fail(pe)
		}
	}()

	return msgChan, errChan
}

// parseStdoutLine parses one complete line of the CLI's NDJSON stdout.
// Returns nil for lines that carry no message (blank or non-JSON lines).
func parseStdoutLine(line []byte) (json.RawMessage, error) {
	trimmed := bytes.TrimSpace(line)
	if len(trimmed) == 0 || trimmed[0] != '{' {
		return nil, nil
	}
	if !json.Valid(trimmed) {
		var v any
		err := json.Unmarshal(trimmed, &v)
		return nil, NewJSONDecodeError(
			fmt.Sprintf("failed to decode JSON: %s", truncateForError(trimmed)),
			err, string(trimmed))
	}
	out := make(json.RawMessage, len(trimmed))
	copy(out, trimmed)
	return out, nil
}

func truncateForError(b []byte) string {
	const max = 100
	if len(b) <= max {
		return string(b)
	}
	return string(b[:max]) + "..."
}

// versionAtLeast reports whether version (X.Y.Z prefix) is >= minimum.
func versionAtLeast(version, minimum string) bool {
	m := versionRE.FindStringSubmatch(version)
	if m == nil {
		return false
	}
	return compareVersions(m[1]+"."+m[2]+"."+m[3], minimum) >= 0
}

// checkClaudeVersion warns if the CLI's first system/init message shows it is
// an old version. The version comes from the running CLI rather than from a
// separate "claude -v" process.
func (t *SubprocessTransport) checkClaudeVersion(data json.RawMessage) {
	if t.versionChecked.Load() {
		return
	}
	var init struct {
		Type              string `json:"type"`
		Subtype           string `json:"subtype"`
		ClaudeCodeVersion any    `json:"claude_code_version"`
	}
	if err := json.Unmarshal(data, &init); err != nil || init.Type != "system" || init.Subtype != "init" {
		return
	}
	t.versionChecked.Store(true)

	version, _ := init.ClaudeCodeVersion.(string)
	match := versionRE.FindString(version)
	if match == "" {
		logger().Warn(fmt.Sprintf(
			"claudeagent: Claude Code at %s is too old to report its version, and may be unsupported in the Agent SDK. Minimum required version is %s. Some features may not work correctly.",
			t.cliPath, minimumClaudeCodeVersion))
	} else if compareVersions(match, minimumClaudeCodeVersion) < 0 {
		logger().Warn(fmt.Sprintf(
			"claudeagent: Claude Code version %s is unsupported in the Agent SDK. Minimum required version is %s. Some features may not work correctly.",
			match, minimumClaudeCodeVersion))
	}
	if t.options.VerbatimPrompts && (match == "" || !versionAtLeast(match, verbatimPromptsMinimumVersion)) {
		v := version
		if v == "" {
			v = "unknown"
		}
		logger().Warn(fmt.Sprintf(
			"claudeagent: VerbatimPrompts is enabled, but Claude Code version %s at %s ignores it: prompts will still have @path mentions expanded and slash commands dispatched. Claude Code %s or later is required.",
			v, t.cliPath, verbatimPromptsMinimumVersion))
	}
}

// Close closes the transport and cleans up resources.
//
// It closes stdin and gives the CLI a grace period to exit on its own (so it
// can flush its session file), then terminates the whole process group
// (including grandchildren spawned by Claude's Task tool), escalating to
// SIGKILL if needed.
func (t *SubprocessTransport) Close() error {
	t.mu.Lock()
	if t.closed {
		t.mu.Unlock()
		return nil
	}
	t.closed = true
	t.closing.Store(true)
	close(t.closeCh)
	t.ready = false

	if t.stdin != nil {
		t.stdin.Close()
		t.stdin = nil
	}
	cmd := t.cmd
	waitDone := t.waitDone
	stdout, stderr := t.stdout, t.stderr
	t.stdout, t.stderr = nil, nil
	t.mu.Unlock()

	closePipes := func() {
		// Closing stdout/stderr unblocks readers even if grandchildren still
		// hold the write ends.
		if stderr != nil {
			stderr.Close()
		}
		if stdout != nil {
			stdout.Close()
		}
	}

	if cmd == nil || cmd.Process == nil || waitDone == nil {
		closePipes()
		return nil
	}

	pid := cmd.Process.Pid
	done := t.startWait()
	select {
	case <-done:
	case <-time.After(gracefulExitTimeout):
		// Say so, since nothing else reports that work was stopped.
		logger().Warn(fmt.Sprintf(
			"claudeagent: Claude Code (pid %d) was still running %s after its input was closed, so the SDK stopped it. Any unfinished work was lost, such as a reply in progress, a sub-agent or a background shell command. To let background sub-agents finish, read RunQuery to the end, or set WaitForBackgroundAgents and call ClaudeSDKClient.ReceiveResponse before closing.",
			pid, gracefulExitTimeout))
		closePipes()
		killProcessGroup(pid)
		select {
		case <-done:
		case <-time.After(gracefulExitTimeout):
			forceKillProcessGroup(pid)
			select {
			case <-done:
			case <-time.After(gracefulExitTimeout):
			}
		}
	}
	closePipes()
	// Terminate anything left in the process group (e.g. background
	// processes spawned by the CLI).
	killProcessGroup(pid)
	return nil
}

// IsReady returns true if the transport is ready.
func (t *SubprocessTransport) IsReady() bool {
	t.mu.Lock()
	defer t.mu.Unlock()
	return t.ready
}

// EndInput closes the stdin stream, after any write under way.
func (t *SubprocessTransport) EndInput() error {
	t.writeMu.Lock()
	defer t.writeMu.Unlock()
	t.mu.Lock()
	defer t.mu.Unlock()

	if t.stdin != nil {
		err := t.stdin.Close()
		t.stdin = nil
		return err
	}
	return nil
}

// compareVersions compares two semantic versions.
// Returns -1 if a < b, 0 if a == b, 1 if a > b.
func compareVersions(a, b string) int {
	partsA := strings.Split(a, ".")
	partsB := strings.Split(b, ".")

	for i := range 3 {
		var numA, numB int
		if i < len(partsA) {
			numA, _ = strconv.Atoi(partsA[i])
		}
		if i < len(partsB) {
			numB, _ = strconv.Atoi(partsB[i])
		}
		if numA < numB {
			return -1
		}
		if numA > numB {
			return 1
		}
	}
	return 0
}
