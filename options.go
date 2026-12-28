package claudeagent

// Option handling shared by RunQuery and ClaudeSDKClient.

import (
	"context"
	"os"
	"slices"
	"strconv"
	"strings"
	"time"
)

// wholeToolAllowed returns the tool an AllowedTools entry allows outright,
// or "" if it allows only specific invocations.
//
// Mirrors the CLI's rule parser: an entry allows a whole tool when it has no
// "(...)" specifier ("Read"), or when the specifier is empty or a lone
// wildcard ("Read()", "Read(*)").
func wholeToolAllowed(entry string) string {
	if strings.TrimSpace(entry) == "" {
		return ""
	}
	open := strings.Index(entry, "(")
	if open == -1 {
		return entry
	}
	if open == 0 || !strings.HasSuffix(entry, ")") {
		return ""
	}
	if inner := entry[open+1 : len(entry)-1]; inner == "" || inner == "*" {
		return entry[:open]
	}
	return ""
}

// canUseToolShadowedWarning returns the warning for options that visibly
// shadow a CanUseTool callback, or "".
func canUseToolShadowedWarning(mode PermissionMode, allowedTools []string) string {
	if mode == PermissionModeBypassPermissions {
		return "claudeagent: CanUseTool will not be invoked: PermissionMode 'bypassPermissions' auto-approves every tool call (except explicit deny rules) before the callback is consulted. To gate every tool call, use a PreToolUse hook instead."
	}
	var shadowed []string
	for _, entry := range allowedTools {
		if tool := wholeToolAllowed(entry); tool != "" && !slices.Contains(shadowed, tool) {
			shadowed = append(shadowed, tool)
		}
	}
	if len(shadowed) == 0 {
		return ""
	}
	return "claudeagent: CanUseTool will not be invoked for: " + strings.Join(shadowed, ", ") +
		". An AllowedTools entry that allows a whole tool auto-approves it before the callback is consulted. " +
		"To gate every tool call, use a PreToolUse hook; or narrow the entry so calls fall through to CanUseTool. " +
		"Allow rules from settings files can also shadow the callback but are not visible here."
}

// configureCanUseTool validates CanUseTool and routes permission prompts
// over the control protocol. It returns options unchanged when no callback
// is set; otherwise it checks the callback is not combined with
// PermissionPromptToolName, logs a (once-per-process) warning when other
// options visibly shadow it, and returns a copy with
// PermissionPromptToolName "stdio".
func configureCanUseTool(options ClaudeAgentOptions) (ClaudeAgentOptions, error) {
	if options.CanUseTool == nil {
		return options, nil
	}
	if options.PermissionPromptToolName != "" {
		return options, NewCLIConnectionError("CanUseTool callback cannot be used with PermissionPromptToolName; use one or the other", nil)
	}
	// Skills: SkillsAll makes the transport append a bare "Skill" to the
	// effective allowed tools, so it shadows the callback like a
	// hand-written entry.
	allowed := options.AllowedTools
	if s, ok := options.Skills.(string); ok && s == SkillsAll && !slices.Contains(allowed, "Skill") {
		allowed = append(slices.Clone(allowed), "Skill")
	}
	if msg := canUseToolShadowedWarning(options.PermissionMode, allowed); msg != "" {
		warnOnce(msg)
	}
	options.PermissionPromptToolName = "stdio"
	return options, nil
}

// buildQueryOptions builds the QueryOptions for a session from its options.
func buildQueryOptions(options ClaudeAgentOptions, initializeTimeout time.Duration) QueryOptions {
	qo := QueryOptions{
		CanUseTool:          options.CanUseTool,
		Hooks:               options.Hooks,
		SdkMcpServers:       make(map[string]*SdkMcpServer),
		Agents:              options.Agents,
		InitializeTimeout:   initializeTimeout,
		ForwardSubagentText: options.ForwardSubagentText,
		VerbatimPrompts:     options.VerbatimPrompts,

		AskWhenAutoModeCannotCheck: options.AskWhenAutoModeCannotCheck,

		RunEndCeiling: runEndCeilingFromEnv(options.Env),
	}

	// ExcludeDynamicSections and Snapshot travel in the initialize request
	// (older CLIs ignore unknown initialize fields).
	switch sp := options.SystemPrompt.(type) {
	case *SystemPromptPreset, SystemPromptPreset:
		if preset := asSystemPromptPreset(sp); preset != nil {
			if preset.ExcludeDynamicSections {
				v := true
				qo.ExcludeDynamicSections = &v
			}
			qo.SystemPromptSnapshot = preset.Snapshot
		}
	case *SystemPromptCustom:
		if sp != nil {
			qo.SystemPromptSnapshot = sp.Snapshot
		}
	case SystemPromptCustom:
		qo.SystemPromptSnapshot = sp.Snapshot
	}

	// SkillsAll and unset are equivalent at the wire level (no filter), so
	// only an explicit list is sent.
	if list, _, err := skillsList(options.Skills); err == nil && list != nil {
		qo.Skills = list
	}
	return qo
}

// initTimeoutFromEnv reads a millisecond timeout from env var name.
// atLeastDefault keeps the result at or above the 60s default.
func initTimeoutFromEnv(name string, atLeastDefault bool) time.Duration {
	timeout := 60 * time.Second
	if s := os.Getenv(name); s != "" {
		if ms, err := strconv.ParseInt(s, 10, 64); err == nil {
			t := time.Duration(ms) * time.Millisecond
			if !atLeastDefault || t > timeout {
				timeout = t
			}
		}
	}
	return timeout
}

// prepareSession validates SessionStore options, materializes a
// store-backed resume (unless a custom transport is used), configures
// CanUseTool, and repoints the options at the materialized config dir. The
// caller must call materialized.cleanup() once the subprocess has exited.
func prepareSession(ctx context.Context, options ClaudeAgentOptions, customTransport bool) (ClaudeAgentOptions, *materializedResume, error) {
	if err := validateSessionStoreOptions(&options); err != nil {
		return options, nil, err
	}
	if _, _, err := skillsList(options.Skills); err != nil {
		return options, nil, err
	}
	var materialized *materializedResume
	if !customTransport {
		m, err := materializeResumeSession(ctx, &options)
		if err != nil {
			return options, nil, err
		}
		materialized = m
	}
	configured, err := configureCanUseTool(options)
	if err != nil {
		materialized.cleanup()
		return options, nil, err
	}
	if materialized != nil {
		configured = applyMaterializedOptions(configured, materialized)
	}
	return configured, materialized, nil
}

// attachMirror wires a transcript mirror batcher into q when a SessionStore
// is configured. env is the caller's original ClaudeAgentOptions.Env.
func attachMirror(q *Query, options ClaudeAgentOptions, env map[string]string, materialized *materializedResume) {
	if options.SessionStore == nil {
		return
	}
	flush := options.SessionStoreFlush
	if flush == "" {
		flush = SessionStoreFlushBatched
	}
	q.setTranscriptMirrorBatcher(buildMirrorBatcher(options.SessionStore, materialized, env, q.reportMirrorError, flush))
}
