package claudeagent

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"sync"
	"time"

	"github.com/google/jsonschema-go/jsonschema"
)

// PermissionMode represents the permission mode for Claude operations.
type PermissionMode string

const (
	// PermissionModeDefault is the standard permission behavior; prompts for
	// dangerous operations.
	PermissionModeDefault PermissionMode = "default"
	// PermissionModeAcceptEdits auto-accepts file edit operations.
	PermissionModeAcceptEdits PermissionMode = "acceptEdits"
	// PermissionModePlan is planning mode: no execution of tools.
	PermissionModePlan PermissionMode = "plan"
	// PermissionModeBypassPermissions bypasses all permission checks.
	PermissionModeBypassPermissions PermissionMode = "bypassPermissions"
	// PermissionModeAuto lets a model classifier approve or deny each tool call.
	PermissionModeAuto PermissionMode = "auto"
	// PermissionModeDontAsk denies anything not pre-approved by allow rules.
	PermissionModeDontAsk PermissionMode = "dontAsk"
)

// SdkBeta represents SDK beta feature flags.
// See https://docs.anthropic.com/en/api/beta-headers
type SdkBeta string

const (
	SdkBetaContext1M SdkBeta = "context-1m-2025-08-07"
)

// ToolsPreset represents a tools preset configuration.
type ToolsPreset struct {
	Type   string `json:"type"`   // "preset"
	Preset string `json:"preset"` // "claude_code"
}

// ThinkingDisplay controls whether thinking text is returned summarized or
// omitted. Opus 4.7+ defaults to "omitted" (signature-only); pass
// "summarized" to receive text.
type ThinkingDisplay = string

const (
	ThinkingDisplaySummarized ThinkingDisplay = "summarized"
	ThinkingDisplayOmitted    ThinkingDisplay = "omitted"
)

// ThinkingConfig represents the thinking configuration interface.
type ThinkingConfig interface {
	isThinkingConfig()
	// GetType returns the type of thinking config.
	GetType() string
}

// ThinkingConfigAdaptive enables adaptive thinking.
type ThinkingConfigAdaptive struct {
	// Display is forwarded as --thinking-display ("summarized" or "omitted").
	Display ThinkingDisplay `json:"display,omitempty"`
}

func (ThinkingConfigAdaptive) isThinkingConfig() {}
func (ThinkingConfigAdaptive) GetType() string   { return "adaptive" }

// ThinkingConfigEnabled enables thinking with a specific budget.
type ThinkingConfigEnabled struct {
	BudgetTokens int `json:"budget_tokens"`
	// Display is forwarded as --thinking-display ("summarized" or "omitted").
	Display ThinkingDisplay `json:"display,omitempty"`
}

func (ThinkingConfigEnabled) isThinkingConfig() {}
func (ThinkingConfigEnabled) GetType() string   { return "enabled" }

// ThinkingConfigDisabled disables thinking.
type ThinkingConfigDisabled struct{}

func (ThinkingConfigDisabled) isThinkingConfig() {}
func (ThinkingConfigDisabled) GetType() string   { return "disabled" }

// SettingSource represents the source of settings.
type SettingSource string

const (
	SettingSourceUser    SettingSource = "user"
	SettingSourceProject SettingSource = "project"
	SettingSourceLocal   SettingSource = "local"
)

// SkillsAll is the ClaudeAgentOptions.Skills value meaning "every discovered
// skill".
const SkillsAll = "all"

// SystemPromptPreset represents a preset system prompt configuration.
type SystemPromptPreset struct {
	Type   string `json:"type"`   // "preset"
	Preset string `json:"preset"` // "claude_code"
	Append string `json:"append,omitempty"`
	// ExcludeDynamicSections strips per-user dynamic sections (cwd, memory, git
	// status) from the system prompt so it stays cacheable across users. Sent
	// via the initialize request; older CLIs silently ignore it.
	ExcludeDynamicSections bool `json:"exclude_dynamic_sections,omitempty"`
	// Snapshot controls whether the session keeps the system prompt it
	// recorded on its first request. When true, every later request
	// (including after resume) sends the recorded prompt, so changing Append
	// has no effect until the session is compacted or a new session starts.
	// When false, the prompt is rebuilt on every request. nil leaves the CLI
	// default (true, except in bare mode). Requires Claude Code CLI 2.1.257+.
	Snapshot *bool `json:"snapshot,omitempty"`
}

// SystemPromptCustom is a custom system prompt in the form that can also set
// Snapshot. Equivalent to passing a plain string as SystemPrompt otherwise.
type SystemPromptCustom struct {
	Type   string `json:"type"` // "custom"
	Prompt string `json:"prompt"`
	// Snapshot has the same meaning as SystemPromptPreset.Snapshot, applied
	// to Prompt.
	Snapshot *bool `json:"snapshot,omitempty"`
}

// SystemPromptFile represents a file-based system prompt configuration.
type SystemPromptFile struct {
	Type string `json:"type"` // "file"
	Path string `json:"path"`
}

// TaskBudget represents a task budget configuration.
type TaskBudget struct {
	Total int `json:"total"`
}

// SDKSessionInfo contains session metadata returned by ListSessions / GetSessionInfo.
// Extracted from stat + head/tail reads without full JSONL parsing.
type SDKSessionInfo struct {
	SessionID    string `json:"session_id"`
	Summary      string `json:"summary"`
	LastModified int64  `json:"last_modified"` // milliseconds since epoch
	// FileSize is the JSONL byte count. Only set for the local-disk path;
	// store-backed listings leave it nil.
	FileSize    *int64 `json:"file_size,omitempty"`
	CustomTitle string `json:"custom_title,omitempty"`
	FirstPrompt string `json:"first_prompt,omitempty"`
	GitBranch   string `json:"git_branch,omitempty"`
	Cwd         string `json:"cwd,omitempty"`
	Tag         string `json:"tag,omitempty"`
	CreatedAt   *int64 `json:"created_at,omitempty"` // milliseconds since epoch
}

// SessionMessage is a user or assistant message from a session transcript,
// returned by GetSessionMessages / GetSubagentMessages.
type SessionMessage struct {
	Type      string         `json:"type"` // "user" or "assistant"
	UUID      string         `json:"uuid"`
	SessionID string         `json:"session_id"`
	Message   map[string]any `json:"message"`
	// ParentToolUseID is, for messages returned by GetSubagentMessages /
	// GetSubagentMessagesFromStore, the id of the Agent tool_use block in the
	// parent session that spawned the subagent (empty if that metadata is
	// unavailable). Always empty for top-level session messages.
	ParentToolUseID string `json:"parent_tool_use_id,omitempty"`
	// ParentAgentID is, for subagent messages, the agent id of the subagent
	// that spawned this subagent, or empty if it was spawned by the main
	// session (or the metadata is unavailable).
	ParentAgentID string `json:"parent_agent_id,omitempty"`
}

// ForkSessionResult is the result of a ForkSession operation.
type ForkSessionResult struct {
	SessionID string `json:"session_id"`
}

// AgentDefinition represents an agent definition configuration.
type AgentDefinition struct {
	Description string `json:"description"`
	Prompt      string `json:"prompt"`
	// Tools lists the tools the agent may use. Passing "Skill" here is
	// deprecated; use Skills instead.
	Tools           []string `json:"tools,omitempty"`
	DisallowedTools []string `json:"disallowedTools,omitempty"`
	// Model is a model alias ("sonnet", "opus", "haiku", "inherit") or a full model ID.
	Model         string   `json:"model,omitempty"`
	Skills        []string `json:"skills,omitempty"`
	Memory        string   `json:"memory,omitempty"` // "user", "project", "local"
	McpServers    []any    `json:"mcpServers,omitempty"`
	InitialPrompt string   `json:"initialPrompt,omitempty"`
	MaxTurns      *int     `json:"maxTurns,omitempty"`
	Background    *bool    `json:"background,omitempty"`
	// Effort controls thinking depth. Valid string values: "low", "medium", "high", "xhigh", "max". Integer also accepted.
	Effort         any            `json:"effort,omitempty"`
	PermissionMode PermissionMode `json:"permissionMode,omitempty"`
}

// EffortLevel represents valid effort levels for the Effort option.
// See https://docs.anthropic.com/en/docs/build-with-claude/effort.
type EffortLevel = string

const (
	EffortLow    EffortLevel = "low"
	EffortMedium EffortLevel = "medium"
	EffortHigh   EffortLevel = "high"
	EffortXHigh  EffortLevel = "xhigh"
	EffortMax    EffortLevel = "max"
)

// ModelAlias represents a Claude model alias accepted by the CLI's --model flag.
// A full model ID (e.g. "claude-fable-5") may also be passed to the Model field.
type ModelAlias = string

const (
	ModelOpus   ModelAlias = "opus"
	ModelSonnet ModelAlias = "sonnet"
	ModelHaiku  ModelAlias = "haiku"
	ModelFable  ModelAlias = "fable"
)

// PermissionUpdateDestination represents where permissions are updated.
type PermissionUpdateDestination string

const (
	PermissionDestinationUserSettings    PermissionUpdateDestination = "userSettings"
	PermissionDestinationProjectSettings PermissionUpdateDestination = "projectSettings"
	PermissionDestinationLocalSettings   PermissionUpdateDestination = "localSettings"
	PermissionDestinationSession         PermissionUpdateDestination = "session"
)

// PermissionBehavior represents the behavior for a permission.
type PermissionBehavior string

const (
	PermissionBehaviorAllow PermissionBehavior = "allow"
	PermissionBehaviorDeny  PermissionBehavior = "deny"
	PermissionBehaviorAsk   PermissionBehavior = "ask"
)

// PermissionRuleValue represents a permission rule value.
type PermissionRuleValue struct {
	ToolName string `json:"toolName"`
	// RuleContent is what the rule matches within the tool, e.g. "npm test"
	// for Bash. An empty string makes a rule that covers every use of the tool.
	RuleContent string `json:"ruleContent,omitempty"`
}

// PermissionUpdateType represents the type of permission update.
type PermissionUpdateType string

const (
	PermissionUpdateAddRules          PermissionUpdateType = "addRules"
	PermissionUpdateReplaceRules      PermissionUpdateType = "replaceRules"
	PermissionUpdateRemoveRules       PermissionUpdateType = "removeRules"
	PermissionUpdateSetMode           PermissionUpdateType = "setMode"
	PermissionUpdateAddDirectories    PermissionUpdateType = "addDirectories"
	PermissionUpdateRemoveDirectories PermissionUpdateType = "removeDirectories"
)

// PermissionUpdate represents a permission update configuration.
type PermissionUpdate struct {
	Type        PermissionUpdateType   `json:"type"`
	Rules       []*PermissionRuleValue `json:"rules,omitempty"`
	Behavior    PermissionBehavior     `json:"behavior,omitempty"`
	Mode        PermissionMode         `json:"mode,omitempty"`
	Directories []string               `json:"directories,omitempty"`
	// Destination is where the update applies and is kept: "session" (in
	// memory until the session ends), "localSettings", "projectSettings" or
	// "userSettings". Empty is sent as "session".
	Destination PermissionUpdateDestination `json:"destination,omitempty"`
}

// ToWire converts the PermissionUpdate to the control protocol format.
//
// Claude Code rejects an update that lacks a field its type needs, and then
// ignores every update in the same response. So this method:
//   - leaves ruleContent out when RuleContent is empty, which is how Claude
//     Code expects a rule for the whole tool;
//   - sends "session" when Destination is empty;
//   - returns an error when a field the type needs is missing: Rules and
//     Behavior for addRules/replaceRules/removeRules, Mode for setMode, and
//     Directories for addDirectories/removeDirectories;
//   - returns an error when Type is none of those six.
func (p *PermissionUpdate) ToWire() (map[string]any, error) {
	destination := p.Destination
	if destination == "" {
		destination = PermissionDestinationSession
	}
	result := map[string]any{
		"type":        p.Type,
		"destination": destination,
	}

	switch p.Type {
	case PermissionUpdateAddRules, PermissionUpdateReplaceRules, PermissionUpdateRemoveRules:
		if p.Rules == nil {
			return nil, fmt.Errorf("PermissionUpdate(type=%q) has no rules; set Rules to a list of PermissionRuleValue", p.Type)
		}
		if p.Behavior == "" {
			return nil, fmt.Errorf("PermissionUpdate(type=%q) has no behavior; set Behavior to 'allow', 'deny' or 'ask'", p.Type)
		}
		rules := make([]map[string]any, 0, len(p.Rules))
		for _, rule := range p.Rules {
			if rule == nil {
				continue
			}
			wireRule := map[string]any{"toolName": rule.ToolName}
			if rule.RuleContent != "" {
				wireRule["ruleContent"] = rule.RuleContent
			}
			rules = append(rules, wireRule)
		}
		result["rules"] = rules
		result["behavior"] = p.Behavior
	case PermissionUpdateSetMode:
		if p.Mode == "" {
			return nil, fmt.Errorf("PermissionUpdate(type='setMode') has no mode; set Mode to a permission mode such as 'acceptEdits'")
		}
		result["mode"] = p.Mode
	case PermissionUpdateAddDirectories, PermissionUpdateRemoveDirectories:
		if p.Directories == nil {
			return nil, fmt.Errorf("PermissionUpdate(type=%q) has no directories; set Directories to a list of paths", p.Type)
		}
		result["directories"] = p.Directories
	default:
		return nil, fmt.Errorf("PermissionUpdate has type %q, which this version of the SDK cannot send; use one of addRules, replaceRules, removeRules, setMode, addDirectories or removeDirectories", p.Type)
	}
	return result, nil
}

// ToMap converts PermissionUpdate to a map for JSON serialization.
//
// Deprecated: use ToWire, which reports updates that Claude Code would
// reject. ToMap returns nil for such updates.
func (p *PermissionUpdate) ToMap() map[string]any {
	m, err := p.ToWire()
	if err != nil {
		return nil
	}
	return m
}

// ToolPermissionContext provides context for tool permission callbacks.
type ToolPermissionContext struct {
	Signal      context.Context     // For cancellation
	Suggestions []*PermissionUpdate // Permission suggestions from CLI
	// ToolUseID uniquely identifies this tool call within the assistant
	// message. Always non-empty when delivered to a CanUseTool callback.
	ToolUseID string
	// AgentID is the sub-agent ID if running within a sub-agent.
	AgentID string
	// BlockedPath is the file path that triggered the permission request, if
	// applicable (e.g. a Bash command accessing a path outside allowed dirs).
	BlockedPath string
	// DecisionReason explains why this permission request was triggered. When
	// a PreToolUse hook returns permissionDecision "ask" with a
	// permissionDecisionReason, that reason is forwarded here.
	DecisionReason string
	// Title is the full permission prompt sentence (e.g. "Claude wants to
	// read foo.txt"). Prefer it as the primary prompt text when present.
	Title string
	// DisplayName is a short noun phrase for the tool action (e.g. "Read
	// file"), suitable for button labels or compact UI.
	DisplayName string
	// Description is a human-readable subtitle for the permission UI.
	Description string
	// AutoModeUnchecked is true when auto mode's safety check did not run for
	// this call. Show the call to a person. DecisionReason has the sentence to
	// show; it can be the tool's own reason for asking, so also say that
	// nothing checked the call. An allow covers this call only: the CLI drops
	// any UpdatedPermissions returned with it. See
	// ClaudeAgentOptions.AskWhenAutoModeCannotCheck.
	AutoModeUnchecked bool
}

// PermissionResult represents the result of a permission check.
type PermissionResult interface {
	isPermissionResult()
}

// PermissionResultAllow represents an allow permission result.
type PermissionResultAllow struct {
	Behavior     PermissionBehavior `json:"behavior"`
	UpdatedInput map[string]any     `json:"updatedInput,omitempty"`
	// UpdatedPermissions are permission updates to apply along with this
	// allow. If any of them cannot be sent (PermissionUpdate.ToWire returns
	// an error), none are sent and a warning is logged; the tool call is
	// still allowed.
	UpdatedPermissions []*PermissionUpdate `json:"updatedPermissions,omitempty"`
}

func (PermissionResultAllow) isPermissionResult() {}

// PermissionResultDeny represents a deny permission result.
type PermissionResultDeny struct {
	Behavior PermissionBehavior `json:"behavior"`
	// Message says why the call was denied. If blank, the SDK sends a
	// sentence naming the tool.
	Message   string `json:"message,omitempty"`
	Interrupt bool   `json:"interrupt,omitempty"`
}

func (PermissionResultDeny) isPermissionResult() {}

// CanUseToolFunc is the callback type for tool permission requests.
//
// It is invoked only when the CLI's permission rules evaluate to "ask" for a
// tool call. It is not invoked for tool calls already permitted by
// AllowedTools, PermissionMode (e.g. acceptEdits / bypassPermissions), or
// permissions.allow rules in settings. To observe or gate every tool call,
// use a PreToolUse hook instead.
type CanUseToolFunc func(toolName string, input map[string]any, ctx ToolPermissionContext) (PermissionResult, error)

// HookEvent represents hook event types.
type HookEvent string

const (
	HookEventPreToolUse        HookEvent = "PreToolUse"
	HookEventPostToolUse       HookEvent = "PostToolUse"
	HookEventPostToolUseFail   HookEvent = "PostToolUseFailure"
	HookEventUserPromptSubmit  HookEvent = "UserPromptSubmit"
	HookEventStop              HookEvent = "Stop"
	HookEventSubagentStop      HookEvent = "SubagentStop"
	HookEventPreCompact        HookEvent = "PreCompact"
	HookEventNotification      HookEvent = "Notification"
	HookEventSubagentStart     HookEvent = "SubagentStart"
	HookEventPermissionRequest HookEvent = "PermissionRequest"
)

// HookEffort is the reasoning effort in effect when a hook fires.
type HookEffort struct {
	// Level is the effort level for the current turn (e.g. "low", "high",
	// "max"), after any downgrade for the selected model.
	Level string `json:"level"`
}

// BackgroundTaskSummary is an in-flight background task, as listed on Stop
// and SubagentStop inputs. Description and Command are capped at 1000
// characters; a clipped value ends with an in-string "… [+N chars]" marker.
type BackgroundTaskSummary struct {
	ID string `json:"id"`
	// Type is the task-type label (e.g. "shell", "subagent", "monitor",
	// "workflow").
	Type        string `json:"type"`
	Status      string `json:"status"`
	Description string `json:"description"`
	// Command is the shell command line. Only present for shell tasks.
	Command string `json:"command,omitempty"`
	// AgentType is the subagent type name. Only present for subagent tasks.
	AgentType string `json:"agent_type,omitempty"`
	// Server is the MCP server name. Only present for monitor / MCP tasks.
	Server string `json:"server,omitempty"`
	// Tool is the MCP tool name. Only present for monitor / MCP tasks.
	Tool string `json:"tool,omitempty"`
	// Name is the workflow name. Only present for workflow tasks.
	Name string `json:"name,omitempty"`
}

// SessionCronSummary is a session-scoped scheduled wakeup, as listed on Stop
// and SubagentStop inputs.
type SessionCronSummary struct {
	ID string `json:"id"`
	// Schedule is a cron expression, e.g. "0 9 * * 1-5".
	Schedule string `json:"schedule"`
	// Recurring is false for one-shot wakeups.
	Recurring bool `json:"recurring"`
	// Prompt is submitted when the cron fires (capped at 1000 characters).
	Prompt string `json:"prompt"`
}

// HookInput represents the input data for hook callbacks.
// It is a union of the fields of every hook event; fields not relevant to the
// event are left empty.
type HookInput struct {
	SessionID      string    `json:"session_id"`
	TranscriptPath string    `json:"transcript_path"`
	Cwd            string    `json:"cwd"`
	PermissionMode string    `json:"permission_mode,omitempty"`
	HookEventName  HookEvent `json:"hook_event_name"`
	// PromptID is the UUID of the user prompt being processed. Absent until
	// the first user input.
	PromptID string `json:"prompt_id,omitempty"`
	// Effort is the effort in effect for the current turn. Present for hooks
	// that fire within a tool-use context on models that support effort.
	Effort       *HookEffort    `json:"effort,omitempty"`
	ToolName     string         `json:"tool_name,omitempty"`
	ToolInput    map[string]any `json:"tool_input,omitempty"`
	ToolResponse any            `json:"tool_response,omitempty"`
	ToolUseID    string         `json:"tool_use_id,omitempty"`
	// DurationMs is the tool execution time in milliseconds (PostToolUse /
	// PostToolUseFailure). Excludes permission-prompt and hook time.
	DurationMs         *int   `json:"duration_ms,omitempty"`
	Error              string `json:"error,omitempty"`
	IsInterrupt        bool   `json:"is_interrupt,omitempty"`
	Prompt             string `json:"prompt,omitempty"`
	StopHookActive     bool   `json:"stop_hook_active,omitempty"`
	Trigger            string `json:"trigger,omitempty"`
	CustomInstructions string `json:"custom_instructions,omitempty"`
	// LastAssistantMessage is the text content of the last assistant message
	// before stopping (Stop / SubagentStop).
	LastAssistantMessage string `json:"last_assistant_message,omitempty"`
	// BackgroundTasks lists in-flight background work (Stop / SubagentStop).
	BackgroundTasks []BackgroundTaskSummary `json:"background_tasks,omitempty"`
	// SessionCrons lists session-scoped scheduled wakeups that will resume
	// this session later (Stop / SubagentStop).
	SessionCrons          []SessionCronSummary `json:"session_crons,omitempty"`
	AgentID               string               `json:"agent_id,omitempty"`
	AgentTranscriptPath   string               `json:"agent_transcript_path,omitempty"`
	AgentType             string               `json:"agent_type,omitempty"`
	Message               string               `json:"message,omitempty"`
	Title                 string               `json:"title,omitempty"`
	NotificationType      string               `json:"notification_type,omitempty"`
	PermissionSuggestions []*PermissionUpdate  `json:"permission_suggestions,omitempty"`
}

// HookOutput represents the output from hook callbacks.
//
// HookSpecificOutput carries event-specific controls, keyed as on the wire,
// e.g. {"hookEventName": "PreToolUse", "permissionDecision": "deny"}.
// PreToolUse's permissionDecision also accepts "defer", which stops the run
// and reports the call as ResultMessage.DeferredToolUse. PostToolUse accepts
// "updatedToolOutput" to replace any tool's output before the model sees it.
type HookOutput struct {
	Async              *bool          `json:"async,omitempty"`
	AsyncTimeout       *int           `json:"asyncTimeout,omitempty"`
	Continue           *bool          `json:"continue,omitempty"`
	SuppressOutput     bool           `json:"suppressOutput,omitempty"`
	StopReason         string         `json:"stopReason,omitempty"`
	Decision           string         `json:"decision,omitempty"` // "block"
	SystemMessage      string         `json:"systemMessage,omitempty"`
	Reason             string         `json:"reason,omitempty"`
	HookSpecificOutput map[string]any `json:"hookSpecificOutput,omitempty"`
}

// HookContext provides context for hook callbacks.
type HookContext struct {
	Signal context.Context
}

// HookCallback is the callback type for hooks.
type HookCallback func(input HookInput, toolUseID string, ctx HookContext) (HookOutput, error)

// HookOnFailure controls what happens when a hook callback fails.
type HookOnFailure string

const (
	// HookOnFailureContinue counts a failure as no decision (the default).
	HookOnFailureContinue HookOnFailure = "continue"
	// HookOnFailureBlock blocks the action when a callback returns an error
	// or a value the CLI rejects (such as permissionDecision "Deny"). A
	// callback with no opinion must return an empty HookOutput.
	HookOnFailureBlock HookOnFailure = "block"
)

// HookMatcher represents a hook matcher configuration.
//
// Multiple matchers registered on the same event are dispatched concurrently
// by the CLI; design each hook to be independent.
type HookMatcher struct {
	Matcher string         `json:"matcher,omitempty"`
	Hooks   []HookCallback `json:"-"`
	// Timeout in seconds for all hooks in this matcher (default: 60).
	Timeout float64 `json:"timeout,omitempty"`
	// OnFailure controls what happens when a callback in this matcher fails.
	// With HookOnFailureBlock, a callback that returns an error or a value
	// the CLI rejects blocks the action. Stop, SubagentStop, TaskCompleted
	// and TeammateIdle ignore this option. Empty or HookOnFailureContinue
	// counts a failure as no decision. With HookOnFailureBlock, connecting to
	// a CLI too old to honor it returns a CLIConnectionError.
	OnFailure HookOnFailure `json:"-"`
}

// McpServerType represents the type of MCP server.
type McpServerType string

const (
	McpServerTypeStdio McpServerType = "stdio"
	McpServerTypeSSE   McpServerType = "sse"
	McpServerTypeHTTP  McpServerType = "http"
	McpServerTypeSDK   McpServerType = "sdk"
)

// McpServerConfig represents MCP server configuration.
type McpServerConfig struct {
	Type    McpServerType     `json:"type,omitempty"`
	Command string            `json:"command,omitempty"`
	Args    []string          `json:"args,omitempty"`
	Env     map[string]string `json:"env,omitempty"`
	URL     string            `json:"url,omitempty"`
	Headers map[string]string `json:"headers,omitempty"`
	Name    string            `json:"name,omitempty"`
}

// SdkPluginConfig represents SDK plugin configuration.
type SdkPluginConfig struct {
	Type string `json:"type"` // "local"
	Path string `json:"path"`
}

// The sandbox types below are merged over the "sandbox" block of
// ClaudeAgentOptions.Settings (see ClaudeAgentOptions.Sandbox). A field left at
// its zero value is not sent and keeps the value from the settings. For lists,
// nil is "not set"; an empty non-nil list is sent.

// SandboxTLSTerminateConfig holds TLS termination settings for the sandbox's
// network proxy. Leave both paths empty to have the sandbox generate a
// certificate for the session.
type SandboxTLSTerminateConfig struct {
	CACertPath string `json:"caCertPath,omitempty"`
	CAKeyPath  string `json:"caKeyPath,omitempty"`
}

// SandboxNetworkConfig represents network configuration for sandbox.
type SandboxNetworkConfig struct {
	// AllowedDomains lists domain names that sandboxed processes can access.
	AllowedDomains []string `json:"allowedDomains,omitzero"`
	// DeniedDomains are always blocked, even if matched by AllowedDomains.
	DeniedDomains []string `json:"deniedDomains,omitzero"`
	// StrictAllowlist denies hosts not in AllowedDomains instead of
	// prompting. Applies to sandboxed commands only.
	StrictAllowlist bool `json:"strictAllowlist,omitempty"`
	// AllowManagedDomainsOnly, when true in managed settings, respects only
	// managed-settings AllowedDomains.
	AllowManagedDomainsOnly bool     `json:"allowManagedDomainsOnly,omitempty"`
	AllowUnixSockets        []string `json:"allowUnixSockets,omitzero"`
	AllowAllUnixSockets     bool     `json:"allowAllUnixSockets,omitempty"`
	AllowLocalBinding       bool     `json:"allowLocalBinding,omitempty"`
	// AllowMachLookup lists macOS XPC/Mach service names to allow (supports
	// a trailing wildcard).
	AllowMachLookup []string `json:"allowMachLookup,omitzero"`
	HTTPProxyPort   int      `json:"httpProxyPort,omitempty"`
	SocksProxyPort  int      `json:"socksProxyPort,omitempty"`
	// TLSTerminate is experimental. It lets the sandbox's proxy see HTTPS
	// request bodies, using the given CA certificate and key.
	TLSTerminate *SandboxTLSTerminateConfig `json:"tlsTerminate,omitempty"`
}

// SandboxFilesystemConfig limits filesystem access for sandboxed commands.
type SandboxFilesystemConfig struct {
	// AllowWrite lists extra paths sandboxed commands may write. Combined
	// with paths from Edit allow rules.
	AllowWrite []string `json:"allowWrite,omitzero"`
	// DenyWrite lists paths sandboxed commands may not write. Combined with
	// paths from Edit deny rules.
	DenyWrite []string `json:"denyWrite,omitzero"`
	// DenyRead lists paths sandboxed commands may not read. Combined with
	// paths from Read deny rules.
	DenyRead []string `json:"denyRead,omitzero"`
	// AllowRead lists paths inside DenyRead that may be read again.
	AllowRead []string `json:"allowRead,omitzero"`
	// AllowManagedReadPathsOnly, when true in managed settings, uses only
	// managed-settings AllowRead paths.
	AllowManagedReadPathsOnly bool `json:"allowManagedReadPathsOnly,omitempty"`
	// Disabled (macOS and Linux only) turns off filesystem isolation while
	// keeping network isolation, which also drops DenyRead and credential
	// file denies. Default: false. nil keeps the value from the settings.
	Disabled *bool `json:"disabled,omitempty"`
}

// SandboxCredentialFileEntry is a credential file or directory to protect
// from sandboxed commands.
type SandboxCredentialFileEntry struct {
	// Path to the file or directory. Required.
	Path string `json:"path"`
	// Mode is required. "deny" blocks reads; "mask" shows sandboxed commands
	// a placeholder that the proxy swaps for the real value on the way out
	// (on macOS and Windows, "mask" works like "deny"). The fields below
	// apply to "mask" only.
	Mode string `json:"mode"`
	// Extract is a regex whose first group marks each value to mask, instead
	// of masking the whole file.
	Extract string `json:"extract,omitempty"`
	// OnExtractNoMatch is what to do when nothing matches: "warn" (default)
	// leaves the file readable, "deny" blocks reading it, and "error" stops
	// at sandbox setup.
	OnExtractNoMatch string `json:"onExtractNoMatch,omitempty"`
	// Decode set to "jwt" masks JSON Web Tokens.
	Decode string `json:"decode,omitempty"`
	// MaskClaims lists token claims to mask instead of the whole token.
	// Requires Decode.
	MaskClaims []string `json:"maskClaims,omitzero"`
	// MaskDuplicates also masks copies of each value found elsewhere in the
	// file.
	MaskDuplicates bool `json:"maskDuplicates,omitempty"`
	// InjectHosts lists hosts the real value is sent to.
	InjectHosts []string `json:"injectHosts,omitzero"`
}

// SandboxCredentialEnvVarEntry is an environment variable to protect from
// sandboxed commands.
type SandboxCredentialEnvVarEntry struct {
	// Name of the variable. Required.
	Name string `json:"name"`
	// Mode is required. "deny" unsets the variable; "mask" shows sandboxed
	// commands a placeholder that the proxy swaps for the real value on the
	// way out. The fields below apply to "mask" only.
	Mode string `json:"mode"`
	// Extract is a regex whose first group marks each value to mask, instead
	// of masking the whole value.
	Extract string `json:"extract,omitempty"`
	// OnExtractNoMatch is what to do when nothing matches: "warn" (default)
	// leaves the variable unmasked, "deny" unsets it, and "error" stops at
	// sandbox setup. With Decode, only "warn" is accepted.
	OnExtractNoMatch string `json:"onExtractNoMatch,omitempty"`
	// Decode set to "jwt" masks a JSON Web Token. Cannot be combined with
	// Extract.
	Decode string `json:"decode,omitempty"`
	// MaskClaims lists token claims to mask instead of the whole token.
	// Requires Decode.
	MaskClaims []string `json:"maskClaims,omitzero"`
	// InjectHosts lists hosts the real value is sent to.
	InjectHosts []string `json:"injectHosts,omitzero"`
}

// SandboxAWSPair names the masked environment variables that together hold
// one AWS credential.
type SandboxAWSPair struct {
	AccessKeyIDVar     string `json:"accessKeyIdVar"`
	SecretAccessKeyVar string `json:"secretAccessKeyVar"`
	SessionTokenVar    string `json:"sessionTokenVar,omitempty"`
}

// SandboxSigV4Config says how to handle AWS requests the proxy cannot
// re-sign: "deny" (the default) refuses the request, "passthrough" forwards it
// without re-signing.
type SandboxSigV4Config struct {
	// Streaming covers streaming uploads with per-chunk signatures.
	Streaming string `json:"streaming,omitempty"`
	// Presigned covers presigned URLs.
	Presigned string `json:"presigned,omitempty"`
	// SigV4A covers SigV4A asymmetric signatures.
	SigV4A string `json:"sigv4a,omitempty"`
}

// SandboxCredentialsConfig lists credentials to hide from sandboxed commands.
type SandboxCredentialsConfig struct {
	// Preset "standard" (the default) keeps sandboxed commands from reading
	// well-known credential stores, such as ~/.ssh and ~/.aws; "none" turns
	// that off. Needs Claude Code 2.1.341 or later.
	Preset string `json:"preset,omitempty"`
	// Files lists credential files or directories to protect.
	Files []SandboxCredentialFileEntry `json:"files,omitzero"`
	// EnvVars lists environment variables to protect.
	EnvVars []SandboxCredentialEnvVarEntry `json:"envVars,omitzero"`
	// AllowPlaintextInject allows the real value to be sent over plain HTTP.
	AllowPlaintextInject bool `json:"allowPlaintextInject,omitempty"`
	// AWSPairs lists masked variables that form one AWS credential, for
	// variable names other than the standard AWS ones.
	AWSPairs []SandboxAWSPair `json:"awsPairs,omitzero"`
	// SigV4 says how to handle AWS requests the proxy cannot re-sign.
	SigV4 *SandboxSigV4Config `json:"sigv4,omitempty"`
}

// SandboxRipgrepConfig is a custom ripgrep command.
type SandboxRipgrepConfig struct {
	Command string   `json:"command"`
	Args    []string `json:"args,omitzero"`
}

// SandboxIgnoreViolations lists sandbox violations to leave unreported.
//
// It maps a command pattern to a list of strings. A violation is left
// unreported when the command's text contains the pattern and the
// violation's text contains one of the strings. The pattern "*" matches every
// command. Both checks are plain substring matches, not globs.
//
// Example: {"*": {"/etc/hosts"}} leaves violations that mention /etc/hosts
// unreported for every command. This only affects which violations are
// reported, not what the sandbox blocks.
type SandboxIgnoreViolations = map[string][]string

// SandboxSettings controls the sandbox Claude Code runs Bash commands in:
// whether it is on, and what sandboxed commands may read, write and reach.
//
// These settings apply to sandboxed commands only. Claude Code's own tools,
// such as Read, Edit and WebFetch, follow permission rules, and Read and Edit
// rules also add to the sandbox's filesystem lists.
type SandboxSettings struct {
	Enabled bool `json:"enabled,omitempty"`
	// FailIfUnavailable makes startup fail when Enabled is true but the
	// sandbox cannot start, instead of running commands unsandboxed with a
	// warning.
	FailIfUnavailable bool `json:"failIfUnavailable,omitempty"`
	// AutoAllowBashIfSandboxed auto-approves bash commands when sandboxed.
	// nil means Claude Code's default, which is true.
	AutoAllowBashIfSandboxed *bool `json:"autoAllowBashIfSandboxed,omitempty"`
	// ExcludedCommands run outside the sandbox (e.g. "git", "docker").
	ExcludedCommands []string `json:"excludedCommands,omitzero"`
	// AllowUnsandboxedCommands lets commands bypass the sandbox via
	// dangerouslyDisableSandbox. nil means Claude Code's default, which is
	// true; point it at false to require the sandbox for every command not in
	// ExcludedCommands.
	AllowUnsandboxedCommands *bool                 `json:"allowUnsandboxedCommands,omitempty"`
	Network                  *SandboxNetworkConfig `json:"network,omitempty"`
	// Filesystem limits what sandboxed commands may read and write.
	Filesystem *SandboxFilesystemConfig `json:"filesystem,omitempty"`
	// Credentials lists credential files and environment variables to hide
	// from sandboxed commands.
	Credentials               *SandboxCredentialsConfig `json:"credentials,omitempty"`
	IgnoreViolations          SandboxIgnoreViolations   `json:"ignoreViolations,omitempty"`
	EnableWeakerNestedSandbox bool                      `json:"enableWeakerNestedSandbox,omitempty"`
	// EnableWeakerNetworkIsolation (macOS only) allows access to the trustd
	// service, which some tools need to check TLS certificates through a
	// custom proxy. Reduces security.
	EnableWeakerNetworkIsolation bool `json:"enableWeakerNetworkIsolation,omitempty"`
	// AllowAppleEvents (macOS only) allows sandboxed commands to send Apple
	// Events, which lets them launch applications outside the sandbox.
	AllowAppleEvents bool `json:"allowAppleEvents,omitempty"`
	// Ripgrep is a custom ripgrep command.
	Ripgrep *SandboxRipgrepConfig `json:"ripgrep,omitempty"`
}

// ContentBlock represents a content block in messages.
type ContentBlock interface {
	isContentBlock()
}

// TextBlock represents a text content block.
type TextBlock struct {
	Text string `json:"text"`
}

func (TextBlock) isContentBlock() {}

// ThinkingBlock represents a thinking content block.
type ThinkingBlock struct {
	Thinking  string `json:"thinking"`
	Signature string `json:"signature"`
}

func (ThinkingBlock) isContentBlock() {}

// ToolUseBlock represents a tool use content block.
type ToolUseBlock struct {
	ID    string         `json:"id"`
	Name  string         `json:"name"`
	Input map[string]any `json:"input"`
}

func (ToolUseBlock) isContentBlock() {}

// ToolResultBlock represents a tool result content block.
type ToolResultBlock struct {
	ToolUseID string `json:"tool_use_id"`
	Content   any    `json:"content,omitempty"` // string or []map[string]any
	IsError   *bool  `json:"is_error,omitempty"`
}

func (ToolResultBlock) isContentBlock() {}

// ServerToolName names a server-side tool.
type ServerToolName = string

const (
	ServerToolAdvisor                 ServerToolName = "advisor"
	ServerToolWebSearch               ServerToolName = "web_search"
	ServerToolWebFetch                ServerToolName = "web_fetch"
	ServerToolCodeExecution           ServerToolName = "code_execution"
	ServerToolBashCodeExecution       ServerToolName = "bash_code_execution"
	ServerToolTextEditorCodeExecution ServerToolName = "text_editor_code_execution"
	ServerToolToolSearchToolRegex     ServerToolName = "tool_search_tool_regex"
	ServerToolToolSearchToolBM25      ServerToolName = "tool_search_tool_bm25"
)

// ServerToolUseBlock is a server-side tool use block (e.g. advisor,
// web_search, web_fetch). The API executes these tools on the model's behalf,
// so the caller never needs to return a result. Branch on Name to know which
// server tool was invoked.
type ServerToolUseBlock struct {
	ID    string         `json:"id"`
	Name  ServerToolName `json:"name"`
	Input map[string]any `json:"input"`
}

func (ServerToolUseBlock) isContentBlock() {}

// ServerToolResultBlock is the result block returned for a server-side tool
// call. Content is the raw object from the API; inspect Content["type"] for
// a specific server tool's result schema.
type ServerToolResultBlock struct {
	ToolUseID string         `json:"tool_use_id"`
	Content   map[string]any `json:"content"`
}

func (ServerToolResultBlock) isContentBlock() {}

// ImageSource represents the source of an image content block.
type ImageSource struct {
	Type      string `json:"type"`       // "base64"
	MediaType string `json:"media_type"` // e.g. "image/png", "image/jpeg", "image/gif", "image/webp"
	Data      string `json:"data"`       // base64-encoded image data
}

// ImageBlock represents an image content block.
type ImageBlock struct {
	Source ImageSource `json:"source"`
}

func (ImageBlock) isContentBlock() {}

// MarshalJSON implements json.Marshaler for ImageBlock so the "type" field is included.
func (b ImageBlock) MarshalJSON() ([]byte, error) {
	type imageBlockJSON struct {
		Type   string      `json:"type"`
		Source ImageSource `json:"source"`
	}
	return json.Marshal(imageBlockJSON{Type: string(ContentBlockTypeImage), Source: b.Source})
}

// Message represents a message in the conversation.
type Message interface {
	isMessage()
}

// MessageOriginKind enumerates known values of MessageOrigin.Kind. Newer CLI
// versions may emit kinds not listed here; treat anything unrecognized as
// "not human".
type MessageOriginKind = string

const (
	MessageOriginHuman            MessageOriginKind = "human"
	MessageOriginChannel          MessageOriginKind = "channel"
	MessageOriginPeer             MessageOriginKind = "peer"
	MessageOriginTaskNotification MessageOriginKind = "task-notification"
	MessageOriginCoordinator      MessageOriginKind = "coordinator"
	MessageOriginUnclassified     MessageOriginKind = "unclassified"
	MessageOriginObserver         MessageOriginKind = "observer"
	MessageOriginAutoContinuation MessageOriginKind = "auto-continuation"
	MessageOriginObserverActivity MessageOriginKind = "observer-activity"
)

// Values of MessageOrigin.Subkind for kind "task-notification".
const (
	TaskNotificationOriginScheduledTrigger = "scheduled-trigger"
	TaskNotificationOriginPeerSendMessage  = "peer-send-message"
)

// MessageOrigin is the provenance of a user-role message, and — on a
// ResultMessage — of the message that triggered that turn.
//
// In streaming-input mode a single connection interleaves the turns you send
// with turns the session injects on its own (background-task notifications,
// scheduled-task prompts, MCP channel messages, messages relayed from peer
// sessions, ...). Origin tells you what started a turn. It does not tell you
// whether a ResultMessage covers your prompt: send each prompt with a "uuid"
// (see ClaudeSDKClient.SendMessage) and look for it in
// ResultMessage.UserMessageUUID / UserMessageUUIDs.
//
// Only Kind is always present; the remaining fields depend on Kind. Raw holds
// the object as received from the CLI, including undocumented keys.
type MessageOrigin struct {
	// Kind is the discriminator. See MessageOriginKind.
	Kind MessageOriginKind `json:"kind"`
	// Server is, for kind "channel", the MCP server the message arrived on.
	Server string `json:"server,omitempty"`
	// From is, for kind "peer"/"observer", the sender address. Sender-asserted:
	// use it for routing/display, never as proof of identity.
	From string `json:"from,omitempty"`
	// Name is, for kind "peer", the sender display name (normalized by the CLI).
	Name string `json:"name,omitempty"`
	// FromSession is, for kind "peer", the sender's host-openable session id.
	FromSession string `json:"fromSession,omitempty"`
	// SenderTaskID is, for kind "peer"/"observer", the task id of the
	// in-process background subagent that sent this message.
	SenderTaskID string `json:"senderTaskId,omitempty"`
	// Body is, for kind "peer", the decoded message body with the peer
	// envelope stripped.
	Body string `json:"body,omitempty"`
	// VerifiedPeerPid is, for kind "peer", the kernel-verified pid of the
	// process that connected to this session's local messaging socket.
	VerifiedPeerPid *int `json:"verifiedPeerPid,omitempty"`
	// Subkind is, for kind "task-notification", "scheduled-trigger" or
	// "peer-send-message" when applicable.
	Subkind string `json:"subkind,omitempty"`
	// Raw is the origin object exactly as received from the CLI.
	Raw map[string]any `json:"-"`
}

// UnmarshalJSON keeps the raw object alongside the typed fields.
func (o *MessageOrigin) UnmarshalJSON(data []byte) error {
	type plain MessageOrigin
	var p plain
	if err := json.Unmarshal(data, &p); err != nil {
		// A known field with an unexpected type must not drop the origin:
		// keep what decoded and pass the raw object through.
		var typeErr *json.UnmarshalTypeError
		if !errors.As(err, &typeErr) {
			return err
		}
	}
	var raw map[string]any
	if err := json.Unmarshal(data, &raw); err != nil {
		return err
	}
	*o = MessageOrigin(p)
	o.Raw = raw
	return nil
}

// UserMessage represents a user message.
type UserMessage struct {
	Content         any    `json:"content"` // string or []ContentBlock
	UUID            string `json:"uuid,omitempty"`
	ParentToolUseID string `json:"parent_tool_use_id,omitempty"`
	// ToolUseResult is the tool's own result, passed through as the CLI sent
	// it. Often a map[string]any for built-in tools, but it can be a []any
	// (MCP tools) or a string (failed or denied calls), so check its type.
	ToolUseResult any `json:"tool_use_result,omitempty"`
	// Origin is the provenance of this message, or nil when the CLI did not
	// attribute it. Populated on injected turns (task notifications,
	// channel/peer messages, ...) and on user messages the CLI replays;
	// tool-result messages never carry it.
	Origin *MessageOrigin `json:"origin,omitempty"`
}

func (UserMessage) isMessage() {}

// GetContentBlocks returns content blocks if content is a slice.
func (m *UserMessage) GetContentBlocks() []ContentBlock {
	if blocks, ok := m.Content.([]ContentBlock); ok {
		return blocks
	}
	return nil
}

// GetContentString returns content as string if it is a string.
func (m *UserMessage) GetContentString() string {
	if s, ok := m.Content.(string); ok {
		return s
	}
	return ""
}

// AssistantMessageError represents error types for assistant messages.
type AssistantMessageError string

const (
	AssistantMessageErrorAuthFailed     AssistantMessageError = "authentication_failed"
	AssistantMessageErrorBilling        AssistantMessageError = "billing_error"
	AssistantMessageErrorRateLimit      AssistantMessageError = "rate_limit"
	AssistantMessageErrorInvalidRequest AssistantMessageError = "invalid_request"
	AssistantMessageErrorServer         AssistantMessageError = "server_error"
	AssistantMessageErrorUnknown        AssistantMessageError = "unknown"
)

// AssistantMessage represents an assistant message.
type AssistantMessage struct {
	Content         []ContentBlock        `json:"content"`
	Model           string                `json:"model"`
	ParentToolUseID string                `json:"parent_tool_use_id,omitempty"`
	Error           AssistantMessageError `json:"error,omitempty"`
	// Usage is the raw API usage object for this message, if reported.
	Usage map[string]any `json:"usage,omitempty"`
	// MessageID is the API message id (message.id).
	MessageID  string `json:"message_id,omitempty"`
	StopReason string `json:"stop_reason,omitempty"`
	SessionID  string `json:"session_id,omitempty"`
	UUID       string `json:"uuid,omitempty"`
	// UserMessageUUID is the uuid of the user message this turn is answering
	// (see ResultMessage.UserMessageUUID). Set on the first top-level
	// assistant message after that value is set or changes; empty on others.
	UserMessageUUID string `json:"user_message_uuid,omitempty"`
	// UserMessageUUIDs lists the uuid of every user message this turn has
	// taken in so far. Set on the same messages as UserMessageUUID, except
	// on older CLIs.
	UserMessageUUIDs []string `json:"user_message_uuids,omitempty"`
}

func (AssistantMessage) isMessage() {}

// SystemMessage represents a system message.
//
// For Subtype "init", Data is the session metadata frame described by
// SystemInitData; decode it with InitData.
type SystemMessage struct {
	Subtype string         `json:"subtype"`
	Data    map[string]any `json:"data"`
}

func (SystemMessage) isMessage() {}

// GetSystemMessage returns the base system message. Every typed system
// message (TaskStartedMessage, HookEventMessage, ...) embeds SystemMessage
// and so has this method, which lets callers handle them uniformly; see
// AsSystemMessage.
func (m *SystemMessage) GetSystemMessage() *SystemMessage { return m }

// AsSystemMessage returns the base SystemMessage of msg if msg is a
// SystemMessage or one of the typed system messages that embed it
// (TaskStartedMessage, TaskUpdatedMessage, HookEventMessage, ...).
func AsSystemMessage(msg Message) (*SystemMessage, bool) {
	if s, ok := msg.(interface{ GetSystemMessage() *SystemMessage }); ok {
		return s.GetSystemMessage(), true
	}
	return nil, false
}

// SystemInitMcpServer is an MCP server listed in SystemInitData.
type SystemInitMcpServer struct {
	Name   string `json:"name"`
	Status string `json:"status"`
	// Source is where the server definition came from: "sdk", "plugin", or
	// a config scope such as "user" or "project". Empty on older CLIs.
	Source string `json:"source,omitempty"`
}

// SystemInitPlugin is a loaded plugin listed in SystemInitData.
type SystemInitPlugin struct {
	Name    string `json:"name"`
	Path    string `json:"path"`
	Version string `json:"version,omitempty"`
}

// SystemInitPluginError is a plugin load failure listed in SystemInitData.
type SystemInitPluginError struct {
	// Plugin is "name@marketplace", or a positional tag such as "inline[0]".
	Plugin string `json:"plugin"`
	// Type is the failure category from an open set (e.g. "path-not-found").
	Type    string `json:"type"`
	Message string `json:"message"`
	Path    string `json:"path,omitempty"`
}

// FastModeState is the fast mode state reported in SystemInitData:
// "off", "cooldown" or "on".
type FastModeState = string

// SystemInitData is the shape of SystemMessage.Data for a system/init message.
//
// The CLI emits this session metadata at the start of each turn. The parser
// does not validate the payload, so this describes what the CLI sends rather
// than a guarantee.
type SystemInitData struct {
	Type      string   `json:"type"`
	Subtype   string   `json:"subtype"`
	UUID      string   `json:"uuid"`
	SessionID string   `json:"session_id"`
	Agents    []string `json:"agents,omitempty"`
	// APIKeySource is where the API credential came from: "ANTHROPIC_API_KEY",
	// "apiKeyHelper", "/login managed key", or "none".
	APIKeySource      string                `json:"apiKeySource"`
	Betas             []string              `json:"betas,omitempty"`
	ClaudeCodeVersion string                `json:"claude_code_version"`
	Cwd               string                `json:"cwd"`
	Tools             []string              `json:"tools"`
	McpServers        []SystemInitMcpServer `json:"mcp_servers"`
	Model             string                `json:"model"`
	PermissionMode    PermissionMode        `json:"permissionMode"`
	SlashCommands     []string              `json:"slash_commands"`
	// TerminalSlashCommands are entries of SlashCommands bound to the local
	// terminal (e.g. exit). Present only when non-empty.
	TerminalSlashCommands []string                `json:"terminal_slash_commands,omitempty"`
	OutputStyle           string                  `json:"output_style"`
	Skills                []string                `json:"skills"`
	Plugins               []SystemInitPlugin      `json:"plugins"`
	PluginErrors          []SystemInitPluginError `json:"plugin_errors,omitempty"`
	FastModeState         FastModeState           `json:"fast_mode_state,omitempty"`
	// FastModeDisabledReason names the check that blocks fast mode.
	FastModeDisabledReason string `json:"fast_mode_disabled_reason,omitempty"`
	// Capabilities lists protocol capabilities this CLI supports (e.g.
	// "interrupt_receipt_v1") for feature detection. Open set; absent on
	// CLIs before 2.1.205.
	Capabilities []string `json:"capabilities,omitempty"`
}

// InitData decodes Data as SystemInitData. It returns an error if the
// message is not a system/init message or the payload cannot be decoded.
func (m *SystemMessage) InitData() (*SystemInitData, error) {
	if m.Subtype != "init" {
		return nil, fmt.Errorf("system message subtype is %q, not \"init\"", m.Subtype)
	}
	raw, err := json.Marshal(m.Data)
	if err != nil {
		return nil, err
	}
	var data SystemInitData
	if err := json.Unmarshal(raw, &data); err != nil {
		return nil, err
	}
	return &data, nil
}

// Usage represents token usage information from the Anthropic API.
type Usage struct {
	InputTokens              int `json:"input_tokens"`
	OutputTokens             int `json:"output_tokens"`
	CacheCreationInputTokens int `json:"cache_creation_input_tokens,omitempty"`
	CacheReadInputTokens     int `json:"cache_read_input_tokens,omitempty"`
}

// ModelUsage is the per-model token usage and cost breakdown, passed through
// verbatim from the CLI's modelUsage field (camelCase keys).
type ModelUsage struct {
	InputTokens              int     `json:"inputTokens"`
	OutputTokens             int     `json:"outputTokens"`
	CacheReadInputTokens     int     `json:"cacheReadInputTokens"`
	CacheCreationInputTokens int     `json:"cacheCreationInputTokens"`
	WebSearchRequests        int     `json:"webSearchRequests"`
	CostUSD                  float64 `json:"costUSD"`
	ContextWindow            int     `json:"contextWindow"`
	MaxOutputTokens          int     `json:"maxOutputTokens"`
	// CanonicalModel is the canonical model id used for the pricing lookup
	// (e.g. "claude-opus-4-7"). May differ from the map key.
	CanonicalModel string `json:"canonicalModel,omitempty"`
	// Provider is the API provider that served this model ("firstParty",
	// "bedrock", "vertex", "foundry", ...).
	Provider string `json:"provider,omitempty"`
}

// DeferredToolUse is a tool use that was deferred by a PreToolUse hook
// returning permissionDecision "defer". The run stops and the result message
// carries the deferred call so the caller can decide whether to resume.
type DeferredToolUse struct {
	ID    string         `json:"id"`
	Name  string         `json:"name"`
	Input map[string]any `json:"input"`
}

// ResultMessage is the final message of a turn, with cost and usage
// information.
type ResultMessage struct {
	Subtype           string                `json:"subtype"`
	DurationMs        int                   `json:"duration_ms"`
	DurationAPIMs     int                   `json:"duration_api_ms"`
	IsError           bool                  `json:"is_error"`
	NumTurns          int                   `json:"num_turns"`
	SessionID         string                `json:"session_id"`
	StopReason        string                `json:"stop_reason,omitempty"`
	TotalCostUSD      *float64              `json:"total_cost_usd,omitempty"`
	Usage             *Usage                `json:"usage,omitempty"`
	Result            string                `json:"result,omitempty"`
	StructuredOutput  json.RawMessage       `json:"structured_output,omitempty"`
	ModelUsage        map[string]ModelUsage `json:"modelUsage,omitempty"`
	PermissionDenials []any                 `json:"permission_denials,omitempty"`
	// DeferredToolUse is set when a PreToolUse hook deferred a tool call.
	DeferredToolUse *DeferredToolUse `json:"deferred_tool_use,omitempty"`
	Errors          []string         `json:"errors,omitempty"`
	// APIErrorStatus is the HTTP status code (e.g. 429, 500, 529) of the
	// failing API call when IsError is true and Subtype is "success". Safe to
	// log (no message content).
	APIErrorStatus *int   `json:"api_error_status,omitempty"`
	UUID           string `json:"uuid,omitempty"`
	// TerminalReason says why the query loop terminated (e.g. "completed",
	// "max_turns", "aborted_streaming"). "aborted_streaming" or
	// "aborted_tools" means the turn was cancelled via Interrupt. Empty when
	// the CLI did not report one.
	TerminalReason string `json:"terminal_reason,omitempty"`
	// Origin is the origin of the user message that triggered this turn.
	// See MessageOrigin.
	Origin *MessageOrigin `json:"origin,omitempty"`
	// UserMessageUUID is the uuid of the user message that started this
	// turn (the last one, if several were merged to start it). Covers only
	// messages sent with a top-level "uuid" (see ClaudeSDKClient.SendMessage).
	// Set on error results too, so check TerminalReason and IsError before
	// treating the message as answered.
	UserMessageUUID string `json:"user_message_uuid,omitempty"`
	// UserMessageUUIDs lists the uuid of every user message this turn took
	// in, in order (at most 64).
	UserMessageUUIDs []string `json:"user_message_uuids,omitempty"`
}

func (ResultMessage) isMessage() {}

// UnmarshalStructuredOutput decodes the structured output of a ResultMessage
// into the specified type T.
func UnmarshalStructuredOutput[T any](msg *ResultMessage) (*T, error) {
	if msg.StructuredOutput == nil {
		return nil, fmt.Errorf("no structured output")
	}
	var v T
	if err := json.Unmarshal(msg.StructuredOutput, &v); err != nil {
		return nil, err
	}
	return &v, nil
}

// StreamEvent represents a stream event for partial message updates.
type StreamEvent struct {
	UUID            string         `json:"uuid"`
	SessionID       string         `json:"session_id"`
	Event           map[string]any `json:"event"`
	ParentToolUseID string         `json:"parent_tool_use_id,omitempty"`
	// UserMessageUUID is the uuid of the user message this turn is answering.
	// Set on the first top-level non-ping event after that value is set or
	// changes; empty on others.
	UserMessageUUID string `json:"user_message_uuid,omitempty"`
	// UserMessageUUIDs lists the uuid of every user message this turn has
	// taken in so far.
	UserMessageUUIDs []string `json:"user_message_uuids,omitempty"`
}

func (StreamEvent) isMessage() {}

// RateLimitInfo represents rate limit status emitted by the CLI.
//
// Status is "allowed" (within the limit), "allowed_warning" (approaching the
// limit) or "rejected" (the limit has been hit).
type RateLimitInfo struct {
	Status                string         `json:"status"`
	ResetsAt              *int64         `json:"resetsAt,omitempty"`
	RateLimitType         string         `json:"rateLimitType,omitempty"`
	Utilization           *float64       `json:"utilization,omitempty"`
	OverageStatus         string         `json:"overageStatus,omitempty"`
	OverageResetsAt       *int64         `json:"overageResetsAt,omitempty"`
	OverageDisabledReason string         `json:"overageDisabledReason,omitempty"`
	Raw                   map[string]any `json:"-"`
}

// RateLimitEvent represents a rate limit event emitted by the CLI.
type RateLimitEvent struct {
	RateLimitInfo RateLimitInfo `json:"rate_limit_info"`
	UUID          string        `json:"uuid"`
	SessionID     string        `json:"session_id"`
}

func (RateLimitEvent) isMessage() {}

// ConversationResetMessage is emitted when the session's conversation is
// replaced without ending the connection — e.g. after /clear.
//
// A reset clears the conversation history and zeroes the running totals
// reported on subsequent ResultMessages (e.g. TotalCostUSD). If you
// accumulate those totals across a long-lived session, snapshot them when
// this message arrives.
type ConversationResetMessage struct {
	// NewConversationID is an opaque identifier for the fresh conversation.
	// It is not the session_id of subsequent messages.
	NewConversationID string `json:"new_conversation_id"`
	UUID              string `json:"uuid"`
	// SessionID is the ID of the session that was reset (the outgoing one).
	SessionID string `json:"session_id"`
}

func (ConversationResetMessage) isMessage() {}

// TaskUsage represents usage statistics in task_progress / task_notification messages.
type TaskUsage struct {
	TotalTokens int `json:"total_tokens"`
	ToolUses    int `json:"tool_uses"`
	DurationMs  int `json:"duration_ms"`
}

// TaskStartedMessage is emitted when a task starts.
// Embeds SystemMessage so existing SystemMessage consumers keep working.
type TaskStartedMessage struct {
	SystemMessage
	TaskID      string `json:"task_id"`
	Description string `json:"description"`
	UUID        string `json:"uuid"`
	SessionID   string `json:"session_id"`
	ToolUseID   string `json:"tool_use_id,omitempty"`
	TaskType    string `json:"task_type,omitempty"`
}

// TaskProgressMessage is emitted while a task is in progress.
type TaskProgressMessage struct {
	SystemMessage
	TaskID       string    `json:"task_id"`
	Description  string    `json:"description"`
	Usage        TaskUsage `json:"usage"`
	UUID         string    `json:"uuid"`
	SessionID    string    `json:"session_id"`
	ToolUseID    string    `json:"tool_use_id,omitempty"`
	LastToolName string    `json:"last_tool_name,omitempty"`
}

// TaskNotificationStatus represents the status of a task_notification message.
type TaskNotificationStatus string

const (
	TaskNotificationCompleted TaskNotificationStatus = "completed"
	TaskNotificationFailed    TaskNotificationStatus = "failed"
	TaskNotificationStopped   TaskNotificationStatus = "stopped"
)

// TaskNotificationMessage is emitted when a task completes, fails, or is stopped.
//
// Not every terminal task emits this message: background tasks may report
// completion only via a TaskUpdatedMessage whose status is terminal. Clear
// tracked task IDs on a terminal status from either message (see
// IsTerminalTaskStatus).
type TaskNotificationMessage struct {
	SystemMessage
	TaskID     string                 `json:"task_id"`
	Status     TaskNotificationStatus `json:"status"`
	OutputFile string                 `json:"output_file"`
	Summary    string                 `json:"summary"`
	UUID       string                 `json:"uuid"`
	SessionID  string                 `json:"session_id"`
	ToolUseID  string                 `json:"tool_use_id,omitempty"`
	Usage      *TaskUsage             `json:"usage,omitempty"`
}

// TaskUpdatedStatus is a status value reported inside a task_updated patch.
// pending/running/paused are non-terminal; completed/failed/killed are
// terminal. task_updated reports the raw "killed"; the CLI maps that to
// "stopped" only when it emits a task_notification.
type TaskUpdatedStatus string

const (
	TaskUpdatedPending   TaskUpdatedStatus = "pending"
	TaskUpdatedRunning   TaskUpdatedStatus = "running"
	TaskUpdatedPaused    TaskUpdatedStatus = "paused"
	TaskUpdatedCompleted TaskUpdatedStatus = "completed"
	TaskUpdatedFailed    TaskUpdatedStatus = "failed"
	TaskUpdatedKilled    TaskUpdatedStatus = "killed"
)

// IsTerminalTaskStatus reports whether status means the task has finished and
// should be cleared from any "active task" tracking. It spans both lifecycle
// vocabularies: task_notification reports "stopped" while task_updated
// reports the raw "killed".
func IsTerminalTaskStatus(status string) bool {
	switch status {
	case "completed", "failed", "stopped", "killed":
		return true
	}
	return false
}

// TaskUpdatedMessage is emitted when a background task's state changes.
//
// Patch carries the changed fields (e.g. status, end_time); when Status is
// terminal (see IsTerminalTaskStatus) the task has finished. A background
// task's terminal state can arrive only as a TaskUpdatedMessage with no
// accompanying TaskNotificationMessage — e.g. a task stopped via StopTask
// reports status "killed" here.
type TaskUpdatedMessage struct {
	SystemMessage
	TaskID string         `json:"task_id"`
	Patch  map[string]any `json:"patch"`
	// Status is Patch["status"], or empty if the patch carries no status.
	Status    TaskUpdatedStatus `json:"status,omitempty"`
	SessionID string            `json:"session_id,omitempty"`
	UUID      string            `json:"uuid,omitempty"`
}

// MirrorErrorMessage is emitted when a SessionStore.Append call fails.
//
// Non-fatal — the local-disk transcript is already durable, so the session
// continues unaffected. The failed batch has been dropped (retries exhausted,
// or a single attempt timed out), so the external store may be missing it.
// Subtype is "mirror_error".
type MirrorErrorMessage struct {
	SystemMessage
	Key   *SessionKey `json:"key,omitempty"`
	Error string      `json:"error"`
}

// HookEventMessage is a hook lifecycle event emitted by the CLI when
// ClaudeAgentOptions.IncludeHookEvents is enabled (SessionStart and Setup
// hook events are emitted regardless).
//
// Subtype is "hook_started" when a hook begins executing or "hook_response"
// when it completes (the latter carries output, exit_code and outcome keys
// in Data).
type HookEventMessage struct {
	SystemMessage
	// HookEventName is the name of the hook event (e.g. "PreToolUse").
	HookEventName string `json:"hook_event_name"`
	SessionID     string `json:"session_id,omitempty"`
	UUID          string `json:"uuid,omitempty"`
}

// OutputFormat represents the output format configuration for Claude.
type OutputFormat struct {
	Type   string             `json:"type"`
	Schema *jsonschema.Schema `json:"schema,omitempty"`
}

// ClaudeAgentOptions represents options for the Claude agent.
type ClaudeAgentOptions struct {
	// Tools specifies the base set of built-in tools. Can be []string, *ToolsPreset, or nil.
	// An empty []string disables all built-in tools.
	Tools any `json:"-"`
	// AllowedTools are auto-allowed without prompting. Passing "Skill" here
	// is deprecated; use Skills instead.
	AllowedTools []string `json:"allowed_tools,omitempty"`
	// SystemPrompt is a string, *SystemPromptPreset, *SystemPromptCustom,
	// *SystemPromptFile, or nil (no system prompt).
	SystemPrompt   any                         `json:"system_prompt,omitempty"`
	McpServers     map[string]*McpServerConfig `json:"mcp_servers,omitempty"`
	McpServersPath string                      `json:"-"` // Alternative: path to MCP config file or inline JSON
	// StrictMcpConfig, when true, makes the CLI use only the MCP servers
	// passed via McpServers / McpServersPath, ignoring project, user and
	// plugin MCP configurations (--strict-mcp-config).
	StrictMcpConfig bool           `json:"strict_mcp_config,omitempty"`
	PermissionMode  PermissionMode `json:"permission_mode,omitempty"`
	// ContinueConversation continues the most recent conversation in the
	// current directory. Mutually exclusive with Resume.
	ContinueConversation bool `json:"continue_conversation,omitempty"`
	// Resume is the session ID to resume.
	Resume       string   `json:"resume,omitempty"`
	MaxTurns     *int     `json:"max_turns,omitempty"`
	MaxBudgetUSD *float64 `json:"max_budget_usd,omitempty"`
	// DisallowedTools are removed from the model's context.
	DisallowedTools []string `json:"disallowed_tools,omitempty"`
	Model           string   `json:"model,omitempty"`
	FallbackModel   string   `json:"fallback_model,omitempty"`
	// Betas specifies SDK beta features. See https://docs.anthropic.com/en/api/beta-headers
	Betas                    []SdkBeta `json:"-"`
	PermissionPromptToolName string    `json:"permission_prompt_tool_name,omitempty"`
	Cwd                      string    `json:"cwd,omitempty"`
	CLIPath                  string    `json:"cli_path,omitempty"`
	// Settings is a path to an additional settings JSON file, or an inline
	// JSON string. When Sandbox is also set, the settings are merged with the
	// sandbox settings (a path is read relative to Cwd); settings that
	// cannot be loaded make Connect fail with a CLIConnectionError.
	Settings string   `json:"settings,omitempty"`
	AddDirs  []string `json:"add_dirs,omitempty"`
	// Env holds environment variables for the CLI subprocess, merged over the
	// parent process's environment (CLAUDECODE is dropped from the inherited
	// set). The SDK also sets CLAUDE_CODE_ENTRYPOINT (overridable here) and
	// CLAUDE_AGENT_SDK_VERSION (not overridable).
	Env map[string]string `json:"env,omitempty"`
	// ExtraArgs passes arbitrary CLI flags (without "--"). Use nil values for
	// boolean flags.
	ExtraArgs     map[string]*string `json:"extra_args,omitempty"`
	MaxBufferSize *int               `json:"max_buffer_size,omitempty"`
	// StderrCallback receives each line the CLI writes to stderr.
	StderrCallback func(string) `json:"-"`
	// CanUseTool is a custom permission handler for tool calls that would
	// otherwise prompt the user. See CanUseToolFunc.
	CanUseTool CanUseToolFunc `json:"-"`
	// Hooks are hook callbacks keyed by event. Matchers on the same event are
	// dispatched concurrently by the CLI.
	Hooks map[HookEvent][]*HookMatcher `json:"-"`
	User  string                       `json:"user,omitempty"`
	// IncludePartialMessages emits StreamEvent messages during streaming.
	IncludePartialMessages bool `json:"include_partial_messages,omitempty"`
	// IncludeHookEvents makes the CLI emit hook lifecycle events
	// (PreToolUse, PostToolUse, Stop, ...) as HookEventMessage values in the
	// message stream. SessionStart and Setup hook events are emitted
	// regardless of this setting.
	IncludeHookEvents bool `json:"include_hook_events,omitempty"`
	// ForwardSubagentText forwards a subagent's text and thinking blocks as
	// messages in the stream (with ParentToolUseID set to the spawning Agent
	// tool_use id), not just its tool_use / tool_result blocks.
	ForwardSubagentText bool `json:"forward_subagent_text,omitempty"`
	// VerbatimPrompts delivers every user message the SDK sends exactly as
	// written: no @path file-mention expansion and no slash-command dispatch.
	// Use it when prompt text is assembled from content the end user did not
	// type, so an @/absolute/path inside it cannot make Claude Code read a
	// local file. While on, there is no per-message opt-out. Requires Claude
	// Code 2.1.248+; a warning is logged on older CLIs.
	VerbatimPrompts bool `json:"verbatim_prompts,omitempty"`
	// WaitForBackgroundAgents makes ClaudeSDKClient.ReceiveResponse wait for
	// background sub-agents.
	//
	// By default ReceiveResponse stops at the first ResultMessage. A sub-agent
	// Claude started in the background can still be running then. When it
	// finishes, Claude runs a turn of its own to handle the result, and that
	// turn's messages wait for the next read; if the app calls Close first,
	// the sub-agent is stopped and its work is lost.
	//
	// When true, ReceiveResponse keeps collecting messages, including those
	// later turns' ResultMessages, until Claude reports that it is idle. The
	// wait ends early if you send another prompt after the answer to yours has
	// arrived. It has no time limit while a background sub-agent or workflow
	// the SDK saw start is still running. Anything else that keeps Claude busy
	// between turns ends the wait once CLAUDE_CODE_PRINT_BG_WAIT_CEILING_MS
	// passes with no new turn starting (milliseconds, from Env and then the
	// process environment; 10 minutes by default, 0 for no limit). That clock
	// stops while Claude waits for CanUseTool to answer.
	//
	// This does not wait for a background shell command (Bash with
	// run_in_background). It needs Claude Code 2.1.284 or later, and has no
	// effect if CLAUDE_CODE_BG_TASKS_REPORT_RUNNING=0 or
	// CLAUDE_CODE_SDK_READS_SESSION_STATE=0 is set. To match results to
	// prompts, every prompt is sent with a uuid (a non-empty one you set is
	// kept). RunQuery ignores this option. It is read at connect.
	WaitForBackgroundAgents bool `json:"wait_for_background_agents,omitempty"`
	// AskWhenAutoModeCannotCheck asks CanUseTool about tool calls that auto
	// mode cannot check.
	//
	// Where auto mode's safety check isn't available, such as behind a gateway
	// that drops it, the CLI refuses the calls that need it. When true, it
	// sends them to CanUseTool instead, with
	// ToolPermissionContext.AutoModeUnchecked set. Turn this on only if a
	// person answers CanUseTool: a callback that allows everything would run
	// those calls with no check. Has no effect without CanUseTool. Requires
	// Claude Code 2.1.339 or later; older versions keep refusing the calls.
	AskWhenAutoModeCannotCheck bool `json:"ask_when_auto_mode_cannot_check,omitempty"`
	// ForkSession, when true, makes resumed sessions fork to a new session ID
	// rather than continuing the previous session. Use with Resume.
	ForkSession bool `json:"fork_session,omitempty"`
	// ResumeSessionAt, when resuming, loads the conversation only up to and
	// including the message with this UUID. Use with Resume (and usually
	// ForkSession) to branch from an earlier point.
	ResumeSessionAt string `json:"resume_session_at,omitempty"`
	// ResumeDropsTurn, with ResumeSessionAt, is the UUID of the user prompt
	// whose turn this truncating resume intends to discard. The CLI then
	// validates that every transcript entry after the ResumeSessionAt point
	// belongs to that turn, and refuses the resume otherwise; the refusal
	// surfaces as an error containing "Resume rejected by
	// --resume-drops-turn:". nil leaves the truncation unvalidated.
	ResumeDropsTurn *string                     `json:"resume_drops_turn,omitempty"`
	Agents          map[string]*AgentDefinition `json:"agents,omitempty"`
	// SettingSources controls which filesystem settings to load. nil loads
	// all sources (CLI default); an empty non-nil slice disables filesystem
	// settings entirely (SDK isolation mode). Must include "project" to load
	// CLAUDE.md files.
	SettingSources []SettingSource `json:"setting_sources,omitempty"`
	// Skills selects the skills enabled for the main session:
	//   - nil (default): no SDK auto-configuration; the CLI defaults apply.
	//   - SkillsAll ("all"): enable every discovered skill.
	//   - []string: enable only the listed skills (exact names, or
	//     "plugin:skill"). An empty slice suppresses every skill.
	// When set, the SDK adds the needed Skill rules to the allowed tools and
	// defaults SettingSources to user+project. This is a context filter, not
	// a sandbox.
	Skills any `json:"-"`
	// Sandbox configures the sandbox Bash commands run in.
	//
	// When Settings also has a "sandbox" block, this option is merged over it
	// key by key: a key set here replaces the value from Settings. The lists
	// Filesystem.DenyRead, Filesystem.DenyWrite, Network.DeniedDomains,
	// Credentials.Files and Credentials.EnvVars are combined instead, and
	// Ripgrep and Network.TLSTerminate are replaced whole. Values from
	// Settings that would defeat this option are dropped:
	//   - filesystem.disabled, when this option configures Filesystem,
	//     credential files or the "standard" credentials preset;
	//   - a filesystem.allowRead path at or inside one of this option's
	//     DenyRead, unless this option sets AllowRead;
	//   - network.httpProxyPort and socksProxyPort, when this option limits
	//     domains (AllowedDomains, DeniedDomains or StrictAllowlist) without
	//     setting that port.
	//
	// ExtraArgs["settings"] is used when Settings is empty, and is never sent
	// as a second --settings flag. When the settings come from a file, that
	// file is added to filesystem.denyWrite and gets an Edit ask rule (unless
	// the session starts in bypassPermissions mode), and its relative paths
	// are resolved from its folder; those that allow access are dropped when
	// this option lists any DenyRead path.
	Sandbox *SandboxSettings   `json:"sandbox,omitempty"`
	Plugins []*SdkPluginConfig `json:"plugins,omitempty"`
	// MaxThinkingTokens is deprecated. Use Thinking instead.
	MaxThinkingTokens *int `json:"max_thinking_tokens,omitempty"`
	// Thinking controls extended thinking behavior. Takes precedence over MaxThinkingTokens.
	Thinking ThinkingConfig `json:"-"`
	// Effort controls thinking depth. Valid values: "low", "medium", "high", "xhigh", "max".
	Effort *string `json:"-"`
	// Ultracode enables multi-agent Dynamic Workflow orchestration.
	// When true, {"ultracode": true} is merged into the JSON passed to --settings.
	// Conceptually this is the tier above Effort; requires a CLI build that supports it.
	Ultracode    bool          `json:"-"`
	OutputFormat *OutputFormat `json:"output_format,omitempty"`
	// EnableFileCheckpointing enables file checkpointing to track file changes.
	// When enabled, files can be rewound to their state at any user message.
	EnableFileCheckpointing bool `json:"-"`
	// Worktree creates a new git worktree for this session.
	// If non-nil, --worktree is passed. Empty string means auto-named worktree.
	Worktree *string `json:"-"`
	// Agent specifies the agent for the current session (maps to --agent CLI flag).
	// When set, SystemPrompt is ignored and --system-prompt is not passed.
	Agent string `json:"agent,omitempty"`
	// SessionID specifies a custom session ID (maps to --session-id CLI flag).
	// Must be a valid UUID. Cannot be used with ContinueConversation or Resume
	// unless ForkSession is also set.
	SessionID string `json:"session_id,omitempty"`
	// TaskBudget specifies the API-side task budget in tokens.
	TaskBudget *TaskBudget `json:"task_budget,omitempty"`
	// SessionStore mirrors session transcripts to an external store. Every
	// transcript line written locally is also passed to SessionStore.Append,
	// and Resume / ContinueConversation materialize the session from the
	// store when set.
	SessionStore SessionStore `json:"-"`
	// SessionStoreFlush controls when mirrored entries are flushed to
	// SessionStore: SessionStoreFlushBatched (default) or
	// SessionStoreFlushEager.
	SessionStoreFlush SessionStoreFlushMode `json:"-"`
	// LoadTimeout bounds each SessionStore Load / ListSubkeys / ListSessions
	// call during resume materialization. Zero means the default (60s).
	LoadTimeout time.Duration `json:"-"`
	// ClientApp identifies your app/library (e.g. "my-app/1.0.0") on API
	// requests. Sets CLAUDE_AGENT_SDK_CLIENT_APP for the CLI subprocess and
	// wins over a value in Env. Must be valid in an HTTP header. A pointer to
	// an empty string sends no identifier.
	ClientApp *string `json:"-"`
}

// ToolAnnotations represents annotations for an MCP tool.
type ToolAnnotations struct {
	ReadOnlyHint    *bool `json:"readOnlyHint,omitempty"`
	DestructiveHint *bool `json:"destructiveHint,omitempty"`
	IdempotentHint  *bool `json:"idempotentHint,omitempty"`
	OpenWorldHint   *bool `json:"openWorldHint,omitempty"`
	// MaxResultSizeChars caps the layer-2 tool-result spill threshold on the
	// CLI side. Forwarded via _meta (key "anthropic/maxResultSizeChars") to
	// bypass Zod annotation stripping.
	MaxResultSizeChars *int `json:"-"`
}

// hasValue reports whether at least one annotation hint is set.
func (a *ToolAnnotations) hasValue() bool {
	return a.ReadOnlyHint != nil || a.DestructiveHint != nil ||
		a.IdempotentHint != nil || a.OpenWorldHint != nil
}

// SdkMcpToolHandler is the handler function type for SDK MCP tools.
type SdkMcpToolHandler func(arguments map[string]any) ([]map[string]any, error)

// SdkMcpTool represents an SDK MCP tool definition.
type SdkMcpTool struct {
	Name        string             `json:"name"`
	Description string             `json:"description,omitempty"`
	InputSchema *jsonschema.Schema `json:"inputSchema,omitempty"`
	Handler     SdkMcpToolHandler  `json:"-"`
	Annotations *ToolAnnotations   `json:"annotations,omitempty"`
}

// SdkMcpServer represents an in-process SDK MCP server.
type SdkMcpServer struct {
	Name    string
	Version string
	Tools   []*SdkMcpTool
	mu      sync.RWMutex
}

// NewSdkMcpServer creates a new SDK MCP server.
func NewSdkMcpServer(name, version string) *SdkMcpServer {
	return &SdkMcpServer{
		Name:    name,
		Version: version,
	}
}

// AddTool adds a tool to the SDK MCP server.
func (s *SdkMcpServer) AddTool(tool *SdkMcpTool) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.Tools = append(s.Tools, tool)
}

// GetTools returns all tools from the SDK MCP server.
func (s *SdkMcpServer) GetTools() []*SdkMcpTool {
	s.mu.RLock()
	defer s.mu.RUnlock()
	tools := make([]*SdkMcpTool, len(s.Tools))
	copy(tools, s.Tools)
	return tools
}

// FindTool finds a tool by name.
func (s *SdkMcpServer) FindTool(name string) *SdkMcpTool {
	s.mu.RLock()
	defer s.mu.RUnlock()
	for i := range s.Tools {
		if s.Tools[i].Name == name {
			return s.Tools[i]
		}
	}
	return nil
}

// --- Control protocol wire types ---

// --- Outgoing envelope (SDK → CLI) ---

// controlRequestMessage is the top-level structure sent to the CLI for
// a control_request.
type controlRequestMessage struct {
	Type      MessageType `json:"type"`
	RequestID string      `json:"request_id"`
	Request   any         `json:"request"`
}

// --- Incoming envelope (CLI → SDK) ---

// controlResponseMessage is the top-level structure received from the CLI
// for a control_response.
type controlResponseMessage struct {
	Type     MessageType            `json:"type"`
	Response controlResponsePayload `json:"response"`
}

// controlResponsePayload is the "response" field inside a
// controlResponseMessage.
type controlResponsePayload struct {
	Subtype   ControlSubtype  `json:"subtype"`
	RequestID string          `json:"request_id"`
	Error     string          `json:"error,omitempty"`
	Response  json.RawMessage `json:"response,omitempty"`

	// err carries a typed error (e.g. *ResultError) when a pending request
	// is failed locally rather than by the CLI. Never serialized.
	err error
}

// --- Incoming control requests (CLI → SDK), dispatched by subtype ---

// subtypeEnvelope is used to peek at the subtype of a request payload.
type subtypeEnvelope struct {
	Subtype ControlSubtype `json:"subtype"`
}

type canUseToolRequest struct {
	Subtype               ControlSubtype      `json:"subtype"`
	ToolName              string              `json:"tool_name"`
	Input                 map[string]any      `json:"input"`
	PermissionSuggestions []*PermissionUpdate `json:"permission_suggestions,omitempty"`
	BlockedPath           string              `json:"blocked_path,omitempty"`
	DecisionReason        string              `json:"decision_reason,omitempty"`
	Title                 string              `json:"title,omitempty"`
	DisplayName           string              `json:"display_name,omitempty"`
	Description           string              `json:"description,omitempty"`
	AutoModeUnchecked     json.RawMessage     `json:"auto_mode_unchecked,omitempty"`
	ToolUseID             string              `json:"tool_use_id,omitempty"`
	AgentID               string              `json:"agent_id,omitempty"`
}

type hookCallbackRequest struct {
	Subtype    ControlSubtype `json:"subtype"`
	CallbackID string         `json:"callback_id"`
	Input      HookInput      `json:"input"`
	ToolUseID  string         `json:"tool_use_id,omitempty"`
}

type mcpMessageRequest struct {
	Subtype    ControlSubtype `json:"subtype"`
	ServerName string         `json:"server_name"`
	Message    jsonrpcRequest `json:"message"`
}

// --- JSONRPC types for SDK MCP server ---

// JSONRPC method names used in the MCP protocol.
const (
	jsonrpcMethodInitialize               = "initialize"
	jsonrpcMethodToolsList                = "tools/list"
	jsonrpcMethodToolsCall                = "tools/call"
	jsonrpcMethodNotificationsInitialized = "notifications/initialized"
)

type jsonrpcError struct {
	Code    int    `json:"code"`
	Message string `json:"message"`
}

// MCP initialize result.
type mcpInitializeResult struct {
	ProtocolVersion string          `json:"protocolVersion"`
	Capabilities    mcpCapabilities `json:"capabilities"`
	ServerInfo      mcpServerInfo   `json:"serverInfo"`
}

type mcpCapabilities struct {
	Tools map[string]any `json:"tools"`
}

type mcpServerInfo struct {
	Name    string `json:"name"`
	Version string `json:"version"`
}

// MCP tools/list result.
type mcpToolsListResult struct {
	Tools []mcpToolInfo `json:"tools"`
}

type mcpToolInfo struct {
	Name        string           `json:"name"`
	Description string           `json:"description,omitempty"`
	InputSchema any              `json:"inputSchema"`
	Annotations *ToolAnnotations `json:"annotations,omitempty"`
	Meta        map[string]any   `json:"_meta,omitempty"`
}

// MCP tools/call result. Note: MCP wire format uses "isError" (camelCase)
// but existing CLI has accepted "is_error"; emit both for compatibility.
type mcpToolCallResult struct {
	Content []map[string]any `json:"content"`
	IsError bool             `json:"isError,omitempty"`
}

type jsonrpcRequest struct {
	JSONRPC string          `json:"jsonrpc"`
	ID      any             `json:"id,omitempty"`
	Method  string          `json:"method"`
	Params  json.RawMessage `json:"params,omitempty"`
}

// mcpToolsCallParams is the params for a tools/call JSONRPC request.
type mcpToolsCallParams struct {
	Name      string         `json:"name"`
	Arguments map[string]any `json:"arguments,omitempty"`
}

type jsonrpcResponse struct {
	JSONRPC string        `json:"jsonrpc"`
	ID      any           `json:"id"`
	Result  any           `json:"result,omitempty"`
	Error   *jsonrpcError `json:"error,omitempty"`
}

// --- Control request responses (SDK → CLI, as the "response" payload) ---

type mcpMessageResponse struct {
	McpResponse *jsonrpcResponse `json:"mcp_response"`
}

// --- Outgoing control requests (SDK → CLI), dispatched by subtype ---

// hookMatcherConfig is the wire format for a hook matcher in the initialize request.
type hookMatcherConfig struct {
	Matcher         string   `json:"matcher,omitempty"`
	HookCallbackIDs []string `json:"hookCallbackIds"`
	Timeout         float64  `json:"timeout,omitempty"`
	OnFailure       string   `json:"onFailure,omitempty"`
}

type initializeRequest struct {
	Subtype                ControlSubtype                 `json:"subtype"`
	Hooks                  map[string][]hookMatcherConfig `json:"hooks"`
	Agents                 map[string]*AgentDefinition    `json:"agents,omitempty"`
	ExcludeDynamicSections *bool                          `json:"excludeDynamicSections,omitempty"`
	SystemPromptSnapshot   *bool                          `json:"systemPromptSnapshot,omitempty"`
	Skills                 *[]string                      `json:"skills,omitempty"`
	ForwardSubagentText    bool                           `json:"forwardSubagentText,omitempty"`

	AskWhenAutoModeCannotCheck bool `json:"askWhenAutoModeCannotCheck,omitempty"`
}

// initializeResponse holds the fields of the initialize response the SDK
// itself reads.
type initializeResponse struct {
	HookOnFailureSupported bool   `json:"hook_on_failure_supported"`
	HooksApplied           *bool  `json:"hooks_applied"`
	ResumesDeferredTool    bool   `json:"resumes_deferred_tool"`
	SessionState           string `json:"session_state"`
}

type interruptRequest struct {
	Subtype ControlSubtype `json:"subtype"`
}

type setPermissionModeRequest struct {
	Subtype ControlSubtype `json:"subtype"`
	Mode    string         `json:"mode"`
}

type setModelRequest struct {
	Subtype ControlSubtype `json:"subtype"`
	Model   any            `json:"model"`
}

type mcpStatusRequest struct {
	Subtype ControlSubtype `json:"subtype"`
}

type rewindFilesRequest struct {
	Subtype       ControlSubtype `json:"subtype"`
	UserMessageID string         `json:"user_message_id"`
}

type contextUsageRequest struct {
	Subtype ControlSubtype `json:"subtype"`
}

type mcpReconnectRequest struct {
	Subtype    ControlSubtype `json:"subtype"`
	ServerName string         `json:"serverName"`
}

type mcpToggleRequest struct {
	Subtype    ControlSubtype `json:"subtype"`
	ServerName string         `json:"serverName"`
	Enabled    bool           `json:"enabled"`
}

type stopTaskRequest struct {
	Subtype ControlSubtype `json:"subtype"`
	TaskID  string         `json:"task_id"`
}

// --- MCP config for CLI flags ---

// mcpServersConfig is the wrapper passed to --mcp-config as JSON.
type mcpServersConfig struct {
	McpServers map[string]*McpServerConfig `json:"mcpServers"`
}

// --- Outgoing user message (SDK → CLI) ---

// userInputMessage is the message sent to the CLI when the user provides a prompt.
type userInputMessage struct {
	Type            MessageType      `json:"type"`
	Message         userInputContent `json:"message"`
	ParentToolUseID *string          `json:"parent_tool_use_id"`
	SessionID       string           `json:"session_id"`
	// UUID lets a result be matched to this prompt.
	UUID string `json:"uuid,omitempty"`
	// ClientComposed asks the CLI to deliver the text as written (see
	// ClaudeAgentOptions.VerbatimPrompts).
	ClientComposed bool `json:"client_composed,omitempty"`
}

// userInputContent is the "message" field inside a userInputMessage.
type userInputContent struct {
	Role    MessageRole `json:"role"`
	Content string      `json:"content"`
}
