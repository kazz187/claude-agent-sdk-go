# Claude Agent SDK for Go

A Go SDK for interacting with Claude Code, providing programmatic access to Claude's agentic capabilities.

This SDK is a Go port of the official [claude-agent-sdk-python](https://github.com/anthropics/claude-agent-sdk-python), currently in sync with **v0.2.205**. Python-only concerns (anyio/trio, the `mcp` library bridge, the bundled CLI) are not ported.

## Features

- **One-shot queries**: Simple function for single queries
- **Streaming mode**: Bidirectional, interactive conversations
- **Tool permission callbacks**: Custom approval logic for tool usage
- **Hook callbacks**: Intercept PreToolUse, PostToolUse, and other events
- **Dynamic control**: Interrupt, change models, and modify permissions during conversations
- **MCP server integration**: Connect to Model Context Protocol servers
- **Sandbox support**: Configure bash command isolation
- **Session management**: List, read, rename, tag, delete and fork local sessions and subagent transcripts
- **SessionStore**: Mirror transcripts to external storage and resume from it
- **Git worktrees** (Go extension): start a session in a new worktree (`Worktree` option); session helpers also search the repository's other worktrees

## Requirements

- Go 1.26 or later
- [Claude Code CLI](https://docs.anthropic.com/en/docs/claude-code) installed

Install Claude Code CLI:
```bash
npm install -g @anthropic-ai/claude-code
```

## Installation

```bash
go get github.com/kazz187/claude-agent-sdk-go
```

## Quick Start

### One-shot Query

```go
package main

import (
    "context"
    "fmt"
    "log"

    claude "github.com/kazz187/claude-agent-sdk-go"
)

func main() {
    ctx := context.Background()

    msgChan, errChan := claude.RunQuery(ctx, "What is 2 + 2?", nil)

    for {
        select {
        case err := <-errChan:
            if err != nil {
                log.Fatal(err)
            }
        case msg, ok := <-msgChan:
            if !ok {
                return
            }
            switch m := msg.(type) {
            case *claude.AssistantMessage:
                for _, block := range m.Content {
                    if tb, ok := block.(claude.TextBlock); ok {
                        fmt.Println("Claude:", tb.Text)
                    }
                }
            case *claude.ResultMessage:
                if m.TotalCostUSD != nil {
                    fmt.Printf("Cost: $%.4f\n", *m.TotalCostUSD)
                }
            }
        }
    }
}
```

### Streaming Mode (Interactive)

```go
package main

import (
    "context"
    "fmt"
    "log"

    claude "github.com/kazz187/claude-agent-sdk-go"
)

func main() {
    ctx := context.Background()

    client := claude.NewClaudeSDKClient(&claude.ClaudeAgentOptions{
        AllowedTools: []string{"Read", "Write"},
        SystemPrompt: "You are a helpful coding assistant.",
    })

    if err := client.Connect(ctx); err != nil {
        log.Fatal(err)
    }
    defer client.Close()

    // Send a query
    if err := client.SendQuery(ctx, "Create a hello.txt file"); err != nil {
        log.Fatal(err)
    }

    // Receive response
    messages, err := client.ReceiveResponse(ctx)
    if err != nil {
        log.Fatal(err)
    }

    for _, msg := range messages {
        switch m := msg.(type) {
        case *claude.AssistantMessage:
            for _, block := range m.Content {
                if tb, ok := block.(claude.TextBlock); ok {
                    fmt.Println("Claude:", tb.Text)
                }
            }
        }
    }
}
```

### Tool Permission Callback

```go
canUseTool := func(toolName string, input map[string]any, ctx claude.ToolPermissionContext) (claude.PermissionResult, error) {
    fmt.Printf("Tool requested: %s\n", toolName)

    switch toolName {
    case "Read":
        return claude.PermissionResultAllow{Behavior: "allow"}, nil
    case "Bash":
        if cmd, ok := input["command"].(string); ok {
            if strings.Contains(cmd, "rm -rf") {
                return claude.PermissionResultDeny{
                    Behavior: "deny",
                    Message:  "Dangerous command not allowed",
                }, nil
            }
        }
        return claude.PermissionResultAllow{Behavior: "allow"}, nil
    default:
        return claude.PermissionResultAllow{Behavior: "allow"}, nil
    }
}

client := claude.NewClaudeSDKClient(&claude.ClaudeAgentOptions{
    AllowedTools: []string{"Read", "Write", "Bash"},
    CanUseTool:   canUseTool,
})
```

With `AskWhenAutoModeCannotCheck: true`, tool calls that auto mode could not check are sent to `CanUseTool` with `ctx.AutoModeUnchecked` set. Turn it on only if a person answers the callback.

### Background Sub-agents

By default `ReceiveResponse` stops at the first `ResultMessage`, and `Close` stops sub-agents still running in the background. Set `WaitForBackgroundAgents: true` to keep receiving, including the turns Claude runs when they finish, until Claude is idle.

### Sandbox

```go
no := false
opts := &claude.ClaudeAgentOptions{
    Settings: "settings.json",
    Sandbox: &claude.SandboxSettings{
        Enabled:                  true,
        AllowUnsandboxedCommands: &no, // nil keeps Claude Code's default (true)
        Filesystem:               &claude.SandboxFilesystemConfig{DenyRead: []string{"~/.ssh"}},
    },
}
```

`Sandbox` is merged over the `sandbox` block of `Settings`; see the `ClaudeAgentOptions.Sandbox` doc comment for the rules.

### Errors

When the CLI ends a failed run (e.g. `error_max_turns`, an API error) it emits a `ResultMessage` with `IsError: true` and exits non-zero. The SDK delivers the `ResultMessage` first and then a `*ResultError` carrying the result payload, so you can branch without string matching:

```go
var re *claude.ResultError
if errors.As(err, &re) {
    fmt.Println(re.Subtype, re.TerminalReason, re.APIErrorStatus, re.Errors)
}
```

`errors.As(err, &processErr)` with a `*claude.ProcessError` target also matches a `*ResultError`.

### Distributed Tracing

When the context passed to `RunQuery`, `RunQuerySync` or `ClaudeSDKClient.Connect` carries an active OpenTelemetry span, the SDK hands its W3C trace context to the CLI as `TRACEPARENT` / `TRACESTATE`, so the CLI's spans join your trace. No propagator needs to be registered.

```go
ctx, span := tracer.Start(ctx, "review")
defer span.End()

messages, errs := claudeagent.RunQuery(ctx, prompt, options)
```

- The CLI exports spans only when its own telemetry is configured (for example `CLAUDE_CODE_ENABLE_TELEMETRY=1`, `CLAUDE_CODE_ENHANCED_TELEMETRY_BETA=1`, `OTEL_TRACES_EXPORTER=otlp` and `OTEL_EXPORTER_OTLP_ENDPOINT` in `Env`).
- The context is read once, when the CLI starts: every turn of a `ClaudeSDKClient` belongs to the span given to `Connect`.
- `TRACEPARENT` set in `Env` turns this off. Without an active span, values inherited from the process environment are passed on unchanged.

### Session Store

```go
store := claude.NewInMemorySessionStore() // or your own SessionStore implementation
opts := &claude.ClaudeAgentOptions{SessionStore: store}

res, _ := claude.RunQuerySync(ctx, "Remember the word 'kumquat'", opts)

// Later, possibly on another machine: resume from the store.
opts.Resume = res.Result.SessionID
res, _ = claude.RunQuerySync(ctx, "What word did I ask you to remember?", opts)

sessions, _ := claude.ListSessionsFromStore(ctx, store, "", 0, 0)
```

A `SessionStore` needs only `Append` and `Load`; implement `SessionStoreLister`, `SessionStoreSummaryLister` (with `FoldSessionSummary`), `SessionStoreDeleter` and `SessionStoreSubkeyLister` for listing, fast summaries, deletion and subagent resume. `ImportSessionToStore` replays a local session into a store. Adapter authors can check their implementation with `sessionstoretest.Run(t, makeStore, nil)`.

## API Reference

### Functions

- `RunQuery(ctx, prompt, options)` - Execute a one-shot query
- `RunQuerySync(ctx, prompt, options)` - Execute a synchronous query (blocking)
- `ListSessions`, `GetSessionInfo`, `GetSessionMessages` - Read local session transcripts
- `ListSubagents`, `GetSubagentMessages` - Read subagent transcripts
- `RenameSession`, `TagSession`, `DeleteSession`, `ForkSession` - Mutate local sessions
- `ListSessionsFromStore`, `GetSessionInfoFromStore`, `GetSessionMessagesFromStore`, `ListSubagentsFromStore`, `GetSubagentMessagesFromStore` - Read from a `SessionStore`
- `RenameSessionViaStore`, `TagSessionViaStore`, `DeleteSessionViaStore`, `ForkSessionViaStore`, `ImportSessionToStore` - Mutate a `SessionStore`

### Types

- `ClaudeSDKClient` - Main client for streaming mode
- `ClaudeAgentOptions` - Configuration options
- `Message` - Interface for all message types
- `AssistantMessage` - Claude's response with content blocks
- `UserMessage` - User messages
- `SystemMessage` - System messages
- `ResultMessage` - Query result with cost and usage info
- `StreamEvent`, `RateLimitEvent`, `ConversationResetMessage` - Other messages
- `TaskStartedMessage`, `TaskProgressMessage`, `TaskNotificationMessage`, `TaskUpdatedMessage`, `HookEventMessage`, `MirrorErrorMessage` - Typed system messages (use `AsSystemMessage` to handle them uniformly)
- `TextBlock`, `ToolUseBlock`, `ToolResultBlock`, `ThinkingBlock`, `ServerToolUseBlock`, `ServerToolResultBlock`, `ImageBlock` - Content blocks
- `ResultError`, `ProcessError`, `CLIConnectionError`, `CLINotFoundError`, `JSONDecodeError`, `MessageParseError` - Errors

### ClaudeSDKClient Methods

- `Connect(ctx)` - Connect in streaming mode
- `SendQuery(ctx, prompt)` - Send a query
- `SendMessage(ctx, message)` - Send a raw user message (e.g. with a `uuid` to match against `ResultMessage.UserMessageUUIDs`)
- `ReceiveMessages(ctx)` - Receive messages as channels
- `ReceiveResponse(ctx)` - Receive all messages until ResultMessage (with `WaitForBackgroundAgents`, until Claude is idle)
- `Interrupt()` - Send interrupt signal
- `SetPermissionMode(mode)` - Change permission mode (`SetPermissionModeWithResult` also returns the mode now in effect)
- `SetModel(model)` - Change AI model
- `StopTask(ctx, taskID)`, `RewindFiles(ctx, id)`, `GetMcpStatus(ctx)`, `GetContextUsage(ctx)`, `ReconnectMcpServer(ctx, name)`, `ToggleMcpServer(ctx, name, enabled)` - Control requests
- `GetServerInfo()` - Get server initialization info
- `Close()` - Disconnect

## Examples

See the `examples/` directory for more examples:

- `quick_start/` - Basic usage examples
- `streaming_mode/` - Interactive streaming examples
- `tool_permission/` - Custom tool permission callbacks

## Architecture

The SDK follows the same architecture as the Python SDK:

```
┌─────────────────────────────────────────┐
│            ClaudeSDKClient              │
│  (High-level API for users)             │
└────────────────────┬────────────────────┘
                     │
┌────────────────────▼────────────────────┐
│                 Query                    │
│  (Control protocol, hooks, permissions) │
└────────────────────┬────────────────────┘
                     │
┌────────────────────▼────────────────────┐
│              Transport                   │
│  (Abstract I/O interface)               │
└────────────────────┬────────────────────┘
                     │
┌────────────────────▼────────────────────┐
│         SubprocessTransport             │
│  (Claude CLI subprocess communication)  │
└─────────────────────────────────────────┘
```

## License

MIT License

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.
