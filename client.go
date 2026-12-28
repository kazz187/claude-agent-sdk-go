package claudeagent

import (
	"context"
	"encoding/json"
	"fmt"
	"maps"
	"os"
	"sync"
)

// ClaudeSDKClient provides a client for bidirectional, interactive conversations with Claude Code.
type ClaudeSDKClient struct {
	options         ClaudeAgentOptions
	customTransport Transport
	transport       Transport
	query           *Query

	// verbatimPrompts is captured at connect so every prompt in a session is
	// stamped consistently.
	verbatimPrompts bool
	// materialized is the temp config dir of a SessionStore-backed resume.
	materialized *materializedResume

	// Parsed message channels (created once per connection)
	parsedMsgChan chan Message
	parsedErrChan chan error
	// frames feeds ReceiveResponse; nil unless WaitForBackgroundAgents.
	frames *frameStream

	mu     sync.Mutex
	closed bool
}

// NewClaudeSDKClient creates a new ClaudeSDKClient.
func NewClaudeSDKClient(options *ClaudeAgentOptions) *ClaudeSDKClient {
	opts := ClaudeAgentOptions{}
	if options != nil {
		opts = *options
	}

	// Set SDK entrypoint
	os.Setenv("CLAUDE_CODE_ENTRYPOINT", "sdk-go-client")

	return &ClaudeSDKClient{
		options: opts,
	}
}

// NewClaudeSDKClientWithTransport creates a new ClaudeSDKClient with a custom
// transport. The CLI-flag options are not applied to a custom transport, and
// a SessionStore-backed resume is not materialized for it.
func NewClaudeSDKClientWithTransport(options *ClaudeAgentOptions, transport Transport) *ClaudeSDKClient {
	client := NewClaudeSDKClient(options)
	client.customTransport = transport
	return client
}

// Connect connects to Claude with an optional initial prompt.
// If prompt is empty, the client enters streaming mode for interactive use.
func (c *ClaudeSDKClient) Connect(ctx context.Context) error {
	return c.ConnectWithPrompt(ctx, "")
}

// ConnectWithPrompt connects to Claude with a prompt.
// Pass empty string for streaming mode without an initial prompt.
func (c *ClaudeSDKClient) ConnectWithPrompt(ctx context.Context, prompt string) error {
	c.mu.Lock()
	defer c.mu.Unlock()

	if c.transport != nil {
		return ErrAlreadyConnected
	}
	c.closed = false

	// Validate options, materialize a SessionStore-backed resume, and route
	// permission prompts over the control protocol when CanUseTool is set.
	opts, materialized, err := prepareSession(ctx, c.options, c.customTransport != nil)
	if err != nil {
		return err
	}
	c.materialized = materialized

	fail := func(err error) error {
		if c.query != nil {
			c.query.Close()
			c.query = nil
		} else if c.transport != nil && c.customTransport == nil {
			c.transport.Close()
		}
		c.transport = nil
		c.materialized.cleanup()
		c.materialized = nil
		return err
	}

	// Use provided custom transport or create subprocess transport
	if c.customTransport != nil {
		c.transport = c.customTransport
	} else {
		// Always streaming mode
		c.transport = NewSubprocessTransport("", opts)
	}

	if err := c.transport.Connect(ctx); err != nil {
		c.transport = nil
		c.materialized.cleanup()
		c.materialized = nil
		return err
	}

	// Initialize timeout honors CLAUDE_CODE_STREAM_CLOSE_TIMEOUT (at least 60s).
	initTimeout := initTimeoutFromEnv("CLAUDE_CODE_STREAM_CLOSE_TIMEOUT", true)

	// Create Query to handle control protocol (ClaudeSDKClient always uses
	// streaming mode).
	c.verbatimPrompts = opts.VerbatimPrompts
	c.query = NewQuery(c.transport, true, buildQueryOptions(opts, initTimeout))
	c.query.readUntilIdle = opts.WaitForBackgroundAgents
	attachMirror(c.query, opts, c.options.Env, c.materialized)

	// Start reading messages and initialize
	if err := c.query.Start(ctx); err != nil {
		return fail(err)
	}

	if _, err := c.query.Initialize(); err != nil {
		return fail(err)
	}

	// Start the message parsing goroutine
	c.parsedErrChan = make(chan error, 1)
	if opts.WaitForBackgroundAgents {
		c.parsedMsgChan = make(chan Message)
		c.frames = &frameStream{frames: make(chan *clientFrame)}
		go c.pumpFrames(ctx, c.query, c.frames, c.parsedMsgChan, c.parsedErrChan)
	} else {
		c.parsedMsgChan = make(chan Message, 100)
		c.frames = nil
		go c.parseMessages(ctx, c.query, c.parsedMsgChan, c.parsedErrChan)
	}

	// If we have an initial prompt, send it.
	if prompt != "" {
		if err := c.writeUserMessage(ctx, c.transport, c.query, prompt, "default"); err != nil {
			return fail(err)
		}
	}

	return nil
}

// parseMessages is a single goroutine that parses raw messages into typed messages.
func (c *ClaudeSDKClient) parseMessages(ctx context.Context, query *Query, msgChan chan Message, errChan chan error) {
	defer close(msgChan)
	defer close(errChan)

	rawMsgChan := query.ReceiveMessages()

	for {
		select {
		case <-ctx.Done():
			return
		case <-query.ctx.Done():
			return // closed: what was not read yet is dropped
		case rawMsg, ok := <-rawMsgChan:
			if !ok {
				// Query reports a fatal error just before closing the
				// message channel. Reading it only now keeps it behind every
				// message, however slow the consumer is.
				if err := pendingError(query.Errors()); err != nil {
					deliverFatal(ctx, msgChan, errChan, err)
				}
				return
			}

			msg, err := ParseMessage(rawMsg)
			if err != nil {
				select {
				case errChan <- err:
				default:
				}
				continue
			}

			// Skip nil messages (unknown types - forward compatible)
			if msg == nil {
				continue
			}

			select {
			case msgChan <- msg:
			case <-ctx.Done():
				return
			case <-query.ctx.Done():
				return
			}
		}
	}
}

// pendingError returns an error already queued on ch, without blocking.
func pendingError(ch <-chan error) error {
	if ch == nil {
		return nil
	}
	select {
	case err := <-ch:
		return err
	default:
		return nil
	}
}

// deliverFatal delivers a fatal error once the consumer has received every
// message before it. A stale non-fatal error (e.g. a MessageParseError) still
// sitting in errChan's buffer is replaced rather than letting the fatal one
// be dropped.
func deliverFatal[T any](ctx context.Context, msgChan chan T, errChan chan error, err error) {
	waitForDrain(ctx, ctx, msgChan)
	for range 2 {
		select {
		case errChan <- err:
			return
		default:
		}
		select {
		case <-errChan:
		default:
		}
	}
}

// ReceiveMessages returns channels for receiving parsed messages and errors
// from Claude. An error is delivered only after every message before it.
func (c *ClaudeSDKClient) ReceiveMessages(ctx context.Context) (<-chan Message, <-chan error) {
	c.mu.Lock()
	defer c.mu.Unlock()

	if c.parsedMsgChan == nil {
		msgChan := make(chan Message)
		errChan := make(chan error, 1)
		close(msgChan)
		errChan <- ErrNotConnected
		close(errChan)
		return msgChan, errChan
	}

	return c.parsedMsgChan, c.parsedErrChan
}

// writeUserMessage writes a plain-text user message to the transport.
func (c *ClaudeSDKClient) writeUserMessage(ctx context.Context, transport Transport, query *Query, prompt, sessionID string) error {
	message := userInputMessage{
		Type: MessageTypeUser,
		Message: userInputContent{
			Role:    MessageRoleUser,
			Content: prompt,
		},
		SessionID:      sessionID,
		ClientComposed: c.verbatimPrompts,
	}
	if query.readUntilIdle {
		message.UUID = newUUID()
	}

	data, err := json.Marshal(message)
	if err != nil {
		return fmt.Errorf("failed to marshal message: %w", err)
	}
	if message.UUID != "" {
		query.prompts.track(message.UUID)
	}

	return transport.Write(ctx, string(data)+"\n")
}

// SendQuery sends a new message/query in streaming mode.
func (c *ClaudeSDKClient) SendQuery(ctx context.Context, prompt string) error {
	return c.SendQueryWithSessionID(ctx, prompt, "default")
}

// SendQueryWithSessionID sends a new message/query with a specific session ID.
func (c *ClaudeSDKClient) SendQueryWithSessionID(ctx context.Context, prompt string, sessionID string) error {
	c.mu.Lock()
	transport, query := c.transport, c.query
	c.mu.Unlock()

	if transport == nil || query == nil {
		return ErrNotConnected
	}

	return c.writeUserMessage(ctx, transport, query, prompt, sessionID)
}

// SendMessage sends a raw user message object in streaming mode, e.g.
//
//	{"type": "user", "message": {"role": "user", "content": "..."}, "uuid": "<uuid>"}
//
// Use it to attach a "uuid" to a prompt, then match it against
// ResultMessage.UserMessageUUID / UserMessageUUIDs to find the turn that took
// in that prompt; use a new uuid for every message. "type" defaults to
// "user", "session_id" to "default" and "parent_tool_use_id" to null. With
// VerbatimPrompts, client_composed is set to true.
func (c *ClaudeSDKClient) SendMessage(ctx context.Context, message map[string]any) error {
	c.mu.Lock()
	transport, query := c.transport, c.query
	verbatim := c.verbatimPrompts
	c.mu.Unlock()

	if transport == nil || query == nil {
		return ErrNotConnected
	}

	msg := make(map[string]any, len(message)+3)
	maps.Copy(msg, message)
	if _, ok := msg["type"]; !ok {
		msg["type"] = string(MessageTypeUser)
	}
	if _, ok := msg["session_id"]; !ok {
		msg["session_id"] = "default"
	}
	if _, ok := msg["parent_tool_use_id"]; !ok {
		msg["parent_tool_use_id"] = nil
	}
	data, err := query.encodePrompt(msg, verbatim)
	if err != nil {
		return fmt.Errorf("failed to marshal message: %w", err)
	}
	return transport.Write(ctx, string(data)+"\n")
}

// SendQueryStream sends messages from a channel in streaming mode, then
// closes stdin once the channel is closed and the run has ended.
func (c *ClaudeSDKClient) SendQueryStream(ctx context.Context, messages <-chan map[string]any) error {
	c.mu.Lock()
	query := c.query
	c.mu.Unlock()

	if query == nil {
		return ErrNotConnected
	}

	return query.StreamInput(ctx, messages)
}

// Interrupt sends an interrupt signal (only works with streaming mode).
func (c *ClaudeSDKClient) Interrupt() error {
	c.mu.Lock()
	query := c.query
	c.mu.Unlock()

	if query == nil {
		return ErrNotConnected
	}

	return query.Interrupt()
}

// SetPermissionMode changes the permission mode during conversation (streaming mode only).
func (c *ClaudeSDKClient) SetPermissionMode(mode PermissionMode) error {
	c.mu.Lock()
	query := c.query
	c.mu.Unlock()

	if query == nil {
		return ErrNotConnected
	}

	return query.SetPermissionMode(string(mode))
}

// SetPermissionModeWithResult is SetPermissionMode that also returns the mode
// now in effect, or "" if Claude Code did not report a known PermissionMode, in
// which case the mode in effect is unknown.
//
// From Claude Code 2.1.319 on, the mode can differ from the one requested: if
// "auto" is requested while a model change is still being applied, and another
// mode is set before it finishes, the "auto" request succeeds with that other
// mode. So keep the returned mode, not the argument.
func (c *ClaudeSDKClient) SetPermissionModeWithResult(mode PermissionMode) (PermissionMode, error) {
	c.mu.Lock()
	query := c.query
	c.mu.Unlock()

	if query == nil {
		return "", ErrNotConnected
	}

	return query.SetPermissionModeWithResult(string(mode))
}

// SetModel changes the AI model during conversation (streaming mode only).
// Pass nil to use the default model.
func (c *ClaudeSDKClient) SetModel(model *string) error {
	c.mu.Lock()
	query := c.query
	c.mu.Unlock()

	if query == nil {
		return ErrNotConnected
	}

	return query.SetModel(model)
}

// RewindFiles rewinds tracked files to their state at a specific user message.
// Requires EnableFileCheckpointing to be set in options.
func (c *ClaudeSDKClient) RewindFiles(ctx context.Context, userMessageID string) error {
	c.mu.Lock()
	query := c.query
	c.mu.Unlock()

	if query == nil {
		return ErrNotConnected
	}

	return query.RewindFiles(userMessageID)
}

// GetMcpStatus gets current MCP server connection status.
func (c *ClaudeSDKClient) GetMcpStatus(ctx context.Context) (json.RawMessage, error) {
	c.mu.Lock()
	query := c.query
	c.mu.Unlock()

	if query == nil {
		return nil, ErrNotConnected
	}

	return query.GetMcpStatus()
}

// GetContextUsage gets a breakdown of current context window usage by category.
func (c *ClaudeSDKClient) GetContextUsage(ctx context.Context) (json.RawMessage, error) {
	c.mu.Lock()
	query := c.query
	c.mu.Unlock()

	if query == nil {
		return nil, ErrNotConnected
	}

	return query.GetContextUsage()
}

// ReconnectMcpServer reconnects a disconnected or failed MCP server.
func (c *ClaudeSDKClient) ReconnectMcpServer(ctx context.Context, serverName string) error {
	c.mu.Lock()
	query := c.query
	c.mu.Unlock()

	if query == nil {
		return ErrNotConnected
	}

	return query.ReconnectMcpServer(serverName)
}

// ToggleMcpServer enables or disables an MCP server.
func (c *ClaudeSDKClient) ToggleMcpServer(ctx context.Context, serverName string, enabled bool) error {
	c.mu.Lock()
	query := c.query
	c.mu.Unlock()

	if query == nil {
		return ErrNotConnected
	}

	return query.ToggleMcpServer(serverName, enabled)
}

// StopTask stops a running task by task ID. Afterwards the CLI reports the
// task's end as a TaskUpdatedMessage whose status is terminal ("killed"); a
// TaskNotificationMessage with status "stopped" may follow but is sometimes
// suppressed, so clear the task on a terminal status from either message.
func (c *ClaudeSDKClient) StopTask(ctx context.Context, taskID string) error {
	c.mu.Lock()
	query := c.query
	c.mu.Unlock()

	if query == nil {
		return ErrNotConnected
	}

	return query.StopTask(taskID)
}

// GetServerInfo returns server initialization info including available commands.
func (c *ClaudeSDKClient) GetServerInfo() json.RawMessage {
	c.mu.Lock()
	query := c.query
	c.mu.Unlock()

	if query == nil {
		return nil
	}

	return query.GetInitializationResult()
}

// Close disconnects from Claude and releases resources. The client can be
// connected again afterwards.
//
// With the built-in transport, Claude Code is given 5 seconds to exit once its
// input is closed. If it is still running after that (still writing a reply,
// or waiting on background work), it is stopped, that work is lost, and a
// warning is logged. To let background sub-agents finish first, see
// ClaudeAgentOptions.WaitForBackgroundAgents.
//
// Readers of messages end without an error; messages not read yet are
// dropped.
func (c *ClaudeSDKClient) Close() error {
	c.mu.Lock()
	defer c.mu.Unlock()

	if c.closed {
		return nil
	}
	c.closed = true

	if c.query != nil {
		c.query.Close()
		c.query = nil
	}

	if c.transport != nil && c.customTransport == nil {
		c.transport.Close()
	}
	c.transport = nil

	// The temp config dir of a store-backed resume holds a credentials copy;
	// remove it once the subprocess is gone.
	c.materialized.cleanup()
	c.materialized = nil

	return nil
}

// Disconnect is an alias for Close.
func (c *ClaudeSDKClient) Disconnect() error {
	return c.Close()
}

// ReceiveResponse is a convenience method that receives messages until a ResultMessage is received.
//
// It stops at the first ResultMessage, which in streaming-input mode can
// belong to a turn the session injected on its own (see MessageOrigin); use
// ReceiveMessages to keep reading.
//
// With ClaudeAgentOptions.WaitForBackgroundAgents set, it goes on past a
// ResultMessage while Claude Code reports it is still busy (for example, a
// background sub-agent is running), until Claude reports that it is idle. The
// list can then hold several ResultMessages, end on another message, or, after
// Interrupt between turns, hold none.
func (c *ClaudeSDKClient) ReceiveResponse(ctx context.Context) ([]Message, error) {
	c.mu.Lock()
	msgChan := c.parsedMsgChan
	errChan := c.parsedErrChan
	query, frames := c.query, c.frames
	c.mu.Unlock()

	if msgChan == nil {
		return nil, ErrNotConnected
	}
	if frames != nil && query != nil {
		return c.receiveUntilIdle(ctx, query, frames, errChan)
	}

	var messages []Message

	for {
		// Messages first: an error is queued only after every message before
		// it, and select would pick at random.
		errs := errChan
		if len(msgChan) > 0 {
			errs = nil
		}
		select {
		case <-ctx.Done():
			return messages, ctx.Err()
		case err, ok := <-errs:
			if !ok {
				errChan = nil
				continue
			}
			if err != nil {
				return messages, err
			}
		case msg, ok := <-msgChan:
			if !ok {
				// Both channels may have been ready; don't lose the error.
				return messages, pendingError(errChan)
			}
			messages = append(messages, msg)

			// Stop after receiving ResultMessage
			if _, isResult := msg.(*ResultMessage); isResult {
				return messages, nil
			}
		}
	}
}

// CommandArgs returns the CLI command arguments used to launch the subprocess.
// Returns nil if the transport is not a SubprocessTransport or Connect has not been called.
func (c *ClaudeSDKClient) CommandArgs() []string {
	c.mu.Lock()
	defer c.mu.Unlock()

	if st, ok := c.transport.(*SubprocessTransport); ok {
		return st.CommandArgs()
	}
	return nil
}
