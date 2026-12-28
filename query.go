package claudeagent

import (
	"context"
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"maps"
	"os"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/google/jsonschema-go/jsonschema"
)

// Wire types for routing and control protocol parsing.

// MessageType represents the type field of a CLI message.
type MessageType string

const (
	MessageTypeUser                 MessageType = "user"
	MessageTypeAssistant            MessageType = "assistant"
	MessageTypeSystem               MessageType = "system"
	MessageTypeResult               MessageType = "result"
	MessageTypeStreamEvent          MessageType = "stream_event"
	MessageTypeRateLimitEvent       MessageType = "rate_limit_event"
	MessageTypeConversationReset    MessageType = "conversation_reset"
	MessageTypeTranscriptMirror     MessageType = "transcript_mirror"
	MessageTypeControlResponse      MessageType = "control_response"
	MessageTypeControlRequest       MessageType = "control_request"
	MessageTypeControlCancelRequest MessageType = "control_cancel_request"
)

// MessageRole represents the role field of a message.
type MessageRole string

const (
	MessageRoleUser      MessageRole = "user"
	MessageRoleAssistant MessageRole = "assistant"
)

// ContentBlockType represents the type field of a content block.
type ContentBlockType string

const (
	ContentBlockTypeText              ContentBlockType = "text"
	ContentBlockTypeThinking          ContentBlockType = "thinking"
	ContentBlockTypeToolUse           ContentBlockType = "tool_use"
	ContentBlockTypeToolResult        ContentBlockType = "tool_result"
	ContentBlockTypeImage             ContentBlockType = "image"
	ContentBlockTypeServerToolUse     ContentBlockType = "server_tool_use"
	ContentBlockTypeAdvisorToolResult ContentBlockType = "advisor_tool_result"
)

// ControlSubtype represents the subtype field of control protocol messages.
type ControlSubtype string

const (
	// Incoming control request subtypes (from CLI)
	ControlSubtypeCanUseTool   ControlSubtype = "can_use_tool"
	ControlSubtypeHookCallback ControlSubtype = "hook_callback"
	ControlSubtypeMcpMessage   ControlSubtype = "mcp_message"

	// Outgoing control request subtypes (to CLI)
	ControlSubtypeInitialize        ControlSubtype = "initialize"
	ControlSubtypeInterrupt         ControlSubtype = "interrupt"
	ControlSubtypeSetPermissionMode ControlSubtype = "set_permission_mode"
	ControlSubtypeSetModel          ControlSubtype = "set_model"
	ControlSubtypeMcpStatus         ControlSubtype = "mcp_status"
	ControlSubtypeRewindFiles       ControlSubtype = "rewind_files"
	ControlSubtypeContextUsage      ControlSubtype = "get_context_usage"
	ControlSubtypeMcpReconnect      ControlSubtype = "mcp_reconnect"
	ControlSubtypeMcpToggle         ControlSubtype = "mcp_toggle"
	ControlSubtypeStopTask          ControlSubtype = "stop_task"

	// Control response subtypes
	ControlSubtypeError   ControlSubtype = "error"
	ControlSubtypeSuccess ControlSubtype = "success"
)

// deferringTaskTypes are the task types whose completion runs a follow-up
// turn, and which therefore may still need the control channel after the
// turn's result frame. Background shells, monitors, teammates and remote
// agents are left out on purpose: they can run indefinitely, so deferring the
// close on one would withhold it forever.
var deferringTaskTypes = map[string]bool{
	"local_agent":    true,
	"local_workflow": true,
}

const (
	// runEndCeilingEnv is the CLI's own wait for background work once stdin
	// is closed; the SDK bounds its wait for the CLI's "idle" by the same
	// value.
	runEndCeilingEnv = "CLAUDE_CODE_PRINT_BG_WAIT_CEILING_MS"
	// DefaultRunEndCeiling is the default value of the run-end ceiling.
	DefaultRunEndCeiling = 10 * time.Minute
	// maxRunEndCeiling is the longest ceiling honored (~24.8 days).
	maxRunEndCeiling = time.Duration(1<<31-1) * time.Millisecond
)

// runEndCeilingFromEnv reads CLAUDE_CODE_PRINT_BG_WAIT_CEILING_MS as the CLI
// will see it: optionsEnv (ClaudeAgentOptions.Env) overrides the inherited
// environment. It returns a negative duration for "no limit" (the variable
// set to 0) and DefaultRunEndCeiling when unset or not a plain non-negative
// integer.
func runEndCeilingFromEnv(optionsEnv map[string]string) time.Duration {
	raw, ok := optionsEnv[runEndCeilingEnv]
	if !ok {
		raw, ok = os.LookupEnv(runEndCeilingEnv)
	}
	if !ok {
		return DefaultRunEndCeiling
	}
	trimmed := strings.TrimSpace(raw)
	ms, err := strconv.ParseInt(trimmed, 10, 64)
	if errors.Is(err, strconv.ErrRange) && !strings.HasPrefix(trimmed, "-") {
		// A huge but well-formed value: clamp like the CLI does.
		return maxRunEndCeiling
	}
	if err != nil || ms < 0 {
		return DefaultRunEndCeiling
	}
	if ms == 0 {
		return -1
	}
	d := time.Duration(ms) * time.Millisecond
	if d > maxRunEndCeiling || d < 0 {
		d = maxRunEndCeiling
	}
	return d
}

// messageEnvelope is used to peek at the "type" field for routing.
type messageEnvelope struct {
	Type MessageType `json:"type"`
}

// routeEnvelope holds the fields the read loop inspects on every message.
type routeEnvelope struct {
	Type            MessageType     `json:"type"`
	Subtype         string          `json:"subtype"`
	TaskID          string          `json:"task_id"`
	TaskType        string          `json:"task_type"`
	Patch           json.RawMessage `json:"patch"`
	State           json.RawMessage `json:"state"`
	SdkHostOnly     json.RawMessage `json:"sdk_host_only"`
	IsError         json.RawMessage `json:"is_error"`
	ParentToolUseID json.RawMessage `json:"parent_tool_use_id"`
}

func rawIsTrue(raw json.RawMessage) bool {
	return string(raw) == "true"
}

func rawIsNull(raw json.RawMessage) bool {
	return len(raw) == 0 || string(raw) == "null"
}

// rawString decodes a JSON string, falling back to the raw text for other
// JSON values. Returns "" for absent/null.
func rawString(raw json.RawMessage) string {
	if rawIsNull(raw) {
		return ""
	}
	var s string
	if err := json.Unmarshal(raw, &s); err == nil {
		return s
	}
	return string(raw)
}

// controlRequestWire is the wire format for incoming control_request messages.
// Request is kept as json.RawMessage so we can peek at the subtype before
// unmarshalling into a typed struct.
type controlRequestWire struct {
	RequestID string          `json:"request_id"`
	Request   json.RawMessage `json:"request"`
}

// Query handles bidirectional control protocol on top of Transport.
// It manages control request/response routing, hook callbacks,
// tool permission callbacks, SDK MCP servers, message streaming,
// and initialization handshake.
type Query struct {
	transport                  Transport
	isStreamingMode            bool
	canUseTool                 CanUseToolFunc
	hooks                      map[HookEvent][]*HookMatcher
	sdkMcpServers              map[string]*SdkMcpServer
	agents                     map[string]*AgentDefinition
	initializeTimeout          time.Duration
	excludeDynamicSections     *bool
	systemPromptSnapshot       *bool
	skills                     []string
	forwardSubagentText        bool
	askWhenAutoModeCannotCheck bool
	verbatimPrompts            bool
	runEndCeiling              time.Duration // negative: no limit
	// readUntilIdle prepares for ClaudeSDKClient.ReceiveResponse reading until
	// the CLI reports "idle" (see WaitForBackgroundAgents): host-only
	// session-state frames stay on the message stream, and prompts are
	// tracked. Set before Start.
	readUntilIdle bool
	prompts       promptTracker

	// Control protocol state
	pendingResponses map[string]chan *controlResponsePayload
	hookCallbacks    map[string]HookCallback
	nextCallbackID   int64
	requestCounter   int64
	// inflightRequests tracks cancel functions for control requests we are
	// currently handling, keyed by the CLI-provided request_id. A
	// control_cancel_request cancels these.
	inflightRequests map[string]context.CancelFunc

	// Message stream
	messageChan chan json.RawMessage
	errorChan   chan error
	// readerDone is closed once the read loop is gone: no control response
	// can arrive anymore.
	readerDone chan struct{}

	// Run state: decides when stdin can be closed (see WaitForResultAndEndInput).
	runMu sync.Mutex
	// runEnded is closed when the run is over. Work the CLI takes up after
	// the run ended swaps in a fresh channel (reopenRunLocked).
	runEnded       chan struct{}
	runEndedClosed bool
	// runFinal is set once stdin is closed or the reader is gone: the run
	// then stays ended.
	runFinal       bool
	resultReceived bool
	// waitsWithoutPrompt is true once StreamInput, having written no prompt,
	// waits for a run the CLI reported; "idle" then ends the run even
	// without a result.
	waitsWithoutPrompt bool
	// sessionState is the CLI's latest session_state_changed state;
	// hasSessionState is false while the CLI sends none (older CLIs).
	sessionState    string
	hasSessionState bool
	ceilingTimer    *time.Timer
	ceilingGen      int
	// turnInProgress: a main-thread turn is under way; the ceiling counts
	// only the wait between turns.
	turnInProgress bool
	// inflightTasks holds IDs of started-but-not-finished deferring tasks.
	inflightTasks map[string]struct{}
	// lastErrorResult is the payload of the most recent message when it is
	// a result with is_error true; used to turn the CLI's trailing non-zero
	// exit into a ResultError.
	lastErrorResult map[string]any

	// SessionStore mirroring
	mirror *transcriptMirrorBatcher

	// State
	mu                   sync.Mutex
	initialized          bool
	closed               bool
	closedFlag           atomic.Bool
	initializationResult json.RawMessage

	// Context for cancellation
	ctx    context.Context
	cancel context.CancelFunc
	wg     sync.WaitGroup
}

// QueryOptions contains options for creating a Query.
type QueryOptions struct {
	CanUseTool        CanUseToolFunc
	Hooks             map[HookEvent][]*HookMatcher
	SdkMcpServers     map[string]*SdkMcpServer
	Agents            map[string]*AgentDefinition
	InitializeTimeout time.Duration
	// ExcludeDynamicSections is sent via the initialize request (see
	// SystemPromptPreset.ExcludeDynamicSections). nil omits it.
	ExcludeDynamicSections *bool
	// SystemPromptSnapshot is sent via the initialize request (see
	// SystemPromptPreset.Snapshot). nil omits it.
	SystemPromptSnapshot *bool
	// Skills is the skill allowlist sent via the initialize request. nil
	// omits it (no filter); an empty non-nil slice suppresses all skills.
	Skills []string
	// ForwardSubagentText asks the CLI to forward subagent text/thinking
	// blocks (see ClaudeAgentOptions.ForwardSubagentText).
	ForwardSubagentText bool
	// AskWhenAutoModeCannotCheck asks the CLI to send tool calls auto mode
	// cannot check to CanUseTool (see
	// ClaudeAgentOptions.AskWhenAutoModeCannotCheck).
	AskWhenAutoModeCannotCheck bool
	// VerbatimPrompts marks every user message written by StreamInput as
	// client_composed (see ClaudeAgentOptions.VerbatimPrompts).
	VerbatimPrompts bool
	// RunEndCeiling bounds how long stdin stays open past a result with no
	// new turn while the CLI still reports "running". Zero reads
	// CLAUDE_CODE_PRINT_BG_WAIT_CEILING_MS (default 10 minutes); a negative
	// value waits for "idle" however long it takes.
	RunEndCeiling time.Duration
}

// NewQuery creates a new Query.
func NewQuery(transport Transport, isStreamingMode bool, options QueryOptions) *Query {
	initTimeout := options.InitializeTimeout
	if initTimeout == 0 {
		initTimeout = 60 * time.Second
	}

	ceiling := options.RunEndCeiling
	if ceiling == 0 {
		ceiling = runEndCeilingFromEnv(nil)
	}

	ctx, cancel := context.WithCancel(context.Background())

	q := &Query{
		transport:                  transport,
		isStreamingMode:            isStreamingMode,
		canUseTool:                 options.CanUseTool,
		hooks:                      options.Hooks,
		sdkMcpServers:              options.SdkMcpServers,
		agents:                     options.Agents,
		initializeTimeout:          initTimeout,
		excludeDynamicSections:     options.ExcludeDynamicSections,
		systemPromptSnapshot:       options.SystemPromptSnapshot,
		skills:                     options.Skills,
		forwardSubagentText:        options.ForwardSubagentText,
		askWhenAutoModeCannotCheck: options.AskWhenAutoModeCannotCheck,
		verbatimPrompts:            options.VerbatimPrompts,
		readerDone:                 make(chan struct{}),
		prompts:                    promptTracker{wake: make(chan struct{}, 1)},
		runEndCeiling:              ceiling,
		pendingResponses:           make(map[string]chan *controlResponsePayload),
		hookCallbacks:              make(map[string]HookCallback),
		inflightRequests:           make(map[string]context.CancelFunc),
		messageChan:                make(chan json.RawMessage, 100),
		errorChan:                  make(chan error, 1),
		runEnded:                   make(chan struct{}),
		inflightTasks:              make(map[string]struct{}),
		ctx:                        ctx,
		cancel:                     cancel,
	}

	return q
}

// setTranscriptMirrorBatcher attaches a batcher that receives
// transcript_mirror frames. The read loop peels those frames off stdout
// (they are not forwarded to consumers), enqueues them, and flushes before
// forwarding each result message.
func (q *Query) setTranscriptMirrorBatcher(b *transcriptMirrorBatcher) {
	q.mirror = b
}

// reportMirrorError surfaces a SessionStore.Append failure as a
// MirrorErrorMessage. Non-blocking: if the message buffer is full the error
// is logged and dropped.
func (q *Query) reportMirrorError(key *SessionKey, errText string) {
	msg := map[string]any{
		"type":       "system",
		"subtype":    "mirror_error",
		"error":      errText,
		"uuid":       newUUID(),
		"session_id": "",
	}
	if key != nil {
		msg["key"] = key
		msg["session_id"] = key.SessionID
	}
	data, err := json.Marshal(msg)
	if err != nil {
		return
	}
	if q.closedFlag.Load() {
		return
	}
	defer func() { _ = recover() }() // messageChan may be closed concurrently
	select {
	case q.messageChan <- data:
	default:
		logger().Warn("claudeagent: dropping mirror_error message (buffer full)", "error", errText)
	}
}

// Start begins reading messages from transport.
func (q *Query) Start(ctx context.Context) error {
	msgChan, errChan := q.transport.ReadMessages(ctx)

	q.wg.Go(func() {
		q.readMessages(ctx, msgChan, errChan)
	})

	return nil
}

// readMessages reads messages from transport and routes them.
func (q *Query) readMessages(ctx context.Context, msgChan <-chan json.RawMessage, errChan <-chan error) {
	defer close(q.messageChan)
	defer close(q.readerDone)
	defer func() {
		// Flush any remaining mirror entries so an early EOF or transport
		// error doesn't drop entries batched this turn.
		if q.mirror != nil {
			q.mirror.flush()
		}
		// Unblock any waiter for the end of the run.
		q.runMu.Lock()
		q.runFinal = true
		q.endRunLocked()
		q.runMu.Unlock()
	}()

	for {
		select {
		case <-ctx.Done():
			q.failPendingRequests(ctx.Err())
			return
		case <-q.ctx.Done():
			q.failPendingRequests(q.ctx.Err())
			return
		case err, ok := <-errChan:
			if !ok {
				errChan = nil
				continue
			}
			if err == nil {
				continue
			}
			// The transport reports an error only after it has queued every
			// message before it, so route those first.
			if !q.drainBuffered(ctx, msgChan) {
				return
			}
			q.fail(ctx, err)
			return
		case msg, ok := <-msgChan:
			if !ok {
				if errChan != nil {
					select {
					case err, ok := <-errChan:
						if ok && err != nil {
							q.fail(ctx, err)
							return
						}
					default:
					}
				}
				q.failPendingRequests(ErrTransportClosed)
				return
			}
			if !q.routeMessage(ctx, msg) {
				return
			}
		}
	}
}

// drainBuffered routes the messages already queued on msgChan without
// waiting for more. Returns false if routing should stop.
func (q *Query) drainBuffered(ctx context.Context, msgChan <-chan json.RawMessage) bool {
	for {
		select {
		case msg, ok := <-msgChan:
			if !ok {
				return true
			}
			if !q.routeMessage(ctx, msg) {
				return false
			}
		default:
			return true
		}
	}
}

// fail reports a fatal transport error: it replaces a ProcessError that
// follows an error result with a ResultError, fails pending control
// requests, and delivers the error once the consumer has received every
// message routed before it.
func (q *Query) fail(ctx context.Context, err error) {
	if q.closedFlag.Load() {
		// Close stopped the CLI, which is not a crash.
		q.failPendingRequests(ErrTransportClosed)
		return
	}
	q.runMu.Lock()
	last := q.lastErrorResult
	q.runMu.Unlock()

	var pe *ProcessError
	if last != nil && errors.As(err, &pe) {
		// The CLI exits non-zero on purpose after an error result; the
		// result payload is the real cause.
		re := newResultError(last, pe.ExitCode)
		re.Cause = err
		err = re
	}
	q.failPendingRequests(err)
	waitForDrain(ctx, q.ctx, q.messageChan)
	select {
	case q.errorChan <- err:
	default:
	}
}

// drainStallTimeout bounds how long waitForDrain waits for a consumer that
// stopped reading.
const drainStallTimeout = 3 * time.Second

// waitForDrain waits until ch has no buffered items (the consumer received
// everything sent before), either context is done, or the consumer makes no
// progress for drainStallTimeout (it stopped reading).
func waitForDrain[T any](ctx, ctx2 context.Context, ch chan T) {
	n := len(ch)
	if n == 0 {
		return
	}
	ticker := time.NewTicker(5 * time.Millisecond)
	defer ticker.Stop()
	lastProgress := time.Now()
	for n > 0 {
		select {
		case <-ctx.Done():
			return
		case <-ctx2.Done():
			return
		case now := <-ticker.C:
			if cur := len(ch); cur < n {
				n = cur
				lastProgress = now
			} else if now.Sub(lastProgress) > drainStallTimeout {
				return
			}
		}
	}
}

// routeMessage routes one message from the CLI. Returns false if the read
// loop should stop.
func (q *Query) routeMessage(ctx context.Context, msg json.RawMessage) bool {
	if q.closedFlag.Load() {
		return false
	}

	var env routeEnvelope
	if err := json.Unmarshal(msg, &env); err != nil {
		var typeErr *json.UnmarshalTypeError
		if !errors.As(err, &typeErr) {
			return true
		}
	}

	switch env.Type {
	case MessageTypeControlResponse:
		q.handleControlResponse(msg)
		return true
	case MessageTypeControlRequest:
		// Register the request here, so that a cancel right behind it is not
		// missed, and handle it in a separate goroutine to avoid blocking
		// the reader.
		if handle := q.acceptControlRequest(msg); handle != nil {
			go handle()
		}
		return true
	case MessageTypeControlCancelRequest:
		var cancelWire struct {
			RequestID string `json:"request_id"`
		}
		if err := json.Unmarshal(msg, &cancelWire); err == nil && cancelWire.RequestID != "" {
			q.mu.Lock()
			cancel, ok := q.inflightRequests[cancelWire.RequestID]
			if ok {
				delete(q.inflightRequests, cancelWire.RequestID)
			}
			q.mu.Unlock()
			if ok {
				cancel()
			}
		}
		return true
	case MessageTypeTranscriptMirror:
		// SessionStore write path: hand mirror frames to the batcher; never
		// forward them to consumers.
		if q.mirror != nil {
			var frame struct {
				FilePath string              `json:"filePath"`
				Entries  []SessionStoreEntry `json:"entries"`
			}
			if err := json.Unmarshal(msg, &frame); err == nil {
				q.mirror.enqueue(frame.FilePath, frame.Entries)
			}
		}
		return true
	}

	isSessionState := env.Type == MessageTypeSystem && env.Subtype == "session_state_changed"

	if env.Type == MessageTypeSystem {
		q.runMu.Lock()
		hadTasks := len(q.inflightTasks) > 0
		q.trackTaskLifecycleLocked(&env)
		if hadTasks && len(q.inflightTasks) == 0 {
			// The ceiling left the last tracked agent alone; the wait
			// between turns starts over now that it settled.
			q.rearmCeilingBetweenTurnsLocked()
		}
		if isSessionState {
			q.onSessionStateLocked(rawString(env.State))
		}
		q.runMu.Unlock()
		// Frames the CLI sent only because the transport asked for them
		// (CLAUDE_CODE_SDK_READS_SESSION_STATE); the caller did not opt in.
		// Kept only for ReceiveResponse to read until idle.
		if isSessionState && rawIsTrue(env.SdkHostOnly) && !q.readUntilIdle {
			return true
		}
	}

	if env.Type == MessageTypeResult {
		// Flush pending mirror entries before forwarding the result so
		// consumers observing it can rely on the store being up to date.
		if q.mirror != nil {
			q.mirror.flush()
		}
		var errorPayload map[string]any
		if rawIsTrue(env.IsError) {
			_ = json.Unmarshal(msg, &errorPayload)
		}
		q.runMu.Lock()
		q.resultReceived = true
		q.turnInProgress = false
		// A result ends a turn, not necessarily the run: a background agent
		// that finished just before it still wakes the session for another
		// turn, whose control requests need stdin. A CLI that reports
		// session state stays "running" while such a turn is owed.
		if !q.hasSessionState || q.sessionState == "idle" || !q.hasBidirectionalNeeds() {
			q.maybeEndRunLocked()
		} else if q.sessionState != "requires_action" {
			q.armCeilingLocked()
		}
		q.lastErrorResult = errorPayload
		q.runMu.Unlock()
	} else if !isSessionState {
		// Anything else means the conversation moved on; a ProcessError now
		// is a fresh crash, not the expected exit after an error result.
		q.runMu.Lock()
		q.lastErrorResult = nil
		if (env.Type == MessageTypeAssistant || env.Type == MessageTypeStreamEvent) && rawIsNull(env.ParentToolUseID) {
			// A main-thread turn is under way: stop the ceiling and reopen
			// the run even if the ceiling ended it.
			q.turnInProgress = true
			q.reopenRunLocked()
			q.clearCeilingLocked()
		}
		q.runMu.Unlock()
	}

	// Regular SDK messages go to the stream
	select {
	case q.messageChan <- msg:
		return true
	case <-ctx.Done():
		return false
	case <-q.ctx.Done():
		return false
	}
}

// --- Run state machine (all *Locked methods require q.runMu) ---

// trackTaskLifecycleLocked tracks in-flight tasks from system task lifecycle
// frames. task_started marks a deferring task in flight; task_notification
// or a task_updated patch with a terminal status clears it.
func (q *Query) trackTaskLifecycleLocked(env *routeEnvelope) {
	if env.TaskID == "" {
		return
	}
	switch env.Subtype {
	case "task_started":
		if deferringTaskTypes[env.TaskType] {
			q.inflightTasks[env.TaskID] = struct{}{}
		}
	case "task_notification":
		delete(q.inflightTasks, env.TaskID)
	case "task_updated":
		var patch struct {
			Status any `json:"status"`
		}
		if json.Unmarshal(env.Patch, &patch) == nil {
			if s, ok := patch.Status.(string); ok && IsTerminalTaskStatus(s) {
				delete(q.inflightTasks, env.TaskID)
			}
		}
	}
}

func (q *Query) onSessionStateLocked(state string) {
	q.sessionState = state
	q.hasSessionState = true
	if state == "idle" {
		if q.resultReceived || q.waitsWithoutPrompt {
			q.maybeEndRunLocked()
		}
		return
	}
	// Work the CLI took up after the run ended reopens the run.
	q.reopenRunLocked()
	if state == "requires_action" {
		// The host is answering a request; stdin must outlast it.
		q.clearCeilingLocked()
	} else {
		q.rearmCeilingBetweenTurnsLocked()
	}
}

// maybeEndRunLocked ends the run unless a tracked background task is still
// in flight (it may still need hook/SDK-MCP control responses over stdin).
func (q *Query) maybeEndRunLocked() {
	if len(q.inflightTasks) > 0 {
		return
	}
	q.endRunLocked()
}

// endRunLocked marks the run over and wakes the stdin-closing waiter.
func (q *Query) endRunLocked() {
	q.clearCeilingLocked()
	if !q.runEndedClosed {
		close(q.runEnded)
		q.runEndedClosed = true
	}
}

// reopenRunLocked reopens an ended run for work that started after it
// ended. Once stdin is closed, or the reader is gone, the run stays ended.
func (q *Query) reopenRunLocked() {
	if q.runEndedClosed && !q.runFinal {
		q.runEnded = make(chan struct{})
		q.runEndedClosed = false
	}
}

// armCeilingLocked ends the run anyway once the ceiling passes with no new
// turn, so work that never finishes cannot hold stdin open forever.
func (q *Query) armCeilingLocked() {
	q.clearCeilingLocked()
	if q.runEndCeiling <= 0 || q.runEndedClosed || q.runFinal || q.closedFlag.Load() ||
		q.turnInProgress || !q.hasBidirectionalNeeds() {
		return
	}
	gen := q.ceilingGen
	q.ceilingTimer = time.AfterFunc(q.runEndCeiling, func() { q.endRunAtCeiling(gen) })
}

func (q *Query) rearmCeilingBetweenTurnsLocked() {
	if q.resultReceived && q.hasSessionState && q.sessionState != "idle" && q.sessionState != "requires_action" {
		q.armCeilingLocked()
	}
}

func (q *Query) endRunAtCeiling(gen int) {
	q.runMu.Lock()
	defer q.runMu.Unlock()
	if gen != q.ceilingGen {
		return
	}
	q.ceilingTimer = nil
	if len(q.inflightTasks) > 0 {
		// A tracked background agent is still running and may still need
		// stdin; the ceiling starts over once it settles.
		return
	}
	q.endRunLocked()
}

func (q *Query) clearCeilingLocked() {
	q.ceilingGen++
	if q.ceilingTimer != nil {
		q.ceilingTimer.Stop()
		q.ceilingTimer = nil
	}
}

// hasBidirectionalNeeds reports whether the CLI may still send control
// requests that need a reply (SDK MCP servers, hooks, or a CanUseTool
// callback). Closing stdin while any of these are configured makes every
// later request fail CLI-side with "Stream closed".
func (q *Query) hasBidirectionalNeeds() bool {
	return len(q.sdkMcpServers) > 0 || len(q.hooks) > 0 || q.canUseTool != nil
}

// cliHasRunUnderWay reports whether the CLI reports a run, such as a
// deferred tool call it reruns on a resume.
func (q *Query) cliHasRunUnderWay() bool {
	q.runMu.Lock()
	defer q.runMu.Unlock()
	return q.cliHasRunUnderWayLocked()
}

// cliHasRunUnderWayLocked is cliHasRunUnderWay for callers holding runMu.
func (q *Query) cliHasRunUnderWayLocked() bool {
	state, has := q.sessionState, q.hasSessionState
	if !has {
		var init initializeResponse
		if raw := q.GetInitializationResult(); raw != nil {
			_ = json.Unmarshal(raw, &init)
		}
		if init.ResumesDeferredTool {
			return true
		}
		state = init.SessionState
	}
	return state == "running" || state == "requires_action"
}

// failPendingRequests sends err to all pending control requests.
func (q *Query) failPendingRequests(err error) {
	q.mu.Lock()
	defer q.mu.Unlock()

	for requestID, ch := range q.pendingResponses {
		select {
		case ch <- &controlResponsePayload{
			Subtype:   ControlSubtypeError,
			RequestID: requestID,
			Error:     err.Error(),
			err:       err,
		}:
		default:
		}
		delete(q.pendingResponses, requestID)
	}
}

// handleControlResponse handles incoming control response from CLI.
func (q *Query) handleControlResponse(msg json.RawMessage) {
	var wire controlResponseMessage
	if err := json.Unmarshal(msg, &wire); err != nil {
		return
	}

	if wire.Response.RequestID == "" {
		return
	}

	q.mu.Lock()
	ch, ok := q.pendingResponses[wire.Response.RequestID]
	if ok {
		delete(q.pendingResponses, wire.Response.RequestID)
	}
	q.mu.Unlock()

	if ok && ch != nil {
		payload := wire.Response
		select {
		case ch <- &payload:
		default:
		}
	}
}

// acceptControlRequest registers an incoming control request as in flight and
// returns the function that handles it, or nil if the request is malformed.
func (q *Query) acceptControlRequest(msg json.RawMessage) func() {
	var wire controlRequestWire
	if err := json.Unmarshal(msg, &wire); err != nil {
		return nil
	}
	if wire.RequestID == "" || wire.Request == nil {
		return nil
	}

	// Peek at the subtype
	var envelope subtypeEnvelope
	if err := json.Unmarshal(wire.Request, &envelope); err != nil {
		return nil
	}

	// Register a cancel function so the CLI can abandon this request via
	// control_cancel_request. When cancelled, we skip sending a response —
	// the CLI has already moved on.
	reqCtx, cancel := context.WithCancel(q.ctx)
	q.mu.Lock()
	q.inflightRequests[wire.RequestID] = cancel
	q.mu.Unlock()
	return func() { q.handleControlRequest(reqCtx, cancel, wire, envelope.Subtype) }
}

// handleControlRequest answers an accepted control request.
func (q *Query) handleControlRequest(reqCtx context.Context, cancel context.CancelFunc, wire controlRequestWire, subtype ControlSubtype) {
	defer func() {
		q.mu.Lock()
		delete(q.inflightRequests, wire.RequestID)
		q.mu.Unlock()
		cancel()
	}()

	var responseData any
	var err error

	switch subtype {
	case ControlSubtypeCanUseTool:
		responseData, err = q.handleCanUseTool(reqCtx, wire.Request)
	case ControlSubtypeHookCallback:
		responseData, err = q.handleHookCallback(reqCtx, wire.Request)
	case ControlSubtypeMcpMessage:
		responseData, err = q.handleMcpMessage(wire.Request)
	default:
		err = fmt.Errorf("unsupported control request subtype: %s", subtype)
	}

	// If the CLI cancelled this request, skip sending a response.
	if reqCtx.Err() != nil {
		return
	}

	// Send response
	var response controlResponseMessage
	if err != nil {
		response = controlResponseMessage{
			Type: MessageTypeControlResponse,
			Response: controlResponsePayload{
				Subtype:   ControlSubtypeError,
				RequestID: wire.RequestID,
				Error:     err.Error(),
			},
		}
	} else {
		rawResponse, mErr := json.Marshal(responseData)
		if mErr != nil {
			response = controlResponseMessage{
				Type: MessageTypeControlResponse,
				Response: controlResponsePayload{
					Subtype:   ControlSubtypeError,
					RequestID: wire.RequestID,
					Error:     fmt.Sprintf("failed to marshal response: %v", mErr),
				},
			}
		} else {
			response = controlResponseMessage{
				Type: MessageTypeControlResponse,
				Response: controlResponsePayload{
					Subtype:   ControlSubtypeSuccess,
					RequestID: wire.RequestID,
					Response:  rawResponse,
				},
			}
		}
	}

	data, _ := json.Marshal(response)
	_ = q.transport.Write(q.ctx, string(data)+"\n")
}

// permissionUpdatesToWire converts the permission updates of an allow
// result. It returns nil (and logs a warning) if any update cannot be
// converted: the updates are sent all together or not at all, because the
// one that failed may be a restriction the others were meant to come with.
func permissionUpdatesToWire(updates []*PermissionUpdate) []map[string]any {
	wire := make([]map[string]any, 0, len(updates))
	for i, update := range updates {
		if update == nil {
			continue
		}
		m, err := update.ToWire()
		if err != nil {
			logger().Warn(fmt.Sprintf(
				"claudeagent: the CanUseTool callback allowed the tool call, but none of its permission updates were applied, because UpdatedPermissions[%d] cannot be sent: %v",
				i, err))
			return nil
		}
		wire = append(wire, m)
	}
	return wire
}

// handleCanUseTool handles tool permission requests.
func (q *Query) handleCanUseTool(reqCtx context.Context, raw json.RawMessage) (any, error) {
	if q.canUseTool == nil {
		return nil, fmt.Errorf("canUseTool callback is not provided")
	}

	var req canUseToolRequest
	if err := json.Unmarshal(raw, &req); err != nil {
		return nil, fmt.Errorf("failed to unmarshal can_use_tool request: %w", err)
	}

	ctx := ToolPermissionContext{
		Signal:         reqCtx,
		Suggestions:    req.PermissionSuggestions,
		ToolUseID:      req.ToolUseID,
		AgentID:        req.AgentID,
		BlockedPath:    req.BlockedPath,
		DecisionReason: req.DecisionReason,
		Title:          req.Title,
		DisplayName:    req.DisplayName,
		Description:    req.Description,

		AutoModeUnchecked: rawIsTrue(req.AutoModeUnchecked),
	}

	result, err := q.canUseTool(req.ToolName, req.Input, ctx)
	if err != nil {
		return nil, err
	}

	switch r := result.(type) {
	case *PermissionResultAllow:
		if r == nil {
			return nil, fmt.Errorf("tool permission callback returned a nil *PermissionResultAllow")
		}
		return allowResponse(*r, req.Input), nil
	case PermissionResultAllow:
		return allowResponse(r, req.Input), nil
	case *PermissionResultDeny:
		if r == nil {
			return nil, fmt.Errorf("tool permission callback returned a nil *PermissionResultDeny")
		}
		return denyResponse(*r, req.ToolName), nil
	case PermissionResultDeny:
		return denyResponse(r, req.ToolName), nil
	default:
		return nil, fmt.Errorf("tool permission callback must return PermissionResultAllow or PermissionResultDeny, got %T", result)
	}
}

func allowResponse(r PermissionResultAllow, originalInput map[string]any) map[string]any {
	updatedInput := r.UpdatedInput
	if updatedInput == nil {
		updatedInput = originalInput
	}
	resp := map[string]any{
		"behavior":     PermissionBehaviorAllow,
		"updatedInput": updatedInput,
	}
	if r.UpdatedPermissions != nil {
		if updates := permissionUpdatesToWire(r.UpdatedPermissions); updates != nil {
			resp["updatedPermissions"] = updates
		}
	}
	return resp
}

func denyResponse(r PermissionResultDeny, toolName string) map[string]any {
	// Claude Code can put this message in an error tool result, and the API
	// refuses one with empty content.
	message := r.Message
	if strings.TrimSpace(message) == "" {
		message = fmt.Sprintf("Permission to use %s has been denied.", toolName)
	}
	resp := map[string]any{
		"behavior": PermissionBehaviorDeny,
		"message":  message,
	}
	if r.Interrupt {
		resp["interrupt"] = true
	}
	return resp
}

// handleHookCallback handles hook callback requests.
func (q *Query) handleHookCallback(reqCtx context.Context, raw json.RawMessage) (any, error) {
	var req hookCallbackRequest
	if err := json.Unmarshal(raw, &req); err != nil {
		return nil, fmt.Errorf("failed to unmarshal hook_callback request: %w", err)
	}

	q.mu.Lock()
	callback, ok := q.hookCallbacks[req.CallbackID]
	q.mu.Unlock()

	if !ok {
		return nil, fmt.Errorf("no hook callback found for ID: %s", req.CallbackID)
	}

	ctx := HookContext{
		Signal: reqCtx,
	}

	output, err := callback(req.Input, req.ToolUseID, ctx)
	if err != nil {
		return nil, err
	}

	return output, nil
}

// handleMcpMessage handles SDK MCP server requests.
func (q *Query) handleMcpMessage(raw json.RawMessage) (any, error) {
	var req mcpMessageRequest
	if err := json.Unmarshal(raw, &req); err != nil {
		return nil, fmt.Errorf("failed to unmarshal mcp_message request: %w", err)
	}

	if req.ServerName == "" {
		return nil, fmt.Errorf("missing server_name for MCP request")
	}

	resp := q.handleSdkMcpRequest(req.ServerName, &req.Message)
	return mcpMessageResponse{McpResponse: resp}, nil
}

func newJSONRPCResult(id any, result any) *jsonrpcResponse {
	return &jsonrpcResponse{JSONRPC: "2.0", ID: id, Result: result}
}

func newJSONRPCError(id any, code int, msg string) *jsonrpcResponse {
	return &jsonrpcResponse{JSONRPC: "2.0", ID: id, Error: &jsonrpcError{Code: code, Message: msg}}
}

// handleSdkMcpRequest handles an MCP JSONRPC request for an SDK server.
func (q *Query) handleSdkMcpRequest(serverName string, req *jsonrpcRequest) *jsonrpcResponse {
	if q.sdkMcpServers == nil {
		return newJSONRPCError(req.ID, -32601, fmt.Sprintf("Server '%s' not found", serverName))
	}

	server, ok := q.sdkMcpServers[serverName]
	if !ok {
		return newJSONRPCError(req.ID, -32601, fmt.Sprintf("Server '%s' not found", serverName))
	}

	switch req.Method {
	case jsonrpcMethodInitialize:
		return newJSONRPCResult(req.ID, mcpInitializeResult{
			ProtocolVersion: "2024-11-05",
			Capabilities:    mcpCapabilities{Tools: map[string]any{}},
			ServerInfo:      mcpServerInfo{Name: server.Name, Version: server.Version},
		})

	case jsonrpcMethodToolsList:
		tools := server.GetTools()
		toolsData := make([]mcpToolInfo, len(tools))
		for i, tool := range tools {
			info := mcpToolInfo{
				Name:        tool.Name,
				Description: tool.Description,
				InputSchema: tool.InputSchema,
			}
			if info.InputSchema == nil || tool.InputSchema == nil {
				info.InputSchema = &jsonschema.Schema{Type: "object", Properties: map[string]*jsonschema.Schema{}}
			}
			if tool.Annotations != nil {
				if tool.Annotations.hasValue() {
					info.Annotations = tool.Annotations
				}
				// Forward maxResultSizeChars via _meta so it survives Zod
				// annotation stripping on the CLI side.
				if tool.Annotations.MaxResultSizeChars != nil {
					info.Meta = map[string]any{
						"anthropic/maxResultSizeChars": *tool.Annotations.MaxResultSizeChars,
					}
				}
			}
			toolsData[i] = info
		}
		return newJSONRPCResult(req.ID, mcpToolsListResult{Tools: toolsData})

	case jsonrpcMethodToolsCall:
		var params mcpToolsCallParams
		if err := json.Unmarshal(req.Params, &params); err != nil {
			return newJSONRPCError(req.ID, -32602, "invalid params for tools/call")
		}
		toolName := params.Name
		arguments := params.Arguments

		tool := server.FindTool(toolName)
		if tool == nil {
			return newJSONRPCError(req.ID, -32601, fmt.Sprintf("Tool '%s' not found", toolName))
		}

		if tool.Handler == nil {
			return newJSONRPCError(req.ID, -32603, fmt.Sprintf("Tool '%s' has no handler", toolName))
		}

		content, err := tool.Handler(arguments)
		if err != nil {
			return newJSONRPCResult(req.ID, mcpToolCallResult{
				Content: []map[string]any{{"type": "text", "text": err.Error()}},
				IsError: true,
			})
		}

		if content == nil {
			content = []map[string]any{} // MCP requires a list
		}
		return newJSONRPCResult(req.ID, mcpToolCallResult{Content: content})

	case jsonrpcMethodNotificationsInitialized:
		// JSON-RPC notifications get no reply, but the control request that
		// carried one still expects an ack.
		return newJSONRPCResult(nil, struct{}{})

	default:
		return newJSONRPCError(req.ID, -32601, fmt.Sprintf("Method '%s' not found", req.Method))
	}
}

// sendControlRequest sends a control request to CLI and waits for response.
func (q *Query) sendControlRequest(request any, timeout time.Duration) (json.RawMessage, error) {
	if !q.isStreamingMode {
		return nil, fmt.Errorf("control requests require streaming mode")
	}

	// Generate unique request ID
	counter := atomic.AddInt64(&q.requestCounter, 1)
	randBytes := make([]byte, 4)
	_, _ = rand.Read(randBytes)
	requestID := fmt.Sprintf("req_%d_%s", counter, hex.EncodeToString(randBytes))

	// Build request
	controlRequest := controlRequestMessage{
		Type:      MessageTypeControlRequest,
		RequestID: requestID,
		Request:   request,
	}

	data, err := json.Marshal(controlRequest)
	if err != nil {
		return nil, fmt.Errorf("failed to marshal control request: %w", err)
	}

	// Create response channel
	responseChan := make(chan *controlResponsePayload, 1)
	q.mu.Lock()
	q.pendingResponses[requestID] = responseChan
	q.mu.Unlock()

	if err := q.transport.Write(q.ctx, string(data)+"\n"); err != nil {
		q.mu.Lock()
		delete(q.pendingResponses, requestID)
		q.mu.Unlock()
		return nil, err
	}

	// Wait for response with timeout
	ctx, cancel := context.WithTimeout(q.ctx, timeout)
	defer cancel()

	result := func(payload *controlResponsePayload) (json.RawMessage, error) {
		if payload.err != nil {
			return nil, payload.err
		}
		if payload.Subtype == ControlSubtypeError {
			return nil, fmt.Errorf("control request error: %s", payload.Error)
		}
		return payload.Response, nil
	}
	forget := func() {
		q.mu.Lock()
		delete(q.pendingResponses, requestID)
		q.mu.Unlock()
	}

	select {
	case payload := <-responseChan:
		return result(payload)

	case <-q.readerDone:
		// The answer, or the reader's own error, may have come in just before.
		select {
		case payload := <-responseChan:
			return result(payload)
		default:
		}
		forget()
		return nil, ErrTransportClosed

	case <-ctx.Done():
		forget()
		if q.ctx.Err() != nil {
			return nil, ErrTransportClosed
		}
		var env subtypeEnvelope
		if raw, mErr := json.Marshal(request); mErr == nil {
			_ = json.Unmarshal(raw, &env)
		}
		return nil, fmt.Errorf("control request timeout: %s", env.Subtype)
	}
}

// Initialize initializes the control protocol if in streaming mode.
func (q *Query) Initialize() (json.RawMessage, error) {
	if !q.isStreamingMode {
		return nil, nil
	}

	// Build hooks configuration for initialization
	var hooksConfig map[string][]hookMatcherConfig
	blocksOnFailure := false
	for event, matchers := range q.hooks {
		if len(matchers) == 0 {
			continue
		}

		configs := make([]hookMatcherConfig, 0, len(matchers))
		for _, matcher := range matchers {
			if matcher == nil {
				continue
			}
			callbackIDs := make([]string, 0, len(matcher.Hooks))
			for _, callback := range matcher.Hooks {
				callbackID := fmt.Sprintf("hook_%d", atomic.AddInt64(&q.nextCallbackID, 1))
				q.mu.Lock()
				q.hookCallbacks[callbackID] = callback
				q.mu.Unlock()
				callbackIDs = append(callbackIDs, callbackID)
			}

			cfg := hookMatcherConfig{
				Matcher:         matcher.Matcher,
				HookCallbackIDs: callbackIDs,
				Timeout:         matcher.Timeout,
			}
			if matcher.OnFailure != "" {
				cfg.OnFailure = string(matcher.OnFailure)
				// The CLI reads an unknown value as "block".
				if matcher.OnFailure != HookOnFailureContinue {
					blocksOnFailure = true
				}
			}
			configs = append(configs, cfg)
		}
		if hooksConfig == nil {
			hooksConfig = make(map[string][]hookMatcherConfig)
		}
		hooksConfig[string(event)] = configs
	}

	req := initializeRequest{
		Subtype:                ControlSubtypeInitialize,
		Hooks:                  hooksConfig,
		ExcludeDynamicSections: q.excludeDynamicSections,
		SystemPromptSnapshot:   q.systemPromptSnapshot,
		ForwardSubagentText:    q.forwardSubagentText,

		AskWhenAutoModeCannotCheck: q.askWhenAutoModeCannotCheck,
	}
	if len(q.agents) > 0 {
		req.Agents = q.agents
	}
	if q.skills != nil {
		req.Skills = &q.skills
	}

	response, err := q.sendControlRequest(req, q.initializeTimeout)
	if err != nil {
		return nil, err
	}

	// A guard set to fail closed would fail open or never run. A responder
	// that doesn't honor onFailure (an older CLI) drops the field and
	// answers normally; hooks_applied false means nothing registered these
	// callbacks, as on a process that was already running.
	if blocksOnFailure {
		var resp initializeResponse
		_ = json.Unmarshal(response, &resp)
		if !resp.HookOnFailureSupported {
			return nil, NewCLIConnectionError("the process answering initialize does not honor OnFailure on hook matchers, so a hook that fails would not block; update Claude Code if it is old, or remove OnFailure: HookOnFailureBlock from your hooks", nil)
		}
		if resp.HooksApplied != nil && !*resp.HooksApplied {
			return nil, NewCLIConnectionError("this session was already running and did not register your hooks, so a hook set to OnFailure: HookOnFailureBlock would never run; start a new session, or remove OnFailure: HookOnFailureBlock from your hooks", nil)
		}
	}

	q.mu.Lock()
	q.initialized = true
	q.initializationResult = response
	q.mu.Unlock()

	return response, nil
}

// Interrupt sends an interrupt control request.
func (q *Query) Interrupt() error {
	q.prompts.noteInterrupt()
	_, err := q.sendControlRequest(interruptRequest{Subtype: ControlSubtypeInterrupt}, 60*time.Second)
	return err
}

// SetPermissionMode changes the permission mode.
func (q *Query) SetPermissionMode(mode string) error {
	_, err := q.SetPermissionModeWithResult(mode)
	return err
}

// SetPermissionModeWithResult changes the permission mode and returns the mode
// now in effect. See ClaudeSDKClient.SetPermissionModeWithResult.
func (q *Query) SetPermissionModeWithResult(mode string) (PermissionMode, error) {
	raw, err := q.sendControlRequest(setPermissionModeRequest{
		Subtype: ControlSubtypeSetPermissionMode,
		Mode:    mode,
	}, 60*time.Second)
	if err != nil {
		return "", err
	}
	var resp struct {
		Mode string `json:"mode"`
	}
	if json.Unmarshal(raw, &resp) != nil {
		return "", nil
	}
	switch current := PermissionMode(resp.Mode); current {
	case "manual": // Claude Code's alias for "default"
		return PermissionModeDefault, nil
	case PermissionModeDefault, PermissionModeAcceptEdits, PermissionModePlan,
		PermissionModeBypassPermissions, PermissionModeDontAsk, PermissionModeAuto:
		return current, nil
	}
	return "", nil
}

// SetModel changes the AI model. Pass nil to use default.
func (q *Query) SetModel(model *string) error {
	var m any
	if model != nil {
		m = *model
	}
	_, err := q.sendControlRequest(setModelRequest{
		Subtype: ControlSubtypeSetModel,
		Model:   m,
	}, 60*time.Second)
	return err
}

// GetMcpStatus gets current MCP server connection status.
func (q *Query) GetMcpStatus() (json.RawMessage, error) {
	return q.sendControlRequest(mcpStatusRequest{Subtype: ControlSubtypeMcpStatus}, 60*time.Second)
}

// RewindFiles rewinds tracked files to their state at a specific user message.
func (q *Query) RewindFiles(userMessageID string) error {
	_, err := q.sendControlRequest(rewindFilesRequest{
		Subtype:       ControlSubtypeRewindFiles,
		UserMessageID: userMessageID,
	}, 60*time.Second)
	return err
}

// GetContextUsage gets a breakdown of current context window usage by category.
func (q *Query) GetContextUsage() (json.RawMessage, error) {
	return q.sendControlRequest(contextUsageRequest{Subtype: ControlSubtypeContextUsage}, 60*time.Second)
}

// ReconnectMcpServer reconnects a disconnected or failed MCP server.
func (q *Query) ReconnectMcpServer(serverName string) error {
	_, err := q.sendControlRequest(mcpReconnectRequest{
		Subtype:    ControlSubtypeMcpReconnect,
		ServerName: serverName,
	}, 60*time.Second)
	return err
}

// ToggleMcpServer enables or disables an MCP server.
func (q *Query) ToggleMcpServer(serverName string, enabled bool) error {
	_, err := q.sendControlRequest(mcpToggleRequest{
		Subtype:    ControlSubtypeMcpToggle,
		ServerName: serverName,
		Enabled:    enabled,
	}, 60*time.Second)
	return err
}

// StopTask stops a running task by task ID. Afterwards the CLI reports the
// task's end as a TaskUpdatedMessage whose status is terminal ("killed");
// a TaskNotificationMessage with status "stopped" may follow but is
// sometimes suppressed.
func (q *Query) StopTask(taskID string) error {
	_, err := q.sendControlRequest(stopTaskRequest{
		Subtype: ControlSubtypeStopTask,
		TaskID:  taskID,
	}, 60*time.Second)
	return err
}

// ReceiveMessages returns a channel for receiving SDK messages.
func (q *Query) ReceiveMessages() <-chan json.RawMessage {
	return q.messageChan
}

// Errors returns a channel for receiving errors. An error is delivered only
// after the consumer has received every message routed before it, and the
// message channel is closed right after.
func (q *Query) Errors() <-chan error {
	return q.errorChan
}

// GetInitializationResult returns the initialization result.
func (q *Query) GetInitializationResult() json.RawMessage {
	q.mu.Lock()
	defer q.mu.Unlock()
	return q.initializationResult
}

// stampUserMessage applies VerbatimPrompts to an outgoing user message: it
// returns message unchanged when verbatim is false, otherwise a copy with
// client_composed set to true (overwriting any caller-supplied value).
func stampUserMessage(message map[string]any, verbatim bool) map[string]any {
	if !verbatim {
		return message
	}
	out := make(map[string]any, len(message)+1)
	maps.Copy(out, message)
	out["client_composed"] = true
	return out
}

// beginPrompt records that a prompt is about to be written: it owes a run
// of its own, so an earlier run having ended does not end it.
func (q *Query) beginPrompt() {
	q.runMu.Lock()
	q.reopenRunLocked()
	q.resultReceived = false
	q.clearCeilingLocked()
	q.runMu.Unlock()
}

// WaitForResultAndEndInput waits for the end of the run (if needed) and
// then closes stdin.
//
// If SDK MCP servers, hooks, or a CanUseTool callback require bidirectional
// communication, stdin stays open until the run ends: the CLI's "idle"
// session state after a result, or, from a CLI that reports no session
// state, the first result with no tracked background agent in flight. The
// wait is bounded between turns by CLAUDE_CODE_PRINT_BG_WAIT_CEILING_MS
// (10 minutes by default).
func (q *Query) WaitForResultAndEndInput() error {
	return q.waitForResultAndEndInput(context.Background())
}

// waitForResultAndEndInput is WaitForResultAndEndInput that gives up, leaving
// stdin open, once ctx is done.
func (q *Query) waitForResultAndEndInput(ctx context.Context) error {
	q.runMu.Lock()
	// Look again after each wake-up: work the CLI took up in the meantime
	// reopens the run.
	for q.hasBidirectionalNeeds() && !q.runEndedClosed && q.ctx.Err() == nil {
		ch := q.runEnded
		q.runMu.Unlock()
		select {
		case <-ch:
		case <-q.ctx.Done():
		case <-ctx.Done():
			return ctx.Err()
		}
		q.runMu.Lock()
	}
	q.runFinal = true
	q.clearCeilingLocked()
	q.runMu.Unlock()
	return q.transport.EndInput()
}

// StreamInput streams input messages to transport, then closes stdin.
//
// If SDK MCP servers, hooks, or a CanUseTool callback are present, it waits
// for the run to end before closing stdin (see WaitForResultAndEndInput).
// Each prompt written owes a run of its own, so the wait is for the last
// prompt's run. With no prompt written, it waits only if the CLI reports a
// run under way, such as a deferred tool call it reruns on a resume.
//
// When ctx is done it returns ctx.Err() and leaves stdin open.
func (q *Query) StreamInput(ctx context.Context, messages <-chan map[string]any) error {
	written := 0
	var streamErr error
loop:
	for {
		select {
		case <-ctx.Done():
			return ctx.Err()
		case <-q.ctx.Done():
			break loop
		case msg, ok := <-messages:
			if !ok {
				break loop
			}
			if q.closedFlag.Load() {
				break loop
			}
			// Encode first, so a prompt that can't be encoded leaves the run as it is.
			data, err := q.encodePrompt(msg, q.verbatimPrompts)
			if err != nil {
				streamErr = fmt.Errorf("failed to marshal message: %w", err)
				break loop
			}
			q.beginPrompt()
			if err := q.transport.Write(ctx, string(data)+"\n"); err != nil {
				streamErr = err
				break loop
			}
			written++
		}
	}

	// Decide and record in one critical section, so an "idle" routed in
	// between is not missed.
	var endErr error
	q.runMu.Lock()
	wait := written > 0 || q.cliHasRunUnderWayLocked()
	if wait {
		q.waitsWithoutPrompt = written == 0
	} else {
		// No prompt was written and the CLI reports no run, so nothing will
		// end a wait. Close stdin now.
		q.runFinal = true
	}
	q.runMu.Unlock()
	if wait {
		endErr = q.waitForResultAndEndInput(ctx)
	} else {
		endErr = q.transport.EndInput()
	}
	if streamErr != nil {
		return streamErr
	}
	return endErr
}

// Close closes the query and transport.
func (q *Query) Close() error {
	q.mu.Lock()
	if q.closed {
		q.mu.Unlock()
		return nil
	}
	q.closed = true
	q.mu.Unlock()
	q.closedFlag.Store(true)

	// Final-flush mirror entries before tearing down so the current turn is
	// not dropped when the process exits immediately.
	if q.mirror != nil {
		q.mirror.close()
	}

	q.cancel()
	q.runMu.Lock()
	q.clearCeilingLocked()
	q.runMu.Unlock()
	q.wg.Wait()

	return q.transport.Close()
}
