package claudeagent

// ClaudeSDKClient.ReceiveResponse with ClaudeAgentOptions.WaitForBackgroundAgents.
//
// Ported from claude-agent-sdk-python: Query's prompt accounting and
// ClaudeSDKClient._receive_until_idle. What counts is the session state and
// the prompts answered as of the last frame the consumer took, not as of the
// last frame read from the CLI, which runs ahead. So frames are handed over on
// unbuffered channels and accounted for when they are taken.

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"maps"
	"slices"
	"sync"
	"time"
)

// idleResultGrace is how long ReceiveResponse waits for a turn's result after
// an "idle" that arrived inside that turn (some CLI versions send "idle" just
// before the result). A variable so tests can shorten it.
var idleResultGrace = 5 * time.Second

const (
	sessionStateIdle           = "idle"
	sessionStateRequiresAction = "requires_action"
)

// trackedPrompt is a prompt written and not yet answered.
type trackedPrompt struct {
	uuid string
	// finished is set when the CLI reports that it is done with the prompt;
	// the entry then goes at the next result or idle, answered or not.
	finished bool
}

// promptTracker matches results to the prompts they answer.
type promptTracker struct {
	mu      sync.Mutex
	pending []trackedPrompt // oldest first
	written int
	// writtenAtLastAnswer is written as of the last result that answered a
	// prompt.
	writtenAtLastAnswer int
	// resultsListPrompts is set once any result has listed the prompts it
	// answered (user_message_uuids). From then on only those lists count.
	resultsListPrompts bool
	// lastResultAnswered: the last result taken answered a prompt.
	lastResultAnswered bool
	// interrupted: Interrupt was called since the last result was taken.
	interrupted bool
	// state is the session state as of the last frame taken, "" until the CLI
	// reports one (older CLIs never do).
	state string

	// wake has room for one signal, sent when a prompt is written.
	wake chan struct{}
}

func (p *promptTracker) track(uuid string) {
	p.mu.Lock()
	p.pending = append(p.pending, trackedPrompt{uuid: uuid})
	p.written++
	p.mu.Unlock()
	select {
	case p.wake <- struct{}{}:
	default:
	}
}

func (p *promptTracker) noteInterrupt() {
	p.mu.Lock()
	defer p.mu.Unlock()
	p.interrupted = true
}

func (p *promptTracker) unanswered() int {
	p.mu.Lock()
	defer p.mu.Unlock()
	return len(p.pending)
}

func (p *promptTracker) index(uuid string) int {
	return slices.IndexFunc(p.pending, func(t trackedPrompt) bool { return t.uuid == uuid })
}

func (p *promptTracker) dropFinished() {
	p.pending = slices.DeleteFunc(p.pending, func(t trackedPrompt) bool { return t.finished })
}

// consume updates the accounting for a frame the consumer took.
func (p *promptTracker) consume(f *clientFrame) {
	p.mu.Lock()
	defer p.mu.Unlock()
	switch {
	case f.isSessionState():
		p.state = f.state()
		if p.state != sessionStateIdle {
			return
		}
		p.dropFinished()
		if !p.resultsListPrompts && p.written == p.writtenAtLastAnswer {
			// A CLI whose results name no prompts: it is idle, and no prompt
			// was written after the last answered result was read, so take
			// every earlier prompt as answered.
			p.pending = nil
		}
	case f.env.Type == MessageTypeResult:
		p.interrupted = false
		p.accountResult(f)
	case f.env.Type == "command_lifecycle":
		// No result names a prompt the CLI drops, such as one blocked by a
		// UserPromptSubmit hook. It is removed at the next result or idle, not
		// here, because the result that names a prompt taken in mid-turn comes
		// after this frame.
		switch rawString(f.env.State) {
		case "completed", "cancelled", "discarded":
			if i := p.index(rawString(f.env.CommandUUID)); i >= 0 {
				p.pending[i].finished = true
			}
		}
	}
}

// accountResult takes the prompts a result answers off the pending list.
func (p *promptTracker) accountResult(f *clientFrame) {
	var listed []any
	if json.Unmarshal(f.env.UserMessageUUIDs, &listed) != nil || listed == nil {
		var single string
		if json.Unmarshal(f.env.UserMessageUUID, &single) == nil && !rawIsNull(f.env.UserMessageUUID) {
			listed = []any{single}
		} else if len(f.env.UserMessageUUIDs) > 0 && f.env.UserMessageUUIDs[0] == '[' {
			listed = []any{}
		}
	}

	answered := false
	switch {
	case listed != nil:
		// Every prompt the turn consumed: a batch the CLI merged into it and
		// any prompt folded into it mid-turn.
		p.resultsListPrompts = true
		for _, v := range listed {
			if uuid, ok := v.(string); ok {
				if i := p.index(uuid); i >= 0 {
					p.pending = slices.Delete(p.pending, i, i+1)
					answered = true
				}
			}
		}
	case p.resultsListPrompts:
		// This CLI names the prompts each turn answers, so a result naming
		// none answers none of ours.
	default:
		// Older CLIs name no prompts; count one per prompted result.
		answered = f.isPromptedResult()
		if answered && len(p.pending) > 0 {
			p.pending = p.pending[1:]
		}
	}
	p.lastResultAnswered = answered
	if answered {
		p.writtenAtLastAnswer = p.written
	}
	p.dropFinished()
}

// encodePrompt encodes a message about to be written to the CLI, marking it
// client_composed when verbatim. With readUntilIdle, a "user" message gets a
// uuid unless it has a non-empty one, and counts as unanswered until a result
// answers it.
func (q *Query) encodePrompt(message map[string]any, verbatim bool) ([]byte, error) {
	message = stampUserMessage(message, verbatim)
	uuid := ""
	if q.readUntilIdle && fmt.Sprint(message["type"]) == string(MessageTypeUser) {
		if uuid, _ = message["uuid"].(string); uuid == "" {
			uuid = newUUID()
			message = maps.Clone(message)
			message["uuid"] = uuid
		}
	}
	data, err := json.Marshal(message)
	// A message that can't be written must not count as a prompt.
	if err == nil && uuid != "" {
		q.prompts.track(uuid)
	}
	return data, err
}

// backgroundAgentsRunning reports whether a background agent or workflow the
// reader saw start has not finished yet.
func (q *Query) backgroundAgentsRunning() bool {
	q.runMu.Lock()
	defer q.runMu.Unlock()
	return len(q.inflightTasks) > 0
}

// clientFrame is one message from the CLI on its way to the consumer.
type clientFrame struct {
	env struct {
		Type             MessageType     `json:"type"`
		Subtype          string          `json:"subtype"`
		State            json.RawMessage `json:"state"`
		SdkHostOnly      json.RawMessage `json:"sdk_host_only"`
		ParentToolUseID  json.RawMessage `json:"parent_tool_use_id"`
		Origin           json.RawMessage `json:"origin"`
		QueuedTurnCount  json.RawMessage `json:"queued_turn_count"`
		UserMessageUUID  json.RawMessage `json:"user_message_uuid"`
		UserMessageUUIDs json.RawMessage `json:"user_message_uuids"`
		CommandUUID      json.RawMessage `json:"command_uuid"`
	}
	// msg is nil for frames the caller does not see.
	msg Message
	// err is set instead when the message could not be parsed.
	err error
}

func newClientFrame(raw json.RawMessage) *clientFrame {
	f := &clientFrame{}
	_ = json.Unmarshal(raw, &f.env)
	// The caller did not opt in to host-only session-state frames.
	if !f.isSessionState() || !rawIsTrue(f.env.SdkHostOnly) {
		f.msg, f.err = ParseMessage(raw)
	}
	return f
}

func (f *clientFrame) isSessionState() bool {
	return f.env.Type == MessageTypeSystem && f.env.Subtype == "session_state_changed"
}

func (f *clientFrame) state() string {
	var s string
	_ = json.Unmarshal(f.env.State, &s)
	return s
}

// startsMainTurn reports whether the frame shows a main-thread turn under way.
// An init frame opens every turn; a main-thread assistant or stream_event
// frame also counts, in case init was not seen.
func (f *clientFrame) startsMainTurn() bool {
	switch f.env.Type {
	case MessageTypeSystem:
		return f.env.Subtype == "init"
	case MessageTypeAssistant, MessageTypeStreamEvent:
		return rawIsNull(f.env.ParentToolUseID)
	}
	return false
}

// isPromptedResult reports whether a result ends a turn the app's own prompt
// started: no origin, or kind "human". Any other kind is a turn the CLI
// started itself.
func (f *clientFrame) isPromptedResult() bool {
	var origin struct {
		Kind any `json:"kind"`
	}
	if json.Unmarshal(f.env.Origin, &origin) != nil {
		return true
	}
	return origin.Kind == nil || origin.Kind == "human"
}

// queuedTurns is how many of the app's prompts were still queued in the CLI
// when this result was produced.
func (f *clientFrame) queuedTurns() int {
	var n int
	_ = json.Unmarshal(f.env.QueuedTurnCount, &n)
	return n
}

// frameStream hands frames to ReceiveResponse.
type frameStream struct {
	frames chan *clientFrame // unbuffered

	// tail holds the invisible frames left when the CLI's stream ended. It is
	// set before frames is closed.
	mu   sync.Mutex
	tail []*clientFrame
}

func (s *frameStream) popTail() *clientFrame {
	s.mu.Lock()
	defer s.mu.Unlock()
	if len(s.tail) == 0 {
		return nil
	}
	f := s.tail[0]
	s.tail = s.tail[1:]
	return f
}

// pumpFrames replaces parseMessages when WaitForBackgroundAgents is set. Each
// frame goes either to ReceiveResponse, through s, or to a caller reading
// ReceiveMessages, through msgChan. The latter sees only visible messages;
// the invisible frames before one count as taken along with it.
func (c *ClaudeSDKClient) pumpFrames(ctx context.Context, q *Query, s *frameStream, msgChan chan Message, errChan chan error) {
	defer close(s.frames)
	defer close(msgChan)
	defer close(errChan)

	raw := q.ReceiveMessages()
	var queue []*clientFrame
	for {
		visible := slices.IndexFunc(queue, func(f *clientFrame) bool { return f.msg != nil })
		if visible < 0 && raw == nil {
			s.mu.Lock()
			s.tail = queue
			s.mu.Unlock()
			if err := pendingError(q.Errors()); err != nil {
				deliverFatal(ctx, msgChan, errChan, err)
			}
			return
		}

		// Channels left nil are never selected.
		var in <-chan json.RawMessage
		if visible < 0 {
			in = raw
		}
		var frames chan *clientFrame
		var head *clientFrame
		if len(queue) > 0 {
			frames, head = s.frames, queue[0]
		}
		var out chan Message
		var msg Message
		if visible >= 0 {
			out, msg = msgChan, queue[visible].msg
		}

		select {
		case <-ctx.Done():
			return
		case <-q.ctx.Done():
			return
		case data, ok := <-in:
			if !ok {
				raw = nil
				continue
			}
			f := newClientFrame(data)
			if f.err != nil {
				select {
				case errChan <- f.err:
				default:
				}
			}
			queue = append(queue, f)
		case frames <- head:
			queue = queue[1:]
		case out <- msg:
			for _, f := range queue[:visible+1] {
				q.prompts.consume(f)
			}
			queue = queue[visible+1:]
		}
	}
}

type frameWait int

const (
	frameReceived frameWait = iota
	frameStreamEnded
	frameDeadlinePassed
	frameStopped
)

// next takes the next frame off the stream. It gives up once deadline (if not
// zero) passes, or as soon as stop (if not nil) is true.
func (s *frameStream) next(ctx context.Context, q *Query, deadline time.Time, stop func() bool) (*clientFrame, frameWait, error) {
	var timeout <-chan time.Time
	if !deadline.IsZero() {
		timer := time.NewTimer(time.Until(deadline))
		defer timer.Stop()
		timeout = timer.C
	}
	for {
		if err := ctx.Err(); err != nil {
			return nil, frameStopped, err
		}
		if stop != nil && stop() {
			return nil, frameStopped, nil
		}
		select {
		case <-ctx.Done():
		case <-q.prompts.wake:
		case f, ok := <-s.frames:
			if !ok {
				if f = s.popTail(); f == nil {
					return nil, frameStreamEnded, nil
				}
			}
			q.prompts.consume(f)
			return f, frameReceived, nil
		case <-timeout:
			return nil, frameDeadlinePassed, nil
		}
	}
}

// receiveUntilIdle is ReceiveResponse with WaitForBackgroundAgents set.
//
// It ends:
//   - at the first result, if the CLI reports no session state;
//   - at a result that answers one of this call's prompts while another
//     prompt is unanswered or queued (that one is the next call's);
//   - at a result or an "idle" read between turns, once the CLI is idle.
//     Other frames never end the wait, even while the state reads "idle" (a
//     finished shell's task_notification can arrive then);
//   - 5 seconds after an "idle", if this call's own prompt has not started a
//     turn by then. Its answer is then the next call's to read;
//   - after Interrupt, at an "idle" with no prompt outstanding, even if this
//     call has read no result;
//   - when a later prompt is sent, after this call has read its own answer (or
//     once a result has been read, if the call began with no prompt
//     outstanding);
//   - at the end of the stream;
//   - when CLAUDE_CODE_PRINT_BG_WAIT_CEILING_MS passes between turns. The
//     clock restarts at each result, at each "running" and when the last
//     tracked background agent finishes. It is off during a turn, while the
//     CLI reports "requires_action", and while a background agent the reader
//     saw start is still running.
func (c *ClaudeSDKClient) receiveUntilIdle(ctx context.Context, q *Query, s *frameStream, errChan <-chan error) ([]Message, error) {
	ceiling := runEndCeilingFromEnv(c.options.Env)
	arm := func(d time.Duration) time.Time {
		if d < 0 {
			return time.Time{} // no limit
		}
		return time.Now().Add(d)
	}
	grace := func() time.Time {
		if ceiling < 0 {
			return arm(idleResultGrace)
		}
		return arm(min(ceiling, idleResultGrace))
	}

	var (
		messages []Message
		deadline time.Time
		// waiting: a result was read and the CLI still reports it is busy.
		waiting bool
		// turnOpen: a turn started after that result and has not ended; its
		// result ends the wait, not an "idle" ahead of it.
		turnOpen bool
		// answered: this call has read the result of one of the app's prompts.
		// After that, or if no prompt was outstanding when the call began, a
		// prompt still unanswered is a later call's.
		answered bool
		// heldForAgent: the ceiling is off because a background agent has not
		// finished yet.
		heldForAgent bool
	)
	hadOwnPrompt := q.prompts.unanswered() > 0
	laterPromptPending := func() bool {
		return (answered || !hadOwnPrompt) && q.prompts.unanswered() > 0
	}
	// snapshot returns the accounting as of the last frame taken.
	snapshot := func() (state string, unanswered int, lastAnswered, interrupted bool) {
		q.prompts.mu.Lock()
		defer q.prompts.mu.Unlock()
		return q.prompts.state, len(q.prompts.pending), q.prompts.lastResultAnswered, q.prompts.interrupted
	}
	// betweenTurns is the deadline for a wait between turns.
	betweenTurns := func(state string) time.Time {
		heldForAgent = q.backgroundAgentsRunning()
		if heldForAgent || state == sessionStateRequiresAction {
			return time.Time{}
		}
		return arm(ceiling)
	}

	for {
		var stop func() bool
		if waiting {
			stop = laterPromptPending
		}
		f, outcome, err := s.next(ctx, q, deadline, stop)
		if err != nil {
			return messages, err
		}
		switch outcome {
		case frameDeadlinePassed:
			if q.backgroundAgentsRunning() {
				// An agent started as the clock ran out: the ceiling does not
				// cut one off.
				deadline, heldForAgent = time.Time{}, true
				continue
			}
			return messages, nil
		case frameStopped:
			return messages, nil
		case frameStreamEnded:
			// Parse errors were returned with their own frame.
			var parseErr *MessageParseError
			if err := pendingError(errChan); err != nil && !errors.As(err, &parseErr) {
				return messages, err
			}
			return messages, nil
		}

		if f.msg != nil {
			messages = append(messages, f.msg)
		}
		if f.err != nil {
			return messages, f.err
		}
		state, unanswered, lastAnswered, interrupted := snapshot()

		switch {
		case f.isSessionState():
			switch {
			case !waiting:
				// Interrupt between turns stops the background agents, and the
				// CLI then goes idle without another result.
				if interrupted && state == sessionStateIdle && unanswered == 0 {
					return messages, nil
				}
			case state == sessionStateIdle:
				if !turnOpen && (answered || unanswered == 0) {
					return messages, nil
				}
				// Either the open turn's result should follow at once, or this
				// "idle" is left over from a background turn and this call's
				// own prompt has yet to start its turn.
				deadline = grace()
			case state == sessionStateRequiresAction:
				// The CLI is waiting for a permission answer or an
				// elicitation, which the ceiling must not cut off.
				deadline = time.Time{}
			case !turnOpen:
				deadline = betweenTurns(state)
			}

		case f.env.Type == MessageTypeResult:
			answered = answered || lastAnswered
			morePrompts := unanswered > 0 || f.queuedTurns() > 0
			if state == "" || answered && morePrompts || state == sessionStateIdle && !morePrompts {
				return messages, nil
			}
			// Background work is owed a turn, or this call's own prompt is
			// still queued behind the turn that just ended.
			waiting, turnOpen = true, false
			deadline = betweenTurns(state)
			if state == sessionStateIdle && !heldForAgent {
				deadline = grace()
			}

		case waiting && f.startsMainTurn():
			turnOpen, deadline = true, time.Time{}

		case waiting && !turnOpen && heldForAgent != q.backgroundAgentsRunning():
			// A background agent started or finished between turns. The ceiling
			// starts over in full once none is left, so the turn that handles
			// it is not cut short.
			deadline = betweenTurns(state)
		}
	}
}
