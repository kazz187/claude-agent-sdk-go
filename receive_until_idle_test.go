package claudeagent

// Ported from claude-agent-sdk-python tests/test_receive_response_background.py.

import (
	"context"
	"encoding/json"
	"errors"
	"maps"
	"reflect"
	"strings"
	"sync"
	"testing"
	"time"
)

type frame = map[string]any

// scriptedCLI replays one script per prompt written. A step is a frame, a
// time.Duration (a pause), an error (fails the stream) or a function called
// with the transport when the prompt is written, which gives the frame.
type scriptedCLI struct {
	mu      sync.Mutex
	scripts [][]any
	prompts []frame
	raw     []string

	steps chan any
	out   chan json.RawMessage
	errs  chan error
	done  chan struct{}
	once  sync.Once
}

func newScriptedCLI(scripts ...[]any) *scriptedCLI {
	return &scriptedCLI{scripts: scripts, steps: make(chan any, 1000),
		out: make(chan json.RawMessage, 100), errs: make(chan error, 1), done: make(chan struct{})}
}

func (s *scriptedCLI) Connect(context.Context) error { return nil }
func (s *scriptedCLI) IsReady() bool                 { return true }
func (s *scriptedCLI) EndInput() error               { return nil }
func (s *scriptedCLI) Close() error                  { s.once.Do(func() { close(s.done) }); return nil }

func (s *scriptedCLI) ReadMessages(context.Context) (<-chan json.RawMessage, <-chan error) {
	go func() {
		defer close(s.out)
		for {
			select {
			case <-s.done:
				return
			case step := <-s.steps:
				switch v := step.(type) {
				case nil:
					return // stdout ends
				case time.Duration:
					time.Sleep(v)
				case error:
					s.errs <- v
					return
				default:
					data, _ := json.Marshal(v)
					select {
					case s.out <- data:
					case <-s.done:
						return
					}
				}
			}
		}
	}()
	return s.out, s.errs
}

func (s *scriptedCLI) Write(_ context.Context, data string) error {
	var msg frame
	_ = json.Unmarshal([]byte(data), &msg)
	if msg["type"] == "control_request" {
		s.steps <- frame{"type": "control_response", "response": frame{"subtype": "success", "request_id": msg["request_id"], "response": frame{}}}
		return nil
	}
	s.mu.Lock()
	s.prompts = append(s.prompts, msg)
	s.raw = append(s.raw, data)
	script := s.scripts[0]
	s.scripts = s.scripts[1:]
	s.mu.Unlock()
	for _, step := range script {
		if fn, ok := step.(func(*scriptedCLI) frame); ok {
			step = fn(s)
		}
		s.steps <- step
	}
	return nil
}

func (s *scriptedCLI) uuids(indexes ...int) []any {
	s.mu.Lock()
	defer s.mu.Unlock()
	var out []any
	for _, i := range indexes {
		out = append(out, s.prompts[i]["uuid"])
	}
	return out
}

func fInit() frame { return frame{"type": "system", "subtype": "init", "session_id": "s", "uuid": "u"} }
func fText(text string) frame {
	return frame{"type": "assistant", "session_id": "s", "message": frame{"model": "m", "content": []any{frame{"type": "text", "text": text}}}}
}
func with(f frame, extra frame) frame {
	f = maps.Clone(f)
	maps.Copy(f, extra)
	return f
}
func fResult(text string) frame {
	return frame{"type": "result", "subtype": "success", "is_error": false, "session_id": "s", "result": text}
}
func fBgResult(text string) frame {
	return with(fResult(text), frame{"origin": frame{"kind": "task-notification"}})
}
func fState(state string) frame {
	return frame{"type": "system", "subtype": "session_state_changed", "state": state, "uuid": "s", "session_id": "s", "sdk_host_only": true}
}
func fOpenState(state string) frame {
	f := fState(state)
	delete(f, "sdk_host_only")
	return f
}
func fStarted() frame {
	return frame{"type": "system", "subtype": "task_started", "task_id": "t1", "task_type": "local_agent", "description": "d", "uuid": "u1", "session_id": "s"}
}
func fDone(id string) frame {
	return frame{"type": "system", "subtype": "task_notification", "task_id": id, "status": "completed", "output_file": "/x", "summary": "done", "uuid": "u2", "session_id": "s"}
}

// answers adds the uuids of the prompts the result answers.
func answers(f frame, prompts ...int) func(*scriptedCLI) frame {
	return func(s *scriptedCLI) frame { return with(f, frame{"user_message_uuids": s.uuids(prompts...)}) }
}
func doneWith(prompt int, how string) func(*scriptedCLI) frame {
	return func(s *scriptedCLI) frame {
		return frame{"type": "command_lifecycle", "command_uuid": s.uuids(prompt)[0], "state": how, "uuid": "c", "session_id": "s"}
	}
}

func seq(parts ...any) []any {
	var out []any
	for _, p := range parts {
		if list, ok := p.([]any); ok {
			out = append(out, list...)
		} else {
			out = append(out, p)
		}
	}
	return out
}

var (
	running, idle = fState("running"), fState("idle")
	launch        = []any{fInit(), fStarted(), fResult("LAUNCHED")}
	background    = []any{fDone("t1"), fInit(), fText("found X"), fBgResult("FOLLOWUP")}
	answer2       = []any{fInit(), fResult("ANSWER_2")}
)

func launchFor(prompt int) []any {
	return []any{fInit(), fStarted(), answers(fResult("LAUNCHED"), prompt)}
}

func describeMsgs(msgs []Message) []string {
	out := []string{}
	for _, m := range msgs {
		raw, _ := json.Marshal(m)
		switch v := m.(type) {
		case *ResultMessage:
			out = append(out, "result:"+v.Result)
		case *AssistantMessage:
			out = append(out, "assistant")
		default:
			var f struct{ Subtype, State string }
			_ = json.Unmarshal(raw, &f)
			if sm, ok := m.(*SystemMessage); ok {
				f.Subtype = sm.Subtype
				f.State, _ = sm.Data["state"].(string)
			}
			switch m.(type) {
			case *TaskStartedMessage:
				f.Subtype = "task_started"
			case *TaskNotificationMessage:
				f.Subtype = "task_notification"
			}
			if f.State != "" && f.Subtype == "session_state_changed" {
				f.Subtype = "state:" + f.State
			}
			out = append(out, f.Subtype)
		}
	}
	return out
}

type idleHarness struct {
	t   *testing.T
	cli *scriptedCLI
	c   *ClaudeSDKClient
}

func newIdleHarness(t *testing.T, opts ClaudeAgentOptions, scripts ...[]any) *idleHarness {
	t.Helper()
	cli := newScriptedCLI(scripts...)
	c := NewClaudeSDKClientWithTransport(&opts, cli)
	if err := c.Connect(context.Background()); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { c.Close() })
	return &idleHarness{t, cli, c}
}

func waiting(scripts ...[]any) func(*testing.T) *idleHarness {
	return func(t *testing.T) *idleHarness {
		return newIdleHarness(t, ClaudeAgentOptions{WaitForBackgroundAgents: true}, scripts...)
	}
}

func ceilingOpts(ms string) ClaudeAgentOptions {
	return ClaudeAgentOptions{WaitForBackgroundAgents: true, Env: map[string]string{runEndCeilingEnv: ms}}
}

func (h *idleHarness) send(prompt string) {
	h.t.Helper()
	if err := h.c.SendQuery(context.Background(), prompt); err != nil {
		h.t.Fatal(err)
	}
}

func (h *idleHarness) collect() []string {
	h.t.Helper()
	ctx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
	defer cancel()
	msgs, err := h.c.ReceiveResponse(ctx)
	if err != nil {
		h.t.Fatalf("ReceiveResponse: %v (after %v)", err, describeMsgs(msgs))
	}
	return describeMsgs(msgs)
}

func (h *idleHarness) want(want ...string) {
	h.t.Helper()
	if got := h.collect(); !reflect.DeepEqual(got, want) {
		h.t.Fatalf("got  %v\nwant %v", got, want)
	}
}

// wantResults checks only the results.
func (h *idleHarness) wantResults(want ...string) {
	h.t.Helper()
	got := []string{}
	for _, m := range h.collect() {
		if r, ok := strings.CutPrefix(m, "result:"); ok {
			got = append(got, r)
		}
	}
	if !reflect.DeepEqual(got, want) {
		h.t.Fatalf("results %v, want %v", got, want)
	}
}

func (h *idleHarness) firstResult() {
	h.t.Helper()
	msgs, _ := h.c.ReceiveMessages(context.Background())
	for {
		select {
		case m := <-msgs:
			if _, ok := m.(*ResultMessage); ok {
				return
			}
		case <-time.After(3 * time.Second):
			h.t.Fatal("no result")
		}
	}
}

// TestReceiveUntilIdle runs prompt by prompt: each step sends a prompt (if
// any) and checks the results of the response that follows.
func TestReceiveUntilIdle(t *testing.T) {
	shellDone := fDone("shell-1")
	failed := with(fResult(""), frame{"subtype": "error_during_execution", "is_error": true})
	type step struct {
		sends int
		want  []string
	}
	one := func(want ...string) step { return step{1, want} }
	tests := []struct {
		name    string
		scripts [][]any
		steps   []step
	}{
		{"old CLI stops at first result", [][]any{seq(launch, background)}, []step{one("LAUNCHED"), {0, []string{"FOLLOWUP"}}}},
		{"waits for idle", [][]any{seq(running, launch, background, idle), seq(running, answer2, idle)},
			[]step{one("LAUNCHED", "FOLLOWUP"), one("ANSWER_2")}},
		{"waits for idle, results name prompts",
			[][]any{seq(running, launchFor(0), background, idle), seq(running, fInit(), answers(fResult("ANSWER_2"), 1), idle)},
			[]step{one("LAUNCHED", "FOLLOWUP"), one("ANSWER_2")}},
		{"idle just before the owed result", [][]any{seq(running, launch, background[:3], idle, background[3]), seq(running, fInit(), idle, fResult("ANSWER_2"))},
			[]step{one("LAUNCHED", "FOLLOWUP"), one("ANSWER_2")}},
		{"notification while idle", [][]any{seq(running, launch, fDone("t1"), fInit(), idle, shellDone, fText("x"), fBgResult("FOLLOWUP"))},
			[]step{one("LAUNCHED", "FOLLOWUP")}},
		{"shell finishing after idle is left", [][]any{seq(running, fInit(), fResult("STARTED"), idle, 50*time.Millisecond, shellDone, running, fInit(), fBgResult("SHELL"), idle)},
			[]step{one("STARTED"), {0, []string{"SHELL"}}}},
		{"back to back prompts", [][]any{seq(running, fInit(), fResult("A")), seq(fInit(), fResult("B"), idle)},
			[]step{{2, []string{"A"}}, {0, []string{"B"}}}},
		{"queued turns end the response", [][]any{seq(running, fInit(), with(fResult("A"), frame{"queued_turn_count": 1}), fInit(), fResult("B"), idle)},
			[]step{one("A")}},
		{"merged batch", [][]any{seq(running, fInit()), seq(answers(fResult("A+B"), 0, 1), idle), seq(running, launchFor(2), background, idle)},
			[]step{{2, []string{"A+B"}}, one("LAUNCHED", "FOLLOWUP")}},
		{"result for someone else's prompt", [][]any{seq(running, fInit(), with(fResult("NOT_OURS"), frame{"user_message_uuids": []any{"x"}}), fInit(), answers(fResult("OURS"), 0), idle)},
			[]step{one("NOT_OURS", "OURS")}},
		{"blocked prompt does not stop the wait",
			[][]any{seq(running, fInit()), seq(doneWith(1, "completed"), fStarted(), answers(fResult("LAUNCHED"), 0), doneWith(0, "completed"), background, idle)},
			[]step{{2, []string{"LAUNCHED", "FOLLOWUP"}}}},
		{"interrupted turn does not stop later waits",
			[][]any{seq(running, fInit(), answers(fResult("A"), 0), idle), seq(running, fInit(), failed, doneWith(1, "cancelled"), idle), seq(running, launchFor(2), background, idle)},
			[]step{one("A"), one(""), one("LAUNCHED", "FOLLOWUP")}},
		{"malformed prompt lists", [][]any{seq(running, fInit(), func(s *scriptedCLI) frame {
			u := s.uuids(0)[0]
			return with(fResult("A"), frame{"user_message_uuids": []any{frame{"x": 1}, []any{2}, u, u}})
		}, idle)}, []step{one("A")}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			h := waiting(tt.scripts...)(t)
			for _, s := range tt.steps {
				for range s.sends {
					h.send("prompt")
				}
				h.wantResults(s.want...)
			}
		})
	}
}

func TestReceiveUntilIdleMessages(t *testing.T) {
	h := waiting(
		seq(running, launch, background, idle),
		seq(fOpenState("running"), fInit(), fResult("TWO"), fOpenState("idle")),
	)(t)
	h.send("one")
	h.want("init", "task_started", "result:LAUNCHED", "task_notification", "init", "assistant", "result:FOLLOWUP")
	// Unmarked state frames are the caller's.
	h.send("two")
	h.want("state:running", "init", "result:TWO", "state:idle")
}

func TestReceiveUntilIdleOffByDefault(t *testing.T) {
	h := newIdleHarness(t, ClaudeAgentOptions{}, seq(running, launch, background, idle))
	h.send("hi")
	h.want("init", "task_started", "result:LAUNCHED")
	h.want("task_notification", "init", "assistant", "result:FOLLOWUP")
	if want := `{"type":"user","message":{"role":"user","content":"hi"},"parent_tool_use_id":null,"session_id":"default"}` + "\n"; h.cli.raw[0] != want {
		t.Errorf("prompt = %s", h.cli.raw[0])
	}
}

func TestReceiveUntilIdleReceiveMessages(t *testing.T) {
	h := waiting(seq(running, launch, background, idle), seq(running, answer2, idle))(t)
	h.send("one")
	h.firstResult()
	h.firstResult() // FOLLOWUP; its idle is left behind and must not end the next call
	h.send("two")
	h.wantResults("ANSWER_2")

	// The channels end, with the error, also when invisible frames trail.
	h = waiting(seq(running, fInit(), fResult("ONE"), idle, errors.New("crash")))(t)
	h.send("one")
	msgs, errs := h.c.ReceiveMessages(context.Background())
	n := 0
	for range msgs {
		n++
	}
	if err := <-errs; n != 2 || err == nil {
		t.Errorf("%d messages, err %v", n, err)
	}
}

func TestReceiveUntilIdlePromptUUIDs(t *testing.T) {
	h := waiting(nil, nil, nil)(t)
	h.send("hi")
	for _, uuid := range []string{"mine", ""} {
		_ = h.c.SendMessage(context.Background(), frame{"message": frame{"role": "user", "content": "x"}, "uuid": uuid})
	}
	ids := h.cli.uuids(0, 1, 2)
	if len(ids[0].(string)) != 36 || ids[1] != "mine" || len(ids[2].(string)) != 36 {
		t.Errorf("uuids = %v", ids)
	}
	if err := h.c.SendMessage(context.Background(), frame{"message": func() {}}); err == nil {
		t.Error("unencodable prompt accepted")
	}
	if n := h.c.query.prompts.unanswered(); n != 3 {
		t.Errorf("unanswered = %d", n)
	}
}

// A prompt sent from another goroutine ends the wait at once.
func TestReceiveUntilIdleLaterPromptWakes(t *testing.T) {
	h := waiting(seq(running, launch), seq(time.Second, answer2, idle))(t)
	h.send("one")
	var sent time.Time
	time.AfterFunc(100*time.Millisecond, func() {
		sent = time.Now()
		_ = h.c.SendQuery(context.Background(), "two")
	})
	h.wantResults("LAUNCHED")
	if d := time.Since(sent); d > 500*time.Millisecond {
		t.Errorf("wait ended after %s", d)
	}
	h.wantResults("ANSWER_2")
}

func TestReceiveUntilIdleReadsThroughBackgroundResult(t *testing.T) {
	h := waiting(seq(running, launch), seq(background[:3], with(fBgResult("FOLLOWUP"), frame{"queued_turn_count": 1}), answer2, idle))(t)
	h.send("one")
	h.firstResult()
	h.send("two")
	h.wantResults("FOLLOWUP", "ANSWER_2")

	// The background turn's leftover idle does not end the next call either.
	h = waiting(seq(running, launchFor(0), background, idle), seq(running, fInit(), answers(fResult("ANSWER_2"), 1), idle))(t)
	h.send("one")
	h.firstResult()
	h.send("two")
	h.wantResults("FOLLOWUP", "ANSWER_2")
}

func TestReceiveUntilIdleAfterInterrupt(t *testing.T) {
	h := waiting(seq(running, launchFor(0)), seq(running, fInit(), answers(fResult("ANSWER_2"), 1), idle))(t)
	h.send("one")
	ctx, cancel := context.WithTimeout(context.Background(), 100*time.Millisecond)
	defer cancel()
	if _, err := h.c.ReceiveResponse(ctx); !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("err = %v", err)
	}
	if err := h.c.Interrupt(); err != nil {
		t.Fatal(err)
	}
	h.cli.steps <- with(fDone("t1"), frame{"status": "stopped"})
	h.cli.steps <- idle
	h.want("task_notification")
	h.send("two")
	h.wantResults("ANSWER_2")
}

func TestReceiveUntilIdleCeiling(t *testing.T) {
	const ms = time.Millisecond
	asked := seq(running, fInit(), fState("requires_action"), fResult("ASKED"), 300*ms, running, fInit(), fBgResult("AFTER"), idle)
	turns := seq(running, launch, 50*ms, fDone("t1"), fInit(), 300*ms, fBgResult("FOLLOWUP"), fState("requires_action"), 300*ms, running, fInit(), fBgResult("SECOND"), idle)
	tests := []struct {
		name, ceiling string
		script        []any
		want          []string
		atLeast       time.Duration
	}{
		{"ends the wait", "50", seq(running, fInit(), fResult("ONE")), []string{"ONE"}, 40 * ms},
		{"open turn without its result", "50", seq(running, launch, fDone("t1"), fInit(), idle), []string{"LAUNCHED"}, 40 * ms},
		{"counts only between turns", "150", turns, []string{"LAUNCHED", "FOLLOWUP", "SECOND"}, 0},
		{"zero is no limit", "0", seq(running, fInit(), fResult("ONE"), 300*ms, fInit(), fBgResult("TWO"), idle), []string{"ONE", "TWO"}, 0},
		{"running agent outlasts it", "50", seq(running, launch, 300*ms, background, idle), []string{"LAUNCHED", "FOLLOWUP"}, 0},
		{"full ceiling after the agent", "500", seq(running, launch, 700*ms, fDone("t1"), 300*ms, background[1:], idle), []string{"LAUNCHED", "FOLLOWUP"}, 0},
		{"starts over when the agent finishes", "100", seq(running, launch, 200*ms, fDone("t1")), []string{"LAUNCHED"}, 250 * ms},
		{"waits for a permission answer", "50", asked, []string{"ASKED", "AFTER"}, 0},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			h := newIdleHarness(t, ceilingOpts(tt.ceiling), tt.script)
			start := time.Now()
			h.send("one")
			h.wantResults(tt.want...)
			if d := time.Since(start); d < tt.atLeast {
				t.Errorf("ended after %s", d)
			}
		})
	}
}

func TestReceiveUntilIdleGrace(t *testing.T) {
	orig := idleResultGrace
	idleResultGrace = 50 * time.Millisecond
	defer func() { idleResultGrace = orig }()

	h := waiting(seq(running, launch, fDone("t1"), fInit(), idle))(t)
	h.send("one")
	h.wantResults("LAUNCHED")

	h = waiting(seq(running, fInit(), answers(fResult("A"), 0), idle), seq(idle, fResult("NAMES_NONE")))(t)
	h.send("a")
	h.wantResults("A")
	h.send("b")
	h.wantResults("NAMES_NONE")
}

func TestReceiveUntilIdleStreamEnd(t *testing.T) {
	h := waiting(seq(running, launch, nil))(t)
	h.send("one")
	h.wantResults("LAUNCHED")

	overloaded := with(fResult("API Error: overloaded"), frame{"is_error": true})
	h = waiting(seq(running, fInit(), overloaded, NewProcessError("failed", 1, "")))(t)
	h.send("one")
	msgs, err := h.c.ReceiveResponse(context.Background())
	var re *ResultError
	if !errors.As(err, &re) || len(msgs) != 2 {
		t.Errorf("messages %v, err %v", describeMsgs(msgs), err)
	}

	// Close ends a waiting reader without an error.
	h = waiting(seq(running, launch))(t)
	h.send("one")
	time.AfterFunc(100*time.Millisecond, func() { h.c.Close() })
	h.wantResults("LAUNCHED")
}
