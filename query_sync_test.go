package claudeagent

// Control-protocol tests for Query, ported from claude-agent-sdk-python
// tests/test_query.py, test_tool_callbacks.py, test_run_end_subprocess.py,
// test_resume_deferred_tool.py, test_transcript_mirror.py (receive loop) and
// test_streaming_client.py (the parts that apply to a custom transport).

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"log/slog"
	"os"
	"reflect"
	"strings"
	"sync"
	"testing"
	"time"
)

// ---------------------------------------------------------------------------
// Fake transport + harness
// ---------------------------------------------------------------------------

const qtWait = 3 * time.Second

// qtFakeTransport is an in-memory Transport. Frames the test sends go over an
// unbuffered channel, so once a send returns the read loop has taken the
// frame (and finished routing the previous one).
type qtFakeTransport struct {
	mu        sync.Mutex
	writes    []string
	frames    []map[string]any
	endInputs int
	events    []string

	msgCh     chan json.RawMessage
	errCh     chan error
	done      chan struct{}
	closeOnce sync.Once

	// respond answers each outgoing control_request when set: it returns
	// the success payload and whether to answer at all.
	respond func(subtype string, req map[string]any) (any, bool)
	// onFrame is called with every parsed outgoing frame.
	onFrame func(frame map[string]any)
}

func qtNewFakeTransport() *qtFakeTransport {
	return &qtFakeTransport{
		msgCh: make(chan json.RawMessage),
		errCh: make(chan error, 1),
		done:  make(chan struct{}),
	}
}

func (f *qtFakeTransport) Connect(context.Context) error { return nil }

func (f *qtFakeTransport) Write(_ context.Context, data string) error {
	var parsed []map[string]any
	for _, line := range strings.Split(strings.TrimSpace(data), "\n") {
		var frame map[string]any
		if err := json.Unmarshal([]byte(line), &frame); err == nil {
			parsed = append(parsed, frame)
		}
	}
	f.mu.Lock()
	f.writes = append(f.writes, data)
	f.frames = append(f.frames, parsed...)
	respond, onFrame := f.respond, f.onFrame
	f.mu.Unlock()
	for _, frame := range parsed {
		if onFrame != nil {
			onFrame(frame)
		}
		if frame["type"] != "control_request" || respond == nil {
			continue
		}
		req, _ := frame["request"].(map[string]any)
		subtype, _ := req["subtype"].(string)
		if payload, ok := respond(subtype, req); ok {
			go f.inject(map[string]any{
				"type": "control_response",
				"response": map[string]any{
					"subtype":    "success",
					"request_id": frame["request_id"],
					"response":   payload,
				},
			})
		}
	}
	return nil
}

// inject sends a frame from a goroutine other than the test's.
func (f *qtFakeTransport) inject(frame any) bool {
	raw, err := json.Marshal(frame)
	if err != nil {
		return false
	}
	select {
	case f.msgCh <- raw:
		return true
	case <-f.done:
		return false
	case <-time.After(qtWait):
		return false
	}
}

func (f *qtFakeTransport) ReadMessages(context.Context) (<-chan json.RawMessage, <-chan error) {
	return f.msgCh, f.errCh
}

func (f *qtFakeTransport) Close() error {
	f.closeOnce.Do(func() { close(f.done) })
	return nil
}

func (f *qtFakeTransport) IsReady() bool { return true }

func (f *qtFakeTransport) EndInput() error {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.endInputs++
	f.events = append(f.events, "input closed")
	return nil
}

func (f *qtFakeTransport) addEvent(e string) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.events = append(f.events, e)
}

func (f *qtFakeTransport) eventLog() []string {
	f.mu.Lock()
	defer f.mu.Unlock()
	return append([]string(nil), f.events...)
}

func (f *qtFakeTransport) endInputCount() int {
	f.mu.Lock()
	defer f.mu.Unlock()
	return f.endInputs
}

func (f *qtFakeTransport) framesOfType(typ string) []map[string]any {
	f.mu.Lock()
	defer f.mu.Unlock()
	var out []map[string]any
	for _, fr := range f.frames {
		if fr["type"] == typ {
			out = append(out, fr)
		}
	}
	return out
}

// controlRequests returns the "request" payloads of outgoing control
// requests with the given subtype.
func (f *qtFakeTransport) controlRequests(subtype string) []map[string]any {
	var out []map[string]any
	for _, fr := range f.framesOfType("control_request") {
		req, _ := fr["request"].(map[string]any)
		if req["subtype"] == subtype {
			out = append(out, req)
		}
	}
	return out
}

// controlResponses returns the "response" envelopes of outgoing
// control_response frames.
func (f *qtFakeTransport) controlResponses() []map[string]any {
	var out []map[string]any
	for _, fr := range f.framesOfType("control_response") {
		resp, _ := fr["response"].(map[string]any)
		out = append(out, resp)
	}
	return out
}

type qtHarness struct {
	t  *testing.T
	ft *qtFakeTransport
	q  *Query

	mu       sync.Mutex
	received []map[string]any
}

// qtStartWith creates and starts a streaming Query over ft. setup runs
// before Start (e.g. to attach a mirror batcher). With collect, a goroutine
// drains ReceiveMessages into h.received.
func qtStartWith(t *testing.T, opts QueryOptions, ft *qtFakeTransport, collect bool, setup func(*Query)) *qtHarness {
	t.Helper()
	if ft == nil {
		ft = qtNewFakeTransport()
	}
	q := NewQuery(ft, true, opts)
	if setup != nil {
		setup(q)
	}
	if err := q.Start(context.Background()); err != nil {
		t.Fatalf("Start: %v", err)
	}
	h := &qtHarness{t: t, ft: ft, q: q}
	t.Cleanup(func() { _ = q.Close() })
	if collect {
		go func() {
			for raw := range q.ReceiveMessages() {
				var m map[string]any
				_ = json.Unmarshal(raw, &m)
				h.mu.Lock()
				h.received = append(h.received, m)
				h.mu.Unlock()
			}
		}()
	}
	return h
}

func qtStart(t *testing.T, opts QueryOptions, ft *qtFakeTransport, collect bool) *qtHarness {
	t.Helper()
	return qtStartWith(t, opts, ft, collect, nil)
}

// qtHandle handles one incoming control request synchronously.
func qtHandle(q *Query, msg json.RawMessage) { q.acceptControlRequest(msg)() }

func qtJSON(t *testing.T, v any) json.RawMessage {
	t.Helper()
	raw, err := json.Marshal(v)
	if err != nil {
		t.Fatalf("marshal: %v", err)
	}
	return raw
}

// send hands a frame to the read loop, failing the test if it is not taken.
func (h *qtHarness) send(frame any) {
	h.t.Helper()
	raw := qtJSON(h.t, frame)
	select {
	case h.ft.msgCh <- raw:
	case <-time.After(qtWait):
		h.t.Fatalf("timed out sending frame %s", raw)
	}
}

// barrier sends a no-op frame: once it is taken, every earlier frame has
// been fully routed.
func (h *qtHarness) barrier() {
	h.t.Helper()
	h.send(map[string]any{"type": "control_cancel_request", "request_id": "qt-barrier"})
}

func (h *qtHarness) runEnded() bool {
	h.q.runMu.Lock()
	defer h.q.runMu.Unlock()
	return h.q.runEndedClosed
}

// assertOpen checks that the run has not ended (stdin stays open).
func (h *qtHarness) assertOpen(what string) {
	h.t.Helper()
	h.barrier()
	if h.runEnded() || h.ft.endInputCount() != 0 {
		h.t.Errorf("%s: stdin closed (run ended=%v, EndInput calls=%d), want open", what, h.runEnded(), h.ft.endInputCount())
	}
}

// assertClosed waits for EndInput to have been called exactly once.
func (h *qtHarness) assertClosed(what string) {
	h.t.Helper()
	qtEventually(h.t, what, func() bool { return h.ft.endInputCount() >= 1 })
	if n := h.ft.endInputCount(); n != 1 {
		h.t.Errorf("%s: EndInput called %d times, want 1", what, n)
	}
}

func (h *qtHarness) receivedCopy() []map[string]any {
	h.mu.Lock()
	defer h.mu.Unlock()
	return append([]map[string]any(nil), h.received...)
}

func (h *qtHarness) receivedOf(typ, subtype string) []map[string]any {
	var out []map[string]any
	for _, m := range h.receivedCopy() {
		if m["type"] == typ && (subtype == "" || m["subtype"] == subtype) {
			out = append(out, m)
		}
	}
	return out
}

// sentinel sends a forwarded marker message and waits until the consumer
// has received it, so every frame before it has been forwarded too.
func (h *qtHarness) sentinel() {
	h.t.Helper()
	h.send(map[string]any{"type": "user", "uuid": "qt-sentinel", "message": map[string]any{"role": "user", "content": "sentinel"}})
	qtEventually(h.t, "sentinel forwarded", func() bool {
		for _, m := range h.receivedCopy() {
			if m["uuid"] == "qt-sentinel" {
				return true
			}
		}
		return false
	})
}

func (h *qtHarness) forwardedStates() []string {
	var out []string
	for _, m := range h.receivedOf("system", "session_state_changed") {
		s, _ := m["state"].(string)
		out = append(out, s)
	}
	return out
}

func qtEventually(t *testing.T, what string, cond func() bool) {
	t.Helper()
	deadline := time.Now().Add(qtWait)
	for !cond() {
		if time.Now().After(deadline) {
			t.Fatalf("timed out waiting for: %s", what)
		}
		time.Sleep(2 * time.Millisecond)
	}
}

func qtNormalize(t *testing.T, v any) any {
	t.Helper()
	var out any
	if err := json.Unmarshal(qtJSON(t, v), &out); err != nil {
		t.Fatalf("unmarshal: %v", err)
	}
	return out
}

func qtAssertJSONEqual(t *testing.T, what string, got, want any) {
	t.Helper()
	g, w := qtNormalize(t, got), qtNormalize(t, want)
	if !reflect.DeepEqual(g, w) {
		t.Errorf("%s:\n got  %s\n want %s", what, qtJSON(t, g), qtJSON(t, w))
	}
}

// --- frames ---

func qtState(state string, hostOnly bool) map[string]any {
	f := map[string]any{
		"type":       "system",
		"subtype":    "session_state_changed",
		"state":      state,
		"uuid":       "uuid-state-" + state,
		"session_id": "test",
	}
	if hostOnly {
		f["sdk_host_only"] = true
	}
	return f
}

func qtAssistant(parentToolUseID any) map[string]any {
	return map[string]any{
		"type": "assistant",
		"message": map[string]any{
			"role":    "assistant",
			"content": []any{map[string]any{"type": "text", "text": "Hello!"}},
			"model":   "claude-sonnet-4-20250514",
		},
		"parent_tool_use_id": parentToolUseID,
	}
}

func qtResult(uid string) map[string]any {
	return map[string]any{
		"type":            "result",
		"subtype":         "success",
		"duration_ms":     100,
		"duration_api_ms": 80,
		"is_error":        false,
		"num_turns":       1,
		"session_id":      "test",
		"total_cost_usd":  0.001,
		"uuid":            uid,
	}
}

func qtTaskStarted(taskID, taskType string) map[string]any {
	f := map[string]any{
		"type":        "system",
		"subtype":     "task_started",
		"task_id":     taskID,
		"description": "background subagent",
		"uuid":        "uuid-ts-" + taskID,
		"session_id":  "test",
	}
	if taskType != "" {
		f["task_type"] = taskType
	}
	return f
}

func qtTaskNotification(taskID string) map[string]any {
	return map[string]any{
		"type":        "system",
		"subtype":     "task_notification",
		"task_id":     taskID,
		"status":      "completed",
		"output_file": "/tmp/" + taskID + ".output",
		"summary":     "done",
		"uuid":        "uuid-tn-" + taskID,
		"session_id":  "test",
	}
}

func qtTaskUpdated(taskID string, patch any) map[string]any {
	return map[string]any{"type": "system", "subtype": "task_updated", "task_id": taskID, "patch": patch}
}

func qtUserPrompt(text string) map[string]any {
	return map[string]any{
		"type":               "user",
		"message":            map[string]any{"role": "user", "content": text},
		"parent_tool_use_id": nil,
		"session_id":         "",
	}
}

func qtStrPtr(s string) *string { return &s }

// qtUnsetenv unsets key for the duration of the test.
func qtUnsetenv(t *testing.T, key string) {
	t.Helper()
	t.Setenv(key, "")
	if err := os.Unsetenv(key); err != nil {
		t.Fatal(err)
	}
}

func qtNoopHook(HookInput, string, HookContext) (HookOutput, error) { return HookOutput{}, nil }

func qtHookOptions(ceiling time.Duration) QueryOptions {
	return QueryOptions{
		Hooks:         map[HookEvent][]*HookMatcher{HookEventPreToolUse: {{Hooks: []HookCallback{qtNoopHook}}}},
		RunEndCeiling: ceiling,
	}
}

// ---------------------------------------------------------------------------
// Initialize request
// ---------------------------------------------------------------------------

// qtCaptureInitialize runs Initialize against a fake CLI answering with
// reply (or {"commands": []}) and returns the request sent.
func qtCaptureInitialize(t *testing.T, opts QueryOptions, reply any) (map[string]any, *Query, error) {
	t.Helper()
	ft := qtNewFakeTransport()
	ft.respond = func(subtype string, _ map[string]any) (any, bool) {
		if subtype == "initialize" && reply != nil {
			return reply, true
		}
		return map[string]any{"commands": []any{}}, true
	}
	if opts.RunEndCeiling == 0 {
		opts.RunEndCeiling = -1
	}
	h := qtStart(t, opts, ft, false)
	_, err := h.q.Initialize()
	reqs := ft.controlRequests("initialize")
	if len(reqs) != 1 {
		t.Fatalf("got %d initialize requests, want 1", len(reqs))
	}
	return reqs[0], h.q, err
}

func TestQueryInitializeDefaults(t *testing.T) {
	req, q, err := qtCaptureInitialize(t, QueryOptions{}, nil)
	if err != nil {
		t.Fatalf("Initialize: %v", err)
	}
	if req["subtype"] != "initialize" {
		t.Errorf("subtype = %v", req["subtype"])
	}
	// hooks is sent as null when no hooks are configured.
	if v, ok := req["hooks"]; !ok || v != nil {
		t.Errorf("hooks = %v (present=%v), want null", v, ok)
	}
	for _, key := range []string{"excludeDynamicSections", "systemPromptSnapshot", "skills", "agents", "forwardSubagentText"} {
		if _, ok := req[key]; ok {
			t.Errorf("%s present in default initialize request: %v", key, req[key])
		}
	}
	if q.GetInitializationResult() == nil {
		t.Error("initialization result not stored")
	}
}

func TestQueryInitializeSendsPromptAndSubagentFields(t *testing.T) {
	excl, snap := true, false
	req, _, err := qtCaptureInitialize(t, QueryOptions{
		ExcludeDynamicSections: &excl,
		SystemPromptSnapshot:   &snap,
		ForwardSubagentText:    true,
	}, nil)
	if err != nil {
		t.Fatalf("Initialize: %v", err)
	}
	if req["excludeDynamicSections"] != true {
		t.Errorf("excludeDynamicSections = %v, want true", req["excludeDynamicSections"])
	}
	// systemPromptSnapshot is sent even when false.
	if v, ok := req["systemPromptSnapshot"]; !ok || v != false {
		t.Errorf("systemPromptSnapshot = %v (present=%v), want false", v, ok)
	}
	if req["forwardSubagentText"] != true {
		t.Errorf("forwardSubagentText = %v, want true", req["forwardSubagentText"])
	}
}

func TestQueryInitializeSkills(t *testing.T) {
	req, _, _ := qtCaptureInitialize(t, QueryOptions{Skills: []string{"pdf", "docx"}}, nil)
	qtAssertJSONEqual(t, "skills list", req["skills"], []string{"pdf", "docx"})

	req, _, _ = qtCaptureInitialize(t, QueryOptions{Skills: []string{}}, nil)
	if v, ok := req["skills"]; !ok {
		t.Error("empty skills slice omitted, want []")
	} else {
		qtAssertJSONEqual(t, "empty skills", v, []string{})
	}

	req, _, _ = qtCaptureInitialize(t, QueryOptions{Skills: nil}, nil)
	if _, ok := req["skills"]; ok {
		t.Error("nil skills sent, want omitted")
	}
}

func TestQueryInitializeAgents(t *testing.T) {
	maxTurns := 3
	req, _, _ := qtCaptureInitialize(t, QueryOptions{Agents: map[string]*AgentDefinition{
		"reviewer": {Description: "Reviews code", Prompt: "Review it", Tools: []string{"Read"}, MaxTurns: &maxTurns},
	}}, nil)
	qtAssertJSONEqual(t, "agents", req["agents"], map[string]any{
		"reviewer": map[string]any{"description": "Reviews code", "prompt": "Review it", "tools": []any{"Read"}, "maxTurns": 3},
	})

	req, _, _ = qtCaptureInitialize(t, QueryOptions{Agents: map[string]*AgentDefinition{}}, nil)
	if _, ok := req["agents"]; ok {
		t.Error("empty agents map sent, want omitted")
	}
}

func TestQueryInitializeHookMatchers(t *testing.T) {
	hooks := map[HookEvent][]*HookMatcher{
		HookEventPreToolUse: {
			{Matcher: "Bash", Hooks: []HookCallback{qtNoopHook, qtNoopHook}, Timeout: 30, OnFailure: HookOnFailureBlock},
			{Hooks: []HookCallback{qtNoopHook}, OnFailure: HookOnFailureContinue},
		},
		HookEventStop: {{Hooks: []HookCallback{qtNoopHook}}},
	}
	req, q, err := qtCaptureInitialize(t, QueryOptions{Hooks: hooks}, map[string]any{"hook_on_failure_supported": true})
	if err != nil {
		t.Fatalf("Initialize: %v", err)
	}
	cfg, _ := req["hooks"].(map[string]any)
	pre, _ := cfg["PreToolUse"].([]any)
	if len(pre) != 2 {
		t.Fatalf("PreToolUse matchers = %v", cfg["PreToolUse"])
	}
	first := pre[0].(map[string]any)
	if first["matcher"] != "Bash" || first["onFailure"] != "block" || first["timeout"] != float64(30) {
		t.Errorf("first matcher = %v", first)
	}
	if ids, _ := first["hookCallbackIds"].([]any); len(ids) != 2 {
		t.Errorf("first matcher callback ids = %v", first["hookCallbackIds"])
	}
	if second := pre[1].(map[string]any); second["onFailure"] != "continue" {
		t.Errorf("second matcher onFailure = %v, want continue", second["onFailure"])
	}
	stop, _ := cfg["Stop"].([]any)
	if len(stop) != 1 {
		t.Fatalf("Stop matchers = %v", cfg["Stop"])
	}
	if _, ok := stop[0].(map[string]any)["onFailure"]; ok {
		t.Error("onFailure sent for a matcher without OnFailure")
	}
	// Every advertised callback id is registered.
	for _, matchers := range cfg {
		for _, m := range matchers.([]any) {
			for _, id := range m.(map[string]any)["hookCallbackIds"].([]any) {
				q.mu.Lock()
				_, ok := q.hookCallbacks[id.(string)]
				q.mu.Unlock()
				if !ok {
					t.Errorf("callback id %v not registered", id)
				}
			}
		}
	}
}

func TestQueryInitializeOnFailureGuard(t *testing.T) {
	block := func(onFailure HookOnFailure) QueryOptions {
		return QueryOptions{Hooks: map[HookEvent][]*HookMatcher{
			HookEventPreToolUse: {{Hooks: []HookCallback{qtNoopHook}, OnFailure: onFailure}},
		}}
	}
	cases := []struct {
		name    string
		opts    QueryOptions
		reply   any
		wantErr string
	}{
		{"block without support", block(HookOnFailureBlock), map[string]any{"commands": []any{}}, "OnFailure"},
		{"unknown value read as block", block(HookOnFailure("Block")), map[string]any{"commands": []any{}}, "OnFailure"},
		{"hooks not applied", block(HookOnFailureBlock), map[string]any{"hook_on_failure_supported": true, "hooks_applied": false}, "did not register"},
		{"block supported", block(HookOnFailureBlock), map[string]any{"hook_on_failure_supported": true}, ""},
		{"block supported, hooks applied", block(HookOnFailureBlock), map[string]any{"hook_on_failure_supported": true, "hooks_applied": true}, ""},
		{"continue without support", block(HookOnFailureContinue), map[string]any{"commands": []any{}}, ""},
		{"unset without support", block(""), map[string]any{"commands": []any{}}, ""},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			_, q, err := qtCaptureInitialize(t, tc.opts, tc.reply)
			if tc.wantErr == "" {
				if err != nil {
					t.Fatalf("Initialize: %v", err)
				}
				return
			}
			var cliErr *CLIConnectionError
			if !errors.As(err, &cliErr) {
				t.Fatalf("err = %T %v, want *CLIConnectionError", err, err)
			}
			if !strings.Contains(err.Error(), tc.wantErr) {
				t.Errorf("err = %q, want it to mention %q", err, tc.wantErr)
			}
			if q.GetInitializationResult() != nil {
				t.Error("initialization result stored despite the refusal")
			}
		})
	}
}

func TestQueryBuildQueryOptionsInitializeFields(t *testing.T) {
	snap := false
	qo := buildQueryOptions(ClaudeAgentOptions{
		SystemPrompt:        &SystemPromptPreset{Type: "preset", Preset: "claude_code", ExcludeDynamicSections: true, Snapshot: &snap},
		Skills:              []string{"pdf"},
		ForwardSubagentText: true,
		VerbatimPrompts:     true,
		Env:                 map[string]string{runEndCeilingEnv: "250"},
	}, 5*time.Second)
	if qo.ExcludeDynamicSections == nil || !*qo.ExcludeDynamicSections {
		t.Errorf("ExcludeDynamicSections = %v", qo.ExcludeDynamicSections)
	}
	if qo.SystemPromptSnapshot == nil || *qo.SystemPromptSnapshot {
		t.Errorf("SystemPromptSnapshot = %v, want false", qo.SystemPromptSnapshot)
	}
	if !reflect.DeepEqual(qo.Skills, []string{"pdf"}) || !qo.ForwardSubagentText || !qo.VerbatimPrompts {
		t.Errorf("qo = %+v", qo)
	}
	if qo.RunEndCeiling != 250*time.Millisecond || qo.InitializeTimeout != 5*time.Second {
		t.Errorf("RunEndCeiling = %v, InitializeTimeout = %v", qo.RunEndCeiling, qo.InitializeTimeout)
	}

	qo = buildQueryOptions(ClaudeAgentOptions{Skills: SkillsAll, SystemPrompt: &SystemPromptCustom{Type: "custom", Prompt: "p", Snapshot: &snap}}, time.Second)
	if qo.Skills != nil {
		t.Errorf("Skills for SkillsAll = %v, want nil (no filter)", qo.Skills)
	}
	if qo.SystemPromptSnapshot == nil || *qo.SystemPromptSnapshot || qo.ExcludeDynamicSections != nil {
		t.Errorf("custom prompt snapshot = %v, exclude = %v", qo.SystemPromptSnapshot, qo.ExcludeDynamicSections)
	}

	if qo := buildQueryOptions(ClaudeAgentOptions{Skills: []string{}}, time.Second); qo.Skills == nil || len(qo.Skills) != 0 {
		t.Errorf("empty skills list = %#v, want non-nil empty", qo.Skills)
	}
}

// ---------------------------------------------------------------------------
// can_use_tool / hook callbacks
// ---------------------------------------------------------------------------

func qtCallbackQuery(t *testing.T, cb CanUseToolFunc) (*Query, *qtFakeTransport) {
	t.Helper()
	ft := qtNewFakeTransport()
	q := NewQuery(ft, true, QueryOptions{CanUseTool: cb, RunEndCeiling: -1})
	t.Cleanup(func() { _ = q.Close() })
	return q, ft
}

func qtControlRequest(t *testing.T, id string, request map[string]any) json.RawMessage {
	t.Helper()
	return qtJSON(t, map[string]any{"type": "control_request", "request_id": id, "request": request})
}

func qtCanUseToolRequest(toolName string, input map[string]any, extra map[string]any) map[string]any {
	req := map[string]any{
		"subtype":                "can_use_tool",
		"tool_name":              toolName,
		"input":                  input,
		"permission_suggestions": []any{},
	}
	for k, v := range extra {
		req[k] = v
	}
	return req
}

// qtOnlyResponse returns the single control_response envelope written.
func qtOnlyResponse(t *testing.T, ft *qtFakeTransport) map[string]any {
	t.Helper()
	resps := ft.controlResponses()
	if len(resps) != 1 {
		t.Fatalf("got %d control responses, want 1: %v", len(resps), resps)
	}
	return resps[0]
}

func TestQueryCanUseToolAllow(t *testing.T) {
	called := false
	q, ft := qtCallbackQuery(t, func(toolName string, input map[string]any, ctx ToolPermissionContext) (PermissionResult, error) {
		called = true
		if toolName != "TestTool" || !reflect.DeepEqual(input, map[string]any{"param": "value"}) {
			t.Errorf("callback got %q %v", toolName, input)
		}
		if ctx.Signal == nil {
			t.Error("ctx.Signal is nil")
		}
		return PermissionResultAllow{}, nil
	})
	qtHandle(q, qtControlRequest(t, "test-1", qtCanUseToolRequest("TestTool", map[string]any{"param": "value"}, nil)))

	if !called {
		t.Fatal("callback not invoked")
	}
	resp := qtOnlyResponse(t, ft)
	if resp["subtype"] != "success" || resp["request_id"] != "test-1" {
		t.Errorf("response envelope = %v", resp)
	}
	// updatedInput defaults to the original input.
	qtAssertJSONEqual(t, "allow response", resp["response"], map[string]any{
		"behavior": "allow", "updatedInput": map[string]any{"param": "value"},
	})
}

func TestQueryCanUseToolAllowUpdatedInput(t *testing.T) {
	q, ft := qtCallbackQuery(t, func(_ string, input map[string]any, _ ToolPermissionContext) (PermissionResult, error) {
		modified := map[string]any{"safe_mode": true}
		for k, v := range input {
			modified[k] = v
		}
		return &PermissionResultAllow{UpdatedInput: modified}, nil
	})
	qtHandle(q, qtControlRequest(t, "test-3", qtCanUseToolRequest("WriteTool", map[string]any{"file_path": "/etc/passwd"}, nil)))
	qtAssertJSONEqual(t, "allow response", qtOnlyResponse(t, ft)["response"], map[string]any{
		"behavior": "allow", "updatedInput": map[string]any{"file_path": "/etc/passwd", "safe_mode": true},
	})
}

func TestQueryCanUseToolSuggestionsRoundTrip(t *testing.T) {
	wire := []any{
		map[string]any{"type": "addRules", "destination": "localSettings", "behavior": "allow", "rules": []any{map[string]any{"toolName": "WebSearch"}}},
		map[string]any{"type": "addRules", "destination": "session", "behavior": "allow", "rules": []any{map[string]any{"toolName": "Bash", "ruleContent": "git status"}}},
		map[string]any{"type": "setMode", "mode": "acceptEdits", "destination": "session"},
	}
	var seen []*PermissionUpdate
	q, ft := qtCallbackQuery(t, func(_ string, _ map[string]any, ctx ToolPermissionContext) (PermissionResult, error) {
		seen = ctx.Suggestions
		return PermissionResultAllow{UpdatedPermissions: ctx.Suggestions}, nil
	})
	qtHandle(q, qtControlRequest(t, "test-roundtrip", qtCanUseToolRequest("WebSearch", map[string]any{"query": "weather"},
		map[string]any{"permission_suggestions": wire})))

	if len(seen) != 3 || seen[0].Destination != PermissionDestinationLocalSettings || seen[0].Rules[0].ToolName != "WebSearch" {
		t.Fatalf("suggestions = %+v", seen)
	}
	resp := qtOnlyResponse(t, ft)
	if resp["subtype"] != "success" {
		t.Fatalf("response = %v", resp)
	}
	inner := resp["response"].(map[string]any)
	// A whole-tool rule goes back without ruleContent (never as null).
	qtAssertJSONEqual(t, "updatedPermissions", inner["updatedPermissions"], wire)
}

func TestQueryCanUseToolUpdateDefaultsToSessionDestination(t *testing.T) {
	q, ft := qtCallbackQuery(t, func(string, map[string]any, ToolPermissionContext) (PermissionResult, error) {
		return PermissionResultAllow{UpdatedPermissions: []*PermissionUpdate{{
			Type: PermissionUpdateAddRules, Rules: []*PermissionRuleValue{{ToolName: "Read"}}, Behavior: PermissionBehaviorAllow,
		}}}, nil
	})
	qtHandle(q, qtControlRequest(t, "r", qtCanUseToolRequest("Read", map[string]any{}, nil)))
	inner := qtOnlyResponse(t, ft)["response"].(map[string]any)
	qtAssertJSONEqual(t, "updatedPermissions", inner["updatedPermissions"], []any{
		map[string]any{"type": "addRules", "destination": "session", "behavior": "allow", "rules": []any{map[string]any{"toolName": "Read"}}},
	})
}

func TestQueryCanUseToolMalformedUpdateSendsNone(t *testing.T) {
	var logBuf bytes.Buffer
	prev := slog.Default()
	slog.SetDefault(slog.New(slog.NewTextHandler(&logBuf, nil)))
	t.Cleanup(func() { slog.SetDefault(prev) })

	q, ft := qtCallbackQuery(t, func(string, map[string]any, ToolPermissionContext) (PermissionResult, error) {
		return PermissionResultAllow{UpdatedPermissions: []*PermissionUpdate{
			{Type: PermissionUpdateAddRules, Rules: []*PermissionRuleValue{{ToolName: "Read"}}, Behavior: PermissionBehaviorAllow, Destination: PermissionDestinationSession},
			{Type: PermissionUpdateAddRules, Rules: []*PermissionRuleValue{{ToolName: "Bash", RuleContent: "ls"}}},
			{Type: PermissionUpdateSetMode, Mode: PermissionModeAcceptEdits},
		}}, nil
	})
	qtHandle(q, qtControlRequest(t, "test-malformed-update", qtCanUseToolRequest("Read", map[string]any{"file_path": "/tmp/x"}, nil)))

	resp := qtOnlyResponse(t, ft)
	inner := resp["response"].(map[string]any)
	if resp["subtype"] != "success" || inner["behavior"] != "allow" {
		t.Fatalf("response = %v, want a successful allow", resp)
	}
	if _, ok := inner["updatedPermissions"]; ok {
		t.Errorf("updatedPermissions sent despite a malformed update: %v", inner["updatedPermissions"])
	}
	logs := logBuf.String()
	if !strings.Contains(logs, "UpdatedPermissions[1] cannot be sent") || !strings.Contains(logs, "has no behavior") {
		t.Errorf("warning not logged; logs: %s", logs)
	}
}

func TestQueryCanUseToolDeny(t *testing.T) {
	cases := []struct {
		name   string
		result PermissionResult
		want   map[string]any
	}{
		{"message", PermissionResultDeny{Message: "Security policy violation"}, map[string]any{"behavior": "deny", "message": "Security policy violation"}},
		{"no message", PermissionResultDeny{}, map[string]any{"behavior": "deny", "message": "Permission to use DangerousTool has been denied."}},
		{"blank message", PermissionResultDeny{Message: " \n", Interrupt: true}, map[string]any{"behavior": "deny", "message": "Permission to use DangerousTool has been denied.", "interrupt": true}},
		{"interrupt", PermissionResultDeny{Message: "stop", Interrupt: true}, map[string]any{"behavior": "deny", "message": "stop", "interrupt": true}},
		{"pointer", &PermissionResultDeny{Message: "ptr", Interrupt: true}, map[string]any{"behavior": "deny", "message": "ptr", "interrupt": true}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			q, ft := qtCallbackQuery(t, func(string, map[string]any, ToolPermissionContext) (PermissionResult, error) {
				return tc.result, nil
			})
			qtHandle(q, qtControlRequest(t, "test-2", qtCanUseToolRequest("DangerousTool", map[string]any{"command": "rm -rf /"}, nil)))
			resp := qtOnlyResponse(t, ft)
			if resp["subtype"] != "success" {
				t.Fatalf("response = %v", resp)
			}
			qtAssertJSONEqual(t, "deny response", resp["response"], tc.want)
		})
	}
}

func TestQueryCanUseToolNilPointerResultIsError(t *testing.T) {
	for name, result := range map[string]PermissionResult{
		"allow": (*PermissionResultAllow)(nil),
		"deny":  (*PermissionResultDeny)(nil),
	} {
		t.Run(name, func(t *testing.T) {
			q, ft := qtCallbackQuery(t, func(string, map[string]any, ToolPermissionContext) (PermissionResult, error) {
				return result, nil
			})
			qtHandle(q, qtControlRequest(t, "nil", qtCanUseToolRequest("T", map[string]any{}, nil)))
			if resp := qtOnlyResponse(t, ft); resp["subtype"] != "error" {
				t.Errorf("response = %v, want error", resp)
			}
		})
	}
}

func TestQueryCanUseToolContextFields(t *testing.T) {
	var got ToolPermissionContext
	q, _ := qtCallbackQuery(t, func(_ string, _ map[string]any, ctx ToolPermissionContext) (PermissionResult, error) {
		got = ctx
		return PermissionResultAllow{}, nil
	})
	qtHandle(q, qtControlRequest(t, "test-reason", qtCanUseToolRequest("Bash", map[string]any{"command": "rm -rf /tmp/x"}, map[string]any{
		"tool_use_id":     "toolu_01DEF456",
		"agent_id":        "agent-456",
		"blocked_path":    "/tmp/x",
		"decision_reason": "PreToolUse hook flagged this as destructive",
		"title":           "Claude wants to run a Bash command",
		"display_name":    "Bash",
		"description":     "rm -rf /tmp/x",
	})))
	want := map[string]string{
		"ToolUseID":      "toolu_01DEF456",
		"AgentID":        "agent-456",
		"BlockedPath":    "/tmp/x",
		"DecisionReason": "PreToolUse hook flagged this as destructive",
		"Title":          "Claude wants to run a Bash command",
		"DisplayName":    "Bash",
		"Description":    "rm -rf /tmp/x",
	}
	v := reflect.ValueOf(got)
	for field, w := range want {
		if g := v.FieldByName(field).String(); g != w {
			t.Errorf("ctx.%s = %q, want %q", field, g, w)
		}
	}

	// A top-level agent sends no agent_id.
	qtHandle(q, qtControlRequest(t, "test-noagent", qtCanUseToolRequest("TestTool", map[string]any{}, map[string]any{"tool_use_id": "toolu_01XYZ789"})))
	if got.ToolUseID != "toolu_01XYZ789" || got.AgentID != "" || got.BlockedPath != "" {
		t.Errorf("ctx = %+v", got)
	}
}

func TestQueryCanUseToolCallbackErrorAndMissingCallback(t *testing.T) {
	q, ft := qtCallbackQuery(t, func(string, map[string]any, ToolPermissionContext) (PermissionResult, error) {
		return nil, errors.New("Callback error")
	})
	qtHandle(q, qtControlRequest(t, "test-5", qtCanUseToolRequest("TestTool", map[string]any{}, nil)))
	resp := qtOnlyResponse(t, ft)
	if resp["subtype"] != "error" || !strings.Contains(resp["error"].(string), "Callback error") || resp["request_id"] != "test-5" {
		t.Errorf("response = %v", resp)
	}

	q2, ft2 := qtCallbackQuery(t, nil)
	qtHandle(q2, qtControlRequest(t, "no-cb", qtCanUseToolRequest("TestTool", map[string]any{}, nil)))
	if resp := qtOnlyResponse(t, ft2); resp["subtype"] != "error" {
		t.Errorf("response without a callback = %v, want error", resp)
	}
}

func TestQueryHookCallbackResponses(t *testing.T) {
	q, ft := qtCallbackQuery(t, nil)
	cont := false
	q.hookCallbacks["ok"] = func(input HookInput, toolUseID string, _ HookContext) (HookOutput, error) {
		if input.HookEventName != HookEventPreToolUse || input.ToolName != "Bash" || toolUseID != "toolu_1" {
			t.Errorf("hook got %+v %q", input, toolUseID)
		}
		return HookOutput{Continue: &cont, StopReason: "Testing", SystemMessage: "msg", Decision: "block"}, nil
	}
	q.hookCallbacks["failing"] = func(HookInput, string, HookContext) (HookOutput, error) {
		return HookOutput{}, errors.New("policy service down")
	}

	qtHandle(q, qtControlRequest(t, "hook-ok", map[string]any{
		"subtype": "hook_callback", "callback_id": "ok", "tool_use_id": "toolu_1",
		"input": map[string]any{"hook_event_name": "PreToolUse", "tool_name": "Bash", "session_id": "s"},
	}))
	resp := qtOnlyResponse(t, ft)
	if resp["subtype"] != "success" {
		t.Fatalf("response = %v", resp)
	}
	qtAssertJSONEqual(t, "hook output", resp["response"], map[string]any{
		"continue": false, "stopReason": "Testing", "systemMessage": "msg", "decision": "block",
	})

	// A failing hook answers with an error frame, never success (OnFailure:
	// block relies on it).
	qtHandle(q, qtControlRequest(t, "test-failed-hook", map[string]any{
		"subtype": "hook_callback", "callback_id": "failing", "input": map[string]any{"test": "data"}, "tool_use_id": nil,
	}))
	resps := ft.controlResponses()
	last := resps[len(resps)-1]
	if last["subtype"] != "error" || last["request_id"] != "test-failed-hook" || !strings.Contains(last["error"].(string), "policy service down") {
		t.Errorf("failed hook response = %v", last)
	}

	// Unknown callback id is an error too.
	qtHandle(q, qtControlRequest(t, "unknown-hook", map[string]any{"subtype": "hook_callback", "callback_id": "nope"}))
	resps = ft.controlResponses()
	if last := resps[len(resps)-1]; last["subtype"] != "error" || last["request_id"] != "unknown-hook" {
		t.Errorf("unknown hook response = %v", last)
	}
}

func TestQueryControlCancelRequestSuppressesResponse(t *testing.T) {
	started := make(chan struct{})
	cancelled := make(chan struct{})
	ft := qtNewFakeTransport()
	h := qtStart(t, QueryOptions{RunEndCeiling: -1, CanUseTool: func(_ string, _ map[string]any, ctx ToolPermissionContext) (PermissionResult, error) {
		close(started)
		select {
		case <-ctx.Signal.Done():
			close(cancelled)
		case <-time.After(qtWait):
		}
		return PermissionResultDeny{Message: "late"}, nil
	}}, ft, true)

	h.send(map[string]any{"type": "control_request", "request_id": "perm_1", "request": qtCanUseToolRequest("Write", map[string]any{}, nil)})
	select {
	case <-started:
	case <-time.After(qtWait):
		t.Fatal("callback not started")
	}
	h.send(map[string]any{"type": "control_cancel_request", "request_id": "perm_1"})
	select {
	case <-cancelled:
	case <-time.After(qtWait):
		t.Fatal("callback's Signal was not cancelled")
	}
	qtEventually(t, "in-flight request removed", func() bool {
		h.q.mu.Lock()
		defer h.q.mu.Unlock()
		return len(h.q.inflightRequests) == 0
	})
	if resps := ft.controlResponses(); len(resps) != 0 {
		t.Errorf("cancelled request answered: %v", resps)
	}
}

func TestQueryControlCancelRequestCancelsHook(t *testing.T) {
	started := make(chan struct{})
	cancelled := make(chan struct{})
	ft := qtNewFakeTransport()
	h := qtStartWith(t, QueryOptions{RunEndCeiling: -1}, ft, true, func(q *Query) {
		q.hookCallbacks["hook_0"] = func(_ HookInput, _ string, ctx HookContext) (HookOutput, error) {
			close(started)
			select {
			case <-ctx.Signal.Done():
				close(cancelled)
				return HookOutput{}, ctx.Signal.Err()
			case <-time.After(qtWait):
				return HookOutput{}, nil
			}
		}
	})
	h.send(map[string]any{"type": "control_request", "request_id": "hook_1", "request": map[string]any{"subtype": "hook_callback", "callback_id": "hook_0"}})
	<-started
	h.send(map[string]any{"type": "control_cancel_request", "request_id": "hook_1"})
	select {
	case <-cancelled:
	case <-time.After(qtWait):
		t.Fatal("hook not cancelled")
	}
	qtEventually(t, "in-flight request removed", func() bool {
		h.q.mu.Lock()
		defer h.q.mu.Unlock()
		_, ok := h.q.inflightRequests["hook_1"]
		return !ok
	})
	if resps := ft.controlResponses(); len(resps) != 0 {
		t.Errorf("cancelled hook answered: %v", resps)
	}
}

func TestQueryControlCancelUnknownAndCompletedRequests(t *testing.T) {
	ft := qtNewFakeTransport()
	h := qtStartWith(t, QueryOptions{RunEndCeiling: -1}, ft, true, func(q *Query) {
		q.hookCallbacks["hook_0"] = qtNoopHook
	})
	h.send(map[string]any{"type": "control_cancel_request", "request_id": "nonexistent"})
	h.send(map[string]any{"type": "control_request", "request_id": "fast_1", "request": map[string]any{"subtype": "hook_callback", "callback_id": "hook_0"}})
	qtEventually(t, "fast hook answered", func() bool { return len(ft.controlResponses()) == 1 })
	qtEventually(t, "completed request removed from in-flight", func() bool {
		h.q.mu.Lock()
		defer h.q.mu.Unlock()
		return len(h.q.inflightRequests) == 0
	})
	// A late cancel for the completed request is a no-op.
	h.send(map[string]any{"type": "control_cancel_request", "request_id": "fast_1"})
	h.send(qtAssistant(nil))
	h.send(qtResult("r1"))
	qtEventually(t, "result forwarded", func() bool { return len(h.receivedOf("result", "")) == 1 })
	if got := len(h.receivedOf("control_cancel_request", "")); got != 0 {
		t.Errorf("cancel requests forwarded to the consumer: %d", got)
	}
}

// ---------------------------------------------------------------------------
// Run end: when stdin is closed
// ---------------------------------------------------------------------------

func TestQueryWaitForResultAndEndInputWithoutCallbacksClosesImmediately(t *testing.T) {
	ft := qtNewFakeTransport()
	q := NewQuery(ft, true, QueryOptions{RunEndCeiling: -1})
	t.Cleanup(func() { _ = q.Close() })
	if err := q.WaitForResultAndEndInput(); err != nil {
		t.Fatal(err)
	}
	if ft.endInputCount() != 1 {
		t.Errorf("EndInput calls = %d, want 1", ft.endInputCount())
	}
}

func TestQueryWaitForResultAndEndInputWaitsForRunEnd(t *testing.T) {
	cases := map[string]QueryOptions{
		"hooks": qtHookOptions(-1),
		"can_use_tool": {RunEndCeiling: -1, CanUseTool: func(string, map[string]any, ToolPermissionContext) (PermissionResult, error) {
			return PermissionResultAllow{}, nil
		}},
		"sdk_mcp_servers": {RunEndCeiling: -1, SdkMcpServers: map[string]*SdkMcpServer{"tools": NewSdkMcpServer("tools", "1.0.0")}},
	}
	for name, opts := range cases {
		t.Run(name, func(t *testing.T) {
			ft := qtNewFakeTransport()
			q := NewQuery(ft, true, opts)
			t.Cleanup(func() { _ = q.Close() })
			done := make(chan struct{})
			go func() { _ = q.WaitForResultAndEndInput(); close(done) }()
			time.Sleep(30 * time.Millisecond)
			if ft.endInputCount() != 0 {
				t.Fatal("stdin closed before the run ended")
			}
			q.runMu.Lock()
			q.endRunLocked()
			q.runMu.Unlock()
			select {
			case <-done:
			case <-time.After(qtWait):
				t.Fatal("waiter did not wake when the run ended")
			}
			if ft.endInputCount() != 1 {
				t.Errorf("EndInput calls = %d, want 1", ft.endInputCount())
			}
		})
	}
}

// qtStartRun starts a Query with a hook, records a prompt as written and
// closes stdin from a goroutine once the run ends, as RunQuery does.
func qtStartRun(t *testing.T, ceiling time.Duration) *qtHarness {
	t.Helper()
	h := qtStart(t, qtHookOptions(ceiling), nil, true)
	h.q.beginPrompt()
	go func() { _ = h.q.WaitForResultAndEndInput() }()
	return h
}

func TestQueryResultWithInflightTaskKeepsStdinOpen(t *testing.T) {
	for name, drain := range map[string]map[string]any{
		"task_notification":     qtTaskNotification("task-1"),
		"task_updated_terminal": qtTaskUpdated("task-1", map[string]any{"status": "completed"}),
		"task_updated_killed":   qtTaskUpdated("task-1", map[string]any{"status": "killed"}),
	} {
		t.Run(name, func(t *testing.T) {
			h := qtStartRun(t, -1)
			h.send(qtAssistant(nil))
			h.send(qtTaskStarted("task-1", "local_agent"))
			h.send(qtResult("uuid-r1"))
			h.assertOpen("after the intermediate result")
			h.send(qtTaskUpdated("task-1", map[string]any{"status": "running"}))
			h.assertOpen("after a non-terminal task_updated")
			h.send(drain)
			h.assertOpen("after the task settled but before a result")
			h.send(qtResult("uuid-r2"))
			h.assertClosed("after the final result")
			qtEventually(t, "both results forwarded", func() bool { return len(h.receivedOf("result", "")) == 2 })
		})
	}
}

func TestQueryShellTasksNeverDeferTheClose(t *testing.T) {
	h := qtStartRun(t, -1)
	h.send(qtAssistant(nil))
	h.send(qtTaskStarted("shell-1", "local_bash"))
	h.send(map[string]any{"type": "system", "subtype": "background_tasks_changed", "tasks": []any{map[string]any{"task_id": "shell-1", "task_type": "local_bash"}}})
	h.send(qtResult("uuid-r1"))
	h.assertClosed("never-ending shell must not hold stdin open")
}

func TestQueryTrackTaskLifecycle(t *testing.T) {
	q := NewQuery(qtNewFakeTransport(), false, QueryOptions{RunEndCeiling: -1})
	t.Cleanup(func() { _ = q.Close() })
	track := func(frame map[string]any) []string {
		t.Helper()
		var env routeEnvelope
		if err := json.Unmarshal(qtJSON(t, frame), &env); err != nil {
			t.Fatalf("unmarshal envelope: %v", err)
		}
		q.runMu.Lock()
		defer q.runMu.Unlock()
		q.trackTaskLifecycleLocked(&env)
		var ids []string
		for id := range q.inflightTasks {
			ids = append(ids, id)
		}
		return ids
	}
	if got := track(qtTaskStarted("task-1", "local_agent")); !reflect.DeepEqual(got, []string{"task-1"}) {
		t.Fatalf("after task_started: %v", got)
	}
	if got := track(qtTaskUpdated("task-1", map[string]any{"status": "running"})); len(got) != 1 {
		t.Errorf("non-terminal patch cleared the task: %v", got)
	}
	if got := track(qtTaskUpdated("task-1", nil)); len(got) != 1 {
		t.Errorf("null patch cleared the task: %v", got)
	}
	if got := track(qtTaskUpdated("task-1", map[string]any{"status": "completed"})); len(got) != 0 {
		t.Errorf("terminal patch did not clear the task: %v", got)
	}
	if got := track(qtTaskNotification("task-1")); len(got) != 0 {
		t.Errorf("draining an unknown task: %v", got)
	}
	if got := track(map[string]any{"subtype": "task_started"}); len(got) != 0 {
		t.Errorf("frame without task_id tracked: %v", got)
	}
	// Shells, monitors, teammates and untyped tasks never defer the close.
	for _, typ := range []string{"local_bash", "monitor_mcp", "monitor_ws", "in_process_teammate", "remote_agent", ""} {
		if got := track(qtTaskStarted(typ+"-1", typ)); len(got) != 0 {
			t.Errorf("task type %q tracked: %v", typ, got)
		}
	}
	// background_tasks_changed neither adds nor removes.
	track(qtTaskStarted("task-1", "local_agent"))
	if got := track(map[string]any{"type": "system", "subtype": "background_tasks_changed", "tasks": []any{}}); len(got) != 1 {
		t.Errorf("background snapshot changed the ledger: %v", got)
	}
	if got := track(qtTaskStarted("wf-1", "local_workflow")); len(got) != 2 {
		t.Errorf("local_workflow not tracked: %v", got)
	}
}

func TestQueryRunEndsAtIdleNotResult(t *testing.T) {
	h := qtStartRun(t, -1)
	h.send(qtState("running", true))
	h.send(qtTaskStarted("task-1", "local_agent"))
	h.send(qtTaskNotification("task-1"))
	h.send(qtResult("uuid-r1"))
	h.assertOpen("after the first result")
	h.send(qtResult("uuid-r2"))
	h.assertOpen("after the second result")
	h.send(qtState("idle", true))
	h.assertClosed("at idle")
	h.sentinel()
	if got := len(h.receivedOf("result", "")); got != 2 {
		t.Errorf("results forwarded = %d, want 2", got)
	}
	// Marked frames are hidden from the consumer.
	if got := h.forwardedStates(); len(got) != 0 {
		t.Errorf("sdk_host_only state frames forwarded: %v", got)
	}
}

func TestQueryOnlyMarkedStateFramesAreHidden(t *testing.T) {
	for _, hostOnly := range []bool{true, false} {
		t.Run(map[bool]string{true: "sdk_host_only", false: "unmarked"}[hostOnly], func(t *testing.T) {
			h := qtStartRun(t, -1)
			h.send(qtState("running", hostOnly))
			h.send(qtResult("uuid-r1"))
			h.assertOpen("after the result")
			h.send(qtState("idle", hostOnly))
			h.assertClosed("at idle")
			h.sentinel()
			want := []string{"running", "idle"}
			if hostOnly {
				want = nil
			}
			if got := h.forwardedStates(); !reflect.DeepEqual(got, want) {
				t.Errorf("forwarded states = %v, want %v", got, want)
			}
		})
	}
}

func TestQueryNoStateFramesClosesAtFirstResult(t *testing.T) {
	h := qtStartRun(t, -1)
	h.send(qtAssistant(nil))
	h.send(qtResult("uuid-r1"))
	h.assertClosed("at the first result")
}

func TestQueryIdleJustBeforeResultEndsAtResult(t *testing.T) {
	h := qtStartRun(t, -1)
	h.send(qtState("running", true))
	h.send(qtState("idle", true))
	h.assertOpen("before the result")
	h.send(qtResult("uuid-r1"))
	h.assertClosed("at the result")
}

func TestQueryIdleBeforeAnyResultDoesNotEndRun(t *testing.T) {
	h := qtStartRun(t, -1)
	h.send(qtState("idle", true))
	h.send(qtState("running", true))
	h.send(qtResult("uuid-r1"))
	h.assertOpen("after the result")
	h.send(qtState("idle", true))
	h.assertClosed("at idle")
}

func TestQueryIdleWithTrackedTaskKeepsStdinOpen(t *testing.T) {
	h := qtStartRun(t, -1)
	h.send(qtState("running", true))
	h.send(qtTaskStarted("task-1", "local_agent"))
	h.send(qtResult("uuid-r1"))
	h.send(qtState("idle", true))
	h.assertOpen("idle with a task in flight")
	h.send(qtTaskNotification("task-1"))
	h.send(qtState("running", true))
	h.send(qtResult("uuid-r2"))
	h.send(qtState("idle", true))
	h.assertClosed("after the task settled")
}

func TestQueryStreamInputWaitsForIdle(t *testing.T) {
	h := qtStart(t, qtHookOptions(-1), nil, true)
	prompts := make(chan map[string]any, 1)
	prompts <- qtUserPrompt("Hello")
	close(prompts)
	go func() { _ = h.q.StreamInput(context.Background(), prompts) }()
	qtEventually(t, "prompt written", func() bool { return len(h.ft.framesOfType("user")) == 1 })
	h.send(qtState("running", true))
	h.send(qtResult("uuid-r1"))
	time.Sleep(20 * time.Millisecond)
	h.assertOpen("after the result")
	h.send(qtState("idle", true))
	h.assertClosed("at idle")
}

func TestQueryStreamLastPromptWaitsForItsOwnRun(t *testing.T) {
	h := qtStart(t, qtHookOptions(-1), nil, true)
	prompts := make(chan map[string]any)
	go func() { _ = h.q.StreamInput(context.Background(), prompts) }()
	prompts <- qtUserPrompt("first")
	qtEventually(t, "first prompt written", func() bool { return len(h.ft.framesOfType("user")) == 1 })
	h.send(qtState("running", true))
	h.send(qtResult("uuid-r1"))
	h.send(qtState("idle", true))
	h.barrier()
	if !h.runEnded() {
		t.Fatal("first run did not end at idle")
	}
	prompts <- qtUserPrompt("second")
	qtEventually(t, "second prompt written", func() bool { return len(h.ft.framesOfType("user")) == 2 })
	close(prompts)
	time.Sleep(20 * time.Millisecond)
	h.assertOpen("after the second prompt")
	h.send(qtState("running", true))
	h.send(qtResult("uuid-r2"))
	h.assertOpen("after the second result")
	h.send(qtState("idle", true))
	h.assertClosed("at the second idle")
}

func TestQueryStreamReopensForWorkAfterIdle(t *testing.T) {
	for _, wake := range []string{"running", "requires_action"} {
		t.Run(wake, func(t *testing.T) {
			h := qtStart(t, qtHookOptions(-1), nil, true)
			prompts := make(chan map[string]any)
			go func() { _ = h.q.StreamInput(context.Background(), prompts) }()
			prompts <- qtUserPrompt("Hello")
			qtEventually(t, "prompt written", func() bool { return len(h.ft.framesOfType("user")) == 1 })
			h.send(qtState("running", true))
			h.send(qtResult("uuid-r1"))
			h.send(qtState("idle", true))
			h.send(qtState(wake, true))
			h.barrier() // the wake frame is routed before the input ends
			close(prompts)
			time.Sleep(20 * time.Millisecond)
			h.assertOpen("after the input ended")
			h.send(qtResult("uuid-r2"))
			h.send(qtState("idle", true))
			h.assertClosed("at the next idle")
		})
	}
}

// --- run-end ceiling ---

const qtCeiling = 100 * time.Millisecond

func TestQueryCeilingEndsRunWithoutIdle(t *testing.T) {
	h := qtStartRun(t, qtCeiling)
	start := time.Now()
	h.send(qtState("running", true))
	h.send(qtResult("uuid-r1"))
	h.assertOpen("right after the result")
	h.assertClosed("at the ceiling")
	if elapsed := time.Since(start); elapsed < qtCeiling {
		t.Errorf("closed after %v, before the %v ceiling", elapsed, qtCeiling)
	}
	// A late idle does not close stdin a second time.
	h.send(qtState("idle", true))
	h.barrier()
	time.Sleep(10 * time.Millisecond)
	if n := h.ft.endInputCount(); n != 1 {
		t.Errorf("EndInput calls = %d, want 1", n)
	}
}

func TestQueryCeilingStoppedByMainThreadTurn(t *testing.T) {
	h := qtStartRun(t, qtCeiling)
	h.send(qtState("running", true))
	h.send(qtResult("uuid-r1"))
	h.send(qtAssistant(nil))
	time.Sleep(3 * qtCeiling)
	h.assertOpen("during the woken turn")
	h.send(qtResult("uuid-r2"))
	h.assertOpen("right after the second result")
	h.assertClosed("at the ceiling after the second result")
}

func TestQueryCeilingNotStoppedBySubagentMessages(t *testing.T) {
	h := qtStartRun(t, qtCeiling)
	h.send(qtState("running", true))
	h.send(qtResult("uuid-r1"))
	h.send(qtAssistant("toolu_agent"))
	h.assertClosed("ceiling despite subagent output")
}

func TestQueryCeilingStoppedByRequiresAction(t *testing.T) {
	h := qtStartRun(t, qtCeiling)
	h.send(qtState("running", true))
	h.send(qtResult("uuid-r1"))
	h.send(qtState("requires_action", true))
	time.Sleep(3 * qtCeiling)
	h.assertOpen("while answering a request")
	h.send(qtState("running", true))
	h.assertOpen("right after the answer")
	h.assertClosed("at the ceiling after the answer")
}

func TestQueryCeilingNotArmedMidTurn(t *testing.T) {
	h := qtStartRun(t, qtCeiling)
	h.send(qtState("running", true))
	h.send(qtResult("uuid-r1"))
	h.send(qtAssistant(nil))
	h.send(qtState("requires_action", true))
	h.send(qtState("running", true))
	time.Sleep(3 * qtCeiling)
	h.assertOpen("during the turn")
	h.send(qtResult("uuid-r2"))
	h.assertClosed("at the ceiling after the turn")
}

func TestQueryCeilingNotArmedByResultWhileAnswering(t *testing.T) {
	h := qtStartRun(t, qtCeiling)
	h.send(qtState("running", true))
	h.send(qtState("requires_action", true))
	h.send(qtResult("uuid-r1"))
	time.Sleep(3 * qtCeiling)
	h.assertOpen("while answering")
	h.send(qtState("running", true))
	h.assertOpen("right after the answer")
	h.assertClosed("at the ceiling after the answer")
}

func TestQueryCeilingLeavesTrackedAgentAlone(t *testing.T) {
	h := qtStartRun(t, qtCeiling)
	h.send(qtState("running", true))
	h.send(qtTaskStarted("task-1", "local_agent"))
	h.send(qtResult("uuid-r1"))
	time.Sleep(3*qtCeiling + qtCeiling/2)
	h.assertOpen("with a tracked task in flight")
	h.send(qtTaskNotification("task-1"))
	h.assertOpen("right after the task settled")
	h.assertClosed("at the ceiling after the task settled")
}

func TestQueryNoCeilingWaitsForIdle(t *testing.T) {
	h := qtStartRun(t, -1)
	h.send(qtState("running", true))
	h.send(qtResult("uuid-r1"))
	time.Sleep(3 * qtCeiling)
	h.assertOpen("with no ceiling")
	h.send(qtState("idle", true))
	h.assertClosed("at idle")
}

func TestQueryCeilingEndedStreamReopensForMainThreadTurn(t *testing.T) {
	h := qtStart(t, qtHookOptions(qtCeiling), nil, true)
	prompts := make(chan map[string]any)
	go func() { _ = h.q.StreamInput(context.Background(), prompts) }()
	prompts <- qtUserPrompt("Hello")
	qtEventually(t, "prompt written", func() bool { return len(h.ft.framesOfType("user")) == 1 })
	h.send(qtState("running", true))
	h.send(qtResult("uuid-r1"))
	qtEventually(t, "ceiling ended the run", h.runEnded)
	h.send(qtAssistant(nil))
	h.barrier() // the turn is routed before the input ends
	close(prompts)
	time.Sleep(20 * time.Millisecond)
	h.assertOpen("after the input ended")
	h.send(qtResult("uuid-r2"))
	h.send(qtState("idle", true))
	h.assertClosed("at idle")
}

func TestQueryNoCeilingArmedOnceStdinClosed(t *testing.T) {
	ft := qtNewFakeTransport()
	q := NewQuery(ft, true, qtHookOptions(50*time.Millisecond))
	t.Cleanup(func() { _ = q.Close() })

	q.runMu.Lock()
	q.onSessionStateLocked("running")
	q.resultReceived = true
	q.armCeilingLocked()
	if q.ceilingTimer == nil {
		t.Fatal("ceiling not armed")
	}
	q.endRunLocked()
	q.runMu.Unlock()

	if err := q.WaitForResultAndEndInput(); err != nil {
		t.Fatal(err)
	}
	if ft.endInputCount() != 1 {
		t.Fatalf("EndInput calls = %d", ft.endInputCount())
	}
	q.runMu.Lock()
	defer q.runMu.Unlock()
	if q.ceilingTimer != nil {
		t.Error("ceiling still armed after stdin closed")
	}
	// Work after stdin closed neither reopens the run nor arms a ceiling.
	q.onSessionStateLocked("running")
	q.armCeilingLocked()
	if q.ceilingTimer != nil {
		t.Error("ceiling armed after stdin closed")
	}
	if !q.runEndedClosed {
		t.Error("run reopened after stdin closed")
	}
}

func TestQueryRunEndCeilingFromEnv(t *testing.T) {
	cases := []struct {
		name    string
		options map[string]string
		ambient *string
		want    time.Duration
	}{
		{"default", nil, nil, DefaultRunEndCeiling},
		{"zero means no limit", map[string]string{runEndCeilingEnv: "0"}, nil, -1},
		{"ambient", nil, qtStrPtr("1234"), 1234 * time.Millisecond},
		{"options over ambient", map[string]string{runEndCeilingEnv: "250"}, qtStrPtr("1234"), 250 * time.Millisecond},
		{"not a number", map[string]string{runEndCeilingEnv: "soon"}, nil, DefaultRunEndCeiling},
		{"negative", map[string]string{runEndCeilingEnv: "-1"}, nil, DefaultRunEndCeiling},
		{"empty option wins", map[string]string{runEndCeilingEnv: ""}, qtStrPtr("1234"), DefaultRunEndCeiling},
		{"2**31 clamped", map[string]string{runEndCeilingEnv: "2147483648"}, nil, maxRunEndCeiling},
		// Python: int(" 250 ") == 250 (test_query.py TestRunEndCeilingFromEnv "whitespace").
		{"whitespace", map[string]string{runEndCeilingEnv: " 250 "}, nil, 250 * time.Millisecond},
		// Python honors a huge value as a very long wait (clamped to 2**31-1 ms).
		{"huge clamped", map[string]string{runEndCeilingEnv: strings.Repeat("9", 400)}, nil, maxRunEndCeiling},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if tc.ambient != nil {
				t.Setenv(runEndCeilingEnv, *tc.ambient)
			} else {
				qtUnsetenv(t, runEndCeilingEnv)
			}
			if got := runEndCeilingFromEnv(tc.options); got != tc.want {
				t.Errorf("runEndCeilingFromEnv(%v) = %v, want %v", tc.options, got, tc.want)
			}
		})
	}
}

// ---------------------------------------------------------------------------
// Follow-up turn served over stdin (test_run_end_subprocess.py, logic only)
// ---------------------------------------------------------------------------

// qtWakeCLI plays a CLI that, after its first result, is woken by a
// background agent and runs a follow-up turn whose hook needs stdin.
func qtWakeCLI(ft *qtFakeTransport, hostOnly, stuck bool) {
	var hookID string
	var mu sync.Mutex
	state := func(s string) map[string]any { return qtState(s, hostOnly) }
	assistant := func(text string) map[string]any {
		return map[string]any{"type": "assistant", "parent_tool_use_id": nil, "session_id": "s",
			"message": map[string]any{"role": "assistant", "model": "m", "content": []any{map[string]any{"type": "text", "text": text}}}}
	}
	result := func(text string) map[string]any {
		return map[string]any{"type": "result", "subtype": "success", "duration_ms": 1, "duration_api_ms": 1,
			"is_error": false, "num_turns": 1, "session_id": "s", "result": text}
	}
	emit := func(frames ...map[string]any) {
		go func() {
			for _, f := range frames {
				if !ft.inject(f) {
					return
				}
			}
		}()
	}
	ft.respond = func(subtype string, req map[string]any) (any, bool) {
		if subtype == "initialize" {
			hooks, _ := req["hooks"].(map[string]any)
			for _, matchers := range hooks {
				for _, m := range matchers.([]any) {
					ids := m.(map[string]any)["hookCallbackIds"].([]any)
					mu.Lock()
					if hookID == "" && len(ids) > 0 {
						hookID = ids[0].(string)
					}
					mu.Unlock()
				}
			}
		}
		return map[string]any{}, true
	}
	ft.onFrame = func(frame map[string]any) {
		switch frame["type"] {
		case "user":
			frames := []map[string]any{state("running"), assistant("LAUNCHED"), result("LAUNCHED")}
			if !stuck {
				mu.Lock()
				id := hookID
				mu.Unlock()
				frames = append(frames, assistant("writing"), map[string]any{
					"type": "control_request", "request_id": "hook-1",
					"request": map[string]any{"subtype": "hook_callback", "callback_id": id, "tool_use_id": "toolu_1",
						"input": map[string]any{"hook_event_name": "PreToolUse", "tool_name": "Write", "tool_input": map[string]any{}}},
				})
			}
			emit(frames...)
		case "control_response":
			if resp, _ := frame["response"].(map[string]any); resp["request_id"] == "hook-1" {
				emit(assistant("FINISHED"), result("FINISHED"), state("idle"))
			}
		}
	}
}

func TestQueryFollowUpTurnIsServedOverStdin(t *testing.T) {
	cases := []struct {
		name       string
		hostOnly   bool
		wantStates []string
	}{
		{"sdk frames hidden", true, nil},
		{"caller opted in sees frames", false, []string{"running", "idle"}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			ft := qtNewFakeTransport()
			qtWakeCLI(ft, tc.hostOnly, false)
			var asked []string
			var mu sync.Mutex
			opts := QueryOptions{RunEndCeiling: -1, Hooks: map[HookEvent][]*HookMatcher{HookEventPreToolUse: {{Hooks: []HookCallback{
				func(input HookInput, _ string, _ HookContext) (HookOutput, error) {
					mu.Lock()
					asked = append(asked, input.ToolName)
					mu.Unlock()
					return HookOutput{}, nil
				},
			}}}}}
			h := qtStart(t, opts, ft, true)
			if _, err := h.q.Initialize(); err != nil {
				t.Fatalf("Initialize: %v", err)
			}
			h.q.beginPrompt()
			if err := ft.Write(context.Background(), string(qtJSON(t, qtUserPrompt("go")))+"\n"); err != nil {
				t.Fatal(err)
			}
			go func() { _ = h.q.WaitForResultAndEndInput() }()

			qtEventually(t, "stdin closed", func() bool { return ft.endInputCount() == 1 })
			var results []string
			for _, r := range h.receivedOf("result", "") {
				results = append(results, r["result"].(string))
			}
			if !reflect.DeepEqual(results, []string{"LAUNCHED", "FINISHED"}) {
				t.Errorf("results = %v", results)
			}
			mu.Lock()
			if !reflect.DeepEqual(asked, []string{"Write"}) {
				t.Errorf("hook asked = %v", asked)
			}
			mu.Unlock()
			h.sentinel()
			if got := h.forwardedStates(); !reflect.DeepEqual(got, tc.wantStates) {
				t.Errorf("forwarded states = %v, want %v", got, tc.wantStates)
			}
		})
	}
}

func TestQueryCeilingClosesStdinWhenIdleNeverComes(t *testing.T) {
	ft := qtNewFakeTransport()
	qtWakeCLI(ft, true, true)
	h := qtStart(t, qtHookOptions(300*time.Millisecond), ft, true)
	if _, err := h.q.Initialize(); err != nil {
		t.Fatalf("Initialize: %v", err)
	}
	start := time.Now()
	h.q.beginPrompt()
	_ = ft.Write(context.Background(), string(qtJSON(t, qtUserPrompt("go")))+"\n")
	go func() { _ = h.q.WaitForResultAndEndInput() }()
	qtEventually(t, "stdin closed by the ceiling", func() bool { return ft.endInputCount() == 1 })
	if elapsed := time.Since(start); elapsed < 300*time.Millisecond {
		t.Errorf("stdin closed after %v, before the ceiling", elapsed)
	}
	if got := len(h.receivedOf("result", "")); got != 1 {
		t.Errorf("results = %d, want 1", got)
	}
}

// ---------------------------------------------------------------------------
// Resumed deferred tool call with an empty prompt stream
// (test_resume_deferred_tool.py, logic only)
// ---------------------------------------------------------------------------

const qtDeferredRequestID = "deferred-call"

var (
	qtHookRequest       = map[string]any{"subtype": "hook_callback", "callback_id": "hook_1", "input": map[string]any{"hook_event_name": "PreToolUse"}, "tool_use_id": "toolu_deferred"}
	qtPermissionRequest = map[string]any{"subtype": "can_use_tool", "tool_name": "Write", "input": map[string]any{}, "tool_use_id": "toolu_deferred"}
	qtMcpRequest        = map[string]any{"subtype": "mcp_message", "server_name": "tools", "message": map[string]any{"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": map[string]any{}}}

	qtDeferred         = map[string]any{"commands": []any{}, "resumes_deferred_tool": true}
	qtNotDeferred      = map[string]any{"commands": []any{}}
	qtRunningAtConnect = map[string]any{"commands": []any{}, "session_state": "running"}
)

type qtDeferredCase struct {
	initReply         map[string]any
	firstState        string
	opts              QueryOptions
	request           map[string]any
	prompts           int
	asksApp           bool
	idleWithoutResult string // "", "before" or "after"
	idleBeforeRequest bool
	badPromptAfter    bool
}

func qtDeferredResult(stopReason string) map[string]any {
	r := map[string]any{"type": "result", "subtype": "success", "duration_ms": 1, "duration_api_ms": 1,
		"is_error": false, "num_turns": 1, "session_id": "session", "stop_reason": stopReason}
	if stopReason == "tool_deferred" {
		r["deferred_tool_use"] = map[string]any{"id": "toolu_deferred", "name": "Write", "input": map[string]any{}}
	}
	return r
}

// qtRunDeferred plays Claude Code resuming a session with a deferred tool
// call and returns the event log and the forwarded results' stop reasons.
func qtRunDeferred(t *testing.T, c qtDeferredCase) ([]string, []string) {
	t.Helper()
	ft := qtNewFakeTransport()
	answered := make(chan struct{}, 1)
	ft.respond = func(subtype string, _ map[string]any) (any, bool) {
		if subtype == "initialize" {
			return c.initReply, true
		}
		return nil, false
	}
	ft.onFrame = func(frame map[string]any) {
		if frame["type"] != "control_response" {
			return
		}
		resp, _ := frame["response"].(map[string]any)
		if resp["request_id"] == qtDeferredRequestID {
			if resp["subtype"] != "success" {
				t.Errorf("deferred call answered with %v", resp)
			}
			ft.addEvent("call answered")
			answered <- struct{}{}
		}
	}
	if c.opts.RunEndCeiling == 0 {
		c.opts.RunEndCeiling = -1
	}
	h := qtStart(t, c.opts, ft, true)
	if _, err := h.q.Initialize(); err != nil {
		t.Fatalf("Initialize: %v", err)
	}
	if c.firstState != "" {
		h.send(qtState(c.firstState, true))
	}
	if c.idleWithoutResult == "before" {
		ft.addEvent("idle")
		h.send(qtState("idle", true))
	}
	h.barrier()

	prompts := make(chan map[string]any, c.prompts+1)
	for range c.prompts {
		prompts <- qtUserPrompt("go on")
	}
	if !c.badPromptAfter {
		close(prompts)
	}
	streamDone := make(chan error, 1)
	go func() { streamDone <- h.q.StreamInput(context.Background(), prompts) }()

	if c.prompts == 0 && !c.badPromptAfter {
		qtEventually(t, "StreamInput decided", func() bool {
			h.q.runMu.Lock()
			waiting := h.q.waitsWithoutPrompt
			h.q.runMu.Unlock()
			return waiting || ft.endInputCount() > 0
		})
	} else {
		qtEventually(t, "prompts written", func() bool { return len(ft.framesOfType("user")) == c.prompts })
		time.Sleep(20 * time.Millisecond)
	}

	sendResult := func(stopReason string) {
		ft.addEvent("result " + stopReason)
		h.send(qtDeferredResult(stopReason))
	}
	switch {
	case c.idleWithoutResult != "":
		if c.idleWithoutResult == "after" {
			ft.addEvent("idle")
			h.send(qtState("idle", true))
		}
	case !c.asksApp:
		sendResult("end_turn")
	case ft.endInputCount() > 0 && c.prompts == 0:
		sendResult("tool_deferred")
	default:
		if c.idleBeforeRequest {
			ft.addEvent("idle")
			h.send(qtState("idle", true))
			h.barrier()
		}
		h.send(map[string]any{"type": "control_request", "request_id": qtDeferredRequestID, "request": c.request})
		select {
		case <-answered:
		case <-time.After(qtWait):
			t.Fatal("deferred call was not answered")
		}
		sendResult("end_turn")
		if c.firstState != "" {
			h.send(qtState("idle", true))
		}
	}
	if c.badPromptAfter {
		h.barrier()
		prompts <- map[string]any{"type": "user", "message": make(chan int)}
		close(prompts)
	}

	select {
	case err := <-streamDone:
		if c.badPromptAfter && err == nil {
			t.Error("StreamInput returned nil for a prompt that cannot be encoded")
		}
	case <-time.After(qtWait):
		t.Fatalf("StreamInput did not return; events %v", ft.eventLog())
	}
	h.barrier()
	h.sentinel()
	var stops []string
	for _, r := range h.receivedOf("result", "") {
		s, _ := r["stop_reason"].(string)
		stops = append(stops, s)
	}
	return ft.eventLog(), stops
}

func qtHookDeferredOpts() QueryOptions { return qtHookOptions(-1) }

func TestQueryDeferredToolKeepsInputOpenUntilCallHasRun(t *testing.T) {
	signs := map[string]struct {
		init  map[string]any
		first string
	}{
		"field":                      {qtDeferred, ""},
		"running-at-connect":         {qtRunningAtConnect, "running"},
		"requires-action-at-connect": {map[string]any{"commands": []any{}, "session_state": "requires_action"}, "requires_action"},
		"running-at-connect-only":    {qtRunningAtConnect, ""},
		"state-message-only":         {qtNotDeferred, "running"},
	}
	for name, sign := range signs {
		t.Run(name, func(t *testing.T) {
			events, stops := qtRunDeferred(t, qtDeferredCase{
				initReply: sign.init, firstState: sign.first, opts: qtHookDeferredOpts(), request: qtHookRequest, asksApp: true,
			})
			if want := []string{"call answered", "result end_turn", "input closed"}; !reflect.DeepEqual(events, want) {
				t.Errorf("events = %v, want %v", events, want)
			}
			if !reflect.DeepEqual(stops, []string{"end_turn"}) {
				t.Errorf("stop reasons = %v", stops)
			}
		})
	}
}

func TestQueryDeferredToolEachCallbackKindKeepsInputOpen(t *testing.T) {
	cases := map[string]struct {
		opts    QueryOptions
		request map[string]any
	}{
		"hooks": {qtHookDeferredOpts(), qtHookRequest},
		"can_use_tool": {QueryOptions{CanUseTool: func(string, map[string]any, ToolPermissionContext) (PermissionResult, error) {
			return PermissionResultAllow{}, nil
		}}, qtPermissionRequest},
		"sdk_mcp_server": {QueryOptions{SdkMcpServers: map[string]*SdkMcpServer{"tools": NewSdkMcpServer("tools", "1.0.0")}}, qtMcpRequest},
	}
	for name, tc := range cases {
		t.Run(name, func(t *testing.T) {
			events, stops := qtRunDeferred(t, qtDeferredCase{initReply: qtDeferred, opts: tc.opts, request: tc.request, asksApp: true})
			if want := []string{"call answered", "result end_turn", "input closed"}; !reflect.DeepEqual(events, want) {
				t.Errorf("events = %v, want %v", events, want)
			}
			if !reflect.DeepEqual(stops, []string{"end_turn"}) {
				t.Errorf("stop reasons = %v", stops)
			}
		})
	}
}

func TestQueryDeferredToolWithoutSignClosesAtOnce(t *testing.T) {
	cases := map[string]struct {
		init  map[string]any
		first string
	}{
		"nothing":          {qtNotDeferred, ""},
		"field-false":      {map[string]any{"commands": []any{}, "resumes_deferred_tool": false}, ""},
		"field-not-a-bool": {map[string]any{"commands": []any{}, "resumes_deferred_tool": "true"}, ""},
		"idle-at-connect":  {map[string]any{"commands": []any{}, "session_state": "idle"}, ""},
		"idle-message":     {qtNotDeferred, "idle"},
		"unknown-state":    {map[string]any{"commands": []any{}, "session_state": "unknown"}, ""},
	}
	for name, tc := range cases {
		t.Run(name, func(t *testing.T) {
			events, stops := qtRunDeferred(t, qtDeferredCase{initReply: tc.init, firstState: tc.first, opts: qtHookDeferredOpts(), request: qtHookRequest, asksApp: true})
			if want := []string{"input closed", "result tool_deferred"}; !reflect.DeepEqual(events, want) {
				t.Errorf("events = %v, want %v", events, want)
			}
			if !reflect.DeepEqual(stops, []string{"tool_deferred"}) {
				t.Errorf("stop reasons = %v", stops)
			}
		})
	}
}

func TestQueryDeferredToolWithoutCallbacksClosesAtOnce(t *testing.T) {
	for name, sign := range map[string]struct {
		init  map[string]any
		first string
	}{"field": {qtDeferred, ""}, "running-at-connect": {qtRunningAtConnect, "running"}} {
		t.Run(name, func(t *testing.T) {
			events, stops := qtRunDeferred(t, qtDeferredCase{initReply: sign.init, firstState: sign.first, asksApp: false})
			if want := []string{"input closed", "result end_turn"}; !reflect.DeepEqual(events, want) {
				t.Errorf("events = %v, want %v", events, want)
			}
			if !reflect.DeepEqual(stops, []string{"end_turn"}) {
				t.Errorf("stop reasons = %v", stops)
			}
		})
	}
}

func TestQueryDeferredToolIdleWithoutResult(t *testing.T) {
	for name, sign := range map[string]struct {
		init  map[string]any
		first string
	}{
		"running-at-connect":          {qtRunningAtConnect, "running"},
		"resumes_deferred_tool":       {qtDeferred, ""},
		"resumes_deferred_tool+state": {qtDeferred, "running"},
	} {
		t.Run("idle after the stream ended ends the wait/"+name, func(t *testing.T) {
			events, stops := qtRunDeferred(t, qtDeferredCase{initReply: sign.init, firstState: sign.first, opts: qtHookDeferredOpts(), idleWithoutResult: "after"})
			if want := []string{"idle", "input closed"}; !reflect.DeepEqual(events, want) {
				t.Errorf("events = %v, want %v", events, want)
			}
			if len(stops) != 0 {
				t.Errorf("stop reasons = %v, want none", stops)
			}
		})
	}
	for name, init := range map[string]map[string]any{"running-at-connect": qtRunningAtConnect, "field": qtDeferred} {
		t.Run("idle read before the stream ended/"+name, func(t *testing.T) {
			events, _ := qtRunDeferred(t, qtDeferredCase{initReply: init, firstState: "running", opts: qtHookDeferredOpts(), idleWithoutResult: "before"})
			if want := []string{"idle", "input closed"}; !reflect.DeepEqual(events, want) {
				t.Errorf("events = %v, want %v", events, want)
			}
		})
	}
}

func TestQueryDeferredToolPromptWritten(t *testing.T) {
	for name, init := range map[string]map[string]any{"field": qtDeferred, "no-field": qtNotDeferred} {
		t.Run("input stays open until the result/"+name, func(t *testing.T) {
			events, stops := qtRunDeferred(t, qtDeferredCase{initReply: init, opts: qtHookDeferredOpts(), request: qtHookRequest, asksApp: true, prompts: 1})
			if want := []string{"call answered", "result end_turn", "input closed"}; !reflect.DeepEqual(events, want) {
				t.Errorf("events = %v, want %v", events, want)
			}
			if !reflect.DeepEqual(stops, []string{"end_turn"}) {
				t.Errorf("stop reasons = %v", stops)
			}
		})
	}
	t.Run("idle before the result does not end the wait", func(t *testing.T) {
		events, _ := qtRunDeferred(t, qtDeferredCase{initReply: qtNotDeferred, opts: qtHookDeferredOpts(), request: qtHookRequest, asksApp: true, prompts: 1, idleBeforeRequest: true})
		if want := []string{"idle", "call answered", "result end_turn", "input closed"}; !reflect.DeepEqual(events, want) {
			t.Errorf("events = %v, want %v", events, want)
		}
	})
	for _, first := range []string{"", "running"} {
		t.Run("unencodable prompt after the result closes input/first="+first, func(t *testing.T) {
			events, _ := qtRunDeferred(t, qtDeferredCase{initReply: qtNotDeferred, firstState: first, opts: qtHookDeferredOpts(), request: qtHookRequest, asksApp: true, prompts: 1, badPromptAfter: true})
			if want := []string{"call answered", "result end_turn", "input closed"}; !reflect.DeepEqual(events, want) {
				t.Errorf("events = %v, want %v", events, want)
			}
		})
	}
}

// ---------------------------------------------------------------------------
// ResultError: the CLI's non-zero exit after an error result
// ---------------------------------------------------------------------------

func qtErrorResult(subtype string, errs any, overrides map[string]any) map[string]any {
	m := map[string]any{
		"type": "result", "subtype": subtype, "is_error": true, "num_turns": 1, "session_id": "s",
		"duration_ms": 1, "duration_api_ms": 1, "total_cost_usd": 0.0,
	}
	if errs != nil {
		m["errors"] = errs
	}
	for k, v := range overrides {
		m[k] = v
	}
	return m
}

func qtExitError() *ProcessError { return NewProcessError("Command failed with exit code 1", 1, "") }

func qtRecvRaw(t *testing.T, q *Query) json.RawMessage {
	t.Helper()
	select {
	case raw, ok := <-q.ReceiveMessages():
		if !ok {
			t.Fatal("message channel closed")
		}
		return raw
	case <-time.After(qtWait):
		t.Fatal("timed out waiting for a message")
	}
	return nil
}

func qtRecvMsg(t *testing.T, q *Query) map[string]any {
	t.Helper()
	select {
	case raw, ok := <-q.ReceiveMessages():
		if !ok {
			t.Fatal("message channel closed")
		}
		var m map[string]any
		_ = json.Unmarshal(raw, &m)
		return m
	case <-time.After(qtWait):
		t.Fatal("timed out waiting for a message")
	}
	return nil
}

func qtRecvErr(t *testing.T, q *Query) error {
	t.Helper()
	select {
	case err := <-q.Errors():
		return err
	case <-time.After(qtWait):
		t.Fatal("timed out waiting for an error")
	}
	return nil
}

// qtFailAfter sends frames and then the transport error, consuming every
// forwarded message, and returns them with the delivered error.
func qtFailAfter(t *testing.T, frames []map[string]any, exitErr error) ([]map[string]any, error) {
	t.Helper()
	h := qtStart(t, QueryOptions{RunEndCeiling: -1}, nil, false)
	for _, f := range frames {
		h.send(f)
	}
	h.ft.errCh <- exitErr
	var got []map[string]any
	for raw := range h.q.ReceiveMessages() {
		var m map[string]any
		_ = json.Unmarshal(raw, &m)
		got = append(got, m)
	}
	return got, qtRecvErr(t, h.q)
}

func TestQueryResultErrorReplacesExitErrorAfterResultIsReceived(t *testing.T) {
	h := qtStart(t, QueryOptions{RunEndCeiling: -1}, nil, false)
	h.send(qtErrorResult("error_max_turns", []any{"Reached maximum number of turns (60)"}, map[string]any{"num_turns": 60}))
	h.ft.errCh <- qtExitError()

	// The error is withheld until the consumer has the result.
	select {
	case err := <-h.q.Errors():
		t.Fatalf("error %v delivered before the result was received", err)
	case <-time.After(80 * time.Millisecond):
	}
	msg := qtRecvMsg(t, h.q)
	if msg["subtype"] != "error_max_turns" {
		t.Fatalf("first message = %v", msg)
	}
	err := qtRecvErr(t, h.q)

	var re *ResultError
	if !errors.As(err, &re) {
		t.Fatalf("err = %T %v, want *ResultError", err, err)
	}
	var pe *ProcessError
	if !errors.As(err, &pe) || pe.ExitCode != 1 {
		t.Errorf("errors.As(*ProcessError) = %v, exit code %v", pe, pe)
	}
	if !strings.Contains(err.Error(), "Claude Code returned an error result: Reached maximum number of turns (60)") {
		t.Errorf("err text = %q", err.Error())
	}
	if re.ExitCode != 1 || re.Subtype != "error_max_turns" || re.SessionID != "s" ||
		!reflect.DeepEqual(re.Errors, []string{"Reached maximum number of turns (60)"}) {
		t.Errorf("ResultError = %+v", re)
	}
	if !reflect.DeepEqual(re.Data, msg) {
		t.Errorf("Data = %v, want the received result %v", re.Data, msg)
	}
	// The message stream ends after the error.
	select {
	case _, ok := <-h.q.ReceiveMessages():
		if ok {
			t.Error("message after the error")
		}
	case <-time.After(qtWait):
		t.Error("message channel not closed after the error")
	}
}

func TestQueryResultErrorChainsOriginalExitError(t *testing.T) {
	// Python sets ResultError.__cause__ to the ProcessError it replaces
	// (test_query.py test_process_error_after_error_result_uses_result_error_text).
	exitErr := qtExitError()
	_, err := qtFailAfter(t, []map[string]any{qtErrorResult("error_max_turns", []any{"x"}, nil)}, exitErr)
	var re *ResultError
	if !errors.As(err, &re) {
		t.Fatalf("err = %T %v", err, err)
	}
	if cause := errors.Unwrap(re); cause != exitErr {
		t.Errorf("errors.Unwrap(ResultError) = %v, want the original *ProcessError %q", cause, exitErr)
	}
}

func TestQueryResultErrorText(t *testing.T) {
	cases := []struct {
		name   string
		result map[string]any
		want   string
		check  func(t *testing.T, re *ResultError)
	}{
		{
			name:   "api error uses result text, not success subtype",
			result: qtErrorResult("success", []any{}, map[string]any{"result": "API Error: Stream idle timeout - no chunks received", "api_error_status": nil, "terminal_reason": "api_error"}),
			want:   "Claude Code returned an error result: API Error: Stream idle timeout - no chunks received",
			check: func(t *testing.T, re *ResultError) {
				if strings.Contains(re.Error(), "error result: success") || re.Subtype != "success" || re.TerminalReason != "api_error" ||
					re.Result != "API Error: Stream idle timeout - no chunks received" || len(re.Errors) != 0 || re.APIErrorStatus != nil {
					t.Errorf("ResultError = %+v", re)
				}
			},
		},
		{
			name:   "http status fallback",
			result: qtErrorResult("success", []any{}, map[string]any{"result": "", "api_error_status": 529}),
			want:   "Claude Code returned an error result: API error (HTTP 529)",
			check: func(t *testing.T, re *ResultError) {
				if re.APIErrorStatus == nil || *re.APIErrorStatus != 529 {
					t.Errorf("APIErrorStatus = %v", re.APIErrorStatus)
				}
			},
		},
		{name: "blank errors fall back to subtype", result: qtErrorResult("error_during_execution", []any{" "}, nil), want: "Claude Code returned an error result: error_during_execution ("},
		{name: "bare string errors", result: qtErrorResult("error_during_execution", "boom", nil), want: "Claude Code returned an error result: boom ("},
		{name: "non-list errors", result: qtErrorResult("error_during_execution", 42, nil), want: "Claude Code returned an error result: error_during_execution ("},
		{name: "no errors field", result: qtErrorResult("error_during_execution", nil, nil), want: "Claude Code returned an error result: error_during_execution"},
		{name: "joins multiple errors", result: qtErrorResult("error_during_execution", []any{"tool timed out", "ENOENT: missing file"}, nil), want: "tool timed out; ENOENT: missing file"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			msgs, err := qtFailAfter(t, []map[string]any{tc.result}, qtExitError())
			if len(msgs) != 1 {
				t.Errorf("messages = %v", msgs)
			}
			var re *ResultError
			if !errors.As(err, &re) {
				t.Fatalf("err = %T %v, want *ResultError", err, err)
			}
			if !strings.Contains(err.Error(), tc.want) {
				t.Errorf("err = %q, want it to contain %q", err, tc.want)
			}
			if tc.check != nil {
				tc.check(t, re)
			}
		})
	}
}

func TestQueryExitErrorKeptWhenNotAfterErrorResult(t *testing.T) {
	success := map[string]any{"type": "result", "subtype": "success", "is_error": false, "num_turns": 1, "session_id": "s", "duration_ms": 1, "duration_api_ms": 1}
	cases := map[string][]map[string]any{
		"no result":                {},
		"success result":           {success},
		"error then success":       {qtErrorResult("error_during_execution", nil, nil), success},
		"new turn after the error": {qtErrorResult("error_during_execution", nil, nil), {"type": "user", "message": map[string]any{"role": "user", "content": "next turn"}, "session_id": "s"}},
	}
	for name, frames := range cases {
		t.Run(name, func(t *testing.T) {
			msgs, err := qtFailAfter(t, frames, qtExitError())
			if len(msgs) != len(frames) {
				t.Errorf("received %d messages, want %d", len(msgs), len(frames))
			}
			var re *ResultError
			if errors.As(err, &re) {
				t.Fatalf("err = %v, want the plain ProcessError", err)
			}
			if !strings.Contains(err.Error(), "Command failed") {
				t.Errorf("err = %q", err)
			}
		})
	}
}

func TestQueryResultErrorSurvivesSessionStateFrame(t *testing.T) {
	_, err := qtFailAfter(t, []map[string]any{
		qtErrorResult("error_max_turns", []any{"Reached maximum number of turns (10)"}, nil),
		{"type": "system", "subtype": "session_state_changed", "state": "idle", "session_id": "s"},
	}, qtExitError())
	var re *ResultError
	if !errors.As(err, &re) || !strings.Contains(err.Error(), "Claude Code returned an error result") {
		t.Errorf("err = %T %v, want *ResultError", err, err)
	}
}

func TestQueryNonProcessErrorTypePreserved(t *testing.T) {
	_, err := qtFailAfter(t, []map[string]any{qtErrorResult("error_max_turns", nil, nil)}, NewCLIConnectionError("lost the CLI", nil))
	var cliErr *CLIConnectionError
	if !errors.As(err, &cliErr) || !strings.Contains(err.Error(), "lost the CLI") {
		t.Errorf("err = %T %v, want *CLIConnectionError", err, err)
	}
}

func TestQueryPendingInitializeFailsWithResultError(t *testing.T) {
	h := qtStart(t, QueryOptions{RunEndCeiling: -1}, nil, false)
	initErr := make(chan error, 1)
	go func() {
		_, err := h.q.Initialize()
		initErr <- err
	}()
	qtEventually(t, "initialize request written", func() bool { return len(h.ft.controlRequests("initialize")) == 1 })
	h.send(qtErrorResult("error_during_execution", []any{"Resume rejected by --resume-drops-turn: nope"}, map[string]any{"num_turns": 0}))
	h.ft.errCh <- qtExitError()

	var err error
	select {
	case err = <-initErr:
	case <-time.After(qtWait):
		t.Fatal("Initialize did not fail")
	}
	var re *ResultError
	if !errors.As(err, &re) {
		t.Fatalf("Initialize err = %T %v, want *ResultError", err, err)
	}
	if re.ExitCode != 1 || re.Subtype != "error_during_execution" ||
		!strings.Contains(err.Error(), "Claude Code returned an error result: Resume rejected by --resume-drops-turn: nope") {
		t.Errorf("ResultError = %+v (%q)", re, err)
	}
}

// ---------------------------------------------------------------------------
// Transcript mirror frames in the read loop
// ---------------------------------------------------------------------------

func qtMirrorFrame(filePath string, entries ...map[string]any) map[string]any {
	es := make([]any, len(entries))
	for i, e := range entries {
		es[i] = e
	}
	return map[string]any{"type": "transcript_mirror", "filePath": filePath, "entries": es}
}

func qtStartMirror(t *testing.T, store SessionStore, mode SessionStoreFlushMode) *qtHarness {
	t.Helper()
	return qtStartWith(t, QueryOptions{RunEndCeiling: -1}, nil, false, func(q *Query) {
		q.setTranscriptMirrorBatcher(newTranscriptMirrorBatcher(store, stProjectsDir, q.reportMirrorError, mode))
	})
}

func TestMirrorFramesPeeledAndFlushedBeforeResult(t *testing.T) {
	store := newStRecordingStore()
	h := qtStartMirror(t, store, SessionStoreFlushBatched)
	frame := qtMirrorFrame(stMainPath("myproj", "mysess"), map[string]any{"type": "user", "uuid": "u1"})
	h.send(frame)
	h.send(qtAssistant(nil))
	h.send(frame)
	h.send(qtResult("r1"))

	if m := qtRecvMsg(t, h.q); m["type"] != "assistant" {
		t.Fatalf("first message = %v, want the assistant (mirror frames are not forwarded)", m)
	}
	if m := qtRecvMsg(t, h.q); m["type"] != "result" {
		t.Fatalf("second message = %v, want the result", m)
	}
	// The store is up to date by the time the consumer sees the result.
	calls := store.calls()
	if len(calls) != 1 {
		t.Fatalf("append calls = %d, want 1 (coalesced)", len(calls))
	}
	if calls[0].key != (SessionKey{ProjectKey: "myproj", SessionID: "mysess"}) {
		t.Errorf("key = %+v", calls[0].key)
	}
	qtAssertJSONEqual(t, "entries", calls[0].entries, []any{
		map[string]any{"type": "user", "uuid": "u1"}, map[string]any{"type": "user", "uuid": "u1"},
	})
}

func TestMirrorLateFramesFlushedAtStreamEnd(t *testing.T) {
	store := newStRecordingStore()
	h := qtStartMirror(t, store, SessionStoreFlushBatched)
	h.send(qtResult("r1"))
	h.send(qtMirrorFrame(stMainPath("late", "sess"), map[string]any{"type": "user", "uuid": "late-u1"}))
	close(h.ft.msgCh) // EOF
	qtEventually(t, "late frame flushed", func() bool { return len(store.calls()) == 1 })
	c := store.calls()[0]
	if c.key != (SessionKey{ProjectKey: "late", SessionID: "sess"}) || len(c.entries) != 1 || c.entries[0]["uuid"] != "late-u1" {
		t.Errorf("append = %+v", c)
	}
}

func TestMirrorEagerModeAppendsPerFrame(t *testing.T) {
	store := newStRecordingStore()
	h := qtStartMirror(t, store, SessionStoreFlushEager)
	h.send(qtMirrorFrame(stMainPath("p", "s"), map[string]any{"type": "user", "uuid": "u1"}))
	qtEventually(t, "first eager flush", func() bool { return len(store.calls()) == 1 })
	h.send(qtMirrorFrame(stMainPath("p", "s"), map[string]any{"type": "assistant", "uuid": "a1"}))
	qtEventually(t, "second eager flush", func() bool { return len(store.calls()) == 2 })
	h.send(qtAssistant(nil))
	h.send(qtResult("r1"))
	qtRecvMsg(t, h.q)
	qtRecvMsg(t, h.q)
	calls := store.calls()
	if len(calls) != 2 || calls[0].entries[0]["uuid"] != "u1" || calls[1].entries[0]["uuid"] != "a1" {
		t.Errorf("append calls = %+v", calls)
	}
}

func TestMirrorFramesDroppedWithoutStore(t *testing.T) {
	h := qtStart(t, QueryOptions{RunEndCeiling: -1}, nil, false)
	h.send(qtMirrorFrame(stMainPath("proj", "sess"), map[string]any{"type": "user"}))
	h.send(qtAssistant(nil))
	h.send(qtResult("r1"))
	if m := qtRecvMsg(t, h.q); m["type"] != "assistant" {
		t.Errorf("first message = %v", m)
	}
	if m := qtRecvMsg(t, h.q); m["type"] != "result" {
		t.Errorf("second message = %v", m)
	}
}

func TestMirrorAppendFailureYieldsMirrorErrorMessage(t *testing.T) {
	stFastBackoff(t)
	store := &stFailingStore{InMemorySessionStore: NewInMemorySessionStore(), err: errors.New("disk full")}
	h := qtStartMirror(t, store, SessionStoreFlushBatched)
	h.send(qtMirrorFrame(stMainPath("proj", "sess"), map[string]any{"type": "user"}))
	h.send(qtResult("r1"))

	raw := qtRecvRaw(t, h.q)
	msg, err := ParseMessage(raw)
	if err != nil {
		t.Fatalf("ParseMessage(%s): %v", raw, err)
	}
	me, ok := msg.(*MirrorErrorMessage)
	if !ok {
		t.Fatalf("first message = %T %s, want *MirrorErrorMessage", msg, raw)
	}
	if me.Subtype != "mirror_error" || !strings.Contains(me.Error, "disk full") ||
		me.Key == nil || *me.Key != (SessionKey{ProjectKey: "proj", SessionID: "sess"}) {
		t.Errorf("mirror error = %+v key=%+v", me, me.Key)
	}
	// Non-fatal: the result still arrives.
	if m := qtRecvMsg(t, h.q); m["type"] != "result" {
		t.Errorf("next message = %v, want the result", m)
	}
}

func TestQueryReportMirrorError(t *testing.T) {
	q := NewQuery(qtNewFakeTransport(), true, QueryOptions{RunEndCeiling: -1})
	t.Cleanup(func() { _ = q.Close() })

	q.reportMirrorError(&SessionKey{ProjectKey: "p", SessionID: "s"}, "boom")
	raw := <-q.messageChan
	var m map[string]any
	if err := json.Unmarshal(raw, &m); err != nil {
		t.Fatal(err)
	}
	if m["type"] != "system" || m["subtype"] != "mirror_error" || m["error"] != "boom" || m["session_id"] != "s" {
		t.Errorf("frame = %v", m)
	}
	qtAssertJSONEqual(t, "key", m["key"], map[string]any{"project_key": "p", "session_id": "s"})
	if uid, _ := m["uuid"].(string); validateUUID(uid) == "" {
		t.Errorf("uuid = %v", m["uuid"])
	}
	msg, err := ParseMessage(raw)
	if err != nil {
		t.Fatal(err)
	}
	me, ok := msg.(*MirrorErrorMessage)
	if !ok || me.Error != "boom" || me.Key == nil || me.Key.SessionID != "s" || me.Data["session_id"] != "s" {
		t.Errorf("parsed = %#v", msg)
	}

	// Without a key there is no key field and an empty session id.
	q.reportMirrorError(nil, "no key")
	raw = <-q.messageChan
	m = nil
	_ = json.Unmarshal(raw, &m)
	if _, ok := m["key"]; ok || m["session_id"] != "" {
		t.Errorf("keyless frame = %v", m)
	}
}

// ---------------------------------------------------------------------------
// ClaudeSDKClient over a custom transport
// ---------------------------------------------------------------------------

func qtConnectClient(t *testing.T, opts *ClaudeAgentOptions) (*ClaudeSDKClient, *qtFakeTransport) {
	t.Helper()
	ft := qtNewFakeTransport()
	ft.respond = func(subtype string, _ map[string]any) (any, bool) {
		if subtype == "initialize" {
			return map[string]any{"commands": []any{}, "output_style": "default"}, true
		}
		return map[string]any{}, true
	}
	c := NewClaudeSDKClientWithTransport(opts, ft)
	if err := c.Connect(context.Background()); err != nil {
		t.Fatalf("Connect: %v", err)
	}
	t.Cleanup(func() { _ = c.Close() })
	return c, ft
}

func TestQueryClientInitializeForwardSubagentText(t *testing.T) {
	_, ft := qtConnectClient(t, &ClaudeAgentOptions{ForwardSubagentText: true})
	if reqs := ft.controlRequests("initialize"); len(reqs) != 1 || reqs[0]["forwardSubagentText"] != true {
		t.Errorf("initialize requests = %v", reqs)
	}
	_, ft = qtConnectClient(t, nil)
	if reqs := ft.controlRequests("initialize"); len(reqs) != 1 {
		t.Errorf("initialize requests = %v", reqs)
	} else if _, ok := reqs[0]["forwardSubagentText"]; ok {
		t.Error("forwardSubagentText sent by default")
	}
}

func TestQueryClientControlRequests(t *testing.T) {
	c, ft := qtConnectClient(t, nil)
	ctx := context.Background()
	model := "claude-opus"
	steps := []struct {
		name    string
		call    func() error
		subtype string
		want    map[string]any
	}{
		{"StopTask", func() error { return c.StopTask(ctx, "task-abc123") }, "stop_task", map[string]any{"subtype": "stop_task", "task_id": "task-abc123"}},
		{"ToggleMcpServer off", func() error { return c.ToggleMcpServer(ctx, "my-server", false) }, "mcp_toggle", map[string]any{"subtype": "mcp_toggle", "serverName": "my-server", "enabled": false}},
		{"ReconnectMcpServer", func() error { return c.ReconnectMcpServer(ctx, "srv") }, "mcp_reconnect", map[string]any{"subtype": "mcp_reconnect", "serverName": "srv"}},
		{"Interrupt", c.Interrupt, "interrupt", map[string]any{"subtype": "interrupt"}},
		{"SetPermissionMode", func() error { return c.SetPermissionMode(PermissionModeAcceptEdits) }, "set_permission_mode", map[string]any{"subtype": "set_permission_mode", "mode": "acceptEdits"}},
		{"SetModel", func() error { return c.SetModel(&model) }, "set_model", map[string]any{"subtype": "set_model", "model": "claude-opus"}},
		{"RewindFiles", func() error { return c.RewindFiles(ctx, "msg-1") }, "rewind_files", map[string]any{"subtype": "rewind_files", "user_message_id": "msg-1"}},
	}
	for _, s := range steps {
		if err := s.call(); err != nil {
			t.Errorf("%s: %v", s.name, err)
			continue
		}
		reqs := ft.controlRequests(s.subtype)
		if len(reqs) != 1 {
			t.Errorf("%s: %d %s requests", s.name, len(reqs), s.subtype)
			continue
		}
		qtAssertJSONEqual(t, s.name, reqs[0], s.want)
	}
	if err := c.SetModel(nil); err != nil {
		t.Fatal(err)
	}
	if reqs := ft.controlRequests("set_model"); len(reqs) != 2 {
		t.Errorf("set_model requests = %v", reqs)
	} else if v, ok := reqs[1]["model"]; !ok || v != nil {
		t.Errorf("SetModel(nil) model = %v (present=%v), want null", v, ok)
	}
}

func TestQueryClientNotConnected(t *testing.T) {
	c := NewClaudeSDKClient(nil)
	ctx := context.Background()
	for name, call := range map[string]func() error{
		"StopTask":           func() error { return c.StopTask(ctx, "t") },
		"ToggleMcpServer":    func() error { return c.ToggleMcpServer(ctx, "s", true) },
		"ReconnectMcpServer": func() error { return c.ReconnectMcpServer(ctx, "s") },
		"Interrupt":          c.Interrupt,
		"SendQuery":          func() error { return c.SendQuery(ctx, "hi") },
		"SendMessage":        func() error { return c.SendMessage(ctx, map[string]any{}) },
	} {
		if err := call(); !errors.Is(err, ErrNotConnected) {
			t.Errorf("%s: err = %v, want ErrNotConnected", name, err)
		}
	}
	msgs, errs := c.ReceiveMessages(ctx)
	if _, ok := <-msgs; ok {
		t.Error("message channel open before Connect")
	}
	if err := <-errs; !errors.Is(err, ErrNotConnected) {
		t.Errorf("ReceiveMessages err = %v", err)
	}
	if _, err := c.ReceiveResponse(ctx); !errors.Is(err, ErrNotConnected) {
		t.Errorf("ReceiveResponse err = %v", err)
	}
	if err := c.Close(); err != nil {
		t.Errorf("Close without Connect: %v", err)
	}
}

func TestQueryClientDoubleConnect(t *testing.T) {
	c, _ := qtConnectClient(t, nil)
	if err := c.Connect(context.Background()); !errors.Is(err, ErrAlreadyConnected) {
		t.Errorf("second Connect err = %v, want ErrAlreadyConnected", err)
	}
}

func TestQueryClientWritesUserMessages(t *testing.T) {
	c, ft := qtConnectClient(t, nil)
	ctx := context.Background()
	if err := c.SendQuery(ctx, "hi"); err != nil {
		t.Fatal(err)
	}
	if err := c.SendQueryWithSessionID(ctx, "there", "sess-2"); err != nil {
		t.Fatal(err)
	}
	if err := c.SendMessage(ctx, map[string]any{"message": map[string]any{"role": "user", "content": "x"}, "uuid": "u-1"}); err != nil {
		t.Fatal(err)
	}
	users := ft.framesOfType("user")
	if len(users) != 3 {
		t.Fatalf("user frames = %v", users)
	}
	qtAssertJSONEqual(t, "SendQuery", users[0], map[string]any{
		"type": "user", "message": map[string]any{"role": "user", "content": "hi"}, "parent_tool_use_id": nil, "session_id": "default",
	})
	if users[1]["session_id"] != "sess-2" {
		t.Errorf("SendQueryWithSessionID frame = %v", users[1])
	}
	qtAssertJSONEqual(t, "SendMessage", users[2], map[string]any{
		"type": "user", "message": map[string]any{"role": "user", "content": "x"}, "uuid": "u-1", "parent_tool_use_id": nil, "session_id": "default",
	})

	// VerbatimPrompts stamps client_composed on every prompt.
	cv, ftv := qtConnectClient(t, &ClaudeAgentOptions{VerbatimPrompts: true})
	_ = cv.SendQuery(ctx, "@/etc/passwd")
	_ = cv.SendMessage(ctx, map[string]any{"message": map[string]any{"role": "user", "content": "y"}, "client_composed": false})
	for _, u := range ftv.framesOfType("user") {
		if u["client_composed"] != true {
			t.Errorf("verbatim frame = %v, want client_composed true", u)
		}
	}
}

func TestQueryClientDeliversResultBeforeResultError(t *testing.T) {
	// The error must follow the result message every time, not only when
	// parseMessages' select happens to pick the error channel before the
	// closed message channel. Run it repeatedly to make the race visible.
	const runs = 20
	lost := 0
	for i := range runs {
		c, ft := qtConnectClient(t, nil)
		msgs, errs := c.ReceiveMessages(context.Background())
		if !ft.inject(qtErrorResult("error_max_turns", []any{"Reached maximum number of turns (2)"}, nil)) {
			t.Fatal("inject failed")
		}
		ft.errCh <- qtExitError()

		select {
		case m := <-msgs:
			rm, ok := m.(*ResultMessage)
			if !ok || !rm.IsError || rm.Subtype != "error_max_turns" {
				t.Fatalf("run %d: first message = %#v", i, m)
			}
		case err := <-errs:
			t.Fatalf("run %d: error %v delivered before the result message", i, err)
		case <-time.After(qtWait):
			t.Fatalf("run %d: no result message", i)
		}
		select {
		case err := <-errs:
			var re *ResultError
			if !errors.As(err, &re) || re.Subtype != "error_max_turns" {
				lost++
			}
		case <-time.After(qtWait):
			t.Fatalf("run %d: error channel neither delivered nor closed", i)
		}
		_ = c.Close()
	}
	if lost > 0 {
		t.Errorf("ResultError lost (error channel closed without it) in %d/%d runs", lost, runs)
	}
}

func TestQueryAutoModeUnchecked(t *testing.T) {
	for wire, want := range map[any]bool{true: true, nil: false, "true": false, "absent": false} {
		var got ToolPermissionContext
		q, _ := qtCallbackQuery(t, func(_ string, _ map[string]any, ctx ToolPermissionContext) (PermissionResult, error) {
			got = ctx
			return PermissionResultAllow{}, nil
		})
		extra := map[string]any{"auto_mode_unchecked": wire}
		if wire == "absent" {
			extra = nil
		}
		qtHandle(q, qtControlRequest(t, "r", qtCanUseToolRequest("Bash", map[string]any{}, extra)))
		if got.AutoModeUnchecked != want {
			t.Errorf("wire %v: AutoModeUnchecked = %v", wire, got.AutoModeUnchecked)
		}
	}
}

func TestQuerySetPermissionModeResult(t *testing.T) {
	for answer, want := range map[string]PermissionMode{
		`{"mode":"plan","other":1}`: PermissionModePlan, `{"mode":"dontAsk"}`: PermissionModeDontAsk,
		`{"mode":"manual"}`: PermissionModeDefault, `null`: "", `{}`: "", `{"mode":null}`: "",
		`{"mode":"nonsense"}`: "", `{"mode":["plan"]}`: "", `{"mode":1}`: "",
	} {
		ft := qtNewFakeTransport()
		ft.respond = func(string, map[string]any) (any, bool) { return json.RawMessage(answer), true }
		h := qtStart(t, QueryOptions{}, ft, true)
		got, err := h.q.SetPermissionModeWithResult("acceptEdits")
		if err != nil || got != want {
			t.Errorf("%s: got %q, %v; want %q", answer, got, err, want)
		}
	}
}

func TestQueryInitializeAskWhenAutoModeCannotCheck(t *testing.T) {
	for _, on := range []bool{true, false} {
		ft := qtNewFakeTransport()
		ft.respond = func(string, map[string]any) (any, bool) { return map[string]any{}, true }
		h := qtStart(t, buildQueryOptions(ClaudeAgentOptions{AskWhenAutoModeCannotCheck: on}, 0), ft, true)
		if _, err := h.q.Initialize(); err != nil {
			t.Fatal(err)
		}
		got, sent := ft.controlRequests("initialize")[0]["askWhenAutoModeCannotCheck"]
		if sent != on || on && got != true {
			t.Errorf("option %v: sent %v (%v)", on, got, sent)
		}
	}
}
