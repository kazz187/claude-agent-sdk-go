package claudeagent

// Tests for the message parser, result errors and permission update wire
// format ported from the Python SDK (tests/test_message_parser.py,
// tests/test_errors.py, tests/test_types.py).

import (
	"encoding/json"
	"errors"
	"fmt"
	"reflect"
	"strings"
	"testing"
)

// tsyncParse parses a JSON literal with ParseMessage and fails on error.
func tsyncParse(t *testing.T, raw string) Message {
	t.Helper()
	msg, err := ParseMessage(json.RawMessage(raw))
	if err != nil {
		t.Fatalf("ParseMessage(%s) returned error: %v", raw, err)
	}
	if msg == nil {
		t.Fatalf("ParseMessage(%s) returned nil message", raw)
	}
	return msg
}

// tsyncParseErr parses a JSON literal and requires a *MessageParseError.
func tsyncParseErr(t *testing.T, raw string) *MessageParseError {
	t.Helper()
	msg, err := ParseMessage(json.RawMessage(raw))
	if err == nil {
		t.Fatalf("ParseMessage(%s) = %#v, want *MessageParseError", raw, msg)
	}
	var pe *MessageParseError
	if !errors.As(err, &pe) {
		t.Fatalf("ParseMessage(%s) error = %T (%v), want *MessageParseError", raw, err, err)
	}
	return pe
}

// tsyncJSONMap decodes a JSON object literal into a map.
func tsyncJSONMap(t *testing.T, raw string) map[string]any {
	t.Helper()
	var m map[string]any
	if err := json.Unmarshal([]byte(raw), &m); err != nil {
		t.Fatalf("invalid test JSON %s: %v", raw, err)
	}
	return m
}

// ---------------------------------------------------------------------------
// Hook events
// ---------------------------------------------------------------------------

func TestParseHookEventMessage(t *testing.T) {
	raw := `{"type":"system","subtype":"hook_started","hook_event":"PreToolUse","hook_name":"PreToolUse",` +
		`"session_id":"sess-123","uuid":"uuid-456","tool_name":"Bash","tool_input":{"command":"ls"}}`
	msg := tsyncParse(t, raw)
	hook, ok := msg.(*HookEventMessage)
	if !ok {
		t.Fatalf("got %T, want *HookEventMessage", msg)
	}
	if hook.Subtype != "hook_started" || hook.HookEventName != "PreToolUse" ||
		hook.SessionID != "sess-123" || hook.UUID != "uuid-456" {
		t.Errorf("unexpected hook message: %+v", hook)
	}
	if !reflect.DeepEqual(hook.Data, tsyncJSONMap(t, raw)) {
		t.Errorf("Data = %v, want the full frame", hook.Data)
	}
	base, ok := AsSystemMessage(msg)
	if !ok || base.Subtype != "hook_started" {
		t.Errorf("AsSystemMessage = %v, %v", base, ok)
	}
}

func TestParseHookEventMessage_Response(t *testing.T) {
	raw := `{"type":"system","subtype":"hook_response","hook_event":"PostToolUse","hook_name":"PostToolUse",` +
		`"session_id":"sess-123","uuid":"uuid-789","output":"","exit_code":0,"outcome":"success"}`
	hook, ok := tsyncParse(t, raw).(*HookEventMessage)
	if !ok {
		t.Fatal("not a *HookEventMessage")
	}
	if hook.Subtype != "hook_response" || hook.HookEventName != "PostToolUse" || hook.UUID != "uuid-789" {
		t.Errorf("unexpected hook message: %+v", hook)
	}
	if hook.Data["output"] != "" || hook.Data["exit_code"] != float64(0) || hook.Data["outcome"] != "success" {
		t.Errorf("Data lost response keys: %v", hook.Data)
	}
}

func TestParseHookEventMessage_NameFallbacks(t *testing.T) {
	tests := []struct {
		name   string
		fields string
		want   string
	}{
		{"hook_event wins", `"hook_event":"A","hook_name":"B","hook_event_name":"C"`, "A"},
		{"hook_name only", `"hook_name":"Stop"`, "Stop"},
		{"hook_event_name only", `"hook_event_name":"SessionStart"`, "SessionStart"},
		{"empty hook_event falls through", `"hook_event":"","hook_name":"B"`, "B"},
		{"empty hook_name falls through", `"hook_event":"","hook_name":"","hook_event_name":"C"`, "C"},
		{"non-string ignored", `"hook_event":5,"hook_name":"B"`, "B"},
		{"none", `"foo":"bar"`, ""},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			raw := `{"type":"system","subtype":"hook_started",` + tt.fields + `}`
			hook, ok := tsyncParse(t, raw).(*HookEventMessage)
			if !ok {
				t.Fatal("not a *HookEventMessage")
			}
			if hook.HookEventName != tt.want {
				t.Errorf("HookEventName = %q, want %q", hook.HookEventName, tt.want)
			}
			if hook.SessionID != "" || hook.UUID != "" {
				t.Errorf("minimal frame should leave SessionID/UUID empty: %+v", hook)
			}
		})
	}
}

// ---------------------------------------------------------------------------
// task_updated
// ---------------------------------------------------------------------------

func TestParseTaskUpdatedMessage(t *testing.T) {
	tests := []struct {
		name         string
		extra        string
		wantPatch    map[string]any
		wantStatus   TaskUpdatedStatus
		wantTerminal bool
	}{
		{
			name:         "terminal with ids",
			extra:        `,"patch":{"status":"completed","end_time":1780405729183},"uuid":"uuid-4","session_id":"session-1"`,
			wantPatch:    map[string]any{"status": "completed", "end_time": float64(1780405729183)},
			wantStatus:   TaskUpdatedCompleted,
			wantTerminal: true,
		},
		{"pending", `,"patch":{"status":"pending"}`, map[string]any{"status": "pending"}, TaskUpdatedPending, false},
		{"running", `,"patch":{"status":"running"}`, map[string]any{"status": "running"}, TaskUpdatedRunning, false},
		{"paused", `,"patch":{"status":"paused"}`, map[string]any{"status": "paused"}, TaskUpdatedPaused, false},
		{"failed", `,"patch":{"status":"failed"}`, map[string]any{"status": "failed"}, TaskUpdatedFailed, true},
		{"killed", `,"patch":{"status":"killed","end_time":1}`, map[string]any{"status": "killed", "end_time": float64(1)}, TaskUpdatedKilled, true},
		{"no patch", ``, map[string]any{}, "", false},
		{"patch without status", `,"patch":{"end_time":1780405729183}`, map[string]any{"end_time": float64(1780405729183)}, "", false},
		{"string patch", `,"patch":"completed"`, map[string]any{}, "", false},
		{"list patch", `,"patch":["completed"]`, map[string]any{}, "", false},
		{"number patch", `,"patch":42`, map[string]any{}, "", false},
		{"null patch", `,"patch":null`, map[string]any{}, "", false},
		{"non-string status", `,"patch":{"status":7}`, map[string]any{"status": float64(7)}, "", false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			raw := `{"type":"system","subtype":"task_updated","task_id":"task-abc"` + tt.extra + `}`
			msg := tsyncParse(t, raw)
			tu, ok := msg.(*TaskUpdatedMessage)
			if !ok {
				t.Fatalf("got %T, want *TaskUpdatedMessage", msg)
			}
			if tu.TaskID != "task-abc" {
				t.Errorf("TaskID = %q", tu.TaskID)
			}
			if tu.Patch == nil || !reflect.DeepEqual(tu.Patch, tt.wantPatch) {
				t.Errorf("Patch = %#v, want %#v", tu.Patch, tt.wantPatch)
			}
			if tu.Status != tt.wantStatus {
				t.Errorf("Status = %q, want %q", tu.Status, tt.wantStatus)
			}
			if got := IsTerminalTaskStatus(string(tu.Status)); got != tt.wantTerminal {
				t.Errorf("IsTerminalTaskStatus(%q) = %v, want %v", tu.Status, got, tt.wantTerminal)
			}
			if tu.Subtype != "task_updated" || !reflect.DeepEqual(tu.Data, tsyncJSONMap(t, raw)) {
				t.Errorf("base SystemMessage not populated: %q %v", tu.Subtype, tu.Data)
			}
			if base, ok := AsSystemMessage(msg); !ok || base.Subtype != "task_updated" {
				t.Errorf("AsSystemMessage = %v, %v", base, ok)
			}
		})
	}

	t.Run("ids", func(t *testing.T) {
		tu := tsyncParse(t, `{"type":"system","subtype":"task_updated","task_id":"t","patch":{},"uuid":"u","session_id":"s"}`).(*TaskUpdatedMessage)
		if tu.UUID != "u" || tu.SessionID != "s" {
			t.Errorf("UUID/SessionID = %q/%q", tu.UUID, tu.SessionID)
		}
		bare := tsyncParse(t, `{"type":"system","subtype":"task_updated","patch":{"status":"completed"}}`).(*TaskUpdatedMessage)
		if bare.UUID != "" || bare.SessionID != "" || bare.TaskID != "" {
			t.Errorf("minimal frame: %+v", bare)
		}
	})
}

func TestParseIsTerminalTaskStatus(t *testing.T) {
	for status, want := range map[string]bool{
		"completed": true, "failed": true, "stopped": true, "killed": true,
		"pending": false, "running": false, "paused": false, "": false, "COMPLETED": false,
	} {
		if got := IsTerminalTaskStatus(status); got != want {
			t.Errorf("IsTerminalTaskStatus(%q) = %v, want %v", status, got, want)
		}
	}
}

// ---------------------------------------------------------------------------
// Other system messages
// ---------------------------------------------------------------------------

func TestParseMirrorErrorMessage(t *testing.T) {
	t.Run("with key", func(t *testing.T) {
		msg := tsyncParse(t, `{"type":"system","subtype":"mirror_error","error":"append failed",`+
			`"key":{"project_key":"proj","session_id":"sess","subpath":"subagents/a"}}`)
		me, ok := msg.(*MirrorErrorMessage)
		if !ok {
			t.Fatalf("got %T, want *MirrorErrorMessage", msg)
		}
		if me.Error != "append failed" {
			t.Errorf("Error = %q", me.Error)
		}
		want := &SessionKey{ProjectKey: "proj", SessionID: "sess", Subpath: "subagents/a"}
		if !reflect.DeepEqual(me.Key, want) {
			t.Errorf("Key = %+v, want %+v", me.Key, want)
		}
		if base, ok := AsSystemMessage(msg); !ok || base.Subtype != "mirror_error" {
			t.Errorf("AsSystemMessage = %v, %v", base, ok)
		}
	})
	t.Run("minimal", func(t *testing.T) {
		me, ok := tsyncParse(t, `{"type":"system","subtype":"mirror_error"}`).(*MirrorErrorMessage)
		if !ok {
			t.Fatal("not a *MirrorErrorMessage")
		}
		if me.Error != "" || me.Key != nil {
			t.Errorf("minimal mirror_error = %+v", me)
		}
	})
	t.Run("non-object key", func(t *testing.T) {
		me := tsyncParse(t, `{"type":"system","subtype":"mirror_error","error":"x","key":"oops"}`).(*MirrorErrorMessage)
		if me.Key != nil {
			t.Errorf("Key = %+v, want nil", me.Key)
		}
	})
}

func TestParseUnknownSystemSubtype(t *testing.T) {
	raw := `{"type":"system","subtype":"some_future_subtype","foo":"bar"}`
	msg := tsyncParse(t, raw)
	sm, ok := msg.(*SystemMessage)
	if !ok {
		t.Fatalf("got %T, want exactly *SystemMessage", msg)
	}
	if sm.Subtype != "some_future_subtype" || !reflect.DeepEqual(sm.Data, tsyncJSONMap(t, raw)) {
		t.Errorf("unexpected SystemMessage %+v", sm)
	}
	if base, ok := AsSystemMessage(msg); !ok || base != sm {
		t.Errorf("AsSystemMessage(*SystemMessage) should return itself")
	}
}

func TestParseAsSystemMessage(t *testing.T) {
	frames := map[string]string{
		"task_started":      `{"type":"system","subtype":"task_started","task_id":"t1","description":"d","uuid":"u1","session_id":"s1"}`,
		"task_progress":     `{"type":"system","subtype":"task_progress","task_id":"t1","description":"d","usage":{"total_tokens":1,"tool_uses":0,"duration_ms":10},"uuid":"u2","session_id":"s1"}`,
		"task_notification": `{"type":"system","subtype":"task_notification","task_id":"t1","status":"stopped","output_file":"/o","summary":"s","uuid":"u3","session_id":"s1"}`,
		"task_updated":      `{"type":"system","subtype":"task_updated","task_id":"t1","patch":{"status":"failed"}}`,
		"hook_started":      `{"type":"system","subtype":"hook_started","hook_event":"PreToolUse"}`,
		"mirror_error":      `{"type":"system","subtype":"mirror_error","error":"e"}`,
		"init":              `{"type":"system","subtype":"init"}`,
	}
	for subtype, raw := range frames {
		t.Run(subtype, func(t *testing.T) {
			base, ok := AsSystemMessage(tsyncParse(t, raw))
			if !ok {
				t.Fatal("AsSystemMessage returned false")
			}
			if base.Subtype != subtype || !reflect.DeepEqual(base.Data, tsyncJSONMap(t, raw)) {
				t.Errorf("base = %+v", base)
			}
		})
	}
	for _, m := range []Message{
		&AssistantMessage{}, &UserMessage{}, &ResultMessage{}, &StreamEvent{}, &ConversationResetMessage{}, nil,
	} {
		if s, ok := AsSystemMessage(m); ok || s != nil {
			t.Errorf("AsSystemMessage(%T) = %v, %v; want nil, false", m, s, ok)
		}
	}
}

func TestParseSystemInitData(t *testing.T) {
	raw := `{"type":"system","subtype":"init","uuid":"u1","session_id":"s1","apiKeySource":"none",` +
		`"claude_code_version":"2.1.284","cwd":"/repo","tools":["Bash"],` +
		`"mcp_servers":[{"name":"docs","status":"connected","source":"sdk"}],"model":"claude-sonnet-5",` +
		`"permissionMode":"default","slash_commands":["compact"],"output_style":"default","skills":[],"plugins":[],` +
		`"fast_mode_state":"off","capabilities":["interrupt_receipt_v1"]}`
	msg := tsyncParse(t, raw)
	sm, ok := msg.(*SystemMessage)
	if !ok {
		t.Fatalf("init should parse to a plain *SystemMessage, got %T", msg)
	}
	if !reflect.DeepEqual(sm.Data, tsyncJSONMap(t, raw)) {
		t.Errorf("Data = %v", sm.Data)
	}
	init, err := sm.InitData()
	if err != nil {
		t.Fatalf("InitData: %v", err)
	}
	if init.UUID != "u1" || init.SessionID != "s1" || init.APIKeySource != "none" ||
		init.ClaudeCodeVersion != "2.1.284" || init.Cwd != "/repo" || init.Model != "claude-sonnet-5" ||
		init.PermissionMode != PermissionModeDefault || init.OutputStyle != "default" || init.FastModeState != "off" {
		t.Errorf("unexpected init data: %+v", init)
	}
	if len(init.McpServers) != 1 || init.McpServers[0] != (SystemInitMcpServer{Name: "docs", Status: "connected", Source: "sdk"}) {
		t.Errorf("McpServers = %+v", init.McpServers)
	}
	if !reflect.DeepEqual(init.Tools, []string{"Bash"}) || !reflect.DeepEqual(init.Capabilities, []string{"interrupt_receipt_v1"}) {
		t.Errorf("Tools/Capabilities = %v / %v", init.Tools, init.Capabilities)
	}

	// Optional keys absent.
	minimal, err := tsyncParse(t, `{"type":"system","subtype":"init","session_id":"s"}`).(*SystemMessage).InitData()
	if err != nil {
		t.Fatalf("InitData(minimal): %v", err)
	}
	if minimal.SessionID != "s" || minimal.Capabilities != nil || minimal.McpServers != nil {
		t.Errorf("minimal init = %+v", minimal)
	}

	// Not an init message.
	other := tsyncParse(t, `{"type":"system","subtype":"compact_boundary"}`).(*SystemMessage)
	if _, err := other.InitData(); err == nil {
		t.Error("InitData on a non-init message should fail")
	}
	// Payload that cannot decode as SystemInitData.
	bad := &SystemMessage{Subtype: "init", Data: map[string]any{"tools": "not-a-list"}}
	if _, err := bad.InitData(); err == nil {
		t.Error("InitData with a mistyped payload should fail")
	}
}

func TestParseConversationReset(t *testing.T) {
	msg := tsyncParse(t, `{"type":"conversation_reset","new_conversation_id":"d2f4a573-ca99-42a2-bb7a-905b40c908e8",`+
		`"uuid":"msg-1","session_id":"66694129-ce74-4ee1-9b0f-994155ac97ba"}`)
	cr, ok := msg.(*ConversationResetMessage)
	if !ok {
		t.Fatalf("got %T, want *ConversationResetMessage", msg)
	}
	want := ConversationResetMessage{
		NewConversationID: "d2f4a573-ca99-42a2-bb7a-905b40c908e8",
		UUID:              "msg-1",
		SessionID:         "66694129-ce74-4ee1-9b0f-994155ac97ba",
	}
	if *cr != want {
		t.Errorf("got %+v, want %+v", *cr, want)
	}

	pe := tsyncParseErr(t, `{"type":"conversation_reset","uuid":"u","session_id":"s"}`)
	if !strings.Contains(pe.Error(), "new_conversation_id") {
		t.Errorf("error %q should name new_conversation_id", pe.Error())
	}
}

// ---------------------------------------------------------------------------
// Content blocks
// ---------------------------------------------------------------------------

func TestParseServerToolBlocks(t *testing.T) {
	msg := tsyncParse(t, `{"type":"assistant","message":{"model":"claude-sonnet-4-5","content":[`+
		`{"type":"server_tool_use","id":"srvtoolu_01ABC","name":"advisor","input":{}},`+
		`{"type":"advisor_tool_result","tool_use_id":"srvtoolu_01ABC","content":{"type":"advisor_result","text":"Consider edge cases around empty input."}},`+
		`{"type":"advisor_tool_result","tool_use_id":"srvtoolu_02","content":{"type":"advisor_redacted_result","encrypted_content":"EuYDCioIDhgC..."}},`+
		`{"type":"server_tool_use","id":"srvtoolu_03","name":"web_search","input":{"query":"go"}}`+
		`]}}`)
	am, ok := msg.(*AssistantMessage)
	if !ok {
		t.Fatalf("got %T", msg)
	}
	if len(am.Content) != 4 {
		t.Fatalf("got %d blocks, want 4: %#v", len(am.Content), am.Content)
	}
	use, ok := am.Content[0].(ServerToolUseBlock)
	if !ok || use.ID != "srvtoolu_01ABC" || use.Name != ServerToolAdvisor || use.Input == nil || len(use.Input) != 0 {
		t.Errorf("block 0 = %#v", am.Content[0])
	}
	res, ok := am.Content[1].(ServerToolResultBlock)
	if !ok || res.ToolUseID != "srvtoolu_01ABC" ||
		!reflect.DeepEqual(res.Content, map[string]any{"type": "advisor_result", "text": "Consider edge cases around empty input."}) {
		t.Errorf("block 1 = %#v", am.Content[1])
	}
	redacted, ok := am.Content[2].(ServerToolResultBlock)
	if !ok || redacted.Content["type"] != "advisor_redacted_result" || redacted.Content["encrypted_content"] != "EuYDCioIDhgC..." {
		t.Errorf("block 2 = %#v", am.Content[2])
	}
	ws, ok := am.Content[3].(ServerToolUseBlock)
	if !ok || ws.Name != ServerToolWebSearch || ws.Input["query"] != "go" {
		t.Errorf("block 3 = %#v", am.Content[3])
	}
}

func TestParseNonListAssistantContent(t *testing.T) {
	// Python: test_parse_assistant_string_content_raises — anything but a list
	// is a MessageParseError.
	for name, content := range map[string]string{
		"string": `"hi"`,
		"object": `{"type":"text","text":"hi"}`,
		"number": `42`,
		"null":   `null`,
	} {
		t.Run(name, func(t *testing.T) {
			tsyncParseErr(t, `{"type":"assistant","message":{"model":"m","content":`+content+`}}`)
		})
	}
}

func TestParseNonObjectContentBlock(t *testing.T) {
	// Python: test_non_dict_content_block_raises_documented_error.
	for _, role := range []string{"assistant", "user"} {
		for name, block := range map[string]string{"string": `"oops"`, "number": `42`, "list": `["x"]`} {
			t.Run(role+"/"+name, func(t *testing.T) {
				tsyncParseErr(t, `{"type":"`+role+`","message":{"model":"m","content":[`+block+`]}}`)
			})
		}
	}
}

func TestParseMissingRequiredFields(t *testing.T) {
	for name, raw := range map[string]string{
		"user without message":         `{"type":"user"}`,
		"assistant without message":    `{"type":"assistant"}`,
		"assistant without content":    `{"type":"assistant","message":{"model":"m"}}`,
		"system without subtype":       `{"type":"system"}`,
		"result without subtype":       `{"type":"result","session_id":"s"}`,
		"result without session_id":    `{"type":"result","subtype":"success"}`,
		"stream_event without uuid":    `{"type":"stream_event","session_id":"s","event":{}}`,
		"stream_event without event":   `{"type":"stream_event","uuid":"u","session_id":"s"}`,
		"not an object":                `"not a dict"`,
		"missing type":                 `{"message":{"content":[]}}`,
		"conversation_reset no new id": `{"type":"conversation_reset"}`,
	} {
		t.Run(name, func(t *testing.T) {
			pe := tsyncParseErr(t, raw)
			if pe.RawData == nil {
				t.Error("MessageParseError should carry the raw data")
			}
		})
	}
}

// ---------------------------------------------------------------------------
// Assistant / stream_event / result fields
// ---------------------------------------------------------------------------

func TestParseAssistantMessageAllFields(t *testing.T) {
	msg := tsyncParse(t, `{"type":"assistant","message":{"content":[{"type":"text","text":"Hello"}],`+
		`"model":"claude-sonnet-4-5-20250929","id":"msg_01HRq7YZE3apPqSHydvG77Ve","stop_reason":"end_turn",`+
		`"usage":{"input_tokens":100,"output_tokens":50,"cache_read_input_tokens":2000,"cache_creation_input_tokens":500}},`+
		`"session_id":"fdf2d90a-fd9e-4736-ae35-806edd13643f","uuid":"0dbd2453-1209-4fe9-bd51-4102f64e33df",`+
		`"parent_tool_use_id":"toolu_parent","error":"rate_limit"}`)
	am := msg.(*AssistantMessage)
	if am.MessageID != "msg_01HRq7YZE3apPqSHydvG77Ve" || am.StopReason != "end_turn" ||
		am.SessionID != "fdf2d90a-fd9e-4736-ae35-806edd13643f" || am.UUID != "0dbd2453-1209-4fe9-bd51-4102f64e33df" ||
		am.Model != "claude-sonnet-4-5-20250929" || am.ParentToolUseID != "toolu_parent" ||
		am.Error != AssistantMessageErrorRateLimit {
		t.Errorf("unexpected assistant message: %+v", am)
	}
	wantUsage := map[string]any{
		"input_tokens": float64(100), "output_tokens": float64(50),
		"cache_read_input_tokens": float64(2000), "cache_creation_input_tokens": float64(500),
	}
	if !reflect.DeepEqual(am.Usage, wantUsage) {
		t.Errorf("Usage = %v, want %v", am.Usage, wantUsage)
	}

	bare := tsyncParse(t, `{"type":"assistant","message":{"content":[{"type":"text","text":"hi"}],"model":"claude-opus-4-5"}}`).(*AssistantMessage)
	if bare.Usage != nil || bare.MessageID != "" || bare.StopReason != "" || bare.SessionID != "" ||
		bare.UUID != "" || bare.UserMessageUUID != "" || bare.UserMessageUUIDs != nil || bare.Error != "" {
		t.Errorf("optional fields should be empty when absent: %+v", bare)
	}
}

func TestParseUserMessageUUIDs(t *testing.T) {
	frames := map[string]string{
		"assistant":              `{"type":"assistant","message":{"content":[],"model":"claude-opus-4-6"}`,
		"stream_event":           `{"type":"stream_event","uuid":"event-1","session_id":"session_123","event":{"type":"message_start"}`,
		"result-success":         `{"type":"result","subtype":"success","duration_ms":1000,"duration_api_ms":500,"is_error":false,"num_turns":2,"session_id":"session_123"`,
		"result-error_execution": `{"type":"result","subtype":"error_during_execution","duration_ms":1000,"duration_api_ms":500,"is_error":true,"num_turns":2,"session_id":"session_123"`,
	}
	variants := []struct {
		name  string
		extra string
		uuid  string
		uuids []string
	}{
		{"absent", ``, "", nil},
		{"single-only", `,"user_message_uuid":"user-1"`, "user-1", nil},
		{"merged", `,"user_message_uuid":"user-2","user_message_uuids":["user-1","user-2"]`, "user-2", []string{"user-1", "user-2"}},
	}
	for frameName, frame := range frames {
		for _, v := range variants {
			t.Run(frameName+"/"+v.name, func(t *testing.T) {
				msg := tsyncParse(t, frame+v.extra+`}`)
				var uuid string
				var uuids []string
				switch m := msg.(type) {
				case *AssistantMessage:
					uuid, uuids = m.UserMessageUUID, m.UserMessageUUIDs
				case *StreamEvent:
					uuid, uuids = m.UserMessageUUID, m.UserMessageUUIDs
				case *ResultMessage:
					uuid, uuids = m.UserMessageUUID, m.UserMessageUUIDs
				default:
					t.Fatalf("unexpected type %T", msg)
				}
				if uuid != v.uuid || !reflect.DeepEqual(uuids, v.uuids) {
					t.Errorf("got %q %#v, want %q %#v", uuid, uuids, v.uuid, v.uuids)
				}
			})
		}
	}
}

func TestParseEmptyUserMessageUUIDsStayDistinct(t *testing.T) {
	// An empty list stays distinguishable from an absent one.
	rm := tsyncParse(t, `{"type":"result","subtype":"error_during_execution","is_error":true,"session_id":"s","user_message_uuids":[]}`).(*ResultMessage)
	if rm.UserMessageUUID != "" || rm.UserMessageUUIDs == nil || len(rm.UserMessageUUIDs) != 0 {
		t.Errorf("result: uuid=%q uuids=%#v, want empty non-nil slice", rm.UserMessageUUID, rm.UserMessageUUIDs)
	}
	am := tsyncParse(t, `{"type":"assistant","message":{"content":[],"model":"m"},"user_message_uuids":[]}`).(*AssistantMessage)
	if am.UserMessageUUIDs == nil || len(am.UserMessageUUIDs) != 0 {
		t.Errorf("assistant: uuids=%#v, want empty non-nil slice", am.UserMessageUUIDs)
	}
	se := tsyncParse(t, `{"type":"stream_event","uuid":"e","session_id":"s","event":{},"user_message_uuids":[]}`).(*StreamEvent)
	if se.UserMessageUUIDs == nil || len(se.UserMessageUUIDs) != 0 {
		t.Errorf("stream_event: uuids=%#v, want empty non-nil slice", se.UserMessageUUIDs)
	}
}

func TestParseStreamEventFields(t *testing.T) {
	se := tsyncParse(t, `{"type":"stream_event","uuid":"e1","session_id":"s1","event":{"type":"content_block_delta"},`+
		`"parent_tool_use_id":"toolu_1","user_message_uuid":"um"}`).(*StreamEvent)
	if se.UUID != "e1" || se.SessionID != "s1" || se.ParentToolUseID != "toolu_1" || se.UserMessageUUID != "um" ||
		se.Event["type"] != "content_block_delta" {
		t.Errorf("unexpected stream event %+v", se)
	}
}

const tsyncResultBase = `"type":"result","subtype":"success","duration_ms":1000,"duration_api_ms":500,"is_error":false,"num_turns":1,"session_id":"session_123"`

func TestParseResultMessageNewFields(t *testing.T) {
	t.Run("all", func(t *testing.T) {
		rm := tsyncParse(t, `{"type":"result","subtype":"success","duration_ms":3000,"duration_api_ms":2000,"is_error":true,`+
			`"num_turns":1,"session_id":"fdf2d90a","stop_reason":"end_turn","total_cost_usd":0.0106,`+
			`"usage":{"input_tokens":3,"output_tokens":24},"result":"Hello",`+
			`"modelUsage":{"claude-sonnet-4-5-20250929":{"inputTokens":3,"outputTokens":24,"cacheReadInputTokens":20012,`+
			`"cacheCreationInputTokens":7,"webSearchRequests":2,"costUSD":0.0106,"contextWindow":200000,"maxOutputTokens":64000,`+
			`"canonicalModel":"claude-sonnet-4-5","provider":"firstParty","someFutureKey":1}},`+
			`"permission_denials":[],"uuid":"d379c496","api_error_status":529,"terminal_reason":"aborted_tools",`+
			`"deferred_tool_use":{"id":"toolu_01abc","name":"Bash","input":{"command":"rm -rf /tmp/scratch"}}}`).(*ResultMessage)
		mu, ok := rm.ModelUsage["claude-sonnet-4-5-20250929"]
		if !ok {
			t.Fatalf("ModelUsage = %+v", rm.ModelUsage)
		}
		wantMU := ModelUsage{
			InputTokens: 3, OutputTokens: 24, CacheReadInputTokens: 20012, CacheCreationInputTokens: 7,
			WebSearchRequests: 2, CostUSD: 0.0106, ContextWindow: 200000, MaxOutputTokens: 64000,
			CanonicalModel: "claude-sonnet-4-5", Provider: "firstParty",
		}
		if mu != wantMU {
			t.Errorf("ModelUsage entry = %+v, want %+v", mu, wantMU)
		}
		if rm.PermissionDenials == nil || len(rm.PermissionDenials) != 0 {
			t.Errorf("PermissionDenials = %#v, want empty non-nil", rm.PermissionDenials)
		}
		if rm.APIErrorStatus == nil || *rm.APIErrorStatus != 529 {
			t.Errorf("APIErrorStatus = %v", rm.APIErrorStatus)
		}
		if rm.TerminalReason != "aborted_tools" || rm.UUID != "d379c496" || rm.StopReason != "end_turn" || !rm.IsError {
			t.Errorf("unexpected result %+v", rm)
		}
		if rm.TotalCostUSD == nil || *rm.TotalCostUSD != 0.0106 {
			t.Errorf("TotalCostUSD = %v", rm.TotalCostUSD)
		}
		want := &DeferredToolUse{ID: "toolu_01abc", Name: "Bash", Input: map[string]any{"command": "rm -rf /tmp/scratch"}}
		if !reflect.DeepEqual(rm.DeferredToolUse, want) {
			t.Errorf("DeferredToolUse = %+v, want %+v", rm.DeferredToolUse, want)
		}
	})

	t.Run("absent", func(t *testing.T) {
		rm := tsyncParse(t, `{`+tsyncResultBase+`}`).(*ResultMessage)
		if rm.ModelUsage != nil || rm.PermissionDenials != nil || rm.DeferredToolUse != nil || rm.Errors != nil ||
			rm.APIErrorStatus != nil || rm.UUID != "" || rm.TerminalReason != "" || rm.Origin != nil {
			t.Errorf("optional fields should be empty: %+v", rm)
		}
	})

	t.Run("null api_error_status and stop_reason", func(t *testing.T) {
		rm := tsyncParse(t, `{`+tsyncResultBase+`,"api_error_status":null,"stop_reason":null,"errors":null}`).(*ResultMessage)
		if rm.APIErrorStatus != nil || rm.StopReason != "" || rm.Errors != nil {
			t.Errorf("null fields should be empty: %+v", rm)
		}
	})
}

func TestParseResultMessageErrors(t *testing.T) {
	tests := []struct {
		name  string
		field string
		want  []string
	}{
		{"list", `"errors":["Tool execution failed: permission denied","Unable to write to /etc/hosts"]`,
			[]string{"Tool execution failed: permission denied", "Unable to write to /etc/hosts"}},
		{"bare string", `"errors":"boom"`, []string{"boom"}},
		{"non-string entries dropped", `"errors":["a",3,null,{"x":1},"b"]`, []string{"a", "b"}},
		{"empty list", `"errors":[]`, nil},
		{"wrong type", `"errors":42`, nil},
		{"absent", ``, nil},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			sep := ""
			if tt.field != "" {
				sep = ","
			}
			msg, err := ParseMessage(json.RawMessage(`{"type":"result","subtype":"error_during_execution","is_error":true,"session_id":"s"` + sep + tt.field + `}`))
			if err != nil {
				t.Fatalf("ParseMessage: %v", err)
			}
			rm := msg.(*ResultMessage)
			if len(rm.Errors) != len(tt.want) || (len(tt.want) > 0 && !reflect.DeepEqual(rm.Errors, tt.want)) {
				t.Errorf("Errors = %#v, want %#v", rm.Errors, tt.want)
			}
			if rm.Subtype != "error_during_execution" || !rm.IsError {
				t.Errorf("unexpected result %+v", rm)
			}
		})
	}
}

// ---------------------------------------------------------------------------
// Message origin
// ---------------------------------------------------------------------------

func TestParseMessageOriginOnUser(t *testing.T) {
	peer := `{"kind":"peer","from":"peer-addr","name":"other-session","verifiedPeerPid":4242,"someFutureField":true}`
	for name, content := range map[string]string{"string": `"hi"`, "blocks": `[{"type":"text","text":"hi"}]`} {
		t.Run(name, func(t *testing.T) {
			um := tsyncParse(t, `{"type":"user","message":{"content":`+content+`},"origin":`+peer+`}`).(*UserMessage)
			if um.Origin == nil {
				t.Fatal("Origin is nil")
			}
			o := um.Origin
			if o.Kind != MessageOriginPeer || o.From != "peer-addr" || o.Name != "other-session" ||
				o.VerifiedPeerPid == nil || *o.VerifiedPeerPid != 4242 {
				t.Errorf("unexpected origin %+v", o)
			}
			if !reflect.DeepEqual(o.Raw, tsyncJSONMap(t, peer)) {
				t.Errorf("Raw = %v, want the origin object as received", o.Raw)
			}
		})
	}
}

func TestParseMessageOriginAbsentOrMalformed(t *testing.T) {
	for name, extra := range map[string]string{
		"absent":        ``,
		"null":          `,"origin":null`,
		"string":        `,"origin":"human"`,
		"empty object":  `,"origin":{}`,
		"non-str kind":  `,"origin":{"kind":5}`,
		"list":          `,"origin":["human"]`,
		"null kind":     `,"origin":{"kind":null}`,
		"number origin": `,"origin":1`,
	} {
		t.Run(name, func(t *testing.T) {
			um := tsyncParse(t, `{"type":"user","message":{"content":"hi"}`+extra+`}`).(*UserMessage)
			if um.Origin != nil {
				t.Errorf("user Origin = %+v, want nil", um.Origin)
			}
			rm := tsyncParse(t, `{`+tsyncResultBase+extra+`}`).(*ResultMessage)
			if rm.Origin != nil {
				t.Errorf("result Origin = %+v, want nil", rm.Origin)
			}
		})
	}
}

func TestParseMessageOriginOnResult(t *testing.T) {
	tests := []struct {
		origin  string
		kind    string
		subkind string
	}{
		{`{"kind":"human"}`, MessageOriginHuman, ""},
		{`{"kind":"task-notification","subkind":"scheduled-trigger"}`, MessageOriginTaskNotification, TaskNotificationOriginScheduledTrigger},
		{`{"kind":"task-notification","subkind":"peer-send-message"}`, MessageOriginTaskNotification, TaskNotificationOriginPeerSendMessage},
		{`{"kind":"unclassified"}`, MessageOriginUnclassified, ""},
		{`{"kind":"brand-new-kind","extra":[1,2]}`, "brand-new-kind", ""},
	}
	for _, tt := range tests {
		t.Run(tt.origin, func(t *testing.T) {
			rm := tsyncParse(t, `{`+tsyncResultBase+`,"origin":`+tt.origin+`}`).(*ResultMessage)
			if rm.Origin == nil {
				t.Fatal("Origin is nil")
			}
			if rm.Origin.Kind != tt.kind || rm.Origin.Subkind != tt.subkind {
				t.Errorf("Origin = %+v", rm.Origin)
			}
			if !reflect.DeepEqual(rm.Origin.Raw, tsyncJSONMap(t, tt.origin)) {
				t.Errorf("Raw = %v", rm.Origin.Raw)
			}
		})
	}
}

// TestParseMessageOriginMistypedKnownFieldIsKept: Python (and parseOrigin's
// own doc comment) treat any object with a string "kind" as a valid origin
// and pass it through. A known field with an unexpected JSON type must not
// make the whole origin disappear.
func TestParseMessageOriginMistypedKnownFieldIsKept(t *testing.T) {
	for name, origin := range map[string]string{
		"string pid":    `{"kind":"peer","from":"addr","verifiedPeerPid":"4242"}`,
		"float pid":     `{"kind":"peer","from":"addr","verifiedPeerPid":4242.5}`,
		"object server": `{"kind":"channel","server":{"name":"slack"}}`,
	} {
		t.Run(name, func(t *testing.T) {
			um := tsyncParse(t, `{"type":"user","message":{"content":"hi"},"origin":`+origin+`}`).(*UserMessage)
			if um.Origin == nil {
				t.Fatalf("origin %s (object with a string kind) was dropped; want Origin with Kind and Raw preserved", origin)
			}
			if um.Origin.Kind == "" || um.Origin.Raw == nil {
				t.Errorf("Origin = %+v", um.Origin)
			}
		})
	}
}

// ---------------------------------------------------------------------------
// ResultError (errors.go)
// ---------------------------------------------------------------------------

func TestResultErrorCarriesPayload(t *testing.T) {
	data := tsyncJSONMap(t, `{"type":"result","subtype":"success","is_error":true,"errors":[],`+
		`"result":"API Error: Stream idle timeout - no chunks received","api_error_status":529,`+
		`"terminal_reason":"api_error","session_id":"s-1"}`)
	re := newResultError(data, 1)

	if re.ExitCode != 1 || re.Subtype != "success" || len(re.Errors) != 0 ||
		re.Result != "API Error: Stream idle timeout - no chunks received" ||
		re.TerminalReason != "api_error" || re.SessionID != "s-1" {
		t.Errorf("unexpected ResultError %+v", re)
	}
	if re.APIErrorStatus == nil || *re.APIErrorStatus != 529 {
		t.Errorf("APIErrorStatus = %v", re.APIErrorStatus)
	}
	if reflect.ValueOf(re.Data).Pointer() != reflect.ValueOf(data).Pointer() {
		t.Error("Data should be the payload map itself")
	}
	msg := re.Error()
	for _, want := range []string{
		"Claude Code returned an error result: API Error: Stream idle timeout - no chunks received",
		"exit code: 1",
	} {
		if !strings.Contains(msg, want) {
			t.Errorf("Error() = %q, missing %q", msg, want)
		}
	}
}

func TestResultErrorMatchesProcessError(t *testing.T) {
	re := newResultError(map[string]any{"subtype": "error_max_turns", "errors": []any{"too many"}}, 2)
	for name, err := range map[string]error{
		"direct":  re,
		"wrapped": fmt.Errorf("query failed: %w", re),
	} {
		t.Run(name, func(t *testing.T) {
			var pe *ProcessError
			if !errors.As(err, &pe) {
				t.Fatal("errors.As(*ProcessError) should match a *ResultError")
			}
			if pe.ExitCode != 2 || !strings.Contains(pe.Error(), "too many") || !strings.Contains(pe.Error(), "exit code: 2") {
				t.Errorf("ProcessError = %v (exit %d)", pe, pe.ExitCode)
			}
			var got *ResultError
			if !errors.As(err, &got) || got != re {
				t.Error("errors.As(*ResultError) should still match")
			}
			var notFound *CLINotFoundError
			if errors.As(err, &notFound) {
				t.Error("a ResultError must not match *CLINotFoundError")
			}
		})
	}
}

func TestResultErrorToleratesMalformedFields(t *testing.T) {
	re := newResultError(map[string]any{
		"errors": 42, "api_error_status": "500", "subtype": 7, "result": []any{"x"},
		"terminal_reason": false, "session_id": nil,
	}, 0)
	if re.Subtype != "" || len(re.Errors) != 0 || re.Result != "" || re.APIErrorStatus != nil ||
		re.TerminalReason != "" || re.SessionID != "" {
		t.Errorf("malformed fields should be dropped: %+v", re)
	}
	// errorResultText still falls back to the (string) HTTP status.
	if !strings.Contains(re.Error(), "API error (HTTP 500)") {
		t.Errorf("Error() = %q", re.Error())
	}

	empty := newResultError(nil, 1)
	if empty.Error() == "" || !strings.Contains(empty.Error(), "unknown error") {
		t.Errorf("nil payload: Error() = %q", empty.Error())
	}
}

func TestResultErrorNormalizeErrors(t *testing.T) {
	tests := []struct {
		name string
		in   any
		want []string
	}{
		{"bare string", "boom", []string{"boom"}},
		{"blank and non-string dropped", []any{" ", "x ", 3}, []string{"x"}},
		{"string slice", []string{" a", "", "b"}, []string{"a", "b"}},
		{"blank bare string", "   ", nil},
		{"nil", nil, nil},
		{"number", 42, nil},
		{"map", map[string]any{"a": "b"}, nil},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := normalizeResultErrors(tt.in)
			if len(got) != len(tt.want) || (len(got) > 0 && !reflect.DeepEqual(got, tt.want)) {
				t.Errorf("normalizeResultErrors(%#v) = %#v, want %#v", tt.in, got, tt.want)
			}
		})
	}
}

func TestResultErrorTextPrecedence(t *testing.T) {
	tests := []struct {
		name string
		data string
		want string
	}{
		{"errors win", `{"errors":["a","b"],"result":"r","subtype":"error_max_turns","api_error_status":500}`, "a; b"},
		{"bare string errors", `{"errors":"bare","result":"r"}`, "bare"},
		{"result when errors empty", `{"errors":[],"result":"  API Error: overloaded  ","subtype":"success"}`, "API Error: overloaded"},
		{"result when errors blank", `{"errors":[" "],"result":"r"}`, "r"},
		{"non-success subtype", `{"errors":[],"result":"   ","subtype":"error_max_turns","api_error_status":500}`, "error_max_turns"},
		{"success subtype skipped for status", `{"subtype":"success","api_error_status":529}`, "API error (HTTP 529)"},
		{"status alone", `{"api_error_status":429}`, "API error (HTTP 429)"},
		{"null status", `{"subtype":"success","api_error_status":null}`, "unknown error"},
		{"empty subtype", `{"subtype":""}`, "unknown error"},
		{"nothing", `{}`, "unknown error"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			data := tsyncJSONMap(t, tt.data)
			if got := errorResultText(data); got != tt.want {
				t.Errorf("errorResultText(%s) = %q, want %q", tt.data, got, tt.want)
			}
			re := newResultError(data, 1)
			if want := "Claude Code returned an error result: " + tt.want; re.Message != want {
				t.Errorf("Message = %q, want %q", re.Message, want)
			}
		})
	}
}

func TestResultErrorProcessErrorText(t *testing.T) {
	pe := NewProcessError("Process failed", 1, "Command not found")
	for _, want := range []string{"Process failed", "exit code: 1", "Command not found"} {
		if !strings.Contains(pe.Error(), want) {
			t.Errorf("Error() = %q, missing %q", pe.Error(), want)
		}
	}
	jde := NewJSONDecodeError("Failed to decode JSON: {invalid json}", errors.New("syntax"), "{invalid json}")
	if jde.RawData != "{invalid json}" || !strings.Contains(jde.Error(), "Failed to decode JSON") || !errors.Is(jde, jde.Cause) {
		t.Errorf("JSONDecodeError = %v", jde)
	}
}

// ---------------------------------------------------------------------------
// PermissionUpdate wire format (types.go)
// ---------------------------------------------------------------------------

// tsyncWireJSON normalizes a wire map through JSON for comparison.
func tsyncWireJSON(t *testing.T, m map[string]any) map[string]any {
	t.Helper()
	data, err := json.Marshal(m)
	if err != nil {
		t.Fatalf("marshal: %v", err)
	}
	return tsyncJSONMap(t, string(data))
}

func TestPermissionUpdateToWire(t *testing.T) {
	update := &PermissionUpdate{
		Type: PermissionUpdateAddRules,
		Rules: []*PermissionRuleValue{
			{ToolName: "Bash", RuleContent: "npm *"},
			{ToolName: "Read"},
			nil,
		},
		Behavior:    PermissionBehaviorAllow,
		Destination: PermissionDestinationLocalSettings,
	}
	wire, err := update.ToWire()
	if err != nil {
		t.Fatalf("ToWire: %v", err)
	}
	want := tsyncJSONMap(t, `{"type":"addRules","destination":"localSettings","behavior":"allow",`+
		`"rules":[{"toolName":"Bash","ruleContent":"npm *"},{"toolName":"Read"}]}`)
	if got := tsyncWireJSON(t, wire); !reflect.DeepEqual(got, want) {
		t.Errorf("ToWire = %v, want %v", got, want)
	}
	if m := update.ToMap(); m == nil || !reflect.DeepEqual(tsyncWireJSON(t, m), want) {
		t.Errorf("ToMap = %v, want %v", m, want)
	}
}

func TestPermissionUpdateWholeToolRuleHasNoRuleContentKey(t *testing.T) {
	wire, err := (&PermissionUpdate{
		Type:     PermissionUpdateAddRules,
		Rules:    []*PermissionRuleValue{{ToolName: "WebSearch"}},
		Behavior: PermissionBehaviorAllow,
	}).ToWire()
	if err != nil {
		t.Fatal(err)
	}
	rules := tsyncWireJSON(t, wire)["rules"].([]any)
	if _, ok := rules[0].(map[string]any)["ruleContent"]; ok {
		t.Errorf("ruleContent should be omitted for a whole-tool rule: %v", rules)
	}
}

func TestPermissionUpdateMissingDestinationIsSession(t *testing.T) {
	rules := []*PermissionRuleValue{{ToolName: "Read"}}
	for _, u := range []*PermissionUpdate{
		{Type: PermissionUpdateAddRules, Rules: rules, Behavior: PermissionBehaviorAllow},
		{Type: PermissionUpdateReplaceRules, Rules: rules, Behavior: PermissionBehaviorDeny},
		{Type: PermissionUpdateRemoveRules, Rules: rules, Behavior: PermissionBehaviorAllow},
		{Type: PermissionUpdateSetMode, Mode: PermissionModeAcceptEdits},
		{Type: PermissionUpdateAddDirectories, Directories: []string{"/tmp/a"}},
		{Type: PermissionUpdateRemoveDirectories, Directories: []string{"/tmp/a"}},
	} {
		t.Run(string(u.Type), func(t *testing.T) {
			wire, err := u.ToWire()
			if err != nil {
				t.Fatalf("ToWire: %v", err)
			}
			if got := tsyncWireJSON(t, wire)["destination"]; got != "session" {
				t.Errorf("destination = %v, want session", got)
			}
		})
	}
}

func TestPermissionUpdateMissingRequiredField(t *testing.T) {
	rules := []*PermissionRuleValue{{ToolName: "Read"}}
	tests := []struct {
		update  PermissionUpdate
		missing string
	}{
		{PermissionUpdate{Type: PermissionUpdateAddRules, Behavior: PermissionBehaviorAllow}, "rules"},
		{PermissionUpdate{Type: PermissionUpdateReplaceRules, Behavior: PermissionBehaviorDeny}, "rules"},
		{PermissionUpdate{Type: PermissionUpdateRemoveRules, Behavior: PermissionBehaviorAsk}, "rules"},
		{PermissionUpdate{Type: PermissionUpdateAddRules, Rules: rules}, "behavior"},
		{PermissionUpdate{Type: PermissionUpdateReplaceRules, Rules: rules}, "behavior"},
		{PermissionUpdate{Type: PermissionUpdateRemoveRules, Rules: rules}, "behavior"},
		{PermissionUpdate{Type: PermissionUpdateSetMode}, "mode"},
		{PermissionUpdate{Type: PermissionUpdateAddDirectories}, "directories"},
		{PermissionUpdate{Type: PermissionUpdateRemoveDirectories}, "directories"},
	}
	for _, tt := range tests {
		t.Run(string(tt.update.Type)+"/"+tt.missing, func(t *testing.T) {
			wire, err := tt.update.ToWire()
			if err == nil || wire != nil {
				t.Fatalf("ToWire = %v, %v; want an error", wire, err)
			}
			if !strings.Contains(err.Error(), "has no "+tt.missing) {
				t.Errorf("error %q should say %q", err, "has no "+tt.missing)
			}
			if m := tt.update.ToMap(); m != nil {
				t.Errorf("ToMap = %v, want nil for an invalid update", m)
			}
		})
	}
}

func TestPermissionUpdateEmptyListsAreValid(t *testing.T) {
	// Only a missing (nil) list is an error; an empty one is sent as is.
	wire, err := (&PermissionUpdate{Type: PermissionUpdateAddRules, Rules: []*PermissionRuleValue{}, Behavior: PermissionBehaviorAllow}).ToWire()
	if err != nil {
		t.Fatalf("empty rules: %v", err)
	}
	if rules, ok := tsyncWireJSON(t, wire)["rules"].([]any); !ok || len(rules) != 0 {
		t.Errorf("rules = %v, want []", wire["rules"])
	}
	wire, err = (&PermissionUpdate{Type: PermissionUpdateAddDirectories, Directories: []string{}}).ToWire()
	if err != nil {
		t.Fatalf("empty directories: %v", err)
	}
	if dirs, ok := tsyncWireJSON(t, wire)["directories"].([]any); !ok || len(dirs) != 0 {
		t.Errorf("directories = %v, want []", wire["directories"])
	}
}

func TestPermissionUpdateUnknownType(t *testing.T) {
	for _, typ := range []PermissionUpdateType{"addSomething", ""} {
		u := &PermissionUpdate{Type: typ, Destination: PermissionDestinationSession}
		wire, err := u.ToWire()
		if err == nil || wire != nil {
			t.Fatalf("type %q: ToWire = %v, %v; want error", typ, wire, err)
		}
		if !strings.Contains(err.Error(), "which this version") || !strings.Contains(err.Error(), string(typ)) {
			t.Errorf("error = %q", err)
		}
		if u.ToMap() != nil {
			t.Errorf("type %q: ToMap should be nil", typ)
		}
	}
}

func TestPermissionUpdateCLISuggestionRoundTrips(t *testing.T) {
	// Echoing a suggestion from Claude Code sends back exactly what it sent.
	for _, raw := range []string{
		`{"type":"addRules","destination":"localSettings","behavior":"allow","rules":[{"toolName":"WebSearch"}]}`,
		`{"type":"replaceRules","destination":"projectSettings","behavior":"deny","rules":[{"toolName":"Bash","ruleContent":"rm -rf *"}]}`,
		`{"type":"removeRules","destination":"userSettings","behavior":"ask","rules":[{"toolName":"mcp__server__tool"}]}`,
		`{"type":"setMode","mode":"plan","destination":"session"}`,
		`{"type":"setMode","mode":"acceptEdits","destination":"session"}`,
		`{"type":"addDirectories","directories":["/tmp/a","/tmp/b"],"destination":"userSettings"}`,
		`{"type":"removeDirectories","directories":["/tmp/a"],"destination":"localSettings"}`,
	} {
		t.Run(raw, func(t *testing.T) {
			var u PermissionUpdate
			if err := json.Unmarshal([]byte(raw), &u); err != nil {
				t.Fatalf("unmarshal: %v", err)
			}
			wire, err := u.ToWire()
			if err != nil {
				t.Fatalf("ToWire: %v", err)
			}
			if got, want := tsyncWireJSON(t, wire), tsyncJSONMap(t, raw); !reflect.DeepEqual(got, want) {
				t.Errorf("round trip = %v, want %v", got, want)
			}
		})
	}
}
