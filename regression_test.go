package claudeagent

// Regression tests for defects found by reviewing the v0.2.190 sync.

import (
	"context"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

// A fatal error queued just before the channels close must not lose the race
// against the closed message channel.
func TestRunQuerySyncNeverLosesEarlyError(t *testing.T) {
	opts := &ClaudeAgentOptions{Skills: 42}
	for i := range 300 {
		if _, err := RunQuerySync(context.Background(), "hi", opts); err == nil {
			t.Fatalf("iteration %d: error lost", i)
		}
	}
}

func TestReceiveResponseNeverLosesFinalError(t *testing.T) {
	want := errors.New("boom")
	for i := range 300 {
		c := &ClaudeSDKClient{parsedMsgChan: make(chan Message), parsedErrChan: make(chan error, 1)}
		c.parsedErrChan <- want
		close(c.parsedErrChan)
		close(c.parsedMsgChan)
		if _, err := c.ReceiveResponse(context.Background()); !errors.Is(err, want) {
			t.Fatalf("iteration %d: err = %v", i, err)
		}
	}
}

// tool_use_result is a string for failed calls and a list for MCP tools.
func TestUserMessageToolUseResultAnyShape(t *testing.T) {
	for _, raw := range []string{`"Error: denied"`, `[{"type":"text","text":"hi"}]`, `{"a":1}`} {
		msg, err := ParseMessage(json.RawMessage(`{"type":"user","message":{"content":"x"},"tool_use_result":` + raw + `}`))
		if err != nil {
			t.Fatalf("%s: %v", raw, err)
		}
		if msg.(*UserMessage).ToolUseResult == nil {
			t.Errorf("%s: result dropped", raw)
		}
	}
}

func regressScript(t *testing.T, body string) string {
	t.Helper()
	path := filepath.Join(t.TempDir(), "claude")
	if err := os.WriteFile(path, []byte("#!/bin/sh\n"+body), 0o755); err != nil {
		t.Fatal(err)
	}
	return path
}

func within(t *testing.T, d time.Duration, what string, fn func()) {
	t.Helper()
	done := make(chan struct{})
	go func() { defer close(done); fn() }()
	select {
	case <-done:
	case <-time.After(d):
		t.Fatalf("%s did not finish within %s", what, d)
	}
}

// A Write blocked on a CLI that does not read stdin must block neither the
// stdout reader nor Close.
func TestBlockedWriteDoesNotBlockReaderOrClose(t *testing.T) {
	cli := regressScript(t, `sleep 0.3
echo '{"type":"system","subtype":"init","claude_code_version":"2.1.358"}'
echo '{"type":"result"}'
exec sleep 3
`)
	tr := NewSubprocessTransport("", ClaudeAgentOptions{CLIPath: cli})
	if err := tr.Connect(context.Background()); err != nil {
		t.Fatal(err)
	}
	msgs, _ := tr.ReadMessages(context.Background())
	wrote := make(chan error, 1)
	go func() { wrote <- tr.Write(context.Background(), strings.Repeat("x", 1<<20)) }()
	within(t, 2*time.Second, "reading while a write is blocked", func() { <-msgs; <-msgs })
	within(t, 2*time.Second, "Close with a blocked write", func() {
		go tr.Close()
		if err := <-wrote; err == nil {
			t.Error("blocked write reported success")
		}
	})
	tr.Close()
}

// Once Close starts, unread output is discarded so the CLI can finish writing
// and exit by itself.
func TestCloseDrainsUnreadOutput(t *testing.T) {
	marker := filepath.Join(t.TempDir(), "done")
	cli := regressScript(t, `i=0
while [ $i -lt 3000 ]; do echo '{"type":"system","subtype":"x","pad":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"}'; i=$((i+1)); done
echo ok > '`+marker+`'
`)
	tr := NewSubprocessTransport("", ClaudeAgentOptions{CLIPath: cli})
	if err := tr.Connect(context.Background()); err != nil {
		t.Fatal(err)
	}
	msgs, _ := tr.ReadMessages(context.Background())
	<-msgs
	within(t, 4*time.Second, "Close", func() { tr.Close() })
	if _, err := os.Stat(marker); err != nil {
		t.Error("CLI was killed before it finished writing")
	}
	within(t, time.Second, "reader goroutine", func() {
		for range msgs {
		}
	})
}

// A client can be reconnected after Close, and the second Close must work.
func TestCloseAfterReconnect(t *testing.T) {
	cli := regressScript(t, `read -r line
id=$(echo "$line" | sed 's/.*"request_id":"\([^"]*\)".*/\1/')
echo "{\"type\":\"control_response\",\"response\":{\"subtype\":\"success\",\"request_id\":\"$id\",\"response\":{}}}"
cat > /dev/null
`)
	c := NewClaudeSDKClient(&ClaudeAgentOptions{CLIPath: cli})
	for i := range 2 {
		if err := c.Connect(context.Background()); err != nil {
			t.Fatalf("connect %d: %v", i, err)
		}
		tr := c.transport.(*SubprocessTransport)
		c.Close()
		select {
		case <-tr.waitDone:
		case <-time.After(time.Second):
			_ = tr.Close()
			t.Fatalf("close %d left the CLI running", i)
		}
	}
}

// A cancel that arrives right behind its request must reach the callback.
func TestCancelRightAfterControlRequest(t *testing.T) {
	for i := range 200 {
		canceled := make(chan bool, 1)
		h := qtStart(t, QueryOptions{CanUseTool: func(_ string, _ map[string]any, ctx ToolPermissionContext) (PermissionResult, error) {
			select {
			case <-ctx.Signal.Done():
				canceled <- true
			case <-time.After(300 * time.Millisecond):
				canceled <- false
			}
			return PermissionResultAllow{}, nil
		}}, nil, true)
		h.send(map[string]any{"type": "control_request", "request_id": "r", "request": map[string]any{"subtype": "can_use_tool", "tool_name": "Bash", "input": map[string]any{}}})
		h.send(map[string]any{"type": "control_cancel_request", "request_id": "r"})
		if !<-canceled {
			t.Fatalf("iteration %d: cancel lost", i)
		}
		_ = h.q.Close()
	}
}

// StreamInput must honor its context while it waits for the run to end.
func TestStreamInputHonorsContext(t *testing.T) {
	h := qtStart(t, QueryOptions{CanUseTool: func(string, map[string]any, ToolPermissionContext) (PermissionResult, error) {
		return PermissionResultAllow{}, nil
	}}, nil, true)
	ctx, cancel := context.WithCancel(context.Background())
	in := make(chan map[string]any, 1)
	in <- map[string]any{"type": "user"}
	time.AfterFunc(50*time.Millisecond, cancel)
	within(t, time.Second, "StreamInput", func() {
		if err := h.q.StreamInput(ctx, in); !errors.Is(err, context.Canceled) {
			t.Errorf("err = %v", err)
		}
	})
}

// A consumer slower than the drain timeout still gets every message.
func TestFatalErrorDoesNotDropBufferedMessages(t *testing.T) {
	t.Parallel()
	if testing.Short() {
		t.Skip()
	}
	ft := qtNewFakeTransport()
	h := qtStart(t, QueryOptions{}, ft, false)
	c := &ClaudeSDKClient{}
	msgs, errs := make(chan Message), make(chan error, 1)
	go c.parseMessages(context.Background(), h.q, msgs, errs)
	for range 5 {
		h.send(map[string]any{"type": "system", "subtype": "x"})
	}
	h.send(map[string]any{"type": "result", "subtype": "success", "session_id": "s"})
	ft.errCh <- errors.New("crash")
	time.Sleep(drainStallTimeout + 500*time.Millisecond)
	n := 0
	for range msgs {
		n++
	}
	if err := <-errs; err == nil || n != 6 {
		t.Errorf("got %d messages, err %v; want 6 and an error", n, err)
	}
}

type noSubkeysStore struct{ SessionStore }

func (noSubkeysStore) ListSubkeys(context.Context, SessionListSubkeysKey) ([]string, error) {
	return nil, ErrNotImplemented
}

// ErrNotImplemented means "as if the method were missing", also on resume.
func TestResumeToleratesUnimplementedListSubkeys(t *testing.T) {
	t.Setenv("CLAUDE_CONFIG_DIR", t.TempDir())
	inner := NewInMemorySessionStore()
	sid := newUUID()
	key := SessionKey{ProjectKey: ProjectKeyForDirectory(""), SessionID: sid}
	_ = inner.Append(context.Background(), key, []SessionStoreEntry{{"type": "user", "uuid": newUUID()}})
	m, err := materializeResumeSession(context.Background(), &ClaudeAgentOptions{SessionStore: noSubkeysStore{inner}, Resume: sid})
	if err != nil || m == nil {
		t.Fatalf("m = %v, err = %v", m, err)
	}
	m.cleanup()
}

// MCP requires content to be a list, also for a handler that returns nil.
func TestMcpToolNilContentIsEmptyList(t *testing.T) {
	server := NewSdkMcpServer("s", "1")
	server.AddTool(&SdkMcpTool{Name: "t", Handler: func(map[string]any) ([]map[string]any, error) { return nil, nil }})
	q := NewQuery(qtNewFakeTransport(), true, QueryOptions{SdkMcpServers: map[string]*SdkMcpServer{"s": server}})
	raw, _ := json.Marshal(q.handleSdkMcpRequest("s", &jsonrpcRequest{ID: 1, Method: "tools/call", Params: json.RawMessage(`{"name":"t"}`)}))
	if !strings.Contains(string(raw), `"content":[]`) {
		t.Errorf("response = %s", raw)
	}
}

// A malformed optional list must not lose the result, and a parse error must
// come with a nil Message.
func TestParseMessageMalformedOptionalFields(t *testing.T) {
	msg, err := ParseMessage(json.RawMessage(`{"type":"result","subtype":"success","session_id":"s","user_message_uuids":[{"x":1},"a"]}`))
	if err != nil || len(msg.(*ResultMessage).UserMessageUUIDs) != 1 {
		t.Errorf("msg = %v, err = %v", msg, err)
	}
	if msg, err := ParseMessage(json.RawMessage(`{"type":"result","subtype":1}`)); err == nil || msg != nil {
		t.Errorf("msg = %#v, err = %v; want nil and an error", msg, err)
	}
}
