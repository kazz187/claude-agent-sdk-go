package claudeagent

import (
	"context"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"

	"go.opentelemetry.io/otel/trace"
)

const (
	testTraceparent  = "00-0af7651916cd43dd8448eb211c80319c-b7ad6b7169203331-01"
	staleTraceparent = "00-11111111111111111111111111111111-2222222222222222-01"
)

// spanContext returns a context with an active span matching testTraceparent.
func spanContext(t *testing.T, state string) context.Context {
	t.Helper()
	traceID, err := trace.TraceIDFromHex("0af7651916cd43dd8448eb211c80319c")
	if err != nil {
		t.Fatal(err)
	}
	spanID, err := trace.SpanIDFromHex("b7ad6b7169203331")
	if err != nil {
		t.Fatal(err)
	}
	ts, err := trace.ParseTraceState(state)
	if err != nil {
		t.Fatal(err)
	}
	return trace.ContextWithSpanContext(context.Background(), trace.NewSpanContext(trace.SpanContextConfig{
		TraceID: traceID, SpanID: spanID, TraceFlags: trace.FlagsSampled, TraceState: ts,
	}))
}

func TestBuildEnvTraceContext(t *testing.T) {
	none := context.Background()
	tests := []struct {
		name      string
		ctx       context.Context
		inherited map[string]string
		userEnv   map[string]string
		parent    string // "" means unset
		state     string
	}{
		{name: "no span", ctx: none},
		{name: "span", ctx: spanContext(t, "vendor=value"), parent: testTraceparent, state: "vendor=value"},
		{
			name: "no span keeps inherited", ctx: none,
			inherited: map[string]string{traceparentEnv: staleTraceparent, tracestateEnv: "vendor=stale"},
			parent:    staleTraceparent, state: "vendor=stale",
		},
		{
			name: "span replaces inherited pair", ctx: spanContext(t, ""),
			inherited: map[string]string{traceparentEnv: staleTraceparent, tracestateEnv: "vendor=stale"},
			parent:    testTraceparent,
		},
		{
			name: "user traceparent wins", ctx: spanContext(t, "vendor=value"),
			userEnv: map[string]string{traceparentEnv: "custom"},
			parent:  "custom",
		},
		{
			name: "user tracestate wins", ctx: spanContext(t, "vendor=value"),
			inherited: map[string]string{tracestateEnv: "vendor=stale"},
			userEnv:   map[string]string{tracestateEnv: "vendor=custom"},
			parent:    testTraceparent, state: "vendor=custom",
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			tsyncUnsetenv(t, traceparentEnv)
			tsyncUnsetenv(t, tracestateEnv)
			for k, v := range tc.inherited {
				t.Setenv(k, v)
			}
			env := tsyncEnvMap(t, tsyncTransport(t, ClaudeAgentOptions{Env: tc.userEnv}).buildEnv(tc.ctx))
			for k, want := range map[string]string{traceparentEnv: tc.parent, tracestateEnv: tc.state} {
				if got, ok := env[k]; got != want || ok != (want != "") {
					t.Errorf("%s = %q (set: %v), want %q", k, got, ok, want)
				}
			}
		})
	}
}

// The context given to RunQuery and Connect must reach the subprocess.
func TestTraceContextReachesCLI(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("uses a shell script as the CLI")
	}
	for _, name := range []string{"RunQuery", "Client"} {
		t.Run(name, func(t *testing.T) {
			dir := t.TempDir()
			out := filepath.Join(dir, "traceparent")
			cli := filepath.Join(dir, "claude")
			script := "#!/bin/sh\nprintf %s \"$TRACEPARENT\" > '" + out + "'\nexit 1\n"
			if err := os.WriteFile(cli, []byte(script), 0o755); err != nil {
				t.Fatal(err)
			}
			ctx, opts := spanContext(t, ""), &ClaudeAgentOptions{CLIPath: cli}
			// The fake CLI exits at once, so both report an error.
			if name == "RunQuery" {
				_, _ = RunQuerySync(ctx, "hi", opts)
			} else {
				c := NewClaudeSDKClient(opts)
				_ = c.Connect(ctx)
				_ = c.Close()
			}
			got, err := os.ReadFile(out)
			if err != nil {
				t.Fatal(err)
			}
			if strings.TrimSpace(string(got)) != testTraceparent {
				t.Errorf("TRACEPARENT = %q, want %q", got, testTraceparent)
			}
		})
	}
}
