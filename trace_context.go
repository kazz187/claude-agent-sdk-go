package claudeagent

import (
	"context"

	"go.opentelemetry.io/otel/propagation"
)

// Environment variables the CLI reads its parent trace context from.
const (
	traceparentEnv = "TRACEPARENT"
	tracestateEnv  = "TRACESTATE"
)

// traceContextEnv returns the W3C trace context of the OpenTelemetry span
// active in ctx as environment variables, so that the CLI's spans join the
// caller's trace. It returns nil when there is no active span, or when
// userEnv sets TRACEPARENT. A TRACESTATE in userEnv is kept.
//
// The W3C propagator is used directly rather than the global one: the global
// one does nothing until the application registers it, and the CLI reads no
// other format.
func traceContextEnv(ctx context.Context, userEnv map[string]string) map[string]string {
	if _, ok := userEnv[traceparentEnv]; ok {
		return nil
	}
	carrier := propagation.MapCarrier{}
	propagation.TraceContext{}.Inject(ctx, carrier)
	traceparent := carrier.Get("traceparent")
	if traceparent == "" {
		return nil
	}
	env := map[string]string{traceparentEnv: traceparent}
	if tracestate := carrier.Get("tracestate"); tracestate != "" {
		if _, ok := userEnv[tracestateEnv]; !ok {
			env[tracestateEnv] = tracestate
		}
	}
	return env
}
