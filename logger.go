package claudeagent

import (
	"log/slog"
	"sync"
)

// logger returns the logger the SDK writes warnings to. It is the default
// slog logger, so applications control the SDK's output with
// slog.SetDefault.
func logger() *slog.Logger {
	return slog.Default()
}

var warnedOnce sync.Map

// warnOnce logs msg at warning level the first time it is seen in this
// process.
func warnOnce(msg string, args ...any) {
	if _, loaded := warnedOnce.LoadOrStore(msg, struct{}{}); loaded {
		return
	}
	logger().Warn(msg, args...)
}
