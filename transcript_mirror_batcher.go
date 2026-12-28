package claudeagent

// Batching layer between transcript_mirror stdout frames and a SessionStore.
//
// The CLI subprocess (started with --session-mirror) emits
// {"type": "transcript_mirror", "filePath": ..., "entries": [...]} frames
// interleaved with normal SDK messages. The read loop peels these off and
// hands them to transcriptMirrorBatcher.enqueue, which accumulates them and
// flushes to SessionStore.Append either when a result message arrives
// (explicit flush) or when the pending buffer exceeds size thresholds
// (background flush). This keeps adapter latency off the hot path.
//
// Ported from claude-agent-sdk-python/_internal/transcript_mirror_batcher.py.

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"sync"
	"time"
)

const (
	mirrorMaxPendingEntries = 500
	mirrorMaxPendingBytes   = 1 << 20 // 1 MiB
	mirrorSendTimeout       = 60 * time.Second
	mirrorAppendMaxAttempts = 3
)

// mirrorAppendBackoff holds the delay before each retry (len must be
// mirrorAppendMaxAttempts-1).
var mirrorAppendBackoff = []time.Duration{200 * time.Millisecond, 800 * time.Millisecond}

var errMirrorAppendTimeout = errors.New("append timed out")

type mirrorItem struct {
	filePath string
	entries  []SessionStoreEntry
	bytes    int
}

type mirrorFailure struct {
	key *SessionKey
	err string
}

// transcriptMirrorBatcher accumulates transcript_mirror frames and flushes
// them to a store.
//
// enqueue is fire-and-forget; flush blocks. When the pending queue exceeds
// maxPendingEntries or maxPendingBytes a background flush fires so memory
// stays flat during long turns.
//
// Adapter failures are retried (mirrorAppendMaxAttempts attempts total) with
// short backoff; timeouts are not retried since the in-flight call may still
// land. Only after the final attempt fails is the batch dropped and reported
// via onError. Failures never propagate — the local-disk transcript is
// already durable.
type transcriptMirrorBatcher struct {
	store             SessionStore
	projectsDir       string
	onError           func(key *SessionKey, err string)
	sendTimeout       time.Duration
	maxPendingEntries int
	maxPendingBytes   int

	mu             sync.Mutex // guards the pending buffer
	pending        []mirrorItem
	pendingEntries int
	pendingBytes   int

	// flushMu serializes drains so appends keep enqueue order.
	flushMu sync.Mutex
	bg      sync.WaitGroup
}

func newTranscriptMirrorBatcher(store SessionStore, projectsDir string, onError func(*SessionKey, string), flushMode SessionStoreFlushMode) *transcriptMirrorBatcher {
	b := &transcriptMirrorBatcher{
		store:             store,
		projectsDir:       projectsDir,
		onError:           onError,
		sendTimeout:       mirrorSendTimeout,
		maxPendingEntries: mirrorMaxPendingEntries,
		maxPendingBytes:   mirrorMaxPendingBytes,
	}
	if flushMode == SessionStoreFlushEager {
		// Zero thresholds: every enqueued frame schedules a background flush.
		b.maxPendingEntries = 0
		b.maxPendingBytes = 0
	}
	return b
}

// enqueue buffers a frame and schedules a background flush if thresholds are
// exceeded.
func (b *transcriptMirrorBatcher) enqueue(filePath string, entries []SessionStoreEntry) {
	size := 0
	if raw, err := json.Marshal(entries); err == nil {
		size = len(raw)
	}
	b.mu.Lock()
	b.pending = append(b.pending, mirrorItem{filePath: filePath, entries: entries, bytes: size})
	b.pendingEntries += len(entries)
	b.pendingBytes += size
	over := b.pendingEntries > b.maxPendingEntries || b.pendingBytes > b.maxPendingBytes
	b.mu.Unlock()
	if over {
		b.bg.Go(b.drain)
	}
}

// flush flushes all pending entries, serialized after any in-flight flush.
func (b *transcriptMirrorBatcher) flush() {
	b.drain()
}

// close waits for background flushes and performs a final flush.
func (b *transcriptMirrorBatcher) close() {
	b.bg.Wait()
	b.drain()
}

// drain detaches the pending buffer and sends it. Never panics on adapter
// errors; errors are reported after the flush lock is released so a slow
// onError callback cannot block later drains.
func (b *transcriptMirrorBatcher) drain() {
	var failures []mirrorFailure
	func() {
		b.flushMu.Lock()
		defer b.flushMu.Unlock()
		b.mu.Lock()
		items := b.pending
		b.pending = nil
		b.pendingEntries = 0
		b.pendingBytes = 0
		b.mu.Unlock()
		if len(items) == 0 {
			return
		}
		failures = b.doFlush(items)
	}()
	for _, f := range failures {
		if b.onError == nil {
			continue
		}
		func() {
			defer func() {
				if r := recover(); r != nil {
					logger().Error("claudeagent: transcript mirror onError callback panicked", "panic", r)
				}
			}()
			b.onError(f.key, f.err)
		}()
	}
}

func (b *transcriptMirrorBatcher) doFlush(items []mirrorItem) []mirrorFailure {
	// Coalesce by file path so each file gets one Append per flush; paths
	// keep first-seen order and entries keep enqueue order.
	var order []string
	byPath := make(map[string][]SessionStoreEntry)
	for _, item := range items {
		if _, ok := byPath[item.filePath]; !ok {
			order = append(order, item.filePath)
		}
		byPath[item.filePath] = append(byPath[item.filePath], item.entries...)
	}

	var failures []mirrorFailure
	for _, filePath := range order {
		entries := byPath[filePath]
		if len(entries) == 0 {
			// Avoid creating phantom keys in adapters that touch storage on
			// an empty Append.
			continue
		}
		key := filePathToSessionKey(filePath, b.projectsDir)
		if key == nil {
			logger().Warn("claudeagent: [SessionStore] dropping mirror frame: filePath is not under the projects dir; subprocess CLAUDE_CONFIG_DIR likely differs from parent",
				"file_path", filePath, "projects_dir", b.projectsDir)
			continue
		}
		var lastErr error
		succeeded := false
		for attempt := range mirrorAppendMaxAttempts {
			if attempt > 0 {
				time.Sleep(mirrorAppendBackoff[attempt-1])
			}
			err := b.appendWithTimeout(*key, entries)
			if err == nil {
				succeeded = true
				break
			}
			lastErr = err
			if errors.Is(err, errMirrorAppendTimeout) {
				// Don't retry on timeout: the in-flight call may still land,
				// so a retry would launch a concurrent duplicate.
				break
			}
		}
		if !succeeded {
			logger().Error("claudeagent: [TranscriptMirrorBatcher] flush failed", "file_path", filePath, "error", lastErr)
			failures = append(failures, mirrorFailure{key: key, err: lastErr.Error()})
		}
	}
	return failures
}

// appendWithTimeout calls store.Append, giving up after sendTimeout even if
// the adapter ignores context cancellation.
func (b *transcriptMirrorBatcher) appendWithTimeout(key SessionKey, entries []SessionStoreEntry) error {
	ctx, cancel := context.WithTimeout(context.Background(), b.sendTimeout)
	defer cancel()
	done := make(chan error, 1)
	go func() {
		defer func() {
			if r := recover(); r != nil {
				done <- fmt.Errorf("SessionStore.Append panicked: %v", r)
			}
		}()
		done <- b.store.Append(ctx, key, entries)
	}()
	select {
	case err := <-done:
		if err != nil && ctx.Err() != nil && errors.Is(err, context.DeadlineExceeded) {
			return fmt.Errorf("%w after %s", errMirrorAppendTimeout, b.sendTimeout)
		}
		return err
	case <-ctx.Done():
		return fmt.Errorf("%w after %s", errMirrorAppendTimeout, b.sendTimeout)
	}
}
