package claudeagent

import (
	"context"
	"encoding/json"
	"errors"
	"time"
)

// QueryResult contains the result of a one-shot query.
type QueryResult struct {
	Messages []Message
	Result   *ResultMessage
}

// RunQuery executes a one-shot query to Claude and returns a channel of messages.
// This is a convenience function for simple queries that don't require
// bidirectional communication.
//
// Errors arrive on the error channel only after every message before them
// has been received from the message channel. When the CLI ends a failed run
// with an error result, the ResultMessage is delivered first and then a
// *ResultError carrying its payload.
//
// Hooks, SDK MCP servers and a CanUseTool callback keep stdin open until the
// run ends (the CLI reports "idle"), so follow-up turns woken by background
// agents can still be served.
//
// For more control over the conversation, use ClaudeSDKClient instead.
func RunQuery(ctx context.Context, prompt string, options *ClaudeAgentOptions) (<-chan Message, <-chan error) {
	msgChan := make(chan Message, 100)
	errChan := make(chan error, 1)

	go func() {
		defer close(msgChan)
		defer close(errChan)

		opts := ClaudeAgentOptions{}
		if options != nil {
			opts = *options
		}

		configured, materialized, err := prepareSession(ctx, opts, false)
		if err != nil {
			errChan <- err
			return
		}
		// Runs last: the subprocess must be gone before its temp config dir.
		defer materialized.cleanup()

		// Create subprocess transport (always streaming mode)
		transport := NewSubprocessTransport("", configured)

		if err := transport.Connect(ctx); err != nil {
			errChan <- err
			return
		}
		defer transport.Close()

		// The initialize timeout only covers the CLI startup handshake; it is
		// separate from how long stdin stays open for the control protocol.
		initTimeout := initTimeoutFromEnv("CLAUDE_CODE_INIT_TIMEOUT", false)

		query := NewQuery(transport, true, buildQueryOptions(configured, initTimeout))
		attachMirror(query, configured, opts.Env, materialized)

		// Start reading messages
		if err := query.Start(ctx); err != nil {
			errChan <- err
			return
		}
		defer query.Close()

		// Initialize (sends hooks, agents via control protocol)
		if _, err := query.Initialize(); err != nil {
			errChan <- err
			return
		}

		// Send the user message via stdin
		message := userInputMessage{
			Type: MessageTypeUser,
			Message: userInputContent{
				Role:    MessageRoleUser,
				Content: prompt,
			},
			SessionID:      "default",
			ClientComposed: configured.VerbatimPrompts,
		}

		data, err := json.Marshal(message)
		if err != nil {
			errChan <- err
			return
		}

		query.beginPrompt()
		if err := transport.Write(ctx, string(data)+"\n"); err != nil {
			errChan <- err
			return
		}

		// Close stdin once the run is over. Hooks, SDK MCP servers and
		// CanUseTool keep it open until then for control responses.
		go func() { _ = query.WaitForResultAndEndInput() }()

		// Read and parse messages
		rawMsgChan := query.ReceiveMessages()
		queryErrChan := query.Errors()

		for {
			select {
			case <-ctx.Done():
				return
			case rawMsg, ok := <-rawMsgChan:
				if !ok {
					// Query reports a fatal error just before closing the
					// message channel. Reading it only now keeps it behind
					// every message, however slow the consumer is. Exit
					// code 0 is a normal termination.
					if err := pendingError(queryErrChan); err != nil {
						var pe *ProcessError
						if !errors.As(err, &pe) || pe.ExitCode != 0 {
							deliverFatal(ctx, msgChan, errChan, err)
						}
					}
					return
				}

				msg, err := ParseMessage(rawMsg)
				if err != nil {
					select {
					case errChan <- err:
					default: // the consumer is not reading errors
					}
					continue
				}

				// Skip nil messages (unknown types)
				if msg == nil {
					continue
				}

				select {
				case msgChan <- msg:
				case <-ctx.Done():
					return
				}
			}
		}
	}()

	return msgChan, errChan
}

// RunQuerySync executes a synchronous query and returns all messages.
// This blocks until the query completes or the context is cancelled.
func RunQuerySync(ctx context.Context, prompt string, options *ClaudeAgentOptions) (*QueryResult, error) {
	msgChan, errChan := RunQuery(ctx, prompt, options)

	result := &QueryResult{
		Messages: make([]Message, 0),
	}

	for {
		select {
		case <-ctx.Done():
			return result, ctx.Err()
		case err, ok := <-errChan:
			if !ok {
				errChan = nil
				continue
			}
			if err != nil {
				// MessageParseError is non-fatal: skip unparseable messages
				// (e.g. user messages echoed back in a newer CLI format).
				var parseErr *MessageParseError
				if errors.As(err, &parseErr) {
					continue
				}
				return result, err
			}
		case msg, ok := <-msgChan:
			if !ok {
				// Both channels may have been ready; don't lose the error.
				if err := pendingError(errChan); err != nil {
					var parseErr *MessageParseError
					if !errors.As(err, &parseErr) {
						return result, err
					}
				}
				return result, ctx.Err()
			}
			result.Messages = append(result.Messages, msg)

			if rm, ok := msg.(*ResultMessage); ok {
				result.Result = rm
				// Give the CLI a moment to exit so the subprocess and any
				// temporary resume config dir (which holds a credentials
				// copy) are cleaned up before returning.
				drainUntilClosed(ctx, msgChan, errChan, postResultDrainTimeout)
				return result, nil
			}
		}
	}
}

// postResultDrainTimeout bounds how long RunQuerySync waits after the result
// for the query to shut down.
const postResultDrainTimeout = 10 * time.Second

// drainUntilClosed discards messages and errors until both channels are
// closed, ctx is done, or timeout passes.
func drainUntilClosed(ctx context.Context, msgChan <-chan Message, errChan <-chan error, timeout time.Duration) {
	timer := time.NewTimer(timeout)
	defer timer.Stop()
	for msgChan != nil || errChan != nil {
		select {
		case <-ctx.Done():
			return
		case <-timer.C:
			return
		case _, ok := <-msgChan:
			if !ok {
				msgChan = nil
			}
		case _, ok := <-errChan:
			if !ok {
				errChan = nil
			}
		}
	}
}
