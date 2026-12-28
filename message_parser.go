package claudeagent

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
)

// Wire format structs for parsing CLI messages.

// userMessageWire is the wire format for user messages from the CLI.
type userMessageWire struct {
	UUID            string          `json:"uuid,omitempty"`
	ParentToolUseID string          `json:"parent_tool_use_id,omitempty"`
	ToolUseResult   any             `json:"tool_use_result,omitempty"`
	Origin          json.RawMessage `json:"origin,omitempty"`
	Message         *struct {
		Content json.RawMessage `json:"content"`
	} `json:"message"`
}

// assistantMessageWire is the wire format for assistant messages from the CLI.
type assistantMessageWire struct {
	ParentToolUseID  string         `json:"parent_tool_use_id,omitempty"`
	Error            string         `json:"error,omitempty"`
	SessionID        string         `json:"session_id,omitempty"`
	UUID             string         `json:"uuid,omitempty"`
	UserMessageUUID  string         `json:"user_message_uuid,omitempty"`
	UserMessageUUIDs lenientStrings `json:"user_message_uuids,omitempty"`
	Message          *struct {
		ID         string          `json:"id,omitempty"`
		Model      string          `json:"model,omitempty"`
		StopReason string          `json:"stop_reason,omitempty"`
		Usage      map[string]any  `json:"usage,omitempty"`
		Content    json.RawMessage `json:"content"`
	} `json:"message"`
}

// systemMessageWire is the wire format for system messages from the CLI.
type systemMessageWire struct {
	Subtype string `json:"subtype"`
}

// streamEventWire is the wire format for stream_event messages from the CLI.
type streamEventWire struct {
	UUID             string         `json:"uuid"`
	SessionID        string         `json:"session_id"`
	Event            map[string]any `json:"event"`
	ParentToolUseID  string         `json:"parent_tool_use_id,omitempty"`
	UserMessageUUID  string         `json:"user_message_uuid,omitempty"`
	UserMessageUUIDs lenientStrings `json:"user_message_uuids,omitempty"`
}

// contentBlockWire is a unified wire format for all content block types.
type contentBlockWire struct {
	Type      ContentBlockType `json:"type"`
	Text      string           `json:"text,omitempty"`
	Thinking  string           `json:"thinking,omitempty"`
	Signature string           `json:"signature,omitempty"`
	ID        string           `json:"id,omitempty"`
	Name      string           `json:"name,omitempty"`
	Input     map[string]any   `json:"input,omitempty"`
	ToolUseID string           `json:"tool_use_id,omitempty"`
	Content   any              `json:"content,omitempty"`
	IsError   *bool            `json:"is_error,omitempty"`
	Source    *ImageSource     `json:"source,omitempty"`
}

// ParseMessage parses a raw JSON message from CLI output into a typed Message.
// Returns nil, nil for unknown message types (forward-compatible).
func ParseMessage(data json.RawMessage) (Message, error) {
	if len(data) == 0 {
		return nil, NewMessageParseError("message data is nil", data)
	}

	var envelope messageEnvelope
	if err := json.Unmarshal(data, &envelope); err != nil {
		return nil, NewMessageParseError("failed to parse message envelope", data)
	}

	if envelope.Type == "" {
		return nil, NewMessageParseError("message missing 'type' field", data)
	}

	switch envelope.Type {
	case MessageTypeUser:
		return parsed(parseUserMessage(data))
	case MessageTypeAssistant:
		return parsed(parseAssistantMessage(data))
	case MessageTypeSystem:
		return parsed(parseSystemMessage(data))
	case MessageTypeResult:
		return parsed(parseResultMessage(data))
	case MessageTypeStreamEvent:
		return parsed(parseStreamEvent(data))
	case MessageTypeRateLimitEvent:
		return parsed(parseRateLimitEvent(data))
	case MessageTypeConversationReset:
		return parsed(parseConversationReset(data))
	default:
		// Forward-compatible: skip unrecognized message types so newer
		// CLI versions don't crash older SDK versions.
		return nil, nil
	}
}

// parsed keeps a nil pointer that comes with an error from becoming a non-nil
// Message.
func parsed[T Message](msg T, err error) (Message, error) {
	if err != nil {
		return nil, err
	}
	return msg, nil
}

// lenientStrings is a list of strings that drops entries of other types, and
// is nil for anything but a list: a malformed optional field must not cost the
// whole message.
type lenientStrings []string

func (l *lenientStrings) UnmarshalJSON(data []byte) error {
	*l = nil
	var entries []any
	if json.Unmarshal(data, &entries) != nil || entries == nil {
		return nil
	}
	*l = lenientStrings{}
	for _, entry := range entries {
		if s, ok := entry.(string); ok {
			*l = append(*l, s)
		}
	}
	return nil
}

// parseOrigin returns the origin object if it is well-formed (an object with
// a string "kind"). Anything else is treated as absent.
func parseOrigin(raw json.RawMessage) *MessageOrigin {
	if len(raw) == 0 || string(raw) == "null" {
		return nil
	}
	var origin MessageOrigin
	if err := json.Unmarshal(raw, &origin); err != nil {
		return nil
	}
	if _, ok := origin.Raw["kind"].(string); !ok {
		return nil
	}
	return &origin
}

func parseRateLimitEvent(data json.RawMessage) (*RateLimitEvent, error) {
	var wire struct {
		RateLimitInfo map[string]any `json:"rate_limit_info"`
		UUID          string         `json:"uuid"`
		SessionID     string         `json:"session_id"`
	}
	if err := json.Unmarshal(data, &wire); err != nil {
		return nil, NewMessageParseError("failed to parse rate_limit_event message", data)
	}
	if wire.RateLimitInfo == nil {
		return nil, NewMessageParseError("rate_limit_event missing 'rate_limit_info' field", data)
	}

	info := RateLimitInfo{Raw: wire.RateLimitInfo}
	if s, ok := wire.RateLimitInfo["status"].(string); ok {
		info.Status = s
	}
	if v, ok := wire.RateLimitInfo["resetsAt"].(float64); ok {
		n := int64(v)
		info.ResetsAt = &n
	}
	if s, ok := wire.RateLimitInfo["rateLimitType"].(string); ok {
		info.RateLimitType = s
	}
	if v, ok := wire.RateLimitInfo["utilization"].(float64); ok {
		info.Utilization = &v
	}
	if s, ok := wire.RateLimitInfo["overageStatus"].(string); ok {
		info.OverageStatus = s
	}
	if v, ok := wire.RateLimitInfo["overageResetsAt"].(float64); ok {
		n := int64(v)
		info.OverageResetsAt = &n
	}
	if s, ok := wire.RateLimitInfo["overageDisabledReason"].(string); ok {
		info.OverageDisabledReason = s
	}

	return &RateLimitEvent{
		RateLimitInfo: info,
		UUID:          wire.UUID,
		SessionID:     wire.SessionID,
	}, nil
}

func parseConversationReset(data json.RawMessage) (*ConversationResetMessage, error) {
	var msg ConversationResetMessage
	if err := json.Unmarshal(data, &msg); err != nil {
		return nil, NewMessageParseError("failed to parse conversation_reset message", data)
	}
	if msg.NewConversationID == "" {
		return nil, NewMessageParseError("conversation_reset message missing 'new_conversation_id' field", data)
	}
	return &msg, nil
}

func parseUserMessage(data json.RawMessage) (*UserMessage, error) {
	var wire userMessageWire
	if err := json.Unmarshal(data, &wire); err != nil {
		return nil, NewMessageParseError("failed to parse user message", data)
	}

	if wire.Message == nil || wire.Message.Content == nil {
		return nil, NewMessageParseError("user message missing 'message' field", data)
	}

	msg := &UserMessage{
		UUID:            wire.UUID,
		ParentToolUseID: wire.ParentToolUseID,
		ToolUseResult:   wire.ToolUseResult,
		Origin:          parseOrigin(wire.Origin),
	}

	// Content can be a string or an array of content blocks.
	var content any
	if err := json.Unmarshal(wire.Message.Content, &content); err != nil {
		return nil, NewMessageParseError("failed to parse user message content", data)
	}

	switch c := content.(type) {
	case string:
		msg.Content = c
	case []any:
		blocks, err := parseContentBlocksFromRaw(wire.Message.Content)
		if err != nil {
			return nil, NewMessageParseError(fmt.Sprintf("failed to parse user content blocks: %v", err), data)
		}
		msg.Content = blocks
	default:
		msg.Content = content
	}

	return msg, nil
}

func parseAssistantMessage(data json.RawMessage) (*AssistantMessage, error) {
	var wire assistantMessageWire
	if err := json.Unmarshal(data, &wire); err != nil {
		return nil, NewMessageParseError("failed to parse assistant message", data)
	}

	if wire.Message == nil || wire.Message.Content == nil {
		return nil, NewMessageParseError("assistant message missing 'content' field", data)
	}

	blocks, err := parseContentBlocksFromRaw(wire.Message.Content)
	if err != nil {
		return nil, NewMessageParseError(fmt.Sprintf("failed to parse assistant content blocks: %v", err), data)
	}

	return &AssistantMessage{
		ParentToolUseID:  wire.ParentToolUseID,
		Error:            AssistantMessageError(wire.Error),
		Model:            wire.Message.Model,
		Content:          blocks,
		Usage:            wire.Message.Usage,
		MessageID:        wire.Message.ID,
		StopReason:       wire.Message.StopReason,
		SessionID:        wire.SessionID,
		UUID:             wire.UUID,
		UserMessageUUID:  wire.UserMessageUUID,
		UserMessageUUIDs: wire.UserMessageUUIDs,
	}, nil
}

func parseSystemMessage(data json.RawMessage) (Message, error) {
	var wire systemMessageWire
	if err := json.Unmarshal(data, &wire); err != nil {
		return nil, NewMessageParseError("failed to parse system message", data)
	}

	if wire.Subtype == "" {
		return nil, NewMessageParseError("system message missing 'subtype' field", data)
	}

	// Keep the full message as Data for backward compatibility.
	var fullMap map[string]any
	if err := json.Unmarshal(data, &fullMap); err != nil {
		return nil, NewMessageParseError("failed to parse system message data", data)
	}

	base := SystemMessage{
		Subtype: wire.Subtype,
		Data:    fullMap,
	}

	switch wire.Subtype {
	case "hook_started", "hook_response":
		// Hook events (emitted when IncludeHookEvents is enabled, and for
		// SessionStart/Setup regardless).
		name, _ := fullMap["hook_event"].(string)
		if name == "" {
			name, _ = fullMap["hook_name"].(string)
		}
		if name == "" {
			name, _ = fullMap["hook_event_name"].(string)
		}
		msg := &HookEventMessage{SystemMessage: base, HookEventName: name}
		msg.SessionID, _ = fullMap["session_id"].(string)
		msg.UUID, _ = fullMap["uuid"].(string)
		return msg, nil
	case "task_started":
		msg := &TaskStartedMessage{SystemMessage: base}
		if err := json.Unmarshal(data, msg); err != nil {
			return nil, NewMessageParseError("failed to parse task_started message", data)
		}
		msg.SystemMessage = base
		return msg, nil
	case "task_progress":
		msg := &TaskProgressMessage{SystemMessage: base}
		if err := json.Unmarshal(data, msg); err != nil {
			return nil, NewMessageParseError("failed to parse task_progress message", data)
		}
		msg.SystemMessage = base
		return msg, nil
	case "task_notification":
		msg := &TaskNotificationMessage{SystemMessage: base}
		if err := json.Unmarshal(data, msg); err != nil {
			return nil, NewMessageParseError("failed to parse task_notification message", data)
		}
		msg.SystemMessage = base
		return msg, nil
	case "task_updated":
		// Terminal task completion sometimes arrives only as a task_updated
		// patch. Parsed defensively: parsing must never fail on a lifecycle
		// event.
		msg := &TaskUpdatedMessage{SystemMessage: base}
		msg.TaskID, _ = fullMap["task_id"].(string)
		patch, _ := fullMap["patch"].(map[string]any)
		if patch == nil {
			patch = map[string]any{}
		}
		msg.Patch = patch
		if status, ok := patch["status"].(string); ok {
			msg.Status = TaskUpdatedStatus(status)
		}
		msg.SessionID, _ = fullMap["session_id"].(string)
		msg.UUID, _ = fullMap["uuid"].(string)
		return msg, nil
	case "mirror_error":
		// SDK-synthesized by the transcript mirror; never emitted by the CLI.
		msg := &MirrorErrorMessage{SystemMessage: base}
		msg.Error, _ = fullMap["error"].(string)
		if keyMap, ok := fullMap["key"].(map[string]any); ok {
			key := &SessionKey{}
			key.ProjectKey, _ = keyMap["project_key"].(string)
			key.SessionID, _ = keyMap["session_id"].(string)
			key.Subpath, _ = keyMap["subpath"].(string)
			msg.Key = key
		}
		return msg, nil
	}

	return &base, nil
}

func parseResultMessage(data json.RawMessage) (*ResultMessage, error) {
	// Decode errors and origin separately: errors is tolerated as a bare
	// string, and a malformed origin is treated as absent. Any other field of
	// an unexpected type is left at its zero value: losing the result would
	// leave callers waiting for the end of the turn.
	type resultAlias ResultMessage
	var wire struct {
		resultAlias
		Errors json.RawMessage `json:"errors,omitempty"`
		Origin json.RawMessage `json:"origin,omitempty"`

		UserMessageUUIDs lenientStrings `json:"user_message_uuids,omitempty"`
	}
	var typeErr *json.UnmarshalTypeError
	if err := json.Unmarshal(data, &wire); err != nil && !errors.As(err, &typeErr) {
		return nil, NewMessageParseError("failed to parse result message", data)
	}
	msg := ResultMessage(wire.resultAlias)
	msg.UserMessageUUIDs = wire.UserMessageUUIDs
	if msg.Subtype == "" {
		return nil, NewMessageParseError("result message missing 'subtype' field", data)
	}
	if msg.SessionID == "" {
		return nil, NewMessageParseError("result message missing 'session_id' field", data)
	}
	if len(wire.Errors) > 0 {
		var raw any
		if err := json.Unmarshal(wire.Errors, &raw); err == nil {
			if s, ok := raw.(string); ok {
				msg.Errors = []string{s}
			} else if list, ok := raw.([]any); ok {
				for _, item := range list {
					if s, ok := item.(string); ok {
						msg.Errors = append(msg.Errors, s)
					}
				}
			}
		}
	}
	msg.Origin = parseOrigin(wire.Origin)
	return &msg, nil
}

func parseStreamEvent(data json.RawMessage) (*StreamEvent, error) {
	var wire streamEventWire
	if err := json.Unmarshal(data, &wire); err != nil {
		return nil, NewMessageParseError("failed to parse stream_event message", data)
	}

	if wire.UUID == "" {
		return nil, NewMessageParseError("stream_event message missing 'uuid' field", data)
	}
	if wire.SessionID == "" {
		return nil, NewMessageParseError("stream_event message missing 'session_id' field", data)
	}
	if wire.Event == nil {
		return nil, NewMessageParseError("stream_event message missing 'event' field", data)
	}

	return &StreamEvent{
		UUID:             wire.UUID,
		SessionID:        wire.SessionID,
		Event:            wire.Event,
		ParentToolUseID:  wire.ParentToolUseID,
		UserMessageUUID:  wire.UserMessageUUID,
		UserMessageUUIDs: wire.UserMessageUUIDs,
	}, nil
}

// parseContentBlocksFromRaw parses a JSON array of content blocks. It fails
// if data is not an array of objects.
func parseContentBlocksFromRaw(data json.RawMessage) ([]ContentBlock, error) {
	trimmed := bytes.TrimSpace(data)
	if len(trimmed) == 0 || trimmed[0] != '[' {
		return nil, fmt.Errorf("content is not a list: %s", truncateForError(trimmed))
	}
	var rawBlocks []json.RawMessage
	if err := json.Unmarshal(trimmed, &rawBlocks); err != nil {
		return nil, fmt.Errorf("content is not a list: %w", err)
	}

	result := make([]ContentBlock, 0, len(rawBlocks))
	for _, raw := range rawBlocks {
		if rb := bytes.TrimSpace(raw); len(rb) == 0 || rb[0] != '{' {
			return nil, fmt.Errorf("invalid content block (expected object): %s", truncateForError(rb))
		}
		var b contentBlockWire
		if err := json.Unmarshal(raw, &b); err != nil {
			return nil, fmt.Errorf("invalid content block (expected object): %w", err)
		}
		switch b.Type {
		case ContentBlockTypeText:
			result = append(result, TextBlock{Text: b.Text})
		case ContentBlockTypeThinking:
			result = append(result, ThinkingBlock{
				Thinking:  b.Thinking,
				Signature: b.Signature,
			})
		case ContentBlockTypeToolUse:
			result = append(result, ToolUseBlock{
				ID:    b.ID,
				Name:  b.Name,
				Input: b.Input,
			})
		case ContentBlockTypeToolResult:
			result = append(result, ToolResultBlock{
				ToolUseID: b.ToolUseID,
				Content:   b.Content,
				IsError:   b.IsError,
			})
		case ContentBlockTypeServerToolUse:
			result = append(result, ServerToolUseBlock{
				ID:    b.ID,
				Name:  b.Name,
				Input: b.Input,
			})
		case ContentBlockTypeAdvisorToolResult:
			content, _ := b.Content.(map[string]any)
			result = append(result, ServerToolResultBlock{
				ToolUseID: b.ToolUseID,
				Content:   content,
			})
		case ContentBlockTypeImage:
			if b.Source != nil {
				result = append(result, ImageBlock{Source: *b.Source})
			}
		}
	}
	return result, nil
}
