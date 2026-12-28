package claudeagent

// Transcript reconstruction helpers: parallel tool-call recovery and
// subagent transcript reading.
//
// Ported from claude-agent-sdk-python/_internal/sessions.py.

import (
	"encoding/json"
	"errors"
	"io/fs"
	"os"
	"path/filepath"
	"sort"
	"strings"
)

// ---------------------------------------------------------------------------
// Parallel tool-call recovery
// ---------------------------------------------------------------------------

// assistantMessageID returns the API message.id of an assistant entry.
func assistantMessageID(entry transcriptEntry) string {
	if t, _ := entry["type"].(string); t != "assistant" {
		return ""
	}
	message, ok := entry["message"].(map[string]any)
	if !ok {
		return ""
	}
	id, _ := message["id"].(string)
	return id
}

// contentBlockIDs returns idField of each blockType content block in an entry.
func contentBlockIDs(entry transcriptEntry, blockType, idField string) []string {
	message, ok := entry["message"].(map[string]any)
	if !ok {
		return nil
	}
	content, ok := message["content"].([]any)
	if !ok {
		return nil
	}
	var ids []string
	for _, b := range content {
		block, ok := b.(map[string]any)
		if !ok {
			continue
		}
		if t, _ := block["type"].(string); t != blockType {
			continue
		}
		if id, ok := block[idField].(string); ok {
			ids = append(ids, id)
		}
	}
	return ids
}

// isToolResultEntry reports whether entry is a user entry with a parent that
// carries a tool_result block.
func isToolResultEntry(entry transcriptEntry) bool {
	if t, _ := entry["type"].(string); t != "user" {
		return false
	}
	if p, _ := entry["parentUuid"].(string); p == "" {
		return false
	}
	return len(contentBlockIDsAny(entry, "tool_result")) > 0
}

// contentBlockIDsAny reports content blocks of blockType regardless of ids.
func contentBlockIDsAny(entry transcriptEntry, blockType string) []map[string]any {
	message, ok := entry["message"].(map[string]any)
	if !ok {
		return nil
	}
	content, ok := message["content"].([]any)
	if !ok {
		return nil
	}
	var out []map[string]any
	for _, b := range content {
		if block, ok := b.(map[string]any); ok {
			if t, _ := block["type"].(string); t == blockType {
				out = append(out, block)
			}
		}
	}
	return out
}

// sameWriter reports whether two entries were written by the same (sub)agent.
func sameWriter(a, b transcriptEntry) bool {
	as, _ := a["isSidechain"].(bool)
	bs, _ := b["isSidechain"].(bool)
	aid, aok := a["agentId"].(string)
	bid, bok := b["agentId"].(string)
	return as == bs && aok == bok && aid == bid
}

func entryUUID(e transcriptEntry) string {
	s, _ := e["uuid"].(string)
	return s
}

func timestampSortKey(e transcriptEntry) string {
	s, _ := e["timestamp"].(string)
	return s
}

// recoverOrphanedParallelToolResults puts back the tool calls and results a
// parallel turn left off the chain.
//
// The CLI writes one assistant entry per content block, so a response with N
// parallel tool calls is N assistant entries that share message.id and are
// chained one after another. Each tool_result entry's parentUuid is its own
// call's assistant entry, so the transcript forks; the parentUuid walk keeps
// only the branch the next turn continued from. For each response on the
// chain, this collects its assistant entries and their tool results that the
// walk did not reach, and inserts them right after the response's last entry
// on the chain. seen holds the uuids on chain; recovered uuids are added.
func recoverOrphanedParallelToolResults(byUUID map[string]transcriptEntry, order []string, chain []transcriptEntry, seen map[string]bool) []transcriptEntry {
	var chainAssistants []transcriptEntry
	for _, e := range chain {
		if t, _ := e["type"].(string); t == "assistant" {
			chainAssistants = append(chainAssistants, e)
		}
	}
	if len(chainAssistants) == 0 {
		return chain
	}

	// Anchor = the last on-chain entry of each response.
	anchorByMessageID := make(map[string]transcriptEntry)
	for _, e := range chainAssistants {
		if id := assistantMessageID(e); id != "" {
			anchorByMessageID[id] = e
		}
	}
	if len(anchorByMessageID) == 0 {
		return chain
	}

	// Group every assistant entry by response, and record which entry made
	// each tool call. A tool_use id claimed by two different responses is
	// ambiguous (nil) and is never used to place a result.
	siblingsByMessageID := make(map[string][]transcriptEntry)
	callOwner := make(map[string]transcriptEntry)
	var toolResultEntries []transcriptEntry
	for _, uid := range order {
		entry := byUUID[uid]
		if mid := assistantMessageID(entry); mid != "" {
			siblingsByMessageID[mid] = append(siblingsByMessageID[mid], entry)
			for _, callID := range contentBlockIDs(entry, "tool_use", "id") {
				owner, ok := callOwner[callID]
				if !ok {
					callOwner[callID] = entry
					continue
				}
				if owner != nil && assistantMessageID(owner) == mid {
					callOwner[callID] = entry
				} else {
					callOwner[callID] = nil
				}
			}
		} else if isToolResultEntry(entry) {
			toolResultEntries = append(toolResultEntries, entry)
		}
	}

	// Index each tool result under the assistant entries it may belong to:
	// its parent, its sourceToolAssistantUUID, and the owner of each call it
	// answers. The last two only count when written by the same agent.
	resultsByAssistant := make(map[string][]transcriptEntry)
	for _, result := range toolResultEntries {
		parent, _ := result["parentUuid"].(string)
		resultsByAssistant[parent] = append(resultsByAssistant[parent], result)
		if source, ok := result["sourceToolAssistantUUID"].(string); ok {
			if src, ok := byUUID[source]; ok && sameWriter(result, src) {
				resultsByAssistant[source] = append(resultsByAssistant[source], result)
			}
		}
		for _, callID := range contentBlockIDs(result, "tool_result", "tool_use_id") {
			if owner := callOwner[callID]; owner != nil && sameWriter(result, owner) {
				ownerID := entryUUID(owner)
				resultsByAssistant[ownerID] = append(resultsByAssistant[ownerID], result)
			}
		}
	}

	// Only needed to place strays, which are rare: built on first use.
	var answeredOnChain map[string]bool
	var filePosition map[string]int

	processed := make(map[string]bool)
	inserts := make(map[string][]transcriptEntry)
	for _, assistant := range chainAssistants {
		mid := assistantMessageID(assistant)
		if mid == "" || processed[mid] {
			continue
		}
		processed[mid] = true

		group := siblingsByMessageID[mid]
		if group == nil {
			group = []transcriptEntry{assistant}
		}
		memberUUIDs := make(map[string]bool, len(group))
		for _, m := range group {
			memberUUIDs[entryUUID(m)] = true
		}
		var orphanedSiblings []transcriptEntry
		for _, m := range group {
			if !seen[entryUUID(m)] {
				orphanedSiblings = append(orphanedSiblings, m)
			}
		}
		var orphanedResults, strays []transcriptEntry
		collected := make(map[string]bool)
		for _, member := range group {
			for _, result := range resultsByAssistant[entryUUID(member)] {
				ruid := entryUUID(result)
				if seen[ruid] || collected[ruid] {
					continue
				}
				collected[ruid] = true
				if parent, _ := result["parentUuid"].(string); memberUUIDs[parent] {
					orphanedResults = append(orphanedResults, result)
				} else {
					strays = append(strays, result)
				}
			}
		}

		if len(strays) > 0 {
			if answeredOnChain == nil {
				answeredOnChain = make(map[string]bool)
				for _, e := range chain {
					for _, id := range contentBlockIDs(e, "tool_result", "tool_use_id") {
						answeredOnChain[id] = true
					}
				}
				filePosition = make(map[string]int, len(order))
				for i, uid := range order {
					filePosition[uid] = i
				}
			}
			answered := make(map[string]bool, len(answeredOnChain))
			for k := range answeredOnChain {
				answered[k] = true
			}
			for _, r := range orphanedResults {
				for _, id := range contentBlockIDs(r, "tool_result", "tool_use_id") {
					answered[id] = true
				}
			}
			sort.SliceStable(strays, func(i, j int) bool {
				return filePosition[entryUUID(strays[i])] < filePosition[entryUUID(strays[j])]
			})
			for _, result := range strays {
				callIDs := contentBlockIDs(result, "tool_result", "tool_use_id")
				answersOpenCall := false
				for _, callID := range callIDs {
					owner := callOwner[callID]
					if !answered[callID] && owner != nil && memberUUIDs[entryUUID(owner)] {
						answersOpenCall = true
						break
					}
				}
				if !answersOpenCall {
					continue
				}
				for _, id := range callIDs {
					answered[id] = true
				}
				orphanedResults = append(orphanedResults, result)
			}
		}

		if len(orphanedSiblings) == 0 && len(orphanedResults) == 0 {
			continue
		}

		// Timestamp order keeps content-block and completion order; the sort
		// is stable, so ties keep file order / call order.
		sort.SliceStable(orphanedSiblings, func(i, j int) bool {
			return timestampSortKey(orphanedSiblings[i]) < timestampSortKey(orphanedSiblings[j])
		})
		sort.SliceStable(orphanedResults, func(i, j int) bool {
			return timestampSortKey(orphanedResults[i]) < timestampSortKey(orphanedResults[j])
		})
		recovered := append(orphanedSiblings, orphanedResults...)
		for _, e := range recovered {
			seen[entryUUID(e)] = true
		}
		inserts[entryUUID(anchorByMessageID[mid])] = recovered
	}

	if len(inserts) == 0 {
		return chain
	}
	result := make([]transcriptEntry, 0, len(chain))
	for _, e := range chain {
		result = append(result, e)
		result = append(result, inserts[entryUUID(e)]...)
	}
	return result
}

// ---------------------------------------------------------------------------
// Subagent transcripts
// ---------------------------------------------------------------------------

// resolveSessionFilePath resolves the on-disk path of a session JSONL file.
// When directory is set, looks in that project directory and its git
// worktrees; otherwise searches all project directories. Returns "" if not
// found.
func resolveSessionFilePath(sessionID, directory string) string {
	path, _ := findSessionFileWithDir(sessionID, directory)
	return path
}

// resolveSubagentsDir returns <projectDir>/<sessionID>/subagents for the
// session, or "" if the session cannot be found.
func resolveSubagentsDir(sessionID, directory string) string {
	resolved := resolveSessionFilePath(sessionID, directory)
	if resolved == "" {
		return ""
	}
	return filepath.Join(strings.TrimSuffix(resolved, ".jsonl"), "subagents")
}

type agentFile struct {
	agentID string
	path    string
}

// collectAgentFiles recursively collects agent-*.jsonl files from baseDir.
// Subagent transcripts may live directly in subagents/ or in nested
// subdirectories such as subagents/workflows/<runId>/.
func collectAgentFiles(baseDir string) []agentFile {
	var results []agentFile
	var walk func(dir string)
	walk = func(dir string) {
		entries, err := os.ReadDir(dir)
		if err != nil {
			return
		}
		// os.ReadDir returns entries sorted by name.
		for _, e := range entries {
			name := e.Name()
			full := filepath.Join(dir, name)
			if e.Type().IsRegular() && strings.HasPrefix(name, "agent-") && strings.HasSuffix(name, ".jsonl") {
				results = append(results, agentFile{
					agentID: strings.TrimSuffix(strings.TrimPrefix(name, "agent-"), ".jsonl"),
					path:    full,
				})
			} else if e.IsDir() {
				walk(full)
			}
		}
	}
	walk(baseDir)
	return results
}

// buildSubagentChain builds the conversation chain for a subagent
// transcript: find the last user/assistant entry and walk parentUuid links
// back to the root.
func buildSubagentChain(entries []transcriptEntry) []transcriptEntry {
	if len(entries) == 0 {
		return nil
	}
	byUUID := make(map[string]transcriptEntry, len(entries))
	for _, e := range entries {
		byUUID[entryUUID(e)] = e
	}
	var leaf transcriptEntry
	for i := len(entries) - 1; i >= 0; i-- {
		if t, _ := entries[i]["type"].(string); t == "user" || t == "assistant" {
			leaf = entries[i]
			break
		}
	}
	if leaf == nil {
		return nil
	}
	var chain []transcriptEntry
	seen := make(map[string]bool)
	for cur := leaf; cur != nil; {
		uid := entryUUID(cur)
		if seen[uid] {
			break
		}
		seen[uid] = true
		chain = append(chain, cur)
		parent, _ := cur["parentUuid"].(string)
		if parent == "" {
			break
		}
		cur = byUUID[parent]
	}
	for i, j := 0, len(chain)-1; i < j; i, j = i+1, j-1 {
		chain[i], chain[j] = chain[j], chain[i]
	}
	return chain
}

// ListSubagents lists subagent IDs for a session by scanning
// ~/.claude/projects/<project>/<sessionId>/subagents/ (including nested
// subdirectories such as workflows/<runId>/). When directory is empty, all
// project directories are searched. Returns nil if the session is not found,
// the sessionID is not a valid UUID, or the session has no subagents.
func ListSubagents(sessionID, directory string) []string {
	if validateUUID(sessionID) == "" {
		return nil
	}
	dir := resolveSubagentsDir(sessionID, directory)
	if dir == "" {
		return nil
	}
	var ids []string
	for _, f := range collectAgentFiles(dir) {
		ids = append(ids, f.agentID)
	}
	return ids
}

// GetSubagentMessages reads a subagent's conversation messages from its JSONL
// transcript, in chronological order. Each message's ParentToolUseID is the
// id of the Agent tool_use in the parent session that spawned the subagent
// (and ParentAgentID the spawning subagent, for nested subagents), read from
// the agent-<agentId>.meta.json sidecar; both are empty if the sidecar is
// missing or unusable. limit == 0 means unlimited.
func GetSubagentMessages(sessionID, agentID, directory string, limit, offset int) []*SessionMessage {
	if validateUUID(sessionID) == "" || agentID == "" {
		return nil
	}
	dir := resolveSubagentsDir(sessionID, directory)
	if dir == "" {
		return nil
	}
	var match string
	for _, f := range collectAgentFiles(dir) {
		if f.agentID == agentID {
			match = f.path
			break
		}
	}
	if match == "" {
		return nil
	}
	content, err := os.ReadFile(match)
	if err != nil || len(content) == 0 {
		return nil
	}
	meta, _ := readAgentMetadataSidecar(match)
	parentToolUseID, parentAgentID := parentIDsFromAgentMetadata(meta)
	return entriesToSubagentMessages(parseTranscriptEntries(string(content)), limit, offset, parentToolUseID, parentAgentID)
}

// agentMetadataSidecarPath maps agent-<id>.jsonl to agent-<id>.meta.json in
// the same directory.
func agentMetadataSidecarPath(transcriptPath string) string {
	return strings.TrimSuffix(transcriptPath, ".jsonl") + ".meta.json"
}

// readAgentMetadataSidecar reads the .meta.json sidecar beside a subagent
// transcript. Returns nil (and no error) when the sidecar is missing, not
// valid JSON, or not a JSON object; other read errors are returned.
func readAgentMetadataSidecar(transcriptPath string) (map[string]any, error) {
	data, err := os.ReadFile(agentMetadataSidecarPath(transcriptPath))
	if err != nil {
		if errors.Is(err, fs.ErrNotExist) {
			return nil, nil
		}
		return nil, err
	}
	var meta map[string]any
	if err := json.Unmarshal(data, &meta); err != nil {
		return nil, nil
	}
	return meta, nil
}

// splitAgentMetadata separates the synthetic agent_metadata entries from
// transcript lines. A subagent's SessionStore stream carries its .meta.json
// sidecar as {"type": "agent_metadata", ...} entries; the last one wins.
func splitAgentMetadata(entries []SessionStoreEntry) (map[string]any, []SessionStoreEntry) {
	var metadata map[string]any
	transcript := make([]SessionStoreEntry, 0, len(entries))
	for _, e := range entries {
		if t, _ := e["type"].(string); t == "agent_metadata" {
			metadata = e
			continue
		}
		transcript = append(transcript, e)
	}
	return metadata, transcript
}

// parentIDsFromAgentMetadata extracts (toolUseId, parentAgentId) from an
// agent metadata object.
func parentIDsFromAgentMetadata(meta map[string]any) (string, string) {
	if meta == nil {
		return "", ""
	}
	toolUseID, _ := meta["toolUseId"].(string)
	parentAgentID, _ := meta["parentAgentId"].(string)
	return toolUseID, parentAgentID
}

// entriesToSubagentMessages builds the subagent chain from parsed entries
// and applies paging. Every message shares the same parent ids.
func entriesToSubagentMessages(entries []transcriptEntry, limit, offset int, parentToolUseID, parentAgentID string) []*SessionMessage {
	chain := buildSubagentChain(entries)
	var messages []*SessionMessage
	for _, e := range chain {
		if t, _ := e["type"].(string); t == "user" || t == "assistant" {
			messages = append(messages, toSessionMessage(e, parentToolUseID, parentAgentID))
		}
	}
	return pageMessages(messages, limit, offset)
}
