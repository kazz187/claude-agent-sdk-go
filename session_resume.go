package claudeagent

// Materialize a SessionStore-backed resume into a temp CLAUDE_CONFIG_DIR.
//
// When Resume (or ContinueConversation) is paired with SessionStore, the
// session JSONL almost certainly does not exist on local disk — it lives in
// the external store. The CLI subprocess only knows how to resume from a
// local file, so this loads the session from the store, writes it to a
// temporary directory laid out like ~/.claude/, and the caller points the
// subprocess at it via CLAUDE_CONFIG_DIR.
//
// Ported from claude-agent-sdk-python/_internal/session_resume.py.

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"maps"
	"os"
	"os/exec"
	"os/user"
	"path/filepath"
	"runtime"
	"sort"
	"strings"
	"time"
)

const (
	defaultLoadTimeout = 60 * time.Second
	// keychainServiceName is the default macOS Keychain service name for
	// OAuth credentials when CLAUDE_CONFIG_DIR is unset.
	keychainServiceName = "Claude Code-credentials"
	// secureStorageDirEnv names the config dir whose OS credential store entry
	// the CLI uses, when it differs from CLAUDE_CONFIG_DIR.
	secureStorageDirEnv = "CLAUDE_SECURESTORAGE_CONFIG_DIR"
)

// resumeSettingsStrippedKeys are user-settings keys that only misbehave under
// the redirected CLAUDE_CONFIG_DIR: plugin declarations reconcile against the
// always-empty temp plugin cache.
var resumeSettingsStrippedKeys = []string{"enabledPlugins", "extraKnownMarketplaces"}

// materializedResume is the result of materializeResumeSession.
type materializedResume struct {
	// configDir is a temporary directory laid out like ~/.claude/.
	configDir string
	// resumeSessionID is the session ID to pass as --resume.
	resumeSessionID string
}

// cleanup removes configDir (best-effort). Call it after the subprocess exits.
func (m *materializedResume) cleanup() {
	if m == nil {
		return
	}
	rmtreeWithRetry(m.configDir)
}

// applyMaterializedOptions returns a copy of options repointed at the
// materialized temp config dir: CLAUDE_CONFIG_DIR in Env, Resume set to the
// materialized session id, and ContinueConversation cleared. It also sets
// CLAUDE_SECURESTORAGE_CONFIG_DIR (unless the caller did) so the CLI still
// finds its login in the OS credential store.
func applyMaterializedOptions(options ClaudeAgentOptions, m *materializedResume) ClaudeAgentOptions {
	env := make(map[string]string, len(options.Env)+1)
	maps.Copy(env, options.Env)
	env["CLAUDE_CONFIG_DIR"] = m.configDir
	if _, ok := options.Env[secureStorageDirEnv]; !ok {
		// Either variable in options.Env beats an inherited one, so an
		// inherited value can't select a different account's login.
		if dir, ok := options.Env["CLAUDE_CONFIG_DIR"]; ok {
			env[secureStorageDirEnv] = dir
		} else if _, ok := os.LookupEnv(secureStorageDirEnv); !ok {
			// "" selects the default entry, used when CLAUDE_CONFIG_DIR is unset.
			env[secureStorageDirEnv] = os.Getenv("CLAUDE_CONFIG_DIR")
		}
	}
	options.Env = env
	options.Resume = m.resumeSessionID
	options.ContinueConversation = false
	return options
}

// buildMirrorBatcher constructs the transcript mirror batcher for a session.
// projectsDir resolves to the materialized temp dir when present (so file
// path → key resolution matches what the subprocess writes), otherwise to
// the projects directory under the effective CLAUDE_CONFIG_DIR.
func buildMirrorBatcher(store SessionStore, m *materializedResume, env map[string]string, onError func(*SessionKey, string), flushMode SessionStoreFlushMode) *transcriptMirrorBatcher {
	projectsDir := getProjectsDirFor(env)
	if m != nil {
		projectsDir = filepath.Join(m.configDir, "projects")
	}
	return newTranscriptMirrorBatcher(store, projectsDir, onError, flushMode)
}

// materializeResumeSession loads a session from options.SessionStore and
// writes it to a temp dir.
//
// Returns nil when no materialization is needed (no store, no
// resume/continue, the store has no entries, or the resolved session ID is
// not a valid UUID) — the caller falls through to the normal resume path.
// For ContinueConversation that means a fresh session.
func materializeResumeSession(ctx context.Context, options *ClaudeAgentOptions) (*materializedResume, error) {
	store := options.SessionStore
	if store == nil {
		return nil, nil
	}
	if options.Resume == "" && !options.ContinueConversation {
		return nil, nil
	}

	timeout := options.LoadTimeout
	if timeout <= 0 {
		timeout = defaultLoadTimeout
	}
	projectKey := ProjectKeyForDirectory(options.Cwd)

	var sessionID string
	var entries []SessionStoreEntry
	var err error
	if options.Resume != "" {
		// The session ID is used as a path component; reject anything that
		// isn't a UUID.
		if validateUUID(options.Resume) == "" {
			return nil, nil
		}
		sessionID, entries, err = loadResumeCandidate(ctx, store, projectKey, options.Resume, timeout)
	} else {
		sessionID, entries, err = resolveContinueCandidate(ctx, store, projectKey, timeout)
	}
	if err != nil {
		return nil, err
	}
	if sessionID == "" {
		return nil, nil
	}

	tmpBase, err := os.MkdirTemp("", "claude-resume-")
	if err != nil {
		return nil, fmt.Errorf("failed to create resume config dir: %w", err)
	}
	if err := populateResumeDir(ctx, store, options, tmpBase, projectKey, sessionID, entries, timeout); err != nil {
		// tmpBase may already hold a .credentials.json copy; remove it.
		rmtreeWithRetry(tmpBase)
		return nil, err
	}
	return &materializedResume{configDir: tmpBase, resumeSessionID: sessionID}, nil
}

func populateResumeDir(ctx context.Context, store SessionStore, options *ClaudeAgentOptions, tmpBase, projectKey, sessionID string, entries []SessionStoreEntry, timeout time.Duration) error {
	projectDir := filepath.Join(tmpBase, "projects", projectKey)
	if err := os.MkdirAll(projectDir, 0o700); err != nil {
		return err
	}
	if err := writeJSONL(filepath.Join(projectDir, sessionID+".jsonl"), entries); err != nil {
		return err
	}
	// Copy auth config from the caller's effective config locations so the
	// subprocess can authenticate. Missing files are fine (API-key auth).
	copyAuthFiles(tmpBase, options.Env)

	if lister, ok := store.(SessionStoreSubkeyLister); ok {
		if err := materializeSubkeys(ctx, store, lister, projectDir, projectKey, sessionID, timeout); err != nil {
			return err
		}
	}
	return nil
}

// rmtreeWithRetry removes path, retrying a few times on transient errors
// (Windows AV/indexer briefly holding a handle). Never fails.
func rmtreeWithRetry(path string) {
	if path == "" {
		return
	}
	for range 4 {
		if err := os.RemoveAll(path); err == nil {
			return
		}
		time.Sleep(100 * time.Millisecond)
	}
	_ = os.RemoveAll(path)
}

// callWithTimeout runs fn with a deadline, giving up after timeout even if
// fn ignores context cancellation, and wraps failures with context.
func callWithTimeout[T any](ctx context.Context, timeout time.Duration, what string, fn func(ctx context.Context) (T, error)) (T, error) {
	ctx, cancel := context.WithTimeout(ctx, timeout)
	defer cancel()
	type result struct {
		v   T
		err error
	}
	done := make(chan result, 1)
	go func() {
		defer func() {
			if r := recover(); r != nil {
				var zero T
				done <- result{zero, fmt.Errorf("panic: %v", r)}
			}
		}()
		v, err := fn(ctx)
		done <- result{v, err}
	}()
	var zero T
	select {
	case r := <-done:
		if r.err != nil {
			if errors.Is(r.err, context.DeadlineExceeded) {
				return zero, fmt.Errorf("%s timed out after %dms during resume materialization", what, timeout.Milliseconds())
			}
			return zero, fmt.Errorf("%s failed during resume materialization: %w", what, r.err)
		}
		return r.v, nil
	case <-ctx.Done():
		if errors.Is(ctx.Err(), context.DeadlineExceeded) {
			return zero, fmt.Errorf("%s timed out after %dms during resume materialization", what, timeout.Milliseconds())
		}
		return zero, fmt.Errorf("%s failed during resume materialization: %w", what, ctx.Err())
	}
}

func loadResumeCandidate(ctx context.Context, store SessionStore, projectKey, sessionID string, timeout time.Duration) (string, []SessionStoreEntry, error) {
	entries, err := callWithTimeout(ctx, timeout, fmt.Sprintf("SessionStore.Load() for session %s", sessionID),
		func(ctx context.Context) ([]SessionStoreEntry, error) {
			return store.Load(ctx, SessionKey{ProjectKey: projectKey, SessionID: sessionID})
		})
	if err != nil {
		return "", nil, err
	}
	if len(entries) == 0 {
		return "", nil, nil
	}
	return sessionID, entries, nil
}

// resolveContinueCandidate picks the most-recently-modified non-sidechain
// session. Sidechain transcripts are mirrored as ordinary top-level keys and
// often have the highest mtime, so walk newest→oldest, skipping them.
func resolveContinueCandidate(ctx context.Context, store SessionStore, projectKey string, timeout time.Duration) (string, []SessionStoreEntry, error) {
	lister, ok := store.(SessionStoreLister)
	if !ok {
		return "", nil, errors.New("ContinueConversation with SessionStore requires the store to implement SessionStoreLister (ListSessions)")
	}
	sessions, err := callWithTimeout(ctx, timeout, "SessionStore.ListSessions()",
		func(ctx context.Context) ([]SessionStoreListEntry, error) {
			return lister.ListSessions(ctx, projectKey)
		})
	if err != nil {
		return "", nil, err
	}
	sorted := append([]SessionStoreListEntry(nil), sessions...)
	sort.SliceStable(sorted, func(i, j int) bool { return sorted[i].Mtime > sorted[j].Mtime })
	for _, cand := range sorted {
		if validateUUID(cand.SessionID) == "" {
			continue
		}
		sid, entries, err := loadResumeCandidate(ctx, store, projectKey, cand.SessionID, timeout)
		if err != nil {
			return "", nil, err
		}
		if sid == "" {
			continue
		}
		if b, _ := entries[0]["isSidechain"].(bool); b {
			continue
		}
		return sid, entries, nil
	}
	return "", nil, nil
}

// writeJSONL writes entries as one JSON line each to path (mode 0600).
func writeJSONL(path string, entries []SessionStoreEntry) error {
	if err := os.MkdirAll(filepath.Dir(path), 0o700); err != nil {
		return err
	}
	var buf bytes.Buffer
	for _, e := range entries {
		line, err := marshalEntryTypeFirst(e)
		if err != nil {
			return err
		}
		buf.Write(line)
		buf.WriteByte('\n')
	}
	return os.WriteFile(path, buf.Bytes(), 0o600)
}

// copyAuthFiles seeds tmpBase with the caller's auth and user config:
// .credentials.json (refreshToken redacted), .claude.json, and user
// settings.json / cowork_settings.json (plugin declarations stripped).
func copyAuthFiles(tmpBase string, optEnv map[string]string) {
	callerConfigDir := optEnv["CLAUDE_CONFIG_DIR"]
	if callerConfigDir == "" {
		callerConfigDir = os.Getenv("CLAUDE_CONFIG_DIR")
	}
	sourceConfigDir := callerConfigDir
	if sourceConfigDir == "" {
		home, _ := os.UserHomeDir()
		sourceConfigDir = filepath.Join(home, ".claude")
	}

	var credsJSON []byte
	if b := readIfPresent(filepath.Join(sourceConfigDir, ".credentials.json")); b != nil {
		credsJSON = b
	}

	// macOS keeps OAuth tokens in the Keychain by default. Redirecting
	// CLAUDE_CONFIG_DIR changes the Keychain service-name suffix, so on CLIs
	// that predate CLAUDE_SECURESTORAGE_CONFIG_DIR the subprocess's lookup
	// misses and falls back to
	// ${tmpBase}/.credentials.json. Populate that file from the parent's
	// Keychain unless env-based auth or a custom config dir is in play.
	envSet := func(k string) bool { return optEnv[k] != "" || os.Getenv(k) != "" }
	if callerConfigDir == "" && !envSet("ANTHROPIC_API_KEY") && !envSet("CLAUDE_CODE_OAUTH_TOKEN") {
		if keychain := readKeychainCredentials(); keychain != nil {
			credsJSON = keychain
		}
	}
	writeRedactedCredentials(credsJSON, filepath.Join(tmpBase, ".credentials.json"))

	claudeJSONSrc := filepath.Join(callerConfigDir, ".claude.json")
	if callerConfigDir == "" {
		home, _ := os.UserHomeDir()
		claudeJSONSrc = filepath.Join(home, ".claude.json")
	}
	copyIfPresent(claudeJSONSrc, filepath.Join(tmpBase, ".claude.json"), nil)

	// User settings carry apiKeyHelper plus env/hooks/permissions; without
	// them an apiKeyHelper-only host fails with "Not logged in".
	for _, name := range []string{"settings.json", "cowork_settings.json"} {
		copyIfPresent(filepath.Join(sourceConfigDir, name), filepath.Join(tmpBase, name), stripSettingsForResume)
	}
}

// stripSettingsForResume drops settings keys that misbehave under a
// redirected config dir, plus env.CLAUDE_CONFIG_DIR. Content that doesn't
// parse as a JSON object is returned untouched.
func stripSettingsForResume(content []byte) []byte {
	trimmed := bytes.TrimPrefix(content, []byte("\xef\xbb\xbf"))
	var parsed map[string]any
	if err := json.Unmarshal(trimmed, &parsed); err != nil || parsed == nil {
		return content
	}
	stripped := false
	for _, key := range resumeSettingsStrippedKeys {
		if _, ok := parsed[key]; ok {
			delete(parsed, key)
			stripped = true
		}
	}
	if envBlock, ok := parsed["env"].(map[string]any); ok {
		if _, ok := envBlock["CLAUDE_CONFIG_DIR"]; ok {
			delete(envBlock, "CLAUDE_CONFIG_DIR")
			stripped = true
		}
	}
	if !stripped {
		return content
	}
	out, err := json.Marshal(parsed)
	if err != nil {
		return content
	}
	return out
}

// writeRedactedCredentials writes creds with claudeAiOauth.refreshToken
// removed, so the resumed subprocess cannot consume the parent's single-use
// refresh token.
func writeRedactedCredentials(creds []byte, dst string) {
	if creds == nil {
		return
	}
	out := creds
	var data map[string]any
	if err := json.Unmarshal(creds, &data); err == nil {
		if oauth, ok := data["claudeAiOauth"].(map[string]any); ok {
			if _, has := oauth["refreshToken"]; has {
				delete(oauth, "refreshToken")
				if b, err := json.Marshal(data); err == nil {
					out = b
				}
			}
		}
	}
	_ = os.WriteFile(dst, out, 0o600)
}

// readIfPresent reads a regular file, or returns nil. A missing source is
// skipped silently; any other failure is logged and skipped.
func readIfPresent(src string) []byte {
	info, err := os.Stat(src)
	if err != nil {
		if !errors.Is(err, os.ErrNotExist) {
			logger().Warn("claudeagent: [SessionStore] resume: skipping file", "path", src, "error", err)
		}
		return nil
	}
	if !info.Mode().IsRegular() {
		logger().Warn("claudeagent: [SessionStore] resume: skipping file (not a regular file)", "path", src)
		return nil
	}
	b, err := os.ReadFile(src)
	if err != nil {
		logger().Warn("claudeagent: [SessionStore] resume: skipping file", "path", src, "error", err)
		return nil
	}
	return b
}

func copyIfPresent(src, dst string, transform func([]byte) []byte) {
	content := readIfPresent(src)
	if content == nil {
		return
	}
	if transform != nil {
		content = transform(content)
	}
	if err := os.WriteFile(dst, content, 0o600); err != nil {
		_ = os.Remove(dst)
		logger().Warn("claudeagent: [SessionStore] resume: skipping file", "path", src, "error", err)
	}
}

// readKeychainCredentials reads OAuth credentials JSON from the macOS
// Keychain (default service name). Best-effort; nil on any error or on
// other platforms.
func readKeychainCredentials() []byte {
	if runtime.GOOS != "darwin" {
		return nil
	}
	username := os.Getenv("USER")
	if username == "" {
		if u, err := user.Current(); err == nil {
			username = u.Username
		} else {
			username = "claude-code-user"
		}
	}
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	out, err := exec.CommandContext(ctx, "security", "find-generic-password",
		"-a", username, "-w", "-s", keychainServiceName).Output()
	if err != nil {
		return nil
	}
	out = bytes.TrimSpace(out)
	if len(out) == 0 {
		return nil
	}
	return out
}

// materializeSubkeys loads and writes all subagent transcripts/metadata
// under sessionID.
func materializeSubkeys(ctx context.Context, store SessionStore, lister SessionStoreSubkeyLister, projectDir, projectKey, sessionID string, timeout time.Duration) error {
	sessionDir := filepath.Join(projectDir, sessionID)
	subkeys, err := callWithTimeout(ctx, timeout, fmt.Sprintf("SessionStore.ListSubkeys() for session %s", sessionID),
		func(ctx context.Context) ([]string, error) {
			return lister.ListSubkeys(ctx, SessionListSubkeysKey{ProjectKey: projectKey, SessionID: sessionID})
		})
	if errors.Is(err, ErrNotImplemented) {
		return nil
	}
	if err != nil {
		return err
	}
	for _, subpath := range subkeys {
		// Subpaths come from an external store and are used as filesystem
		// path components; reject anything that would escape sessionDir.
		if !isSafeSubpath(subpath, sessionDir) {
			logger().Warn("claudeagent: [SessionStore] skipping unsafe subpath from ListSubkeys", "subpath", subpath)
			continue
		}
		key := SessionKey{ProjectKey: projectKey, SessionID: sessionID, Subpath: subpath}
		subEntries, err := callWithTimeout(ctx, timeout, fmt.Sprintf("SessionStore.Load() for session %s subpath %s", sessionID, subpath),
			func(ctx context.Context) ([]SessionStoreEntry, error) {
				return store.Load(ctx, key)
			})
		if err != nil {
			return err
		}
		if len(subEntries) == 0 {
			continue
		}

		// agent_metadata entries describe the .meta.json sidecar (last one
		// wins); everything else is a transcript line.
		metadata, transcript := splitAgentMetadata(subEntries)
		subFile := filepath.Join(sessionDir, filepath.FromSlash(subpath)) + ".jsonl"
		if len(transcript) > 0 {
			if err := writeJSONL(subFile, transcript); err != nil {
				return err
			}
		}
		if metadata != nil {
			meta := make(map[string]any, len(metadata))
			for k, v := range metadata {
				if k != "type" {
					meta[k] = v
				}
			}
			metaFile := agentMetadataSidecarPath(subFile)
			if err := os.MkdirAll(filepath.Dir(metaFile), 0o700); err != nil {
				return err
			}
			b, err := json.Marshal(meta)
			if err != nil {
				return err
			}
			if err := os.WriteFile(metaFile, b, 0o600); err != nil {
				return err
			}
		}
	}
	return nil
}

// isSafeSubpath rejects subpaths that are empty, absolute, drive-prefixed,
// contain "." or ".." components or NUL, or escape sessionDir.
func isSafeSubpath(subpath, sessionDir string) bool {
	if subpath == "" {
		return false
	}
	if filepath.IsAbs(subpath) || strings.HasPrefix(subpath, "/") || strings.HasPrefix(subpath, `\`) {
		return false
	}
	// Drive-prefixed subpaths (C:foo) are never legitimate store keys.
	if len(subpath) >= 2 && subpath[1] == ':' {
		return false
	}
	for _, part := range strings.FieldsFunc(subpath, func(r rune) bool { return r == '/' || r == '\\' }) {
		if part == "." || part == ".." {
			return false
		}
	}
	if strings.ContainsRune(subpath, 0) {
		return false
	}
	base, err := filepath.Abs(sessionDir)
	if err != nil {
		return false
	}
	target, err := filepath.Abs(filepath.Join(sessionDir, filepath.FromSlash(subpath)) + ".jsonl")
	if err != nil {
		return false
	}
	rel, err := filepath.Rel(base, target)
	if err != nil || rel == ".." || strings.HasPrefix(rel, ".."+string(filepath.Separator)) {
		return false
	}
	return true
}
