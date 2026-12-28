package claudeagent

// Combining ClaudeAgentOptions.Sandbox and Ultracode with
// ClaudeAgentOptions.Settings.
//
// Ported from claude-agent-sdk-python/_internal/transport/subprocess_cli.py.

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"maps"
	"os"
	"path/filepath"
	"regexp"
	"runtime"
	"slices"
	"strings"
)

// sandboxCombinedLists are the lists in a sandbox block, by dotted path, that
// the Sandbox option adds to instead of replacing. The option's value replaces
// every other list, since combining an allow-list, excludedCommands or an
// ignoreViolations entry's list would allow, exempt or hide more than the
// option chose.
var sandboxCombinedLists = map[string]bool{
	"filesystem.denyRead":   true,
	"filesystem.denyWrite":  true,
	"network.deniedDomains": true,
	"credentials.files":     true,
	"credentials.envVars":   true,
}

// sandboxReplacedWhole are nested objects the Sandbox option replaces whole
// instead of merging key by key: each describes one command, or one
// certificate and key pair, so mixing halves from two places would be wrong.
var sandboxReplacedWhole = map[string]bool{"ripgrep": true, "network.tlsTerminate": true}

// mergesSettings reports whether an option has to be merged into the
// settings, which are then sent as JSON text.
func (t *SubprocessTransport) mergesSettings() bool {
	return t.options.Sandbox != nil || t.options.Ultracode
}

// buildSettingsValue builds the --settings value, merging the sandbox and
// ultracode settings in if provided. Settings that can't be loaded are an error: launching
// without them would drop the caller's permission rules and hooks.
//
// With either set, ExtraArgs["settings"] is used when Settings is empty, and
// buildCommand does not send it as a flag of its own: Claude Code reads only
// the last --settings flag, so a second one would replace this value.
func (t *SubprocessTransport) buildSettingsValue() (string, error) {
	settings := t.options.Settings
	if !t.mergesSettings() {
		return settings, nil
	}
	if settings == "" {
		if extra := t.options.ExtraArgs["settings"]; extra != nil {
			settings = *extra
		}
	}

	var option map[string]any
	var err error
	if t.options.Sandbox != nil {
		if option, err = toJSONObject(t.options.Sandbox); err != nil {
			return "", NewCLIConnectionError("failed to load settings", err)
		}
	}

	obj := map[string]any{}
	settingsFile := ""
	if settings = strings.TrimSpace(settings); settings != "" {
		raw := []byte(settings)
		if !strings.HasPrefix(settings, "{") || !strings.HasSuffix(settings, "}") {
			// A file path. Read it as the CLI does: relative to its cwd,
			// with or without a BOM.
			raw, settingsFile, err = readSettingsFile(settings, t.options.Cwd)
			if err != nil {
				return "", err
			}
		}
		if obj, err = decodeJSONObject(raw); err != nil {
			return "", NewCLIConnectionError("failed to load settings", err)
		}
		if settingsFile != "" {
			makePathsAbsolute(obj, filepath.Dir(settingsFile), option)
		}
	}
	if option != nil {
		obj["sandbox"] = mergeSandboxSettings(obj["sandbox"], option, t.homeDir())
	}
	if t.options.Ultracode {
		obj["ultracode"] = true
	}
	if settingsFile != "" {
		t.protectSettingsFile(obj, settingsFile)
	}

	data, err := json.Marshal(obj)
	if err != nil {
		return "", NewCLIConnectionError("failed to load settings", err)
	}
	return string(data), nil
}

// readSettingsFile reads a settings file and returns its contents and its
// resolved absolute path.
func readSettingsFile(path, cwd string) ([]byte, string, error) {
	shown := path
	if !filepath.IsAbs(path) && cwd != "" {
		path = filepath.Join(cwd, path)
	}
	data, err := os.ReadFile(path)
	if err != nil {
		var pathErr *fs.PathError
		if strings.Contains(shown, "{") && errors.As(err, &pathErr) {
			// Probably malformed inline JSON, which can hold secrets. The
			// error quotes it as the file name, so leave that out.
			err = pathErr.Err
		}
		return nil, "", NewCLIConnectionError("failed to load settings", err)
	}
	resolved, err := filepath.Abs(path)
	if err != nil {
		return nil, "", NewCLIConnectionError("failed to load settings", err)
	}
	if real, err := filepath.EvalSymlinks(resolved); err == nil {
		resolved = real
	}
	return bytes.TrimPrefix(data, []byte("\xef\xbb\xbf")), resolved, nil
}

// homeDir is what "~" stands for in the CLI subprocess.
func (t *SubprocessTransport) homeDir() string {
	name := "HOME"
	if runtime.GOOS == "windows" {
		name = "USERPROFILE"
	}
	if home := t.options.Env[name]; home != "" {
		return home
	}
	if home, err := os.UserHomeDir(); err == nil && home != "" {
		return home
	}
	return "~"
}

// decodeJSONObject decodes a JSON object, keeping numbers as written.
func decodeJSONObject(raw []byte) (map[string]any, error) {
	if !json.Valid(raw) {
		var v any
		return nil, json.Unmarshal(raw, &v)
	}
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.UseNumber()
	var v any
	if err := dec.Decode(&v); err != nil {
		return nil, err
	}
	obj, ok := v.(map[string]any)
	if !ok {
		return nil, errors.New("settings must contain a JSON object")
	}
	return obj, nil
}

func toJSONObject(v any) (map[string]any, error) {
	raw, err := json.Marshal(v)
	if err != nil {
		return nil, err
	}
	return decodeJSONObject(raw)
}

// combineSandboxLists returns base followed by option, dropping repeated
// strings. Other entries, such as credential objects, are all kept.
func combineSandboxLists(base, option []any) []any {
	combined := make([]any, 0, len(base)+len(option))
	seen := map[string]bool{}
	for _, entry := range slices.Concat(base, option) {
		if s, ok := entry.(string); ok {
			if seen[s] {
				continue
			}
			seen[s] = true
		}
		combined = append(combined, entry)
	}
	return combined
}

// mergeSandboxBlock merges the Sandbox option over the settings' sandbox
// block. A base that is not an object counts as empty.
func mergeSandboxBlock(base any, option map[string]any, path string) map[string]any {
	merged := map[string]any{}
	if b, ok := base.(map[string]any); ok {
		maps.Copy(merged, b)
	}
	for key, value := range option {
		keyPath := key
		if path != "" {
			keyPath = path + "." + key
		}
		switch v := value.(type) {
		case []any:
			if existing, ok := merged[key].([]any); ok && sandboxCombinedLists[keyPath] {
				value = combineSandboxLists(existing, v)
			}
		case map[string]any:
			if existing, ok := merged[key].(map[string]any); ok && !sandboxReplacedWhole[keyPath] {
				value = mergeSandboxBlock(existing, v, keyPath)
			}
		}
		merged[key] = value
	}
	return merged
}

// mergeSandboxSettings combines the settings' sandbox block with the Sandbox
// option, dropping values from the settings that would defeat the option.
func mergeSandboxSettings(base any, option map[string]any, home string) map[string]any {
	merged := mergeSandboxBlock(base, option, "")

	optionFS, _ := option["filesystem"].(map[string]any)
	mergedFS, _ := merged["filesystem"].(map[string]any)
	credentials, _ := option["credentials"].(map[string]any)
	files, _ := credentials["files"].([]any)
	// Entries with mode "mask" count too: Claude Code denies reads instead
	// when it can't mask the path.
	configuresFS := optionFS != nil || credentials["preset"] == "standard" || len(files) > 0
	_, setsDisabled := optionFS["disabled"]
	// Claude Code would otherwise turn off filesystem isolation and its denies.
	if configuresFS && !setsDisabled && mergedFS["disabled"] == true {
		delete(mergedFS, "disabled")
	}

	if denyRead, ok := optionFS["denyRead"].([]any); ok {
		_, setsAllowRead := optionFS["allowRead"]
		if allowRead, ok := mergedFS["allowRead"].([]any); ok && !setsAllowRead {
			var denied []string
			for _, p := range denyRead {
				if s, ok := p.(string); ok {
					denied = append(denied, comparablePath(s, home))
				}
			}
			kept := []any{}
			for _, entry := range allowRead {
				if s, ok := entry.(string); !ok || !reopensAny(comparablePath(s, home), denied) {
					kept = append(kept, entry)
				}
			}
			mergedFS["allowRead"] = kept
		}
	}

	if optionNet, ok := option["network"].(map[string]any); ok {
		mergedNet, _ := merged["network"].(map[string]any)
		_, setsAllowed := optionNet["allowedDomains"]
		deniedDomains, _ := optionNet["deniedDomains"].([]any)
		// Traffic to the settings' own proxy would otherwise skip these lists.
		if setsAllowed || len(deniedDomains) > 0 || optionNet["strictAllowlist"] == true {
			for _, port := range []string{"httpProxyPort", "socksProxyPort"} {
				if _, ok := optionNet[port]; !ok {
					delete(mergedNet, port)
				}
			}
		}
	}
	return merged
}

var (
	trailingGlobRE     = regexp.MustCompile(`[\\/]\*\*$`)
	fromWildcardRE     = regexp.MustCompile(`(?s)[^\\/]*[*?\[].*$`)
	rootRelativeRuleRE = regexp.MustCompile(`^(?:Read|Edit)\(/(?:[^/]|$)`)
	windowsVariableRE  = regexp.MustCompile(`^%\w+%`)
	leadingSlashesRE   = regexp.MustCompile(`^/+`)
)

func startsWithTilde(path string, backslash bool) bool {
	rest, ok := strings.CutPrefix(path, "~")
	return ok && (rest == "" || rest[0] == '/' || backslash && rest[0] == '\\')
}

// comparablePath makes a sandbox path normal and lowercase, without "~" or a
// last "/**".
func comparablePath(path, home string) string {
	path = strings.TrimSpace(path)
	if startsWithTilde(path, true) {
		path = home + path[1:]
	}
	path = trailingGlobRE.ReplaceAllString(path, "/")
	return strings.ToLower(filepath.ToSlash(filepath.Clean(path)))
}

// isRooted reports whether path starts from a root or drive.
func isRooted(path string) bool {
	return strings.HasPrefix(path, "/") || filepath.VolumeName(path) != "" ||
		runtime.GOOS == "windows" && strings.HasPrefix(path, `\`)
}

// reopensAny reports whether Claude Code would let allowed re-open one of the
// denied paths. It does for a path at or inside a denied one, and for a
// wildcard that may match something there. A relative path counts too, because
// Claude Code reads it from a temporary folder.
func reopensAny(allowed string, denied []string) bool {
	if len(denied) == 0 {
		return false
	}
	if !isRooted(allowed) {
		return true
	}
	within := func(path, dir string) bool {
		path, dir = strings.TrimRight(path, "/"), strings.TrimRight(dir, "/")
		return path == dir || strings.HasPrefix(path, dir+"/")
	}
	folder := fromWildcardRE.ReplaceAllString(allowed, "")
	for _, d := range denied {
		if within(folder, d) || folder != allowed && within(d, folder) {
			return true
		}
	}
	return false
}

// rulePath spells an absolute path as permission rules do: //home/a, or C:/a
// on Windows.
func rulePath(path string) string {
	path = leadingSlashesRE.ReplaceAllString(filepath.ToSlash(path), "//")
	// Escaped once for the gitignore-style pattern, then for the Tool(...)
	// around it.
	path = strings.NewReplacer(`\`, `\\`, `*`, `\*`, `[`, `[[]`).Replace(path)
	return strings.NewReplacer(`\`, `\\`, `(`, `\(`, `)`, `\)`).Replace(path)
}

// appendSetting adds entry to the list at a path of keys, creating what is
// missing or null. It adds nothing if a value on the path has another type:
// Claude Code reports that.
func appendSetting(node map[string]any, entry string, keys ...string) {
	for _, key := range keys[:len(keys)-1] {
		if node[key] == nil {
			node[key] = map[string]any{}
		}
		child, ok := node[key].(map[string]any)
		if !ok {
			return
		}
		node = child
	}
	last := keys[len(keys)-1]
	switch list := node[last].(type) {
	case nil:
		node[last] = []any{entry}
	case []any:
		node[last] = append(slices.Clip(list), entry)
	}
}

// protectSettingsFile keeps sandboxed commands from writing the settings
// file, and requires approval to edit it. Claude Code does this itself only
// when it is given the file's path.
func (t *SubprocessTransport) protectSettingsFile(settings map[string]any, file string) {
	appendSetting(settings, file, "sandbox", "filesystem", "denyWrite")
	// An ask rule would also apply in bypassPermissions mode, where Claude
	// Code doesn't require approval.
	if !t.startsInBypassMode(settings) {
		appendSetting(settings, fmt.Sprintf("Edit(%s)", rulePath(file)), "permissions", "ask")
	}
}

// startsInBypassMode reports whether the options or settings start the
// session in bypassPermissions mode.
func (t *SubprocessTransport) startsInBypassMode(settings map[string]any) bool {
	if _, ok := t.options.ExtraArgs["dangerously-skip-permissions"]; ok {
		return true
	}
	mode := string(t.options.PermissionMode)
	if extra := t.options.ExtraArgs["permission-mode"]; extra != nil && *extra != "" {
		mode = *extra
	}
	if permissions, ok := settings["permissions"].(map[string]any); ok && mode == "" {
		mode, _ = permissions["defaultMode"].(string)
	}
	return mode == string(PermissionModeBypassPermissions)
}

// makePathsAbsolute rewrites, in place, the paths that are relative to a
// settings file's folder: in settings sent as JSON text, Claude Code resolves
// them from a temporary folder. Those that allow access are dropped if the
// Sandbox option has a denyRead, because made absolute an allowed path could
// reach a denied one, and through a link no check would see it.
func makePathsAbsolute(settings map[string]any, folder string, option map[string]any) {
	optionFS, _ := option["filesystem"].(map[string]any)
	denyRead, _ := optionFS["denyRead"].([]any)
	dropAllows := len(denyRead) > 0
	windows := runtime.GOOS == "windows"

	absolutePath := func(path string) string {
		stripped := strings.TrimSpace(path)
		// Claude Code expands a leading ~, and on Windows variables like
		// %APPDATA%.
		if isRooted(stripped) || startsWithTilde(stripped, windows) ||
			windows && windowsVariableRE.MatchString(stripped) {
			return path
		}
		return folder + string(filepath.Separator) + stripped
	}
	absoluteRule := func(rule string) string {
		// In a rule, /a starts from the file's folder, and //a is absolute.
		if rootRelativeRuleRE.MatchString(rule) {
			return strings.Replace(rule, "(", "("+rulePath(folder), 1)
		}
		return rule
	}
	rewrite := func(parent map[string]any, key string, allows bool, absolute func(string) string) {
		entries, ok := parent[key].([]any)
		if !ok {
			return
		}
		out := make([]any, 0, len(entries))
		for _, entry := range entries {
			if s, ok := entry.(string); ok {
				abs := absolute(s)
				if abs != s && allows && dropAllows {
					continue
				}
				entry = abs
			}
			out = append(out, entry)
		}
		parent[key] = out
	}

	sandbox, _ := settings["sandbox"].(map[string]any)
	if filesystem, ok := sandbox["filesystem"].(map[string]any); ok {
		rewrite(filesystem, "allowRead", true, absolutePath)
		rewrite(filesystem, "allowWrite", true, absolutePath)
		rewrite(filesystem, "denyRead", false, absolutePath)
		rewrite(filesystem, "denyWrite", false, absolutePath)
	}
	if permissions, ok := settings["permissions"].(map[string]any); ok {
		rewrite(permissions, "allow", true, absoluteRule)
		rewrite(permissions, "ask", false, absoluteRule)
		rewrite(permissions, "deny", false, absoluteRule)
	}
	if credentials, ok := sandbox["credentials"].(map[string]any); ok {
		files, _ := credentials["files"].([]any)
		for _, f := range files {
			if entry, ok := f.(map[string]any); ok {
				if path, ok := entry["path"].(string); ok {
					entry["path"] = absolutePath(path)
				}
			}
		}
	}
}
