//go:build windows

package claudeagent

import (
	"os"
	"os/exec"
)

// setProcGroup is a no-op on Windows.
func setProcGroup(cmd *exec.Cmd) {}

// killProcessGroup terminates the process on Windows (there are no POSIX
// process groups to signal).
func killProcessGroup(pid int) {
	if p, err := os.FindProcess(pid); err == nil {
		_ = p.Kill()
	}
}

// forceKillProcessGroup terminates the process on Windows.
func forceKillProcessGroup(pid int) {
	killProcessGroup(pid)
}
