package sessionstoretest_test

import (
	"context"
	"testing"

	claudeagent "github.com/kazz187/claude-agent-sdk-go"
	"github.com/kazz187/claude-agent-sdk-go/sessionstoretest"
)

func TestInMemorySessionStoreConformance(t *testing.T) {
	sessionstoretest.Run(t, func(t *testing.T) claudeagent.SessionStore {
		return claudeagent.NewInMemorySessionStore()
	}, nil)
}

// minimalStore implements only the required SessionStore methods.
type minimalStore struct {
	inner *claudeagent.InMemorySessionStore
}

func (m minimalStore) Append(ctx context.Context, key claudeagent.SessionKey, entries []claudeagent.SessionStoreEntry) error {
	return m.inner.Append(ctx, key, entries)
}

func (m minimalStore) Load(ctx context.Context, key claudeagent.SessionKey) ([]claudeagent.SessionStoreEntry, error) {
	return m.inner.Load(ctx, key)
}

func TestMinimalSessionStoreConformance(t *testing.T) {
	sessionstoretest.Run(t, func(t *testing.T) claudeagent.SessionStore {
		return minimalStore{inner: claudeagent.NewInMemorySessionStore()}
	}, nil)
}

func TestConformanceSkipOptional(t *testing.T) {
	sessionstoretest.Run(t, func(t *testing.T) claudeagent.SessionStore {
		return claudeagent.NewInMemorySessionStore()
	}, &sessionstoretest.Options{SkipOptional: []string{sessionstoretest.Delete, sessionstoretest.ListSubkeys}})
}
