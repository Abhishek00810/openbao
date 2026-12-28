// Copyright (c) 2026 OpenBao a Series of LF Projects, LLC
// SPDX-License-Identifier: MPL-2.0

package vault

import (
	"context"
	"errors"
	"math/rand/v2"
	"runtime"
	"strconv"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/stretchr/testify/require"
)

// delayedIndexBackend reads the position early in each round-trip, so writes can land mid-lookup.
type delayedIndexBackend struct {
	delay     time.Duration
	position  atomic.Uint64
	lookups   atomic.Int64
	active    atomic.Int64
	maxActive atomic.Int64
	fail      atomic.Bool
}

func (b *delayedIndexBackend) write() uint64 {
	return b.position.Add(1)
}

func (b *delayedIndexBackend) AppliedReplicationIndex(_ context.Context) (string, error) {
	b.lookups.Add(1)
	n := b.active.Add(1)
	defer b.active.Add(-1)
	for {
		m := b.maxActive.Load()
		if n <= m || b.maxActive.CompareAndSwap(m, n) {
			break
		}
	}

	time.Sleep(b.delay / 10)
	position := b.position.Load()
	time.Sleep(b.delay - b.delay/10)

	if b.fail.Load() {
		return "", errors.New("injected lookup failure")
	}

	return strconv.FormatUint(position, 10), nil
}

func (b *delayedIndexBackend) GreaterEqualReplicationIndex(_ context.Context, left, right string) (bool, error) {
	l, err := strconv.ParseUint(left, 10, 64)
	if err != nil {
		return false, err
	}

	r, err := strconv.ParseUint(right, 10, 64)
	if err != nil {
		return false, err
	}

	return l >= r, nil
}

func TestIndexManager_ConcurrentLatestSharesLookups(t *testing.T) {
	const callers = 64
	backend := &delayedIndexBackend{delay: 50 * time.Millisecond}
	mgr := NewIndexManager(backend, nil, 0)

	start := make(chan struct{})
	errs := make(chan error, callers)
	var wg sync.WaitGroup
	for range callers {
		wg.Add(1)
		go func() {
			defer wg.Done()
			<-start
			_, err := mgr.Latest(context.Background())
			errs <- err
		}()
	}

	began := time.Now()
	close(start)
	wg.Wait()
	elapsed := time.Since(began)
	close(errs)

	for err := range errs {
		require.NoError(t, err)
	}
	require.Less(t, elapsed, 10*backend.delay)
	require.LessOrEqual(t, backend.lookups.Load(), int64(5))
	require.Equal(t, int64(1), backend.maxActive.Load())
}

func TestIndexManager_LatestCoversCallersWrites(t *testing.T) {
	backend := &delayedIndexBackend{delay: 2 * time.Millisecond}
	mgr := NewIndexManager(backend, nil, 0)

	const workers, iterations = 32, 40
	var stale atomic.Int64
	var wg sync.WaitGroup
	for range workers {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for range iterations {
				written := backend.write()

				index, err := mgr.Latest(context.Background())
				if err != nil {
					t.Errorf("Latest: %v", err)
					return
				}

				seen, err := backend.GreaterEqualReplicationIndex(context.Background(), index, strconv.FormatUint(written, 10))
				if err != nil {
					t.Errorf("comparing indices: %v", err)
					return
				}
				if !seen {
					stale.Add(1)
				}

				time.Sleep(time.Duration(rand.IntN(4000)) * time.Microsecond)
			}
		}()
	}
	wg.Wait()

	require.Zero(t, stale.Load(), "Latest returned an index older than the caller's own write")
}

func TestIndexManager_LatestCallerTimeoutDoesNotCancelOthers(t *testing.T) {
	backend := &delayedIndexBackend{delay: 100 * time.Millisecond}
	mgr := NewIndexManager(backend, nil, 0)
	backend.write()

	type result struct {
		index string
		err   error
	}
	other := make(chan result, 1)
	go func() {
		index, err := mgr.Latest(context.Background())
		other <- result{index, err}
	}()

	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Millisecond)
	defer cancel()

	began := time.Now()
	_, err := mgr.Latest(ctx)
	require.ErrorIs(t, err, context.DeadlineExceeded)
	require.Less(t, time.Since(began), backend.delay)

	r := <-other
	require.NoError(t, r.err)
	require.Equal(t, "1", r.index)
}

func TestIndexManager_LatestRecoversAfterError(t *testing.T) {
	t.Parallel()

	backend := &delayedIndexBackend{delay: time.Millisecond}
	mgr := NewIndexManager(backend, nil, 0)

	backend.fail.Store(true)
	_, err := mgr.Latest(context.Background())
	require.Error(t, err)

	backend.fail.Store(false)
	backend.write()
	index, err := mgr.Latest(context.Background())
	require.NoError(t, err)
	require.Equal(t, "1", index)
}

func TestIndexManager_GetReusesRecentIndex(t *testing.T) {
	t.Parallel()

	backend := &delayedIndexBackend{delay: time.Millisecond}
	mgr := NewIndexManager(backend, nil, time.Hour)

	backend.write()
	index, err := mgr.Latest(context.Background())
	require.NoError(t, err)
	require.Equal(t, "1", index)

	backend.write()
	lookups := backend.lookups.Load()

	index, err = mgr.Get(context.Background())
	require.NoError(t, err)
	require.Equal(t, "1", index)
	require.Equal(t, lookups, backend.lookups.Load())

	index, err = mgr.Latest(context.Background())
	require.NoError(t, err)
	require.Equal(t, "2", index)
}

func BenchmarkIndexManager_Latest(b *testing.B) {
	backend := &delayedIndexBackend{delay: time.Millisecond}
	mgr := NewIndexManager(backend, nil, 0)
	b.SetParallelism(max(1, 128/runtime.GOMAXPROCS(0)))

	b.ResetTimer()
	b.RunParallel(func(pb *testing.PB) {
		for pb.Next() {
			if _, err := mgr.Latest(context.Background()); err != nil {
				b.Error(err)
			}
		}
	})

	b.ReportMetric(float64(backend.lookups.Load())/float64(b.N), "lookups/op")
}
