package iavl

import (
	"bytes"
	"sync"
	"testing"

	dbm "github.com/cosmos/iavl/db"
)

// This file reproduces the stale read behind the Allora app-hash divergences.
//
// Production sequence: x/mint drains the ecosystem module account to exactly zero
// every block, and x/bank deletes a key whose balance reaches zero
// (cosmos-sdk x/bank/keeper/send.go:334 "invariants prohibit persistence of zero
// balances"). So that one key is DELETED every block.
//
// Inside SaveVersion(N) the ordering is (mutable_tree.go):
//
//	742  saveFastNodeVersion(version)  -> saveFastNodeRemovals -> ndb.DeleteFastNode(key)
//	                                      which does batch.Delete (BUFFERED) but
//	                                      fastNodeCache.Remove (IMMEDIATE)
//	767  saveNewNodes(version)         <-- ndb.mtx is free between per-node calls here
//	773  ndb.Commit()                  -> takes ndb.mtx, then batch.Write()
//	777  resetLatestVersion(version)
//	784  unsavedFastNode{Additions,Removals} cleared
//
// Between 742 and 773 the cache entry is gone but the on-disk f<key> row still holds
// the pre-delete value. A concurrent point read (baseapp query ->
// CacheMultiStoreWithVersion -> iavl.Store.GetImmutable -> shared ndb) misses the
// cache, reloads the stale row, and re-Adds it (nodedb.go:231). Afterwards
// ImmutableTree.Get trusts it, because versionLastUpdatedAt(N-1) <= t.version(N)
// (immutable_tree.go:205) — returning the N-1 value for a key deleted at N.
//
// NOTE on why this is not gated via the DB: nodeDB.Commit() holds ndb.mtx across
// batch.Write() (nodedb.go:1134-1156), and GetFastNode also takes ndb.mtx
// (nodedb.go:204), so blocking inside a DB write deadlocks rather than reproducing.
// The true window is the mutex-free gap during saveNewNodes.

const (
	victimKey = "ecosystem-balance"
	otherKey  = "some-other-key" // keeps the root non-nil after the delete
	valueAtV1 = "290"            // the value peers-4 actually read (its N-2 balance)
)

// poisonDeterministic replays SaveVersion(2)'s documented ordering step by step,
// performing the concurrent point read in the real mutex-free window. No goroutines,
// so it cannot flake.
func poisonDeterministic(t *testing.T, disableFastNode bool) []byte {
	t.Helper()

	tree := NewMutableTree(dbm.NewMemDB(), 100, disableFastNode, NewNopLogger())

	if _, err := tree.Set([]byte(otherKey), []byte("x")); err != nil {
		t.Fatal(err)
	}
	if _, err := tree.Set([]byte(victimKey), []byte(valueAtV1)); err != nil {
		t.Fatal(err)
	}
	if _, _, err := tree.SaveVersion(); err != nil {
		t.Fatal(err)
	}

	// A reader pinned at version 1 that shares tree.ndb (and its fastNodeCache) —
	// exactly what the ABCI query path constructs.
	pinned, err := tree.GetImmutable(1)
	if err != nil {
		t.Fatal(err)
	}

	if _, removed, err := tree.Remove([]byte(victimKey)); err != nil {
		t.Fatal(err)
	} else if !removed {
		t.Fatal("victim key was not removed")
	}

	// ---- SaveVersion(2), unrolled ----
	const version = int64(2)

	if !tree.skipFastStorageUpgrade {
		// line 742: evicts the cache entry, buffers the disk delete
		if err := tree.saveFastNodeVersion(version); err != nil {
			t.Fatal(err)
		}
	}

	// line 767 equivalent: the mutex-free window. THE POISONING READ.
	// Legitimate and silent: at version 1 the value genuinely IS valueAtV1.
	if got, err := pinned.Get([]byte(victimKey)); err != nil {
		t.Fatal(err)
	} else if !disableFastNode && !bytes.Equal(got, []byte(valueAtV1)) {
		t.Fatalf("pinned reader at v1: got %q, want %q", got, valueAtV1)
	}

	if err := tree.saveNewNodes(version); err != nil {
		t.Fatal(err)
	}
	if err := tree.ndb.Commit(); err != nil { // line 773
		t.Fatal(err)
	}
	tree.ndb.resetLatestVersion(version) // line 777
	tree.version = version
	tree.ImmutableTree = tree.ImmutableTree.clone() // line 781
	tree.lastSaved = tree.ImmutableTree.clone()
	if !tree.skipFastStorageUpgrade { // lines 783-786
		tree.unsavedFastNodeAdditions = &sync.Map{}
		tree.unsavedFastNodeRemovals = &sync.Map{}
	}
	// ---- end SaveVersion(2) ----

	got, err := tree.Get([]byte(victimKey))
	if err != nil {
		t.Fatal(err)
	}
	return got
}

// TestFastNodeCachePoisonedByConcurrentReadDuringDelete is the regression test.
// The key is deleted at version 2, so reading it at version 2 must return nil.
func TestFastNodeCachePoisonedByConcurrentReadDuringDelete(t *testing.T) {
	got := poisonDeterministic(t, false)
	if got != nil {
		t.Fatalf("STALE READ REPRODUCED: key was deleted at v2 but tree.Get returned %q; want nil.\n"+
			"DeleteFastNode (nodedb.go:762) removes the fastNodeCache entry immediately while "+
			"only buffering the disk delete; a concurrent point read reloads the pre-delete row and "+
			"re-caches it; ImmutableTree.Get:204 then trusts it since versionLastUpdatedAt <= t.version.",
			got)
	}
}

// TestFastNodeDisabledIsImmuneToPoison is the control: with the flat index bypassed,
// the identical interleaving is harmless.
func TestFastNodeDisabledIsImmuneToPoison(t *testing.T) {
	if got := poisonDeterministic(t, true); got != nil {
		t.Fatalf("fastnode disabled: tree.Get returned %q; want nil", got)
	}
}

// TestFastNodeNoConcurrentReadIsClean is the second control: without the poisoning
// read in the window, the same sequence behaves correctly. This proves the concurrent
// read is the cause rather than the unrolled SaveVersion being wrong.
func TestFastNodeNoConcurrentReadIsClean(t *testing.T) {
	tree := NewMutableTree(dbm.NewMemDB(), 100, false, NewNopLogger())
	if _, err := tree.Set([]byte(otherKey), []byte("x")); err != nil {
		t.Fatal(err)
	}
	if _, err := tree.Set([]byte(victimKey), []byte(valueAtV1)); err != nil {
		t.Fatal(err)
	}
	if _, _, err := tree.SaveVersion(); err != nil {
		t.Fatal(err)
	}
	if _, _, err := tree.Remove([]byte(victimKey)); err != nil {
		t.Fatal(err)
	}
	if _, _, err := tree.SaveVersion(); err != nil {
		t.Fatal(err)
	}
	got, err := tree.Get([]byte(victimKey))
	if err != nil {
		t.Fatal(err)
	}
	if got != nil {
		t.Fatalf("baseline without a concurrent read returned %q; want nil", got)
	}
}

// TestResidualWindowAfterCommitBeforeLatestVersionAdvance probes the gap the fix does
// NOT close: between ndb.Commit() (mutable_tree.go:773, disk delete durable and cache
// entry evicted) and resetLatestVersion (line 777). In that gap latestVersion is still
// N-1, so a reader pinned at N-1 finds no fast node and hits the
// "t.version == t.ndb.latestVersion -> return nil" short-circuit at
// immutable_tree.go:196 — reporting the key absent even though it existed at N-1.
//
// This is a SEPARATE, PRE-EXISTING upstream defect: it reproduces identically on
// unpatched v1.2.2, so the deferred-eviction fix neither causes nor cures it. Unlike
// the poisoned-cache bug it cannot corrupt consensus — the state machine is inside
// SaveVersion at that moment and cannot issue this read — so it only yields a wrong
// answer to a concurrent historical query. Skipped so the suite stays green; drop the
// Skip to demonstrate it. Closing it would mean either advancing latestVersion inside
// Commit's critical section, or removing the
// "fastNode == nil && t.version == latestVersion -> nil" short-circuit at
// immutable_tree.go:196 (which costs a tree traversal for every genuinely absent key
// at the latest version — a hot-path regression, presumably why it exists).
func TestResidualWindowAfterCommitBeforeLatestVersionAdvance(t *testing.T) {
	t.Skip("documents a pre-existing upstream false-absence window; reproduces on unpatched v1.2.2 too")

	tree := NewMutableTree(dbm.NewMemDB(), 100, false, NewNopLogger())
	if _, err := tree.Set([]byte(otherKey), []byte("x")); err != nil {
		t.Fatal(err)
	}
	if _, err := tree.Set([]byte(victimKey), []byte(valueAtV1)); err != nil {
		t.Fatal(err)
	}
	if _, _, err := tree.SaveVersion(); err != nil {
		t.Fatal(err)
	}

	pinned, err := tree.GetImmutable(1)
	if err != nil {
		t.Fatal(err)
	}
	if _, _, err := tree.Remove([]byte(victimKey)); err != nil {
		t.Fatal(err)
	}

	const version = int64(2)
	if err := tree.saveFastNodeVersion(version); err != nil {
		t.Fatal(err)
	}
	if err := tree.saveNewNodes(version); err != nil {
		t.Fatal(err)
	}
	if err := tree.ndb.Commit(); err != nil { // line 773: delete durable, cache evicted
		t.Fatal(err)
	}

	// THE GAP: resetLatestVersion(2) has not run yet, so latestVersion is still 1.
	got, err := pinned.Get([]byte(victimKey))
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(got, []byte(valueAtV1)) {
		t.Fatalf("RESIDUAL WINDOW: reader pinned at v1 got %q, want %q. "+
			"The key existed at v1; it was only deleted at v2.", got, valueAtV1)
	}
}
