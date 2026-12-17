package tabby

import (
	"context"
	"strings"
	"testing"
	"time"
)

func TestSchedulerFastLaneAndPrefixAffinity(t *testing.T) {
	sched := NewScheduler(2, 4, 0.25) // 1 fast-lane slot per replica -> max 3 interactive per replica

	// Saturate non-ephemeral slots across both replicas (6 interactive total).
	var held []*Ticket
	for i := 0; i < 6; i++ {
		tk, err := sched.Acquire(context.Background(), strings.Repeat("Z", 5000), ClassInteractive)
		if err != nil {
			t.Fatalf("acquire interactive %d: %v", i, err)
		}
		held = append(held, tk)
	}

	// Ephemeral fast-lane request must still admit immediately without waiting.
	ephCtx, ephCancel := context.WithTimeout(context.Background(), 200*time.Millisecond)
	defer ephCancel()
	eph, err := sched.Acquire(ephCtx, "ping", ClassEphemeral)
	if err != nil {
		t.Fatalf("fast-lane request blocked behind saturated interactive batch: %v", err)
	}
	eph.Release()

	// Next interactive request must block and cancel cleanly on ctx expiry.
	waitCtx, waitCancel := context.WithTimeout(context.Background(), 30*time.Millisecond)
	defer waitCancel()
	if _, err := sched.Acquire(waitCtx, "long prompt", ClassInteractive); err == nil {
		t.Fatal("expected blocked interactive request to respect ctx cancellation")
	}

	for _, tk := range held {
		tk.Release()
	}

	// Verify prefix-sticky routing hits the same replica when idle.
	prefixPrompt := strings.Repeat("shared-system-prompt-", 20) + "user A"
	tk1, err := sched.Acquire(context.Background(), prefixPrompt, ClassInteractive)
	if err != nil {
		t.Fatal(err)
	}
	firstRep := tk1.ReplicaIdx
	tk1.Release()

	prefixPrompt2 := strings.Repeat("shared-system-prompt-", 20) + "user B"
	tk2, err := sched.Acquire(context.Background(), prefixPrompt2, ClassInteractive)
	if err != nil {
		t.Fatal(err)
	}
	secondRep := tk2.ReplicaIdx
	tk2.Release()

	if firstRep != secondRep {
		t.Fatalf("expected prefix-sticky replica %d, got %d", firstRep, secondRep)
	}
	snap := sched.Snapshot()
	if snap.DPPrefixHits == 0 {
		t.Fatalf("expected dp_prefix_hits > 0, got %+v", snap)
	}
}

func TestSchedulerBoundedAgingAndCancellation(t *testing.T) {
	sched := NewScheduler(1, 2, 0.5) // 1 normal slot, 1 fast-lane slot
	sched.SetMaxSeqLen(4096)

	long1, err := sched.AcquireWithBudget(context.Background(), "long prompt A", 256, ClassInteractive)
	if err != nil {
		t.Fatal(err)
	}
	fast1, err := sched.AcquireWithBudget(context.Background(), "short A", 32, ClassEphemeral)
	if err != nil {
		t.Fatal(err)
	}

	normalReady := make(chan *Ticket, 1)
	go func() {
		tk, aErr := sched.AcquireWithBudget(context.Background(), "long prompt B", 256, ClassInteractive)
		if aErr == nil {
			normalReady <- tk
		}
	}()
	time.Sleep(15 * time.Millisecond)

	// Cancelled waiter must not stall or leak a queued count.
	cancelCtx, cancel := context.WithTimeout(context.Background(), 20*time.Millisecond)
	defer cancel()
	if _, err := sched.AcquireWithBudget(cancelCtx, "cancelled", 256, ClassInteractive); err == nil {
		t.Fatal("expected cancelled interactive waiter to return context error")
	}

	long1.Release()
	select {
	case tk := <-normalReady:
		tk.Release()
	case <-time.After(300 * time.Millisecond):
		t.Fatal("queued normal request did not admit after slot release")
	}
	fast1.Release()
	if snap := sched.Snapshot(); snap.ActiveSlots != 0 || snap.Queued != 0 {
		t.Fatalf("expected clean idle snapshot, got %+v", snap)
	}
}
