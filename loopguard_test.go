package tabby

import (
	"math/rand"
	"slices"
	"testing"
)

func naiveTailCycleOracle(tokens []int, minP, maxP, minC int) (int, bool) {
	for p := minP; p <= maxP; p++ {
		if len(tokens) < p*minC {
			continue
		}
		ok := true
		for k := 1; k < minC; k++ {
			a := tokens[len(tokens)-p:]
			b := tokens[len(tokens)-(k+1)*p : len(tokens)-k*p]
			if !slices.Equal(a, b) {
				ok = false
				break
			}
		}
		if ok {
			return p, true
		}
	}
	return 0, false
}

func TestDetectTailCycleMatchesNaiveOracle(t *testing.T) {
	rng := rand.New(rand.NewSource(42))
	for trial := 0; trial < 200; trial++ {
		seqLen := 20 + rng.Intn(80)
		tokens := make([]int, seqLen)
		for i := range tokens {
			tokens[i] = rng.Intn(3)
		}
		if trial%3 == 0 {
			pat := []int{7, 8, 9, 10}
			for r := 0; r < 5; r++ {
				tokens = append(tokens, pat...)
			}
		}
		gotP, gotOK := DetectTailCycle(tokens, 4, 16, 4)
		wantP, wantOK := naiveTailCycleOracle(tokens, 4, 16, 4)
		if gotP != wantP || gotOK != wantOK {
			t.Fatalf("trial %d mismatch: got (%d, %v), want (%d, %v)", trial, gotP, gotOK, wantP, wantOK)
		}
	}
}

func TestLoopGuardThinkRecoveryAndOutputStop(t *testing.T) {
	guard := NewLoopGuard(LoopGuardConfig{Enabled: true, RecoverThinking: true}, false)
	if act := guard.PushToken(1, "<think>"); act.Kind != LoopContinue {
		t.Fatalf("expected continue on <think>, got %v", act)
	}
	if act := guard.PushToken(2, "keep "); act.Kind != LoopContinue {
		t.Fatalf("expected continue on unique think prefix, got %v", act)
	}

	var recovered LoopAction
	for rep := 0; rep < 4; rep++ {
		for k := 0; k < 4; k++ {
			act := guard.PushToken(10+k, "loop")
			if act.Kind != LoopContinue {
				recovered = act
				break
			}
		}
		if recovered.Kind != LoopContinue {
			break
		}
	}
	if recovered.Kind != LoopRecoverThinking {
		t.Fatalf("expected LoopRecoverThinking, got %v", recovered.Kind)
	}
	if recovered.TrimmedPrefix != "<think>keep loop" && !slices.Equal([]byte(recovered.TrimmedPrefix[:len("<think>keep ")]), []byte("<think>keep ")) {
		t.Fatalf("unexpected trimmed prefix %q", recovered.TrimmedPrefix)
	}

	// Outside thinking, repeating an 8-token pattern 5 times triggers StopRepetition.
	outGuard := NewLoopGuard(LoopGuardConfig{Enabled: true, RecoverThinking: true}, false)
	stopped := false
	for rep := 0; rep < 5; rep++ {
		for k := 0; k < 8; k++ {
			if outGuard.PushToken(100+k, "x").Kind == LoopStopRepetition {
				stopped = true
			}
		}
	}
	if !stopped {
		t.Fatal("expected LoopStopRepetition on 8x5 output cycle")
	}
}
