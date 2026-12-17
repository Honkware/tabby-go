package tabby

import (
	"slices"
	"strings"
	"unicode/utf8"
)

const (
	thinkCycleMinP    = 4
	thinkCycleMaxP    = 64
	thinkCycleMinC    = 4
	outputCycleMinP   = 8
	outputCycleMaxP   = 128
	outputCycleMinC   = 5
	noveltyWindow     = 64
	noveltyThreshold  = 0.30
	noveltySustainMin = 12
)

// LoopActionKind tells the caller whether generation may proceed, should
// recover out of a thinking loop, or should terminate immediately.
type LoopActionKind uint8

const (
	LoopContinue LoopActionKind = iota
	LoopRecoverThinking
	LoopStopRepetition
)

// LoopAction carries the guard decision and optional trimmed prefix on recovery.
type LoopAction struct {
	Kind          LoopActionKind
	TrimmedPrefix string
}

// DetectTailCycle runs an O(W) reversed Z-algorithm to find the smallest suffix
// period p in [minPattern, maxPattern] repeating at least minCount consecutive
// times at the end of tokens. Returns (period, true) when found.
func DetectTailCycle(tokens []int, minPattern, maxPattern, minCount int) (int, bool) {
	if minPattern < 1 {
		minPattern = 1
	}
	if minCount < 2 {
		minCount = 2
	}
	if maxPattern < minPattern || len(tokens) < minPattern*minCount {
		return 0, false
	}
	effMaxP := len(tokens) / minCount
	if maxPattern < effMaxP {
		effMaxP = maxPattern
	}
	if effMaxP < minPattern {
		return 0, false
	}

	winLen := effMaxP * minCount
	win := tokens[len(tokens)-winLen:]
	last := win[winLen-1]

	hasMatch := false
	for p := minPattern; p <= effMaxP; p++ {
		if win[winLen-1-p] == last {
			hasMatch = true
			break
		}
	}
	if !hasMatch {
		return 0, false
	}

	var stackBuf [1024]int
	z := stackBuf[:0]
	if winLen <= len(stackBuf) {
		z = stackBuf[:winLen]
		clear(z)
	} else {
		z = make([]int, winLen)
	}

	l, r := 0, 0
	for idx := 1; idx < winLen; idx++ {
		zi := 0
		if idx <= r {
			zi = r - idx + 1
			if z[idx-l] < zi {
				zi = z[idx-l]
			}
		}
		for idx+zi < winLen && win[winLen-1-zi] == win[winLen-1-(idx+zi)] {
			zi++
		}
		z[idx] = zi
		if idx+zi > r+1 {
			l = idx
			r = idx + zi - 1
		}
	}

	for p := minPattern; p <= effMaxP; p++ {
		if z[p] >= p*(minCount-1) {
			return p, true
		}
	}
	return 0, false
}

// RollingBigramNovelty computes the unique-bigram ratio over the trailing
// window tokens (`unique / (window - 1)`).
func RollingBigramNovelty(tokens []int, window int) (float64, bool) {
	if window < 2 || len(tokens) < window {
		return 0, false
	}
	slice := tokens[len(tokens)-window:]
	nBigrams := window - 1
	var stackBuf [256]uint64
	var bigrams []uint64
	if nBigrams <= len(stackBuf) {
		bigrams = stackBuf[:nBigrams]
	} else {
		bigrams = make([]uint64, nBigrams)
	}
	for i := 0; i < nBigrams; i++ {
		bigrams[i] = (uint64(uint32(slice[i])) << 32) | uint64(uint32(slice[i+1]))
	}
	slices.Sort(bigrams)
	unique := 1
	for i := 1; i < nBigrams; i++ {
		if bigrams[i] != bigrams[i-1] {
			unique++
		}
	}
	return float64(unique) / float64(nBigrams), true
}

// LoopGuard monitors streaming tokens for degenerate repetition loops while
// keeping false triggers off normal prose, tables, and code blocks.
type LoopGuard struct {
	cfg              LoopGuardConfig
	inThinking       bool
	thinkingBuf      []int
	outputBuf        []int
	lowNoveltyStreak int
	tagTail          string
	generated        strings.Builder
	tokenOffsets     []int
}

// NewLoopGuard constructs a guard configured according to cfg.
func NewLoopGuard(cfg LoopGuardConfig, startsInThinking bool) *LoopGuard {
	return &LoopGuard{
		cfg:        cfg,
		inThinking: startsInThinking,
	}
}

// PushToken inspects one generated token and returns the recommended action.
func (g *LoopGuard) PushToken(tokenID int, text string) LoopAction {
	g.tokenOffsets = append(g.tokenOffsets, g.generated.Len())
	g.generated.WriteString(text)
	g.appendTagTail(text)

	if g.inThinking {
		for _, tag := range []string{"</think>", "</thought>", "<|/thought|>", "<channel|>"} {
			if strings.Contains(g.tagTail, tag) {
				g.inThinking = false
				g.lowNoveltyStreak = 0
				g.outputBuf = g.outputBuf[:0]
				g.tagTail = ""
				return LoopAction{Kind: LoopContinue}
			}
		}
	} else {
		for _, tag := range []string{"<think>", "<thought>", "<|thought|>", "<|channel>thought"} {
			if strings.Contains(g.tagTail, tag) {
				g.inThinking = true
				g.thinkingBuf = g.thinkingBuf[:0]
				g.lowNoveltyStreak = 0
				g.tagTail = ""
				return LoopAction{Kind: LoopContinue}
			}
		}
	}

	if !g.cfg.Enabled {
		return LoopAction{Kind: LoopContinue}
	}

	if g.inThinking {
		g.thinkingBuf = appendCappedInts(g.thinkingBuf, tokenID, thinkCycleMaxP*thinkCycleMinC*2)
		if period, ok := DetectTailCycle(g.thinkingBuf, thinkCycleMinP, thinkCycleMaxP, thinkCycleMinC); ok {
			reps := countTailReps(g.thinkingBuf, period)
			return g.triggerThinkRecovery((reps - 1) * period)
		}
		if novelty, ok := RollingBigramNovelty(g.thinkingBuf, noveltyWindow); ok {
			if novelty < noveltyThreshold {
				g.lowNoveltyStreak++
				if g.lowNoveltyStreak >= noveltySustainMin {
					return g.triggerThinkRecovery(noveltyWindow)
				}
			} else {
				g.lowNoveltyStreak = 0
			}
		}
		return LoopAction{Kind: LoopContinue}
	}

	g.outputBuf = appendCappedInts(g.outputBuf, tokenID, outputCycleMaxP*outputCycleMinC*2)
	if _, ok := DetectTailCycle(g.outputBuf, outputCycleMinP, outputCycleMaxP, outputCycleMinC); ok {
		return LoopAction{Kind: LoopStopRepetition}
	}
	return LoopAction{Kind: LoopContinue}
}

func (g *LoopGuard) triggerThinkRecovery(trimTokens int) LoopAction {
	g.inThinking = false
	g.thinkingBuf = g.thinkingBuf[:0]
	g.lowNoveltyStreak = 0
	if !g.cfg.RecoverThinking {
		return LoopAction{Kind: LoopStopRepetition}
	}
	keepIdx := len(g.tokenOffsets) - trimTokens
	if keepIdx < 0 {
		keepIdx = 0
	}
	full := g.generated.String()
	cut := len(full)
	if keepIdx < len(g.tokenOffsets) {
		cut = g.tokenOffsets[keepIdx]
	}
	return LoopAction{
		Kind:          LoopRecoverThinking,
		TrimmedPrefix: full[:cut],
	}
}

func (g *LoopGuard) appendTagTail(text string) {
	if text == "" {
		return
	}
	g.tagTail += text
	const maxTail = 32
	if len(g.tagTail) <= maxTail {
		return
	}
	cut := len(g.tagTail) - maxTail
	for cut < len(g.tagTail) && !utf8.RuneStart(g.tagTail[cut]) {
		cut++
	}
	g.tagTail = g.tagTail[cut:]
}

func appendCappedInts(buf []int, tok, capLimit int) []int {
	buf = append(buf, tok)
	if len(buf) > capLimit {
		drain := len(buf) - capLimit/2
		copy(buf, buf[drain:])
		buf = buf[:len(buf)-drain]
	}
	return buf
}

func countTailReps(tokens []int, period int) int {
	if period <= 0 || len(tokens) < period {
		return 0
	}
	pat := tokens[len(tokens)-period:]
	reps := 1
	pos := len(tokens) - period
	for pos >= period && slices.Equal(tokens[pos-period:pos], pat) {
		reps++
		pos -= period
	}
	return reps
}
