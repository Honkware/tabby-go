package tabby

import (
	"context"
	"math"
	"sync"
	"sync/atomic"
	"time"
)

const (
	prefixBlockBytes    = 256
	defaultAffinityCap  = 4096
	affinitySpillMargin = 2
	fastLanePromptChars = 4096
	defaultSchedMaxSeq  = 32768
	maxEphemeralStreak  = 2
	normalAgeLimit      = 200 * time.Millisecond
)

// RequestClass controls fast-lane slot reservation priority.
type RequestClass int

const (
	ClassEphemeral RequestClass = iota
	ClassInteractive
	ClassBatch
)

// ClassifyPrompt marks short health/probe/quick prompts as fast-lane eligible.
func ClassifyPrompt(prompt string, maxTokens int) RequestClass {
	if len(prompt) <= fastLanePromptChars && maxTokens > 0 && maxTokens <= 64 {
		return ClassEphemeral
	}
	return ClassInteractive
}

// SchedulerSnapshot reports instantaneous slot and DP prefix routing counters.
type SchedulerSnapshot struct {
	ActiveSlots     int    `json:"active_slots"`
	Queued          int    `json:"queued"`
	DPPrefixHits    uint64 `json:"dp_prefix_hits"`
	DPPrefixLookups uint64 `json:"dp_prefix_lookups"`
}

type replicaLoad struct {
	activeSlots       int
	nonEphemeralSlots int
	reservedKV        int64
}

type affinityEntry struct {
	replicaIdx int
	tick       uint64
}

type schedWaiter struct {
	ready      chan struct{}
	enqueuedAt time.Time
	pHash      uint64
	estKV      int64
	class      RequestClass
	replicaIdx int
	admitted   bool
	cancelled  bool
}

// Ticket represents an admitted scheduler slot that must be released when done.
type Ticket struct {
	sched      *Scheduler
	ReplicaIdx int
	class      RequestClass
	estKV      int64
	pHash      uint64
	released   atomic.Bool
}

// Release frees the slot and wakes the next eligible waiting request.
func (t *Ticket) Release() {
	if t == nil || !t.released.CompareAndSwap(false, true) {
		return
	}
	t.sched.releaseSlot(t.ReplicaIdx, t.class, t.estKV, t.pHash)
}

// Scheduler coordinates per-replica concurrency slots, FIFO bounded-aging fast-lane
// admission, KV headroom accounting, and prefix-sticky DP affinity.
type Scheduler struct {
	maxBatchSize  int
	maxSeqLen     int
	kvBudget      int64
	fastLaneSlots int

	mu              sync.Mutex
	replicas        []replicaLoad
	activePrefixes  map[uint64]int
	ephemeralQ      []*schedWaiter
	normalQ         []*schedWaiter
	ephemeralStreak int
	tick            uint64
	affinity        map[uint64]affinityEntry

	activeSlots     atomic.Int64
	queued          atomic.Int64
	dpPrefixHits    atomic.Uint64
	dpPrefixLookups atomic.Uint64
	lastActiveUnix  atomic.Int64
}

// NewScheduler constructs a scheduler for replicas workers with maxBatchSize slots each.
func NewScheduler(replicas, maxBatchSize int, fastLaneFraction float64) *Scheduler {
	replicas, maxBatchSize, fastLane := normalizeSchedulerParams(replicas, maxBatchSize, fastLaneFraction)
	s := &Scheduler{
		maxBatchSize:   maxBatchSize,
		maxSeqLen:      defaultSchedMaxSeq,
		kvBudget:       int64(defaultSchedMaxSeq) * int64(maxBatchSize),
		fastLaneSlots:  fastLane,
		replicas:       make([]replicaLoad, replicas),
		activePrefixes: make(map[uint64]int, 128),
		affinity:       make(map[uint64]affinityEntry, 128),
	}
	s.lastActiveUnix.Store(time.Now().Unix())
	return s
}

func normalizeSchedulerParams(replicas, maxBatchSize int, fastLaneFraction float64) (int, int, int) {
	if replicas <= 0 {
		replicas = 1
	}
	if maxBatchSize <= 0 {
		maxBatchSize = 8
	}
	fastLane := 0
	if maxBatchSize >= 2 && fastLaneFraction > 0 {
		fastLane = int(math.Round(float64(maxBatchSize) * fastLaneFraction))
		if fastLane < 1 {
			fastLane = 1
		}
		if fastLane >= maxBatchSize {
			fastLane = maxBatchSize - 1
		}
	}
	return replicas, maxBatchSize, fastLane
}

// SetMaxSeqLen updates the per-replica KV token budget after model load.
func (s *Scheduler) SetMaxSeqLen(maxSeqLen int) {
	if maxSeqLen <= 0 {
		return
	}
	s.mu.Lock()
	s.maxSeqLen = maxSeqLen
	s.kvBudget = int64(maxSeqLen) * int64(s.maxBatchSize)
	s.mu.Unlock()
}

// Reconfigure resets replica count and slot limits when a new model is loaded.
func (s *Scheduler) Reconfigure(replicas, maxBatchSize int, fastLaneFraction float64) {
	replicas, maxBatchSize, fastLane := normalizeSchedulerParams(replicas, maxBatchSize, fastLaneFraction)

	s.mu.Lock()
	s.maxBatchSize = maxBatchSize
	s.kvBudget = int64(s.maxSeqLen) * int64(maxBatchSize)
	s.fastLaneSlots = fastLane
	s.replicas = make([]replicaLoad, replicas)
	clear(s.activePrefixes)
	clear(s.affinity)
	s.ephemeralStreak = 0
	for _, w := range s.ephemeralQ {
		w.cancelled = true
		close(w.ready)
	}
	for _, w := range s.normalQ {
		w.cancelled = true
		close(w.ready)
	}
	s.ephemeralQ = nil
	s.normalQ = nil
	s.mu.Unlock()

	s.activeSlots.Store(0)
	s.lastActiveUnix.Store(time.Now().Unix())
}

// Snapshot returns atomic queue and prefix-routing counters.
func (s *Scheduler) Snapshot() SchedulerSnapshot {
	return SchedulerSnapshot{
		ActiveSlots:     int(s.activeSlots.Load()),
		Queued:          int(s.queued.Load()),
		DPPrefixHits:    s.dpPrefixHits.Load(),
		DPPrefixLookups: s.dpPrefixLookups.Load(),
	}
}

// TouchActive records recent inference activity for idle-unload tracking.
func (s *Scheduler) TouchActive() {
	s.lastActiveUnix.Store(time.Now().Unix())
}

// IdleSeconds returns seconds elapsed since the last active request completed.
func (s *Scheduler) IdleSeconds() int64 {
	if s.activeSlots.Load() > 0 || s.queued.Load() > 0 {
		return 0
	}
	diff := time.Now().Unix() - s.lastActiveUnix.Load()
	if diff < 0 {
		return 0
	}
	return diff
}

// Acquire blocks until a compatible slot is available or ctx is cancelled.
func (s *Scheduler) Acquire(ctx context.Context, prompt string, class RequestClass) (*Ticket, error) {
	return s.AcquireWithBudget(ctx, prompt, 512, class)
}

// AcquireWithBudget blocks until a slot with KV headroom is available or ctx is cancelled.
func (s *Scheduler) AcquireWithBudget(ctx context.Context, prompt string, maxTokens int, class RequestClass) (*Ticket, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	pHash := promptPrefixHash(prompt)
	if maxTokens <= 0 {
		maxTokens = 512
	} else if maxTokens > 1024 {
		maxTokens = 1024
	}
	rawEstPrompt := int64(len(prompt)/4 + 16)

	s.mu.Lock()
	estKV := s.estimateKVLocked(pHash, rawEstPrompt, maxTokens)
	if class == ClassEphemeral || len(s.normalQ) == 0 {
		if idx, ok := s.tryAcquireLocked(pHash, estKV, class, true); ok {
			if class == ClassEphemeral {
				s.ephemeralStreak++
			} else {
				s.ephemeralStreak = 0
			}
			s.mu.Unlock()
			return &Ticket{sched: s, ReplicaIdx: idx, class: class, estKV: estKV, pHash: pHash}, nil
		}
	}

	w := &schedWaiter{
		ready:      make(chan struct{}),
		enqueuedAt: time.Now(),
		pHash:      pHash,
		estKV:      estKV,
		class:      class,
	}
	if class == ClassEphemeral {
		s.ephemeralQ = append(s.ephemeralQ, w)
	} else {
		s.normalQ = append(s.normalQ, w)
	}
	s.queued.Add(1)
	s.mu.Unlock()

	select {
	case <-w.ready:
		s.queued.Add(-1)
		if !w.admitted {
			return nil, context.Canceled
		}
		return &Ticket{sched: s, ReplicaIdx: w.replicaIdx, class: class, estKV: w.estKV, pHash: pHash}, nil
	case <-ctx.Done():
		s.mu.Lock()
		admitted := w.admitted
		repIdx := w.replicaIdx
		reservedKV := w.estKV
		if !admitted {
			w.cancelled = true
			if class == ClassEphemeral {
				s.ephemeralQ = removeWaiter(s.ephemeralQ, w)
			} else {
				s.normalQ = removeWaiter(s.normalQ, w)
			}
		}
		s.mu.Unlock()
		s.queued.Add(-1)
		if admitted {
			s.releaseSlot(repIdx, class, reservedKV, pHash)
		}
		return nil, ctx.Err()
	}
}

func (s *Scheduler) estimateKVLocked(pHash uint64, estPrompt int64, maxTokens int) int64 {
	if pHash != 0 && s.activePrefixes[pHash] > 0 && estPrompt > 64 {
		estPrompt /= 4
		if estPrompt < 64 {
			estPrompt = 64
		}
	}
	return estPrompt + int64(maxTokens)
}

func removeWaiter(q []*schedWaiter, target *schedWaiter) []*schedWaiter {
	for i, w := range q {
		if w == target {
			copy(q[i:], q[i+1:])
			q[len(q)-1] = nil
			return q[:len(q)-1]
		}
	}
	return q
}

func (s *Scheduler) tryAcquireLocked(pHash uint64, estKV int64, class RequestClass, countLookup bool) (int, bool) {
	nonEphCap := s.maxBatchSize - s.fastLaneSlots
	if nonEphCap < 1 {
		nonEphCap = 1
	}
	ephemeralWaiting := len(s.ephemeralQ)

	leastIdx := -1
	leastLoad := math.MaxInt
	for i, r := range s.replicas {
		if r.activeSlots >= s.maxBatchSize {
			continue
		}
		if class != ClassEphemeral {
			if r.nonEphemeralSlots >= nonEphCap {
				continue
			}
			if ephemeralWaiting > 0 && r.activeSlots+ephemeralWaiting >= s.maxBatchSize {
				continue
			}
		}
		if r.activeSlots > 0 && s.kvBudget > 0 && r.reservedKV+estKV > s.kvBudget {
			continue
		}
		if r.activeSlots < leastLoad {
			leastLoad = r.activeSlots
			leastIdx = i
		}
	}
	if leastIdx < 0 {
		return 0, false
	}

	chosen := leastIdx
	if len(s.replicas) > 1 && pHash != 0 {
		if countLookup {
			s.dpPrefixLookups.Add(1)
		}
		if entry, exists := s.affinity[pHash]; exists && entry.replicaIdx < len(s.replicas) {
			cand := s.replicas[entry.replicaIdx]
			eligible := cand.activeSlots < s.maxBatchSize &&
				(class == ClassEphemeral || (cand.nonEphemeralSlots < nonEphCap && (ephemeralWaiting == 0 || cand.activeSlots+ephemeralWaiting < s.maxBatchSize))) &&
				(cand.activeSlots == 0 || s.kvBudget <= 0 || cand.reservedKV+estKV <= s.kvBudget)
			if eligible && cand.activeSlots <= leastLoad+affinitySpillMargin {
				chosen = entry.replicaIdx
				if countLookup {
					s.dpPrefixHits.Add(1)
				}
			}
		}
		s.putAffinityLocked(pHash, chosen)
	}

	s.replicas[chosen].activeSlots++
	s.replicas[chosen].reservedKV += estKV
	if class != ClassEphemeral {
		s.replicas[chosen].nonEphemeralSlots++
	}
	if pHash != 0 {
		s.activePrefixes[pHash]++
	}
	s.activeSlots.Add(1)
	s.lastActiveUnix.Store(time.Now().Unix())
	return chosen, true
}

func (s *Scheduler) dispatchWaitersLocked() {
	now := time.Now()
	for len(s.ephemeralQ) > 0 || len(s.normalQ) > 0 {
		for len(s.ephemeralQ) > 0 && s.ephemeralQ[0].cancelled {
			s.ephemeralQ = s.ephemeralQ[1:]
		}
		for len(s.normalQ) > 0 && s.normalQ[0].cancelled {
			s.normalQ = s.normalQ[1:]
		}
		if len(s.ephemeralQ) == 0 && len(s.normalQ) == 0 {
			break
		}

		admitNormalFirst := len(s.ephemeralQ) == 0 ||
			(len(s.normalQ) > 0 && (s.ephemeralStreak >= maxEphemeralStreak || now.Sub(s.normalQ[0].enqueuedAt) >= normalAgeLimit))

		if admitNormalFirst {
			w := s.normalQ[0]
			if idx, ok := s.tryAcquireLocked(w.pHash, w.estKV, w.class, true); ok {
				s.normalQ = s.normalQ[1:]
				s.ephemeralStreak = 0
				w.replicaIdx = idx
				w.admitted = true
				close(w.ready)
				continue
			}
			// If a normal head cannot fit yet (e.g., fast-lane cap reserved), still let an ephemeral head use fast-lane capacity.
			if len(s.ephemeralQ) > 0 {
				ew := s.ephemeralQ[0]
				if idx, ok := s.tryAcquireLocked(ew.pHash, ew.estKV, ew.class, true); ok {
					s.ephemeralQ = s.ephemeralQ[1:]
					s.ephemeralStreak++
					ew.replicaIdx = idx
					ew.admitted = true
					close(ew.ready)
					continue
				}
			}
			break
		}

		ew := s.ephemeralQ[0]
		if idx, ok := s.tryAcquireLocked(ew.pHash, ew.estKV, ew.class, true); ok {
			s.ephemeralQ = s.ephemeralQ[1:]
			s.ephemeralStreak++
			ew.replicaIdx = idx
			ew.admitted = true
			close(ew.ready)
			continue
		}
		break
	}
}

func (s *Scheduler) putAffinityLocked(pHash uint64, replicaIdx int) {
	s.tick++
	s.affinity[pHash] = affinityEntry{replicaIdx: replicaIdx, tick: s.tick}
	if len(s.affinity) <= defaultAffinityCap {
		return
	}
	oldestKey := uint64(0)
	oldestTick := uint64(math.MaxUint64)
	for k, v := range s.affinity {
		if v.tick < oldestTick {
			oldestTick = v.tick
			oldestKey = k
		}
	}
	delete(s.affinity, oldestKey)
}

func (s *Scheduler) releaseSlot(replicaIdx int, class RequestClass, estKV int64, pHash uint64) {
	s.mu.Lock()
	if replicaIdx >= 0 && replicaIdx < len(s.replicas) {
		if s.replicas[replicaIdx].activeSlots > 0 {
			s.replicas[replicaIdx].activeSlots--
		}
		if class != ClassEphemeral && s.replicas[replicaIdx].nonEphemeralSlots > 0 {
			s.replicas[replicaIdx].nonEphemeralSlots--
		}
		s.replicas[replicaIdx].reservedKV -= estKV
		if s.replicas[replicaIdx].reservedKV < 0 {
			s.replicas[replicaIdx].reservedKV = 0
		}
	}
	if pHash != 0 {
		if cnt := s.activePrefixes[pHash]; cnt <= 1 {
			delete(s.activePrefixes, pHash)
		} else {
			s.activePrefixes[pHash] = cnt - 1
		}
	}
	s.activeSlots.Add(-1)
	s.lastActiveUnix.Store(time.Now().Unix())
	s.dispatchWaitersLocked()
	s.mu.Unlock()
}

func promptPrefixHash(prompt string) uint64 {
	if prompt == "" {
		return 0
	}
	n := len(prompt)
	if n > prefixBlockBytes {
		n = prefixBlockBytes
	}
	h := uint64(14695981039346656037)
	for i := 0; i < n; i++ {
		h ^= uint64(prompt[i])
		h *= 1099511628211
	}
	return h
}
