package tabby

import (
	"fmt"
	"net/http"
	"sync/atomic"
	"time"
)

// Metrics records atomic Prometheus telemetry for requests, tokens, TTFT, and loops.
type Metrics struct {
	RequestsTotal    atomic.Uint64
	RequestsOK       atomic.Uint64
	RequestsErr      atomic.Uint64
	PromptTokens     atomic.Uint64
	CompletionTokens atomic.Uint64
	CachedTokens     atomic.Uint64
	LoopStops        atomic.Uint64
	LoopRecoveries   atomic.Uint64
	TTFTSumNanos     atomic.Uint64
	TTFTCount        atomic.Uint64
}

// ObserveTTFT records time-to-first-token latency for one stream or completion.
func (m *Metrics) ObserveTTFT(d time.Duration) {
	if d < 0 {
		d = 0
	}
	m.TTFTSumNanos.Add(uint64(d.Nanoseconds()))
	m.TTFTCount.Add(1)
}

// WritePrometheus writes Prometheus text exposition metrics to w.
func (m *Metrics) WritePrometheus(w http.ResponseWriter, sched SchedulerSnapshot, vramMiB float64, modelLoaded bool) {
	w.Header().Set("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
	loadedInt := 0
	if modelLoaded {
		loadedInt = 1
	}
	ttftSumSec := float64(m.TTFTSumNanos.Load()) / 1e9

	fmt.Fprintf(w,
		"# HELP tabby_model_loaded Whether a model is currently loaded (1 or 0).\n"+
			"# TYPE tabby_model_loaded gauge\n"+
			"tabby_model_loaded %d\n"+
			"# HELP tabby_requests_total Total inference requests.\n"+
			"# TYPE tabby_requests_total counter\n"+
			"tabby_requests_total{status=\"ok\"} %d\n"+
			"tabby_requests_total{status=\"error\"} %d\n"+
			"# HELP tabby_active_requests Currently executing scheduler slots.\n"+
			"# TYPE tabby_active_requests gauge\n"+
			"tabby_active_requests %d\n"+
			"# HELP tabby_queued_requests Requests waiting for a scheduler slot.\n"+
			"# TYPE tabby_queued_requests gauge\n"+
			"tabby_queued_requests %d\n"+
			"# HELP tabby_prompt_tokens_total Total prompt tokens evaluated.\n"+
			"# TYPE tabby_prompt_tokens_total counter\n"+
			"tabby_prompt_tokens_total %d\n"+
			"# HELP tabby_completion_tokens_total Total completion tokens generated.\n"+
			"# TYPE tabby_completion_tokens_total counter\n"+
			"tabby_completion_tokens_total %d\n"+
			"# HELP tabby_cached_tokens_total Total prefix-cached prompt tokens.\n"+
			"# TYPE tabby_cached_tokens_total counter\n"+
			"tabby_cached_tokens_total %d\n"+
			"# HELP tabby_ttft_seconds Time to first token summary.\n"+
			"# TYPE tabby_ttft_seconds summary\n"+
			"tabby_ttft_seconds_sum %.6f\n"+
			"tabby_ttft_seconds_count %d\n"+
			"# HELP tabby_loop_stops_total Generations stopped or recovered by loop guard.\n"+
			"# TYPE tabby_loop_stops_total counter\n"+
			"tabby_loop_stops_total{action=\"stop\"} %d\n"+
			"tabby_loop_stops_total{action=\"recover_thinking\"} %d\n"+
			"# HELP tabby_vram_mib Reported worker VRAM usage in MiB.\n"+
			"# TYPE tabby_vram_mib gauge\n"+
			"tabby_vram_mib %.2f\n",
		loadedInt,
		m.RequestsOK.Load(),
		m.RequestsErr.Load(),
		sched.ActiveSlots,
		sched.Queued,
		m.PromptTokens.Load(),
		m.CompletionTokens.Load(),
		m.CachedTokens.Load(),
		ttftSumSec,
		m.TTFTCount.Load(),
		m.LoopStops.Load(),
		m.LoopRecoveries.Load(),
		vramMiB,
	)
}
