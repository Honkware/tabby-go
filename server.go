package tabby

import (
	"bytes"
	"context"
	"crypto/subtle"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log"
	"net/http"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/Honkware/hfjinja"
	"github.com/mitsuhiko/minijinja/minijinja-go/v3/value"
)

// Server exposes OpenAI, Anthropic, TabbyAPI, and Prometheus HTTP endpoints.
type Server struct {
	cfg     Config
	pool    *WorkerPool
	sched   *Scheduler
	metrics *Metrics
	handler http.Handler

	tmplMu   sync.RWMutex
	chatTmpl *hfjinja.Template

	stopIdle chan struct{}
	idleOnce sync.Once
}

// NewServer constructs a configured HTTP server backed by pool and sched.
func NewServer(cfg Config, pool *WorkerPool, sched *Scheduler) *Server {
	if sched == nil {
		sched = NewScheduler(cfg.Model.Replicas, cfg.Model.MaxBatchSize, cfg.Model.FastLaneFraction)
	}
	s := &Server{
		cfg:      cfg,
		pool:     pool,
		sched:    sched,
		metrics:  &Metrics{},
		stopIdle: make(chan struct{}),
	}
	mux := http.NewServeMux()
	mux.HandleFunc("GET /health", s.handleHealth)
	mux.HandleFunc("GET /metrics", s.handleMetrics)
	mux.HandleFunc("GET /v1/models", s.handleListModels)
	mux.HandleFunc("POST /v1/chat/completions", s.handleChatCompletions)
	mux.HandleFunc("POST /v1/completions", s.handleCompletions)
	mux.HandleFunc("POST /v1/messages", s.handleAnthropicMessages)
	mux.HandleFunc("GET /v1/model", s.handleGetModel)
	mux.HandleFunc("POST /v1/model/load", s.handleLoadModel)
	mux.HandleFunc("POST /v1/model/unload", s.handleUnloadModel)
	mux.HandleFunc("GET /v1/model/list", s.handleListAvailableModels)
	mux.HandleFunc("GET /v1/lora", s.handleGetLoRA)
	mux.HandleFunc("GET /v1/lora/list", s.handleListLoRAs)
	mux.HandleFunc("POST /v1/lora/load", s.handleLoadLoRA)
	mux.HandleFunc("POST /v1/lora/unload", s.handleUnloadLoRA)
	mux.HandleFunc("POST /v1/token/encode", s.handleTokenEncode)
	mux.HandleFunc("POST /v1/token/decode", s.handleTokenDecode)
	mux.HandleFunc("GET /v1/stats", s.handleStats)

	s.handler = s.withMiddleware(mux)
	if cfg.Developer.IdleUnloadSecs > 0 {
		go s.idleLoop(time.Duration(cfg.Developer.IdleUnloadSecs) * time.Second)
	}
	return s
}

// Handler returns the HTTP handler with auth and CORS middleware attached.
func (s *Server) Handler() http.Handler {
	return s.handler
}

// Close stops background watchdogs and closes the worker pool.
func (s *Server) Close() error {
	s.idleOnce.Do(func() {
		close(s.stopIdle)
	})
	return s.pool.Close()
}

// LoadModel loads modelName (or default config model) and compiles its chat template.
func (s *Server) LoadModel(ctx context.Context, opts LoadOptions) (*LoadedModel, error) {
	loaded, err := s.pool.LoadModel(ctx, opts)
	if err != nil {
		return nil, err
	}
	compiled, _ := compileModelChatTemplate(loaded.ModelDir, s.cfg.Model.PromptTemplate)
	s.tmplMu.Lock()
	s.chatTmpl = compiled
	s.tmplMu.Unlock()
	s.sched.SetMaxSeqLen(loaded.MaxSeqLen)
	s.sched.Reconfigure(s.pool.ActiveReplicas(), s.cfg.Model.MaxBatchSize, s.cfg.Model.FastLaneFraction)
	s.sched.TouchActive()
	return loaded, nil
}

func compileModelChatTemplate(modelDir, tmplVariant string) (*hfjinja.Template, error) {
	if tmplVariant != "" {
		if info, err := os.Stat(tmplVariant); err == nil && !info.IsDir() {
			cfg, err := hfjinja.LoadFile(tmplVariant)
			if err != nil {
				return nil, err
			}
			return hfjinja.CompileConfig(cfg, "")
		}
	}
	cfg, err := hfjinja.LoadModelDir(modelDir)
	if err != nil {
		return nil, err
	}
	if tmplVariant != "" {
		if tmpl, err := hfjinja.CompileConfig(cfg, tmplVariant); err == nil {
			return tmpl, nil
		}
	}
	return hfjinja.CompileConfig(cfg, "")
}

func (s *Server) idleLoop(limit time.Duration) {
	ticker := time.NewTicker(5 * time.Second)
	defer ticker.Stop()
	for {
		select {
		case <-s.stopIdle:
			return
		case <-ticker.C:
			if s.pool.Loaded() == nil {
				continue
			}
			if s.sched.IdleSeconds() >= int64(limit.Seconds()) {
				log.Printf("unloading idle model after %s inactivity", limit)
				if err := s.pool.UnloadModel(); err != nil {
					log.Printf("idle unload failed: %v", err)
				}
				s.tmplMu.Lock()
				s.chatTmpl = nil
				s.tmplMu.Unlock()
			}
		}
	}
}

func (s *Server) withMiddleware(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if s.cfg.Network.CORS {
			w.Header().Set("Access-Control-Allow-Origin", "*")
			w.Header().Set("Access-Control-Allow-Headers", "Authorization, Content-Type, X-API-Key, X-Admin-Key")
			w.Header().Set("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
			if r.Method == http.MethodOptions {
				w.WriteHeader(http.StatusNoContent)
				return
			}
		}
		if s.cfg.Logging.LogRequests {
			log.Printf("%s %s", r.Method, r.URL.Path)
		}
		if !s.authorize(w, r) {
			return
		}
		next.ServeHTTP(w, r)
	})
}

func (s *Server) authorize(w http.ResponseWriter, r *http.Request) bool {
	if s.cfg.Network.DisableAuth {
		return true
	}
	if r.URL.Path == "/health" || r.URL.Path == "/metrics" {
		return true
	}
	apiKey := s.cfg.Auth.APIKey
	adminKey := s.cfg.Auth.AdminKey
	if apiKey == "" && adminKey == "" {
		return true
	}

	tok := extractAuthToken(r)
	if tok == "" {
		writeJSONError(w, http.StatusUnauthorized, "unauthorized", "missing API token")
		return false
	}

	isAdminRoute := r.URL.Path == "/v1/model/load" ||
		r.URL.Path == "/v1/model/unload" ||
		r.URL.Path == "/v1/lora/load" ||
		r.URL.Path == "/v1/lora/unload"

	if isAdminRoute {
		if adminKey != "" {
			if subtleEqual(tok, adminKey) {
				return true
			}
			writeJSONError(w, http.StatusForbidden, "forbidden", "admin key required")
			return false
		}
		if subtleEqual(tok, apiKey) {
			return true
		}
		writeJSONError(w, http.StatusForbidden, "forbidden", "invalid admin key")
		return false
	}

	if (apiKey != "" && subtleEqual(tok, apiKey)) || (adminKey != "" && subtleEqual(tok, adminKey)) {
		return true
	}
	writeJSONError(w, http.StatusUnauthorized, "unauthorized", "invalid API key")
	return false
}

func extractAuthToken(r *http.Request) string {
	if auth := r.Header.Get("Authorization"); auth != "" {
		if strings.HasPrefix(strings.ToLower(auth), "bearer ") {
			return strings.TrimSpace(auth[7:])
		}
	}
	if k := r.Header.Get("X-Admin-Key"); k != "" {
		return strings.TrimSpace(k)
	}
	if k := r.Header.Get("X-API-Key"); k != "" {
		return strings.TrimSpace(k)
	}
	return ""
}

func subtleEqual(a, b string) bool {
	if len(a) != len(b) || a == "" {
		return false
	}
	return subtle.ConstantTimeCompare([]byte(a), []byte(b)) == 1
}

type chatCompletionReq struct {
	Model                string           `json:"model"`
	Messages             json.RawMessage  `json:"messages"`
	Tools                json.RawMessage  `json:"tools"`
	Stream               bool             `json:"stream"`
	StreamOptions        *streamOpts      `json:"stream_options"`
	MaxTokens            *int             `json:"max_tokens"`
	MaxCompletionTokens  *int             `json:"max_completion_tokens"`
	Temperature          *float64         `json:"temperature"`
	TopP                 *float64         `json:"top_p"`
	TopK                 *int             `json:"top_k"`
	MinP                 *float64         `json:"min_p"`
	RepetitionPenalty    *float64         `json:"repetition_penalty"`
	FrequencyPenalty     *float64         `json:"frequency_penalty"`
	PresencePenalty      *float64         `json:"presence_penalty"`
	DRYMultiplier        *float64         `json:"dry_multiplier"`
	DRYBase              *float64         `json:"dry_base"`
	DRYAllowedLength     *int             `json:"dry_allowed_length"`
	DRYRange             *int             `json:"dry_range"`
	Seed                 *int64           `json:"seed"`
	Stop                 json.RawMessage  `json:"stop"`
	Logprobs             bool             `json:"logprobs"`
	TopLogprobs          int              `json:"top_logprobs"`
	ResponseFormat       *responseFormat  `json:"response_format"`
	AddGenerationPrompt  *bool            `json:"add_generation_prompt"`
	ContinueFinalMessage bool             `json:"continue_final_message"`
	BanEOSToken          bool             `json:"ban_eos_token"`
	AddBOSToken          *bool            `json:"add_bos_token"`
	ChatTemplateKwargs   map[string]any   `json:"chat_template_kwargs"`
}

type streamOpts struct {
	IncludeUsage bool `json:"include_usage"`
}

type responseFormat struct {
	Type       string `json:"type"`
	JSONSchema *struct {
		Name   string `json:"name"`
		Schema any    `json:"schema"`
	} `json:"json_schema"`
}

type completionReq struct {
	Model             string          `json:"model"`
	Prompt            json.RawMessage `json:"prompt"`
	Stream            bool            `json:"stream"`
	StreamOptions     *streamOpts     `json:"stream_options"`
	MaxTokens         *int            `json:"max_tokens"`
	Temperature       *float64        `json:"temperature"`
	TopP              *float64        `json:"top_p"`
	TopK              *int            `json:"top_k"`
	MinP              *float64        `json:"min_p"`
	RepetitionPenalty *float64        `json:"repetition_penalty"`
	FrequencyPenalty  *float64        `json:"frequency_penalty"`
	PresencePenalty   *float64        `json:"presence_penalty"`
	Seed              *int64          `json:"seed"`
	Stop              json.RawMessage `json:"stop"`
	Logprobs          *int            `json:"logprobs"`
	Echo              bool            `json:"echo"`
	AddBOSToken       *bool           `json:"add_bos_token"`
}

type generationOutcome struct {
	Content          string
	Reasoning        string
	ToolCalls        []accumulatedToolCall
	FinishReason     string
	PromptTokens     int
	CompletionTokens int
	CachedTokens     int
	LogprobsContent  []map[string]any
}

type accumulatedToolCall struct {
	ID        string
	Name      string
	Arguments strings.Builder
}

type generationCallbacks struct {
	onStreamEvent func(ev StreamEvent) error
	onLogprob     func(ev WorkerEvent)
}

func (s *Server) ensureLoadedForRequest(ctx context.Context, requestedModel string) (*LoadedModel, error) {
	if loaded := s.pool.Loaded(); loaded != nil {
		return loaded, nil
	}
	target := strings.TrimSpace(requestedModel)
	if target == "" {
		target = s.cfg.Model.ModelName
	}
	if target == "" {
		return nil, errors.New("no model loaded (start with --model or call POST /v1/model/load)")
	}
	return s.LoadModel(ctx, LoadOptions{ModelName: target})
}

func (s *Server) renderPrompt(rawMsgs, rawTools json.RawMessage, addGenPrompt, continueFinal bool, enableThinking *bool) (string, []string, error) {
	s.tmplMu.RLock()
	tmpl := s.chatTmpl
	s.tmplMu.RUnlock()

	if len(rawMsgs) == 0 {
		return "", nil, errors.New("messages must not be empty")
	}

	msgsVal, err := hfjinja.DecodeOrderedJSON(rawMsgs)
	if err != nil {
		return "", nil, fmt.Errorf("decode messages: %w", err)
	}
	rawMsgSlice, ok := msgsVal.AsSlice()
	if !ok {
		return "", nil, errors.New("messages must be a JSON array")
	}
	images := extractMessageImages(rawMsgSlice)

	var rawToolSlice []value.Value
	if len(rawTools) > 0 && string(rawTools) != "null" {
		toolsVal, err := hfjinja.DecodeOrderedJSON(rawTools)
		if err != nil {
			return "", nil, fmt.Errorf("decode tools: %w", err)
		}
		rawToolSlice, ok = toolsVal.AsSlice()
		if !ok {
			return "", nil, errors.New("tools must be a JSON array")
		}
	}

	if tmpl == nil {
		return fallbackRenderChatML(rawMsgSlice, addGenPrompt), images, nil
	}

	canon := true
	if s.cfg.Model.CanonicalizeTools != nil {
		canon = *s.cfg.Model.CanonicalizeTools
	}
	thinkFlag := enableThinking
	if thinkFlag == nil {
		thinkFlag = s.cfg.Model.EnableThinking
	}

	prompt, err := tmpl.Render(hfjinja.RenderOptions{
		RawMessages:          rawMsgSlice,
		RawTools:             rawToolSlice,
		AddGenerationPrompt:  addGenPrompt && !continueFinal,
		ContinueFinalMessage: continueFinal,
		EnableThinking:       thinkFlag,
		CanonicalizeTools:    canon,
	})
	if err != nil {
		return "", nil, fmt.Errorf("render chat_template: %w", err)
	}
	return prompt, images, nil
}

func extractMessageImages(msgs []value.Value) []string {
	var images []string
	for _, msgVal := range msgs {
		vm, ok := msgVal.AsValueMap()
		if !ok {
			continue
		}
		contentVal, ok := vm.Get(value.FromString("content"))
		if !ok || contentVal.Kind() != value.KindSeq {
			continue
		}
		parts, _ := contentVal.AsSlice()
		for _, partVal := range parts {
			pm, ok := partVal.AsValueMap()
			if !ok {
				continue
			}
			if imgURL, ok := pm.Get(value.FromString("image_url")); ok {
				if im, ok := imgURL.AsValueMap(); ok {
					if urlVal, ok := im.Get(value.FromString("url")); ok {
						if urlStr, ok := urlVal.AsString(); ok && urlStr != "" {
							images = append(images, urlStr)
						}
					}
				} else if urlStr, ok := imgURL.AsString(); ok && urlStr != "" {
					images = append(images, urlStr)
				}
			}
			if urlVal, ok := pm.Get(value.FromString("url")); ok {
				if tVal, ok := pm.Get(value.FromString("type")); ok {
					if ts, _ := tVal.AsString(); ts == "image" {
						if urlStr, ok := urlVal.AsString(); ok && urlStr != "" {
							images = append(images, urlStr)
						}
					}
				}
			}
		}
	}
	return images
}

func fallbackRenderChatML(msgs []value.Value, addGen bool) string {
	var b strings.Builder
	for _, mv := range msgs {
		vm, ok := mv.AsValueMap()
		if !ok {
			continue
		}
		role, _ := vm.Get(value.FromString("role"))
		content, _ := vm.Get(value.FromString("content"))
		fmt.Fprintf(&b, "<|im_start|>%s\n%s<|im_end|>\n", role.String(), content.String())
	}
	if addGen {
		b.WriteString("<|im_start|>assistant\n")
	}
	return b.String()
}

func (s *Server) executeGeneration(
	ctx context.Context,
	req EnqueueRequest,
	parseThinkingAndTools bool,
	cb generationCallbacks,
) (generationOutcome, error) {
	s.metrics.RequestsTotal.Add(1)
	class := ClassifyPrompt(req.Prompt, req.MaxTokens)
	ticket, err := s.sched.AcquireWithBudget(ctx, req.Prompt, req.MaxTokens, class)
	if err != nil {
		s.metrics.RequestsErr.Add(1)
		return generationOutcome{}, err
	}
	defer ticket.Release()

	startTime := time.Now()
	recordedTTFT := false
	startsInThinking := strings.HasSuffix(req.Prompt, "<think>\n") || strings.HasSuffix(req.Prompt, "<think>")

	guard := NewLoopGuard(s.cfg.LoopGuard, startsInThinking)
	var parser *ToolStreamParser
	if parseThinkingAndTools {
		parser = NewToolStreamParser(startsInThinking)
	}

	var outcome generationOutcome
	var textBuf, reasonBuf strings.Builder
	var toolCalls []accumulatedToolCall

	applyParsed := func(evs []StreamEvent) error {
		for _, pev := range evs {
			switch pev.Kind {
			case EvTextDelta:
				textBuf.WriteString(pev.Text)
			case EvReasoningDelta:
				reasonBuf.WriteString(pev.Text)
			case EvToolStart:
				for len(toolCalls) <= pev.Index {
					toolCalls = append(toolCalls, accumulatedToolCall{})
				}
				toolCalls[pev.Index].ID = pev.ID
				toolCalls[pev.Index].Name = pev.Name
			case EvToolArgDelta:
				if pev.Index < len(toolCalls) {
					toolCalls[pev.Index].Arguments.WriteString(pev.Text)
				}
			}
			if cb.onStreamEvent != nil {
				if err := cb.onStreamEvent(pev); err != nil {
					return err
				}
			}
		}
		return nil
	}

	// Allow at most 1 loop-recovery restart if thinking stalls cleanly.
	promptCur := req.Prompt
	maxLeft := req.MaxTokens
	if maxLeft <= 0 {
		maxLeft = 1024
	}
	recoveredOnce := false

	for attempt := 0; attempt < 2; attempt++ {
		attemptReq := req
		attemptReq.ID = ""
		attemptReq.Prompt = promptCur
		attemptReq.MaxTokens = maxLeft

		stream, err := s.pool.Enqueue(ticket.ReplicaIdx, attemptReq)
		if err != nil {
			s.metrics.RequestsErr.Add(1)
			return outcome, err
		}

		restartPrefix := ""
		stoppedByLoop := false
		finished := false

		for !finished {
			select {
			case <-ctx.Done():
				stream.Cancel()
				s.metrics.RequestsErr.Add(1)
				return outcome, ctx.Err()
			case ev, ok := <-stream.Events:
				if !ok {
					stream.Finish()
					finished = true
					continue
				}
				switch ev.Ev {
				case "delta":
					if !recordedTTFT {
						s.metrics.ObserveTTFT(time.Since(startTime))
						recordedTTFT = true
					}
					if cb.onLogprob != nil {
						cb.onLogprob(ev)
					}
					if ev.Logprob != nil {
						outcome.LogprobsContent = append(outcome.LogprobsContent, buildLogprobEntry(ev))
					}

					act := guard.PushToken(ev.TokenID, ev.Text)
					switch act.Kind {
					case LoopRecoverThinking:
						if !recoveredOnce {
							recoveredOnce = true
							s.metrics.LoopRecoveries.Add(1)
							stream.Cancel()
							restartPrefix = act.TrimmedPrefix + "\n</think>\n"
							finished = true
							continue
						}
						s.metrics.LoopStops.Add(1)
						stream.Cancel()
						stoppedByLoop = true
						finished = true
						continue
					case LoopStopRepetition:
						s.metrics.LoopStops.Add(1)
						stream.Cancel()
						stoppedByLoop = true
						finished = true
						continue
					}

					if parser != nil {
						if err := applyParsed(parser.Push(ev.Text)); err != nil {
							stream.Cancel()
							s.metrics.RequestsErr.Add(1)
							return outcome, err
						}
					} else if err := applyParsed([]StreamEvent{{Kind: EvTextDelta, Text: ev.Text}}); err != nil {
						stream.Cancel()
						s.metrics.RequestsErr.Add(1)
						return outcome, err
					}
					outcome.CompletionTokens++
					maxLeft--

				case "done":
					stream.Finish()
					if ev.PromptTokens > outcome.PromptTokens {
						outcome.PromptTokens = ev.PromptTokens
					}
					if ev.CompletionTokens > 0 && attempt == 0 && !recoveredOnce {
						outcome.CompletionTokens = ev.CompletionTokens
					}
					outcome.CachedTokens += ev.CachedTokens
					outcome.FinishReason = ev.FinishReason
					finished = true

				case "error":
					stream.Finish()
					s.metrics.RequestsErr.Add(1)
					return outcome, fmt.Errorf("%s: %s", ev.Code, ev.Message)
				}
			}
		}

		if restartPrefix != "" && maxLeft > 16 {
			promptCur = req.Prompt + restartPrefix
			// Reset parser/guard downstream state outside the closed thinking prefix.
			guard = NewLoopGuard(s.cfg.LoopGuard, false)
			if parser != nil {
				if err := applyParsed(parser.Push("\n</think>\n")); err != nil {
					s.metrics.RequestsErr.Add(1)
					return outcome, err
				}
			}
			continue
		}
		if stoppedByLoop {
			outcome.FinishReason = "length"
		}
		break
	}

	if parser != nil {
		if err := applyParsed(parser.Finish()); err != nil {
			s.metrics.RequestsErr.Add(1)
			return outcome, err
		}
	}

	if outcome.FinishReason == "" {
		outcome.FinishReason = "stop"
	}
	if len(toolCalls) > 0 && outcome.FinishReason == "stop" {
		outcome.FinishReason = "tool_calls"
	}

	outcome.Content = textBuf.String()
	outcome.Reasoning = reasonBuf.String()
	outcome.ToolCalls = toolCalls

	s.metrics.RequestsOK.Add(1)
	s.metrics.PromptTokens.Add(uint64(outcome.PromptTokens))
	s.metrics.CompletionTokens.Add(uint64(outcome.CompletionTokens))
	s.metrics.CachedTokens.Add(uint64(outcome.CachedTokens))
	s.sched.TouchActive()
	return outcome, nil
}

func buildLogprobEntry(ev WorkerEvent) map[string]any {
	top := make([]map[string]any, 0, len(ev.TopLogprobs))
	for _, cand := range ev.TopLogprobs {
		top = append(top, map[string]any{
			"token":   cand.Token,
			"logprob": cand.Logprob,
			"bytes":   []byte(cand.Token),
		})
	}
	return map[string]any{
		"token":        ev.Text,
		"logprob":      *ev.Logprob,
		"bytes":        []byte(ev.Text),
		"top_logprobs": top,
	}
}

func (s *Server) handleChatCompletions(w http.ResponseWriter, r *http.Request) {
	var req chatCompletionReq
	if err := decodeJSONBody(r, &req); err != nil {
		writeJSONError(w, http.StatusBadRequest, "invalid_request_error", err.Error())
		return
	}

	loaded, err := s.ensureLoadedForRequest(r.Context(), req.Model)
	if err != nil {
		writeJSONError(w, http.StatusBadRequest, "model_not_loaded", err.Error())
		return
	}

	addGen := true
	if req.AddGenerationPrompt != nil {
		addGen = *req.AddGenerationPrompt
	}
	var enableThink *bool
	if v, ok := req.ChatTemplateKwargs["enable_thinking"]; ok {
		if b, ok := v.(bool); ok {
			enableThink = &b
		}
	}

	prompt, images, err := s.renderPrompt(req.Messages, req.Tools, addGen, req.ContinueFinalMessage, enableThink)
	if err != nil {
		writeJSONError(w, http.StatusBadRequest, "template_error", err.Error())
		return
	}
	if s.cfg.Logging.LogPrompt {
		log.Printf("prompt (%d bytes):\n%s", len(prompt), prompt)
	}

	maxTok := 1024
	if req.MaxCompletionTokens != nil {
		maxTok = *req.MaxCompletionTokens
	} else if req.MaxTokens != nil {
		maxTok = *req.MaxTokens
	}

	stopWords := parseStopField(req.Stop)
	sampling := map[string]any{
		"temperature":   valOr(req.Temperature, 0.7),
		"top_p":         valOr(req.TopP, 0.95),
		"top_k":         valOr(req.TopK, 0),
		"min_p":         valOr(req.MinP, 0.0),
		"rep_pen":       valOr(req.RepetitionPenalty, 1.0),
		"freq_pen":      valOr(req.FrequencyPenalty, 0.0),
		"pres_pen":      valOr(req.PresencePenalty, 0.0),
		"dry_base":      valOr(req.DRYBase, 1.75),
		"ban_eos_token": req.BanEOSToken,
		"add_bos_token": valOr(req.AddBOSToken, false),
	}
	if req.DRYMultiplier != nil {
		sampling["dry_multiplier"] = *req.DRYMultiplier
	}
	if req.DRYAllowedLength != nil {
		sampling["dry_allowed_length"] = *req.DRYAllowedLength
	}
	if req.DRYRange != nil {
		sampling["dry_range"] = *req.DRYRange
	}
	if req.Seed != nil {
		sampling["seed"] = *req.Seed
	}

	var jsonSchema any
	if req.ResponseFormat != nil && req.ResponseFormat.Type == "json_schema" && req.ResponseFormat.JSONSchema != nil {
		jsonSchema = req.ResponseFormat.JSONSchema.Schema
	}

	enqReq := EnqueueRequest{
		Prompt:      prompt,
		MaxTokens:   maxTok,
		Sampling:    sampling,
		Stop:        stopWords,
		Logprobs:    req.Logprobs,
		TopLogprobs: req.TopLogprobs,
		JSONSchema:  jsonSchema,
		Images:      images,
	}

	respID := fmt.Sprintf("chatcmpl-%d", time.Now().UnixNano())
	created := time.Now().Unix()

	if !req.Stream {
		out, err := s.executeGeneration(r.Context(), enqReq, true, generationCallbacks{})
		if err != nil {
			writeJSONError(w, http.StatusInternalServerError, "generation_error", err.Error())
			return
		}
		var contentVal any
		if out.Content != "" {
			contentVal = out.Content
		}
		msg := map[string]any{
			"role":    "assistant",
			"content": contentVal,
		}
		if out.Reasoning != "" {
			msg["reasoning_content"] = out.Reasoning
		}
		if len(out.ToolCalls) > 0 {
			tcs := make([]map[string]any, len(out.ToolCalls))
			for i, tc := range out.ToolCalls {
				tcs[i] = map[string]any{
					"id":   tc.ID,
					"type": "function",
					"function": map[string]any{
						"name":      tc.Name,
						"arguments": tc.Arguments.String(),
					},
				}
			}
			msg["tool_calls"] = tcs
		}
		choice := map[string]any{
			"index":         0,
			"message":       msg,
			"finish_reason": out.FinishReason,
		}
		if req.Logprobs && len(out.LogprobsContent) > 0 {
			choice["logprobs"] = map[string]any{"content": out.LogprobsContent}
		}
		writeJSON(w, http.StatusOK, map[string]any{
			"id":      respID,
			"object":  "chat.completion",
			"created": created,
			"model":   loaded.ModelName,
			"choices": []any{choice},
			"usage": map[string]any{
				"prompt_tokens":     out.PromptTokens,
				"completion_tokens": out.CompletionTokens,
				"total_tokens":      out.PromptTokens + out.CompletionTokens,
				"prompt_tokens_details": map[string]any{
					"cached_tokens": out.CachedTokens,
				},
			},
		})
		return
	}

	flusher, ok := prepareSSE(w)
	if !ok {
		writeJSONError(w, http.StatusInternalServerError, "stream_unsupported", "streaming unsupported")
		return
	}

	sentRole := false
	writeDeltaChunk := func(delta map[string]any, lpEntry map[string]any) error {
		if !sentRole {
			delta["role"] = "assistant"
			sentRole = true
		}
		choice := map[string]any{
			"index": 0,
			"delta": delta,
		}
		if lpEntry != nil {
			choice["logprobs"] = map[string]any{"content": []any{lpEntry}}
		}
		return writeSSEJSON(w, flusher, map[string]any{
			"id":      respID,
			"object":  "chat.completion.chunk",
			"created": created,
			"model":   loaded.ModelName,
			"choices": []any{choice},
		})
	}

	var pendingLP map[string]any
	out, err := s.executeGeneration(r.Context(), enqReq, true, generationCallbacks{
		onLogprob: func(ev WorkerEvent) {
			if req.Logprobs && ev.Logprob != nil {
				pendingLP = buildLogprobEntry(ev)
			}
		},
		onStreamEvent: func(pev StreamEvent) error {
			lp := pendingLP
			pendingLP = nil
			switch pev.Kind {
			case EvTextDelta:
				if lp == nil {
					incRole := !sentRole
					sentRole = true
					return writeFastChatDeltaSSE(w, flusher, respID, loaded.ModelName, created, incRole, "content", pev.Text)
				}
				return writeDeltaChunk(map[string]any{"content": pev.Text}, lp)
			case EvReasoningDelta:
				if lp == nil {
					incRole := !sentRole
					sentRole = true
					return writeFastChatDeltaSSE(w, flusher, respID, loaded.ModelName, created, incRole, "reasoning_content", pev.Text)
				}
				return writeDeltaChunk(map[string]any{"reasoning_content": pev.Text}, lp)
			case EvToolStart:
				return writeDeltaChunk(map[string]any{
					"tool_calls": []any{map[string]any{
						"index": pev.Index,
						"id":    pev.ID,
						"type":  "function",
						"function": map[string]any{
							"name":      pev.Name,
							"arguments": "",
						},
					}},
				}, lp)
			case EvToolArgDelta:
				return writeDeltaChunk(map[string]any{
					"tool_calls": []any{map[string]any{
						"index": pev.Index,
						"function": map[string]any{
							"arguments": pev.Text,
						},
					}},
				}, lp)
			}
			return nil
		},
	})
	if err != nil {
		writeSSEErrorAndDone(w, flusher, err)
		return
	}

	if err := writeSSEJSON(w, flusher, map[string]any{
		"id":      respID,
		"object":  "chat.completion.chunk",
		"created": created,
		"model":   loaded.ModelName,
		"choices": []any{map[string]any{
			"index":         0,
			"delta":         map[string]any{},
			"finish_reason": out.FinishReason,
		}},
	}); err != nil {
		return
	}
	if req.StreamOptions != nil && req.StreamOptions.IncludeUsage {
		if err := writeSSEJSON(w, flusher, map[string]any{
			"id":      respID,
			"object":  "chat.completion.chunk",
			"created": created,
			"model":   loaded.ModelName,
			"choices": []any{},
			"usage": map[string]any{
				"prompt_tokens":     out.PromptTokens,
				"completion_tokens": out.CompletionTokens,
				"total_tokens":      out.PromptTokens + out.CompletionTokens,
				"prompt_tokens_details": map[string]any{
					"cached_tokens": out.CachedTokens,
				},
			},
		}); err != nil {
			return
		}
	}
	writeSSEDone(w, flusher)
}

func (s *Server) handleCompletions(w http.ResponseWriter, r *http.Request) {
	var req completionReq
	if err := decodeJSONBody(r, &req); err != nil {
		writeJSONError(w, http.StatusBadRequest, "invalid_request_error", err.Error())
		return
	}
	loaded, err := s.ensureLoadedForRequest(r.Context(), req.Model)
	if err != nil {
		writeJSONError(w, http.StatusBadRequest, "model_not_loaded", err.Error())
		return
	}
	prompt, err := parseSinglePrompt(req.Prompt)
	if err != nil {
		writeJSONError(w, http.StatusBadRequest, "invalid_request_error", err.Error())
		return
	}
	enqReq := EnqueueRequest{
		Prompt:    prompt,
		MaxTokens: valOr(req.MaxTokens, 256),
		Sampling: map[string]any{
			"temperature":   valOr(req.Temperature, 0.7),
			"top_p":         valOr(req.TopP, 0.95),
			"top_k":         valOr(req.TopK, 0),
			"min_p":         valOr(req.MinP, 0.0),
			"rep_pen":       valOr(req.RepetitionPenalty, 1.0),
			"freq_pen":      valOr(req.FrequencyPenalty, 0.0),
			"pres_pen":      valOr(req.PresencePenalty, 0.0),
			"add_bos_token": valOr(req.AddBOSToken, true),
		},
		Stop:     parseStopField(req.Stop),
		Logprobs: req.Logprobs != nil && *req.Logprobs > 0,
	}
	if req.Seed != nil {
		enqReq.Sampling["seed"] = *req.Seed
	}
	if req.Logprobs != nil {
		enqReq.TopLogprobs = *req.Logprobs
	}

	respID := fmt.Sprintf("cmpl-%d", time.Now().UnixNano())
	created := time.Now().Unix()

	if !req.Stream {
		out, err := s.executeGeneration(r.Context(), enqReq, false, generationCallbacks{})
		if err != nil {
			writeJSONError(w, http.StatusInternalServerError, "generation_error", err.Error())
			return
		}
		text := out.Content
		if req.Echo {
			text = prompt + text
		}
		writeJSON(w, http.StatusOK, map[string]any{
			"id":      respID,
			"object":  "text_completion",
			"created": created,
			"model":   loaded.ModelName,
			"choices": []any{map[string]any{
				"index":         0,
				"text":          text,
				"finish_reason": out.FinishReason,
			}},
			"usage": map[string]any{
				"prompt_tokens":     out.PromptTokens,
				"completion_tokens": out.CompletionTokens,
				"total_tokens":      out.PromptTokens + out.CompletionTokens,
			},
		})
		return
	}

	flusher, ok := prepareSSE(w)
	if !ok {
		writeJSONError(w, http.StatusInternalServerError, "stream_unsupported", "streaming unsupported")
		return
	}
	out, err := s.executeGeneration(r.Context(), enqReq, false, generationCallbacks{
		onStreamEvent: func(pev StreamEvent) error {
			if pev.Kind != EvTextDelta {
				return nil
			}
			return writeSSEJSON(w, flusher, map[string]any{
				"id":      respID,
				"object":  "text_completion",
				"created": created,
				"model":   loaded.ModelName,
				"choices": []any{map[string]any{
					"index": 0,
					"text":  pev.Text,
				}},
			})
		},
	})
	if err != nil {
		writeSSEErrorAndDone(w, flusher, err)
		return
	}
	if err := writeSSEJSON(w, flusher, map[string]any{
		"id":      respID,
		"object":  "text_completion",
		"created": created,
		"model":   loaded.ModelName,
		"choices": []any{map[string]any{
			"index":         0,
			"text":          "",
			"finish_reason": out.FinishReason,
		}},
	}); err != nil {
		return
	}
	writeSSEDone(w, flusher)
}

func (s *Server) handleHealth(w http.ResponseWriter, _ *http.Request) {
	modelName := ""
	if loaded := s.pool.Loaded(); loaded != nil {
		modelName = loaded.ModelName
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"status": "ok",
		"model":  modelName,
	})
}

func (s *Server) handleMetrics(w http.ResponseWriter, r *http.Request) {
	loaded := s.pool.Loaded()
	vram := 0.0
	if loaded != nil {
		vram = loaded.VRAMMiB
		if stats, err := s.pool.Stats(r.Context()); err == nil && len(stats) > 0 {
			sumVRAM := 0.0
			for _, st := range stats {
				sumVRAM += float64(st.VRAMMiB)
			}
			if sumVRAM > 0 {
				vram = sumVRAM
			}
		}
	}
	s.metrics.WritePrometheus(w, s.sched.Snapshot(), vram, loaded != nil)
}

func (s *Server) handleListModels(w http.ResponseWriter, _ *http.Request) {
	data := []any{}
	if loaded := s.pool.Loaded(); loaded != nil {
		data = append(data, map[string]any{
			"id":       loaded.ModelName,
			"object":   "model",
			"owned_by": "tabby-go",
		})
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"object": "list",
		"data":   data,
	})
}

func (s *Server) handleGetModel(w http.ResponseWriter, _ *http.Request) {
	loaded := s.pool.Loaded()
	if loaded == nil {
		writeJSONError(w, http.StatusNotFound, "model_not_loaded", "no model loaded")
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"id":               loaded.ModelName,
		"object":           "model",
		"model_dir":        loaded.ModelDir,
		"max_seq_len":      loaded.MaxSeqLen,
		"vocab_size":       loaded.VocabSize,
		"bpw":              loaded.BPW,
		"head_bits":        loaded.HeadBits,
		"speculative_mode": loaded.SpeculativeMode,
		"load_s":           loaded.LoadSeconds,
		"vram_mib":         loaded.VRAMMiB,
		"replicas":         s.pool.ActiveReplicas(),
	})
}

func (s *Server) handleLoadModel(w http.ResponseWriter, r *http.Request) {
	var body struct {
		ModelName       string         `json:"model_name"`
		Name            string         `json:"name"`
		MaxSeqLen       int            `json:"max_seq_len"`
		CacheMode       string         `json:"cache_mode"`
		SpeculativeMode string         `json:"speculative_mode"`
		DraftModelName  string         `json:"draft_model_name"`
		GPUSplit        []float64      `json:"gpu_split"`
		DraftGPUSplit   []float64      `json:"draft_gpu_split"`
		LoRAPath        string         `json:"lora_path"`
		LoRAScaling     float64        `json:"lora_scaling"`
		ExtraLoad       map[string]any `json:"extra_load"`
		ExtraCache      map[string]any `json:"extra_cache"`
		ExtraGenerator  map[string]any `json:"extra_generator"`
	}
	if err := decodeJSONBody(r, &body); err != nil {
		writeJSONError(w, http.StatusBadRequest, "invalid_request_error", err.Error())
		return
	}
	name := body.ModelName
	if name == "" {
		name = body.Name
	}
	if name == "" {
		writeJSONError(w, http.StatusBadRequest, "invalid_request_error", "model_name is required")
		return
	}
	loaded, err := s.LoadModel(r.Context(), LoadOptions{
		ModelName:       name,
		MaxSeqLen:       body.MaxSeqLen,
		CacheMode:       body.CacheMode,
		SpeculativeMode: body.SpeculativeMode,
		DraftModelName:  body.DraftModelName,
		GPUSplit:        body.GPUSplit,
		DraftGPUSplit:   body.DraftGPUSplit,
		LoRAPath:        body.LoRAPath,
		LoRAScaling:     body.LoRAScaling,
		ExtraLoad:       body.ExtraLoad,
		ExtraCache:      body.ExtraCache,
		ExtraGenerator:  body.ExtraGenerator,
	})
	if err != nil {
		writeJSONError(w, http.StatusBadRequest, "model_load_failed", err.Error())
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"status":           "loaded",
		"model_name":       loaded.ModelName,
		"max_seq_len":      loaded.MaxSeqLen,
		"speculative_mode": loaded.SpeculativeMode,
		"load_s":           loaded.LoadSeconds,
		"vram_mib":         loaded.VRAMMiB,
		"replicas":         s.pool.ActiveReplicas(),
	})
}

func (s *Server) handleUnloadModel(w http.ResponseWriter, _ *http.Request) {
	if err := s.pool.UnloadModel(); err != nil {
		writeJSONError(w, http.StatusInternalServerError, "unload_failed", err.Error())
		return
	}
	s.tmplMu.Lock()
	s.chatTmpl = nil
	s.tmplMu.Unlock()
	writeJSON(w, http.StatusOK, map[string]any{"status": "unloaded"})
}

func (s *Server) handleListAvailableModels(w http.ResponseWriter, _ *http.Request) {
	models := scanDirsWithMarker(s.cfg.Model.ModelDir, "config.json")
	writeJSON(w, http.StatusOK, map[string]any{"data": models})
}

func (s *Server) handleGetLoRA(w http.ResponseWriter, _ *http.Request) {
	loaded := s.pool.Loaded()
	if loaded == nil {
		writeJSONError(w, http.StatusNotFound, "model_not_loaded", "no model loaded")
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{"data": loaded.ActiveLoRA})
}

func (s *Server) handleListLoRAs(w http.ResponseWriter, _ *http.Request) {
	loras := scanDirsWithMarker(s.cfg.LoRA.LoRADir, "adapter_config.json")
	writeJSON(w, http.StatusOK, map[string]any{"data": loras})
}

func (s *Server) handleLoadLoRA(w http.ResponseWriter, r *http.Request) {
	var body struct {
		Name    string  `json:"name"`
		Path    string  `json:"path"`
		Scaling float64 `json:"scaling"`
	}
	if err := decodeJSONBody(r, &body); err != nil {
		writeJSONError(w, http.StatusBadRequest, "invalid_request_error", err.Error())
		return
	}
	target := body.Name
	if target == "" {
		target = body.Path
	}
	active, err := s.pool.LoadLoRA(r.Context(), target, body.Scaling)
	if err != nil {
		writeJSONError(w, http.StatusBadRequest, "lora_load_failed", err.Error())
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{"data": active})
}

func (s *Server) handleUnloadLoRA(w http.ResponseWriter, r *http.Request) {
	if err := s.pool.UnloadLoRA(r.Context()); err != nil {
		writeJSONError(w, http.StatusBadRequest, "lora_unload_failed", err.Error())
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{"status": "unloaded"})
}

func (s *Server) handleTokenEncode(w http.ResponseWriter, r *http.Request) {
	var body struct {
		Text   string `json:"text"`
		AddBOS bool   `json:"add_bos"`
	}
	if err := decodeJSONBody(r, &body); err != nil {
		writeJSONError(w, http.StatusBadRequest, "invalid_request_error", err.Error())
		return
	}
	tokens, err := s.pool.Tokenize(r.Context(), body.Text, body.AddBOS)
	if err != nil {
		writeJSONError(w, http.StatusBadRequest, "tokenize_failed", err.Error())
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"tokens": tokens,
		"length": len(tokens),
	})
}

func (s *Server) handleTokenDecode(w http.ResponseWriter, r *http.Request) {
	var body struct {
		Tokens []int `json:"tokens"`
	}
	if err := decodeJSONBody(r, &body); err != nil {
		writeJSONError(w, http.StatusBadRequest, "invalid_request_error", err.Error())
		return
	}
	text, err := s.pool.Detokenize(r.Context(), body.Tokens)
	if err != nil {
		writeJSONError(w, http.StatusBadRequest, "detokenize_failed", err.Error())
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{"text": text})
}

func (s *Server) handleStats(w http.ResponseWriter, r *http.Request) {
	snap := s.sched.Snapshot()
	workers, err := s.pool.Stats(r.Context())
	if err != nil {
		writeJSONError(w, http.StatusInternalServerError, "stats_failed", err.Error())
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"model":     s.pool.Loaded(),
		"scheduler": snap,
		"workers":   workers,
	})
}

func scanDirsWithMarker(rootDir, markerFile string) []string {
	entries, err := os.ReadDir(rootDir)
	if err != nil {
		return []string{}
	}
	var out []string
	for _, entry := range entries {
		if !entry.IsDir() {
			continue
		}
		if _, err := os.Stat(filepath.Join(rootDir, entry.Name(), markerFile)); err == nil {
			out = append(out, entry.Name())
		}
	}
	sort.Strings(out)
	if out == nil {
		return []string{}
	}
	return out
}

func decodeJSONBody(r *http.Request, dst any) error {
	dec := json.NewDecoder(io.LimitReader(r.Body, 16*1024*1024))
	return dec.Decode(dst)
}

func writeJSON(w http.ResponseWriter, status int, payload any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	enc := json.NewEncoder(w)
	enc.SetEscapeHTML(false)
	if err := enc.Encode(payload); err != nil {
		log.Printf("write json response: %v", err)
	}
}

func writeSSEErrorAndDone(w http.ResponseWriter, flusher http.Flusher, genErr error) {
	if err := writeSSEJSON(w, flusher, map[string]any{"error": map[string]any{"message": genErr.Error()}}); err != nil {
		return
	}
	writeSSEDone(w, flusher)
}

func writeSSEDone(w http.ResponseWriter, flusher http.Flusher) {
	if _, err := io.WriteString(w, "data: [DONE]\n\n"); err != nil {
		return
	}
	flusher.Flush()
}

func writeJSONError(w http.ResponseWriter, status int, errType, msg string) {
	writeJSON(w, status, map[string]any{
		"error": map[string]any{
			"message": msg,
			"type":    errType,
		},
	})
}

func prepareSSE(w http.ResponseWriter) (http.Flusher, bool) {
	flusher, ok := w.(http.Flusher)
	if !ok {
		return nil, false
	}
	w.Header().Set("Content-Type", "text/event-stream")
	w.Header().Set("Cache-Control", "no-cache")
	w.Header().Set("Connection", "keep-alive")
	w.WriteHeader(http.StatusOK)
	return flusher, true
}

func writeSSEJSON(w http.ResponseWriter, flusher http.Flusher, payload any) error {
	b, err := json.Marshal(payload)
	if err != nil {
		return err
	}
	if _, err := fmt.Fprintf(w, "data: %s\n\n", b); err != nil {
		return err
	}
	flusher.Flush()
	return nil
}

var sseBufPool = sync.Pool{
	New: func() any {
		return bytes.NewBuffer(make([]byte, 0, 512))
	},
}

func writeFastChatDeltaSSE(w http.ResponseWriter, flusher http.Flusher, id, model string, created int64, includeRole bool, field, val string) error {
	buf := sseBufPool.Get().(*bytes.Buffer)
	buf.Reset()
	defer sseBufPool.Put(buf)

	buf.WriteString(`data: {"id":`)
	appendJSONString(buf, id)
	buf.WriteString(`,"object":"chat.completion.chunk","created":`)
	buf.Write(strconv.AppendInt(buf.AvailableBuffer(), created, 10))
	buf.WriteString(`,"model":`)
	appendJSONString(buf, model)
	buf.WriteString(`,"choices":[{"index":0,"delta":{`)
	if includeRole {
		buf.WriteString(`"role":"assistant",`)
	}
	buf.WriteByte('"')
	buf.WriteString(field)
	buf.WriteString(`":`)
	appendJSONString(buf, val)
	buf.WriteString("}}]}\n\n")

	if _, err := w.Write(buf.Bytes()); err != nil {
		return err
	}
	flusher.Flush()
	return nil
}

func appendJSONString(buf *bytes.Buffer, s string) {
	buf.WriteByte('"')
	start := 0
	for i := 0; i < len(s); i++ {
		b := s[i]
		if b >= 0x20 && b != '"' && b != '\\' {
			continue
		}
		if start < i {
			buf.WriteString(s[start:i])
		}
		switch b {
		case '"':
			buf.WriteString(`\"`)
		case '\\':
			buf.WriteString(`\\`)
		case '\n':
			buf.WriteString(`\n`)
		case '\r':
			buf.WriteString(`\r`)
		case '\t':
			buf.WriteString(`\t`)
		default:
			const hex = "0123456789abcdef"
			buf.WriteString(`\u00`)
			buf.WriteByte(hex[b>>4])
			buf.WriteByte(hex[b&0x0f])
		}
		start = i + 1
	}
	if start < len(s) {
		buf.WriteString(s[start:])
	}
	buf.WriteByte('"')
}

func parseSinglePrompt(raw json.RawMessage) (string, error) {
	var s string
	if err := json.Unmarshal(raw, &s); err == nil {
		return s, nil
	}
	var arr []string
	if err := json.Unmarshal(raw, &arr); err == nil && len(arr) > 0 {
		return arr[0], nil
	}
	return "", errors.New("prompt must be a string or non-empty string array")
}

func parseStopField(raw json.RawMessage) []string {
	if len(raw) == 0 || string(raw) == "null" {
		return nil
	}
	var s string
	if err := json.Unmarshal(raw, &s); err == nil && s != "" {
		return []string{s}
	}
	var arr []string
	if err := json.Unmarshal(raw, &arr); err == nil {
		return arr
	}
	return nil
}

func valOr[T any](p *T, def T) T {
	if p == nil {
		return def
	}
	return *p
}
