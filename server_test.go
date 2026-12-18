package tabby

import (
	"bufio"
	"bytes"
	"context"
	"encoding/binary"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func setupMockServer(t *testing.T, auth AuthConfig) (*Server, string, string) {
	t.Helper()
	root := t.TempDir()
	modelDir := filepath.Join(root, "models", "demo-qwen4")
	loraDir := filepath.Join(root, "loras", "style-lora")
	if err := os.MkdirAll(modelDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(loraDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(modelDir, "config.json"), []byte(`{"model_type":"qwen"}`), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(loraDir, "adapter_config.json"), []byte(`{}`), 0o644); err != nil {
		t.Fatal(err)
	}
	tokCfg := `{
		"bos_token": "",
		"eos_token": "<|im_end|>",
		"chat_template": "{% if tools %}TOOLS={{ tools | tojson }}\n{% endif %}{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
	}`
	if err := os.WriteFile(filepath.Join(modelDir, "tokenizer_config.json"), []byte(tokCfg), 0o644); err != nil {
		t.Fatal(err)
	}

	cfg := DefaultConfig()
	cfg.Model.ModelDir = filepath.Join(root, "models")
	cfg.Model.ModelName = "demo-qwen4"
	cfg.LoRA.LoRADir = filepath.Join(root, "loras")
	cfg.Developer.WorkerPath = filepath.Join("testdata", "mock_worker.py")
	cfg.Auth = auth

	pool, err := NewWorkerPool(cfg)
	if err != nil {
		t.Fatalf("new pool: %v", err)
	}
	sched := NewScheduler(cfg.Model.Replicas, cfg.Model.MaxBatchSize, cfg.Model.FastLaneFraction)
	srv := NewServer(cfg, pool, sched)
	t.Cleanup(func() {
		if err := srv.Close(); err != nil {
			t.Errorf("close server: %v", err)
		}
	})
	return srv, modelDir, loraDir
}

func doJSONReq(t *testing.T, h http.Handler, method, path string, body any, headers map[string]string) *httptest.ResponseRecorder {
	t.Helper()
	var rBody []byte
	if body != nil {
		var err error
		rBody, err = json.Marshal(body)
		if err != nil {
			t.Fatal(err)
		}
	}
	req := httptest.NewRequest(method, path, bytes.NewReader(rBody))
	req.Header.Set("Content-Type", "application/json")
	for k, v := range headers {
		req.Header.Set(k, v)
	}
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, req)
	return rec
}

func TestEndToEndServerRoutesAuthAndCancellation(t *testing.T) {
	srv, _, _ := setupMockServer(t, AuthConfig{
		APIKey:   "sk-user",
		AdminKey: "sk-admin",
	})
	h := srv.Handler()
	userHdr := map[string]string{"Authorization": "Bearer sk-user"}
	adminHdr := map[string]string{"X-Admin-Key": "sk-admin"}

	// Unauthenticated /health and /metrics succeed; /v1/models rejects missing token.
	if rec := doJSONReq(t, h, "GET", "/health", nil, nil); rec.Code != 200 {
		t.Fatalf("GET /health status=%d body=%s", rec.Code, rec.Body.String())
	}
	if rec := doJSONReq(t, h, "GET", "/v1/models", nil, nil); rec.Code != 401 {
		t.Fatalf("expected 401 on unauthenticated /v1/models, got %d", rec.Code)
	}
	if rec := doJSONReq(t, h, "POST", "/v1/model/load", map[string]any{"model_name": "demo-qwen4"}, userHdr); rec.Code != 403 {
		t.Fatalf("expected 403 using api_key on admin route, got %d", rec.Code)
	}

	// Load model as admin.
	if rec := doJSONReq(t, h, "POST", "/v1/model/load", map[string]any{"model_name": "demo-qwen4"}, adminHdr); rec.Code != 200 {
		t.Fatalf("POST /v1/model/load failed (%d): %s", rec.Code, rec.Body.String())
	}
	if rec := doJSONReq(t, h, "GET", "/v1/model", nil, userHdr); rec.Code != 200 || !strings.Contains(rec.Body.String(), "demo-qwen4") {
		t.Fatalf("GET /v1/model unexpected (%d): %s", rec.Code, rec.Body.String())
	}
	if rec := doJSONReq(t, h, "GET", "/v1/model/list", nil, userHdr); rec.Code != 200 || !strings.Contains(rec.Body.String(), "demo-qwen4") {
		t.Fatalf("GET /v1/model/list unexpected (%d): %s", rec.Code, rec.Body.String())
	}

	// LoRA load/get/list/unload + tokenize/detokenize.
	if rec := doJSONReq(t, h, "GET", "/v1/lora/list", nil, userHdr); rec.Code != 200 || !strings.Contains(rec.Body.String(), "style-lora") {
		t.Fatalf("GET /v1/lora/list unexpected: %s", rec.Body.String())
	}
	if rec := doJSONReq(t, h, "POST", "/v1/lora/load", map[string]any{"name": "style-lora", "scaling": 0.8}, adminHdr); rec.Code != 200 {
		t.Fatalf("POST /v1/lora/load failed: %s", rec.Body.String())
	}
	if rec := doJSONReq(t, h, "GET", "/v1/lora", nil, userHdr); rec.Code != 200 || !strings.Contains(rec.Body.String(), "style-lora") {
		t.Fatalf("GET /v1/lora unexpected: %s", rec.Body.String())
	}
	if rec := doJSONReq(t, h, "POST", "/v1/lora/unload", nil, adminHdr); rec.Code != 200 {
		t.Fatalf("POST /v1/lora/unload failed: %s", rec.Body.String())
	}
	if rec := doJSONReq(t, h, "POST", "/v1/token/encode", map[string]any{"text": "abc"}, userHdr); rec.Code != 200 || !strings.Contains(rec.Body.String(), "[97,98,99]") {
		t.Fatalf("POST /v1/token/encode unexpected: %s", rec.Body.String())
	}
	if rec := doJSONReq(t, h, "POST", "/v1/token/decode", map[string]any{"tokens": []int{97, 98, 99}}, userHdr); rec.Code != 200 || !strings.Contains(rec.Body.String(), `"abc"`) {
		t.Fatalf("POST /v1/token/decode unexpected: %s", rec.Body.String())
	}

	// Non-streaming OpenAI chat completion with thinking + tool call parsing + logprobs + cached_tokens.
	chatRec := doJSONReq(t, h, "POST", "/v1/chat/completions", map[string]any{
		"model": "demo-qwen4",
		"messages": []map[string]any{
			{"role": "user", "content": "MODE:TOOL call ping"},
		},
		"logprobs":     true,
		"top_logprobs": 2,
	}, userHdr)
	if chatRec.Code != 200 {
		t.Fatalf("POST /v1/chat/completions failed (%d): %s", chatRec.Code, chatRec.Body.String())
	}
	var chatResp struct {
		Choices []struct {
			FinishReason string `json:"finish_reason"`
			Message      struct {
				Reasoning string `json:"reasoning_content"`
				ToolCalls []struct {
					Function struct {
						Name      string `json:"name"`
						Arguments string `json:"arguments"`
					} `json:"function"`
				} `json:"tool_calls"`
			} `json:"message"`
		} `json:"choices"`
		Usage struct {
			PromptTokensDetails struct {
				CachedTokens int `json:"cached_tokens"`
			} `json:"prompt_tokens_details"`
		} `json:"usage"`
	}
	if err := json.Unmarshal(chatRec.Body.Bytes(), &chatResp); err != nil {
		t.Fatal(err)
	}
	if len(chatResp.Choices) != 1 || chatResp.Choices[0].FinishReason != "tool_calls" || chatResp.Choices[0].Message.Reasoning != "plan" || len(chatResp.Choices[0].Message.ToolCalls) != 1 {
		t.Fatalf("unexpected chat response: %s", chatRec.Body.String())
	}
	if chatResp.Usage.PromptTokensDetails.CachedTokens != 8 {
		t.Fatalf("expected cached_tokens=8, got %+v", chatResp.Usage)
	}

	// Streaming OpenAI chat completions with stream_options.include_usage.
	sseRec := doJSONReq(t, h, "POST", "/v1/chat/completions", map[string]any{
		"model":          "demo-qwen4",
		"stream":         true,
		"stream_options": map[string]any{"include_usage": true},
		"messages":       []map[string]any{{"role": "user", "content": "MODE:QWEN4_TOOL"}},
	}, userHdr)
	if sseRec.Code != 200 || !strings.Contains(sseRec.Body.String(), `"ping"`) || !strings.Contains(sseRec.Body.String(), `data: [DONE]`) {
		t.Fatalf("unexpected chat SSE (%d): %s", sseRec.Code, sseRec.Body.String())
	}

	// OpenAI legacy /v1/completions.
	cmplRec := doJSONReq(t, h, "POST", "/v1/completions", map[string]any{
		"model":  "demo-qwen4",
		"prompt": "Say hi",
		"echo":   true,
	}, userHdr)
	if cmplRec.Code != 200 || !strings.Contains(cmplRec.Body.String(), "Say hi<think>") {
		t.Fatalf("unexpected /v1/completions (%d): %s", cmplRec.Code, cmplRec.Body.String())
	}

	// Anthropic /v1/messages (streaming SSE).
	anthRec := doJSONReq(t, h, "POST", "/v1/messages", map[string]any{
		"model":      "demo-qwen4",
		"max_tokens": 128,
		"stream":     true,
		"system":     "Be brief.",
		"messages":   []map[string]any{{"role": "user", "content": "MODE:TOOL run"}},
		"tools": []map[string]any{{
			"name":         "ping",
			"description":  "ping tool",
			"input_schema": map[string]any{"type": "object", "properties": map[string]any{"x": map[string]any{"type": "integer"}}},
		}},
	}, userHdr)
	if anthRec.Code != 200 || !strings.Contains(anthRec.Body.String(), "thinking_delta") || !strings.Contains(anthRec.Body.String(), "input_json_delta") || !strings.Contains(anthRec.Body.String(), "message_stop") {
		t.Fatalf("unexpected /v1/messages SSE (%d): %s", anthRec.Code, anthRec.Body.String())
	}

	// Output loop guard stops degenerate looping generation.
	loopRec := doJSONReq(t, h, "POST", "/v1/chat/completions", map[string]any{
		"model":    "demo-qwen4",
		"messages": []map[string]any{{"role": "user", "content": "MODE:LOOP_OUTPUT"}},
	}, userHdr)
	if loopRec.Code != 200 || !strings.Contains(loopRec.Body.String(), `"finish_reason":"length"`) {
		t.Fatalf("expected loop guard length stop (%d): %s", loopRec.Code, loopRec.Body.String())
	}

	// Stats & Prometheus metrics reflect activity.
	if rec := doJSONReq(t, h, "GET", "/v1/stats", nil, userHdr); rec.Code != 200 || !strings.Contains(rec.Body.String(), "cache_tokens_max") {
		t.Fatalf("unexpected /v1/stats (%d): %s", rec.Code, rec.Body.String())
	}
	if rec := doJSONReq(t, h, "GET", "/metrics", nil, nil); rec.Code != 200 || !strings.Contains(rec.Body.String(), "tabby_loop_stops_total{action=\"stop\"} 1") {
		t.Fatalf("unexpected /metrics (%d): %s", rec.Code, rec.Body.String())
	}

	// Disconnect cancellation frees scheduler slots immediately.
	ts := httptest.NewServer(h)
	defer ts.Close()
	ctx, cancel := context.WithCancel(context.Background())
	reqBody, _ := json.Marshal(map[string]any{
		"model":    "demo-qwen4",
		"stream":   true,
		"messages": []map[string]any{{"role": "user", "content": "MODE:SLEEP"}},
	})
	httpReq, _ := http.NewRequestWithContext(ctx, "POST", ts.URL+"/v1/chat/completions", bytes.NewReader(reqBody))
	httpReq.Header.Set("Authorization", "Bearer sk-user")
	resp, err := http.DefaultClient.Do(httpReq)
	if err != nil {
		t.Fatal(err)
	}
	sc := bufio.NewScanner(resp.Body)
	if !sc.Scan() {
		t.Fatal("expected initial SSE chunk before disconnect")
	}
	cancel()
	resp.Body.Close()

	deadline := time.Now().Add(2 * time.Second)
	for srv.sched.Snapshot().ActiveSlots != 0 && time.Now().Before(deadline) {
		time.Sleep(10 * time.Millisecond)
	}
	if active := srv.sched.Snapshot().ActiveSlots; active != 0 {
		t.Fatalf("expected ActiveSlots=0 after disconnect cancel, got %d", active)
	}

	// Unload cleanly.
	if rec := doJSONReq(t, h, "POST", "/v1/model/unload", nil, adminHdr); rec.Code != 200 {
		t.Fatalf("POST /v1/model/unload failed (%d): %s", rec.Code, rec.Body.String())
	}
}

func TestWorkerHotPathFramingAndFastSSE(t *testing.T) {
	var ev WorkerEvent
	if err := json.Unmarshal([]byte(`{"ev":"ready","vram_mib":[4096,2048.5],"active_lora":"/models/loras/my-lora"}`), &ev); err != nil {
		t.Fatalf("unmarshal worker event array vram_mib: %v", err)
	}
	if float64(ev.VRAMMiB) != 6144.5 {
		t.Fatalf("expected summed vram_mib 6144.5, got %v", ev.VRAMMiB)
	}
	if ev.ActiveLoRA == nil || ev.ActiveLoRA.Name != "my-lora" || ev.ActiveLoRA.Scaling != 1.0 {
		t.Fatalf("unexpected decoded active_lora: %+v", ev.ActiveLoRA)
	}

	wc := &workerClient{
		subs:    make(map[string]*subEntry),
		readyCh: make(chan WorkerEvent, 1),
	}
	ch := wc.subscribe("req-9")
	var frame bytes.Buffer
	msg := "hello\n\"world\""
	for _, field := range []any{uint16(1), uint16(len("req-9")), int32(42), uint32(len(msg))} {
		if err := binary.Write(&frame, binary.BigEndian, field); err != nil {
			t.Fatal(err)
		}
	}
	frame.WriteString("req-9")
	frame.WriteString(msg)

	if err := wc.dispatchBinaryDeltas(frame.Bytes()); err != nil {
		t.Fatalf("dispatchBinaryDeltas: %v", err)
	}
	got := <-ch
	if got.Ev != "delta" || got.ID != "req-9" || got.TokenID != 42 || got.Text != msg {
		t.Fatalf("unexpected binary delta event: %+v", got)
	}

	rec := httptest.NewRecorder()
	if err := writeFastChatDeltaSSE(rec, rec, "id\"1", "Qwen3", 1700, true, "content", "a\tb\\c\"d\x01e"); err != nil {
		t.Fatalf("writeFastChatDeltaSSE: %v", err)
	}
	line := strings.TrimPrefix(strings.TrimSpace(rec.Body.String()), "data: ")
	var parsed map[string]any
	if err := json.Unmarshal([]byte(line), &parsed); err != nil {
		t.Fatalf("fast SSE output invalid JSON (%q): %v", line, err)
	}
}
