package tabby

import (
	"bufio"
	"bytes"
	"context"
	_ "embed"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log"
	"net"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"time"
)

//go:embed workers/exl3_worker.py
var embeddedWorkerScript []byte

const (
	maxFrameBytes  = 32 * 1024 * 1024
	binaryDeltaTag = 0x01
)

// TopLogprob mirrors one candidate tuple [token, token_id, logprob] from exl3_worker.py.
type TopLogprob struct {
	Token   string
	TokenID int
	Logprob float64
}

// UnmarshalJSON decodes the 3-element JSON array emitted by the worker.
func (t *TopLogprob) UnmarshalJSON(data []byte) error {
	var raw [3]json.RawMessage
	if err := json.Unmarshal(data, &raw); err != nil {
		return err
	}
	if err := json.Unmarshal(raw[0], &t.Token); err != nil {
		return err
	}
	if err := json.Unmarshal(raw[1], &t.TokenID); err != nil {
		return err
	}
	return json.Unmarshal(raw[2], &t.Logprob)
}

// WorkerEvent represents any event frame emitted by exl3_worker.py.
type WorkerEvent struct {
	Ev               string        `json:"ev"`
	ID               string        `json:"id"`
	Items            []WorkerEvent `json:"items,omitempty"`
	Text             string        `json:"text,omitempty"`
	TokenID          int           `json:"token_id,omitempty"`
	Logprob          *float64      `json:"logprob,omitempty"`
	TopLogprobs      []TopLogprob  `json:"top_logprobs,omitempty"`
	FinishReason     string        `json:"finish_reason,omitempty"`
	PromptTokens     int           `json:"prompt_tokens,omitempty"`
	CompletionTokens int           `json:"completion_tokens,omitempty"`
	CachedTokens     int           `json:"cached_tokens,omitempty"`
	MTPAccepted      int           `json:"mtp_accepted,omitempty"`
	MTPDrafted       int           `json:"mtp_drafted,omitempty"`
	Done             int           `json:"done,omitempty"`
	Total            int           `json:"total,omitempty"`
	Code             string        `json:"code,omitempty"`
	Message          string        `json:"message,omitempty"`
	ModelID          string        `json:"model_id,omitempty"`
	VocabSize        int           `json:"vocab_size,omitempty"`
	MaxSeq           int           `json:"max_seq,omitempty"`
	BPW              float64       `json:"bpw,omitempty"`
	HeadBits         int           `json:"head_bits,omitempty"`
	SpeculativeMode  string        `json:"speculative_mode,omitempty"`
	LoadSeconds      float64       `json:"load_s,omitempty"`
	VRAMMiB          FlexFloat     `json:"vram_mib,omitempty"`
	ActiveLoRA       *ActiveLoRA   `json:"active_lora,omitempty"`
	Tokens           []int         `json:"tokens,omitempty"`
	ActiveJobs       int           `json:"active_jobs,omitempty"`
	KVBits           []int         `json:"kv_bits,omitempty"`
	CPUMoEBytes      int64         `json:"cpu_moe_bytes,omitempty"`
	QSALookups       int64         `json:"qsa_lookups,omitempty"`
	QSAMisses        int64         `json:"qsa_misses,omitempty"`
	QSAFailed        int64         `json:"qsa_fills_failed,omitempty"`
	CacheTokensUsed  int           `json:"cache_tokens_used,omitempty"`
	CacheTokensMax   int           `json:"cache_tokens_max,omitempty"`
}

// FlexFloat accepts either a JSON number or an array of numbers summed into one float64.
type FlexFloat float64

// UnmarshalJSON decodes scalar or per-device array VRAM readings from exl3_worker.py.
func (f *FlexFloat) UnmarshalJSON(data []byte) error {
	trimmed := bytes.TrimSpace(data)
	if len(trimmed) == 0 || bytes.Equal(trimmed, []byte("null")) {
		*f = 0
		return nil
	}
	if trimmed[0] == '[' {
		var arr []float64
		if err := json.Unmarshal(trimmed, &arr); err != nil {
			return err
		}
		var sum float64
		for _, v := range arr {
			sum += v
		}
		*f = FlexFloat(sum)
		return nil
	}
	var v float64
	if err := json.Unmarshal(trimmed, &v); err != nil {
		return err
	}
	*f = FlexFloat(v)
	return nil
}

// ActiveLoRA describes the currently active adapter on the worker.
type ActiveLoRA struct {
	Name    string  `json:"name"`
	Path    string  `json:"path"`
	Scaling float64 `json:"scaling"`
}

// UnmarshalJSON accepts either an object descriptor or a bare adapter path string.
func (a *ActiveLoRA) UnmarshalJSON(data []byte) error {
	trimmed := bytes.TrimSpace(data)
	if len(trimmed) == 0 || bytes.Equal(trimmed, []byte("null")) {
		return nil
	}
	if trimmed[0] == '"' {
		var path string
		if err := json.Unmarshal(trimmed, &path); err != nil {
			return err
		}
		a.Path = path
		a.Name = filepath.Base(path)
		a.Scaling = 1.0
		return nil
	}
	type rawActiveLoRA ActiveLoRA
	return json.Unmarshal(trimmed, (*rawActiveLoRA)(a))
}

// LoadedModel captures metadata for the currently loaded model across replicas.
type LoadedModel struct {
	ModelName       string
	ModelDir        string
	MaxSeqLen       int
	VocabSize       int
	BPW             float64
	HeadBits        int
	SpeculativeMode string
	LoadSeconds     float64
	VRAMMiB         float64
	ActiveLoRA      *ActiveLoRA
}

// EnqueueRequest contains the payload forwarded for worker generation.
type EnqueueRequest struct {
	ID          string         `json:"id"`
	Prompt      string         `json:"prompt"`
	MaxTokens   int            `json:"max_tokens"`
	Sampling    map[string]any `json:"sampling"`
	Stop        []string       `json:"stop,omitempty"`
	Logprobs    bool           `json:"logprobs,omitempty"`
	TopLogprobs int            `json:"top_logprobs,omitempty"`
	JSONSchema  any            `json:"json_schema,omitempty"`
	Grammar     string         `json:"grammar,omitempty"`
	Images      []string       `json:"images,omitempty"`
}

type subEntry struct {
	ch   chan WorkerEvent
	done chan struct{}
}

type workerClient struct {
	index      int
	cmd        *exec.Cmd
	sockPath   string
	conn       net.Conn
	reader     *bufio.Reader
	readBuf    []byte
	sendMu     sync.Mutex
	sendBuf    bytes.Buffer
	subMu      sync.Mutex
	subs       map[string]*subEntry
	readyCh    chan WorkerEvent
	exitErrCh  chan error
	activeJobs atomic.Int64
	closed     atomic.Bool
}

// WorkerPool manages 1 or more UDS Python ExLlamaV3 worker replicas.
type WorkerPool struct {
	cfg        Config
	scriptPath string
	tempScript bool
	reqSeq     atomic.Uint64

	mu      sync.RWMutex
	workers []*workerClient
	loaded  *LoadedModel
}

// NewWorkerPool prepares an empty pool ready to load a model on demand or on boot.
func NewWorkerPool(cfg Config) (*WorkerPool, error) {
	scriptPath := expandHome(cfg.Developer.WorkerPath)
	tempScript := false
	if scriptPath == "" {
		f, err := os.CreateTemp("", "tabby-go-worker-*.py")
		if err != nil {
			return nil, fmt.Errorf("create temp worker script: %w", err)
		}
		if _, err := f.Write(embeddedWorkerScript); err != nil {
			f.Close()
			os.Remove(f.Name())
			return nil, fmt.Errorf("write temp worker script: %w", err)
		}
		if err := f.Chmod(0o700); err != nil {
			f.Close()
			os.Remove(f.Name())
			return nil, fmt.Errorf("chmod temp worker script: %w", err)
		}
		f.Close()
		scriptPath = f.Name()
		tempScript = true
	}
	return &WorkerPool{
		cfg:        cfg,
		scriptPath: scriptPath,
		tempScript: tempScript,
	}, nil
}

// Close shuts down all active workers and removes temporary script artifacts.
func (p *WorkerPool) Close() error {
	var firstErr error
	if err := p.UnloadModel(); err != nil {
		firstErr = err
	}
	if p.tempScript && p.scriptPath != "" {
		if err := os.Remove(p.scriptPath); err != nil && !errors.Is(err, os.ErrNotExist) && firstErr == nil {
			firstErr = err
		}
	}
	return firstErr
}

// Loaded returns a copy of currently loaded model metadata, or nil if unloaded.
func (p *WorkerPool) Loaded() *LoadedModel {
	p.mu.RLock()
	defer p.mu.RUnlock()
	if p.loaded == nil {
		return nil
	}
	cp := *p.loaded
	if p.loaded.ActiveLoRA != nil {
		loraCopy := *p.loaded.ActiveLoRA
		cp.ActiveLoRA = &loraCopy
	}
	return &cp
}

// ActiveReplicas returns the number of live worker processes.
func (p *WorkerPool) ActiveReplicas() int {
	p.mu.RLock()
	defer p.mu.RUnlock()
	return len(p.workers)
}

// LoadOptions overrides config defaults on /v1/model/load requests.
type LoadOptions struct {
	ModelName       string
	MaxSeqLen       int
	CacheMode       string
	SpeculativeMode string
	DraftModelName  string
	GPUSplit        []float64
	DraftGPUSplit   []float64
	LoRAPath        string
	LoRAScaling     float64
	ExtraLoad       map[string]any
	ExtraCache      map[string]any
	ExtraGenerator  map[string]any
}

// LoadModel shuts down any existing workers and boots replicas with the requested model.
func (p *WorkerPool) LoadModel(ctx context.Context, opts LoadOptions) (*LoadedModel, error) {
	if err := p.UnloadModel(); err != nil {
		return nil, fmt.Errorf("unload prior model: %w", err)
	}

	effCfg := p.cfg
	if opts.ModelName != "" {
		effCfg.Model.ModelName = opts.ModelName
	}
	if opts.MaxSeqLen > 0 {
		effCfg.Model.MaxSeqLen = opts.MaxSeqLen
	}
	if opts.CacheMode != "" {
		effCfg.Model.CacheMode = opts.CacheMode
		effCfg.Model.KBits = 0
		effCfg.Model.VBits = 0
	}
	if len(opts.ExtraLoad) > 0 {
		effCfg.Model.ExtraLoad = opts.ExtraLoad
	}
	if len(opts.ExtraCache) > 0 {
		effCfg.Model.ExtraCache = opts.ExtraCache
	}
	if len(opts.ExtraGenerator) > 0 {
		effCfg.Model.ExtraGenerator = opts.ExtraGenerator
	}
	if len(opts.GPUSplit) > 0 {
		effCfg.Model.GPUSplit = opts.GPUSplit
	}
	if len(opts.DraftGPUSplit) > 0 {
		effCfg.DraftModel.DraftGPUSplit = opts.DraftGPUSplit
	}
	if err := effCfg.NormalizeAndValidate(); err != nil {
		return nil, err
	}

	modelDir, err := effCfg.ResolveModelDir(effCfg.Model.ModelName)
	if err != nil {
		return nil, err
	}

	var draftDir string
	draftName := opts.DraftModelName
	if draftName == "" {
		draftName = effCfg.DraftModel.DraftModelName
	}
	if draftName != "" {
		draftDir, err = effCfg.ResolveDraftModelDir(draftName)
		if err != nil {
			return nil, fmt.Errorf("resolve draft model: %w", err)
		}
	}

	loraPath := opts.LoRAPath
	loraScale := opts.LoRAScaling
	if loraPath == "" && len(effCfg.LoRA.LoRAs) > 0 {
		loraPath, err = effCfg.ResolveLoRAPath(effCfg.LoRA.LoRAs[0].Name)
		if err != nil {
			return nil, err
		}
		loraScale = effCfg.LoRA.LoRAs[0].Scaling
	} else if loraPath != "" {
		loraPath, err = effCfg.ResolveLoRAPath(loraPath)
		if err != nil {
			return nil, err
		}
	}

	replicas := effCfg.Model.Replicas
	if replicas <= 0 {
		replicas = 1
	}

	type spawnResult struct {
		idx    int
		worker *workerClient
		ready  WorkerEvent
		err    error
	}
	ch := make(chan spawnResult, replicas)
	for i := 0; i < replicas; i++ {
		go func(idx int) {
			plan := effCfg.WorkerPlan(idx, opts.SpeculativeMode, draftDir, loraPath, loraScale)
			w, ready, err := p.spawnAndLoad(ctx, idx, modelDir, plan)
			ch <- spawnResult{idx: idx, worker: w, ready: ready, err: err}
		}(i)
	}

	workers := make([]*workerClient, replicas)
	var firstReady WorkerEvent
	var loadErr error
	var totalVRAM float64
	for i := 0; i < replicas; i++ {
		res := <-ch
		if res.err != nil {
			if loadErr == nil {
				loadErr = res.err
			}
			continue
		}
		workers[res.idx] = res.worker
		totalVRAM += float64(res.ready.VRAMMiB)
		if res.idx == 0 || firstReady.ModelID == "" {
			firstReady = res.ready
		}
	}

	if loadErr != nil {
		for _, w := range workers {
			if w != nil {
				w.close()
			}
		}
		return nil, loadErr
	}

	modelDisplay := opts.ModelName
	if modelDisplay == "" {
		modelDisplay = effCfg.Model.ModelName
	}
	if modelDisplay == "" {
		modelDisplay = firstReady.ModelID
	} else {
		expandedDisplay := expandHome(modelDisplay)
		if info, statErr := os.Stat(expandedDisplay); statErr == nil && info.IsDir() {
			if abs, absErr := filepath.Abs(expandedDisplay); absErr == nil && abs == modelDir {
				modelDisplay = filepath.Base(modelDir)
			}
		}
	}

	var activeLoRA *ActiveLoRA
	if loraPath != "" {
		activeLoRA = &ActiveLoRA{
			Name:    filepath.Base(loraPath),
			Path:    loraPath,
			Scaling: loraScale,
		}
	}

	loaded := &LoadedModel{
		ModelName:       modelDisplay,
		ModelDir:        modelDir,
		MaxSeqLen:       firstReady.MaxSeq,
		VocabSize:       firstReady.VocabSize,
		BPW:             firstReady.BPW,
		HeadBits:        firstReady.HeadBits,
		SpeculativeMode: firstReady.SpeculativeMode,
		LoadSeconds:     firstReady.LoadSeconds,
		VRAMMiB:         totalVRAM,
		ActiveLoRA:      activeLoRA,
	}

	p.mu.Lock()
	p.workers = workers
	p.loaded = loaded
	p.mu.Unlock()
	return p.Loaded(), nil
}

// UnloadModel terminates all running workers and clears loaded model state.
func (p *WorkerPool) UnloadModel() error {
	p.mu.Lock()
	workers := p.workers
	p.workers = nil
	p.loaded = nil
	p.mu.Unlock()

	var firstErr error
	for _, w := range workers {
		if w == nil {
			continue
		}
		if err := w.close(); err != nil && firstErr == nil {
			firstErr = err
		}
	}
	return firstErr
}

func buildWorkerEnv(base []string, cfg Config, replicaIdx int) []string {
	env := make([]string, 0, len(base)+3)
	hasOrder := false
	hasUnbuf := false
	devs := cfg.ReplicaDevices(replicaIdx)
	overrideVisible := len(devs) > 0 && !cfg.Model.TensorParallel && len(cfg.Model.GPUSplit) == 0

	for _, entry := range base {
		if strings.HasPrefix(entry, "CUDA_DEVICE_ORDER=") {
			hasOrder = true
		} else if strings.HasPrefix(entry, "PYTHONUNBUFFERED=") {
			hasUnbuf = true
		} else if overrideVisible && strings.HasPrefix(entry, "CUDA_VISIBLE_DEVICES=") {
			continue
		}
		env = append(env, entry)
	}
	if !hasUnbuf {
		env = append(env, "PYTHONUNBUFFERED=1")
	}
	if !hasOrder {
		env = append(env, "CUDA_DEVICE_ORDER=PCI_BUS_ID")
	}
	if overrideVisible {
		parts := make([]string, len(devs))
		for i, d := range devs {
			parts[i] = fmt.Sprintf("%d", d)
		}
		env = append(env, "CUDA_VISIBLE_DEVICES="+strings.Join(parts, ","))
	}
	return env
}

func (p *WorkerPool) spawnAndLoad(ctx context.Context, replicaIdx int, modelDir string, plan map[string]any) (*workerClient, WorkerEvent, error) {
	sockFile, err := os.CreateTemp("", fmt.Sprintf("tabby-go-r%d-*.sock", replicaIdx))
	if err != nil {
		return nil, WorkerEvent{}, fmt.Errorf("allocate socket path: %w", err)
	}
	sockPath := sockFile.Name()
	sockFile.Close()
	os.Remove(sockPath)

	listener, err := net.Listen("unix", sockPath)
	if err != nil {
		return nil, WorkerEvent{}, fmt.Errorf("listen unix socket %q: %w", sockPath, err)
	}

	args := []string{p.scriptPath, "--socket", sockPath}
	if p.cfg.Developer.CleanKernelCache {
		args = append(args, "--clean-kernel-cache")
	}
	pyBin := p.cfg.EffectivePython()
	cmd := exec.Command(pyBin, args...)
	cmd.Env = buildWorkerEnv(os.Environ(), p.cfg, replicaIdx)

	stderr, err := cmd.StderrPipe()
	if err != nil {
		listener.Close()
		os.Remove(sockPath)
		return nil, WorkerEvent{}, fmt.Errorf("pipe worker stderr: %w", err)
	}
	if err := cmd.Start(); err != nil {
		listener.Close()
		os.Remove(sockPath)
		return nil, WorkerEvent{}, fmt.Errorf("start python worker (%s): %w", p.cfg.EffectivePython(), err)
	}

	go func() {
		sc := bufio.NewScanner(stderr)
		for sc.Scan() {
			log.Printf("[worker-%d] %s", replicaIdx, sc.Text())
		}
	}()

	exitErrCh := make(chan error, 1)
	go func() {
		exitErrCh <- cmd.Wait()
	}()

	connCh := make(chan net.Conn, 1)
	acceptErrCh := make(chan error, 1)
	go func() {
		c, aErr := listener.Accept()
		listener.Close()
		if aErr != nil {
			acceptErrCh <- aErr
			return
		}
		connCh <- c
	}()

	acceptTimer := time.NewTimer(15 * time.Second)
	defer acceptTimer.Stop()
	var conn net.Conn
	select {
	case conn = <-connCh:
	case aErr := <-acceptErrCh:
		cleanupFailedSpawn(nil, cmd, sockPath)
		return nil, WorkerEvent{}, fmt.Errorf("accept worker socket: %w", aErr)
	case waitErr := <-exitErrCh:
		cleanupFailedSpawn(listener, nil, sockPath)
		return nil, WorkerEvent{}, fmt.Errorf("worker exited before UDS handshake: %w", waitErr)
	case <-acceptTimer.C:
		cleanupFailedSpawn(listener, cmd, sockPath)
		return nil, WorkerEvent{}, errors.New("timed out waiting for worker UDS connection")
	case <-ctx.Done():
		cleanupFailedSpawn(listener, cmd, sockPath)
		return nil, WorkerEvent{}, ctx.Err()
	}

	wc := &workerClient{
		index:     replicaIdx,
		cmd:       cmd,
		sockPath:  sockPath,
		conn:      conn,
		reader:    bufio.NewReaderSize(conn, 64*1024),
		readBuf:   make([]byte, 0, 8192),
		subs:      make(map[string]*subEntry),
		readyCh:   make(chan WorkerEvent, 1),
		exitErrCh: exitErrCh,
	}
	go wc.readLoop()

	if err := wc.sendJSON(map[string]any{
		"op":        "load",
		"model_dir": modelDir,
		"plan":      plan,
	}); err != nil {
		wc.close()
		return nil, WorkerEvent{}, fmt.Errorf("send load command: %w", err)
	}

	select {
	case ev, ok := <-wc.readyCh:
		if !ok {
			wc.close()
			return nil, WorkerEvent{}, errors.New("worker closed before reporting ready")
		}
		if ev.Ev == "error" {
			wc.close()
			if strings.Contains(ev.Message, "No module named 'exllamav3'") {
				return nil, WorkerEvent{}, fmt.Errorf("exllamav3 not found in %q (pass --python /path/to/venv/bin/python, set TABBY_PYTHON, or activate your ExLlamaV3 venv)", pyBin)
			}
			return nil, WorkerEvent{}, fmt.Errorf("worker load error (%s): %s", ev.Code, ev.Message)
		}
		return wc, ev, nil
	case waitErr := <-wc.exitErrCh:
		wc.close()
		return nil, WorkerEvent{}, fmt.Errorf("worker exited during model load: %w", waitErr)
	case <-ctx.Done():
		wc.close()
		return nil, WorkerEvent{}, ctx.Err()
	}
}

func (wc *workerClient) sendJSON(payload any) error {
	wc.sendMu.Lock()
	defer wc.sendMu.Unlock()

	wc.sendBuf.Reset()
	wc.sendBuf.Write([]byte{0, 0, 0, 0})
	enc := json.NewEncoder(&wc.sendBuf)
	enc.SetEscapeHTML(false)
	if err := enc.Encode(payload); err != nil {
		return err
	}
	b := wc.sendBuf.Bytes()
	payloadLen := len(b) - 4
	if payloadLen > maxFrameBytes {
		return fmt.Errorf("frame exceeds %d bytes", maxFrameBytes)
	}
	binary.BigEndian.PutUint32(b[:4], uint32(payloadLen))
	_, err := wc.conn.Write(b)
	return err
}

func (wc *workerClient) readLoop() {
	defer func() {
		wc.subMu.Lock()
		for id, sub := range wc.subs {
			close(sub.ch)
			delete(wc.subs, id)
		}
		wc.subMu.Unlock()
		close(wc.readyCh)
	}()

	src := io.Reader(wc.conn)
	if wc.reader != nil {
		src = wc.reader
	}
	var header [4]byte
	for {
		if _, err := io.ReadFull(src, header[:]); err != nil {
			return
		}
		size := int(binary.BigEndian.Uint32(header[:]))
		if size <= 0 || size > maxFrameBytes {
			return
		}
		if cap(wc.readBuf) < size {
			wc.readBuf = make([]byte, size)
		}
		body := wc.readBuf[:size]
		if _, err := io.ReadFull(src, body); err != nil {
			return
		}
		if body[0] == binaryDeltaTag {
			if err := wc.dispatchBinaryDeltas(body[1:]); err != nil {
				log.Printf("[worker-%d] invalid binary delta frame: %v", wc.index, err)
			}
			continue
		}
		var ev WorkerEvent
		if err := json.Unmarshal(body, &ev); err != nil {
			log.Printf("[worker-%d] invalid event json: %v", wc.index, err)
			continue
		}
		wc.dispatchEvent(ev)
	}
}

func (wc *workerClient) dispatchBinaryDeltas(payload []byte) error {
	if len(payload) < 2 {
		return errors.New("truncated binary delta count")
	}
	count := int(binary.BigEndian.Uint16(payload[:2]))
	off := 2
	for i := 0; i < count; i++ {
		if off+10 > len(payload) {
			return errors.New("truncated binary delta header")
		}
		idLen := int(binary.BigEndian.Uint16(payload[off : off+2]))
		tokenID := int(int32(binary.BigEndian.Uint32(payload[off+2 : off+6])))
		textLen := int(binary.BigEndian.Uint32(payload[off+6 : off+10]))
		off += 10
		if off+idLen+textLen > len(payload) {
			return errors.New("truncated binary delta body")
		}
		id := string(payload[off : off+idLen])
		off += idLen
		text := string(payload[off : off+textLen])
		off += textLen
		wc.dispatchEvent(WorkerEvent{
			Ev:      "delta",
			ID:      id,
			TokenID: tokenID,
			Text:    text,
		})
	}
	return nil
}

func (wc *workerClient) dispatchEvent(ev WorkerEvent) {
	if ev.Ev == "batch" {
		for _, item := range ev.Items {
			wc.dispatchEvent(item)
		}
		return
	}
	if ev.Ev == "ready" || (ev.Ev == "error" && ev.ID == "") {
		select {
		case wc.readyCh <- ev:
		default:
		}
		return
	}

	wc.subMu.Lock()
	sub, ok := wc.subs[ev.ID]
	terminal := ev.Ev == "done" || ev.Ev == "error" || ev.Ev == "tokens" || ev.Ev == "detokenized" || ev.Ev == "lora_status" || ev.Ev == "stats"
	if ok && terminal {
		delete(wc.subs, ev.ID)
	}
	wc.subMu.Unlock()

	if !ok {
		return
	}
	select {
	case sub.ch <- ev:
	case <-sub.done:
	}
	if terminal {
		close(sub.ch)
	}
}

func (wc *workerClient) subscribe(reqID string) chan WorkerEvent {
	sub := &subEntry{
		ch:   make(chan WorkerEvent, 256),
		done: make(chan struct{}),
	}
	wc.subMu.Lock()
	wc.subs[reqID] = sub
	wc.subMu.Unlock()
	return sub.ch
}

func (wc *workerClient) unsubscribe(reqID string) {
	wc.subMu.Lock()
	sub, ok := wc.subs[reqID]
	if ok {
		delete(wc.subs, reqID)
	}
	wc.subMu.Unlock()
	if ok {
		close(sub.done)
	}
}

func cleanupFailedSpawn(listener net.Listener, cmd *exec.Cmd, sockPath string) {
	if listener != nil {
		if err := listener.Close(); err != nil && !errors.Is(err, net.ErrClosed) {
			log.Printf("[worker] close listener: %v", err)
		}
	}
	if cmd != nil && cmd.Process != nil {
		if err := cmd.Process.Kill(); err != nil && !errors.Is(err, os.ErrProcessDone) {
			log.Printf("[worker] kill subprocess: %v", err)
		}
	}
	if sockPath != "" {
		if err := os.Remove(sockPath); err != nil && !errors.Is(err, os.ErrNotExist) {
			log.Printf("[worker] remove socket %q: %v", sockPath, err)
		}
	}
}

func (wc *workerClient) close() error {
	if !wc.closed.CompareAndSwap(false, true) {
		return nil
	}
	if err := wc.sendJSON(map[string]any{"op": "shutdown"}); err != nil {
		log.Printf("[worker-%d] shutdown send: %v", wc.index, err)
	}
	err := wc.conn.Close()

	done := make(chan error, 1)
	go func() {
		select {
		case e := <-wc.exitErrCh:
			done <- e
		case <-time.After(3 * time.Second):
			if wc.cmd.Process != nil {
				if kErr := wc.cmd.Process.Kill(); kErr != nil && !errors.Is(kErr, os.ErrProcessDone) {
					done <- kErr
					return
				}
			}
			done <- nil
		}
	}()
	if waitErr := <-done; waitErr != nil && err == nil {
		err = waitErr
	}
	if wc.sockPath != "" {
		if rErr := os.Remove(wc.sockPath); rErr != nil && !errors.Is(rErr, os.ErrNotExist) && err == nil {
			err = rErr
		}
	}
	return err
}

func (p *WorkerPool) nextID(prefix string) string {
	return fmt.Sprintf("%s-%d", prefix, p.reqSeq.Add(1))
}

func (p *WorkerPool) pickReplica(prompt string) (*workerClient, error) {
	p.mu.RLock()
	workers := p.workers
	p.mu.RUnlock()

	if len(workers) == 0 {
		return nil, errors.New("no model loaded")
	}
	if len(workers) == 1 {
		return workers[0], nil
	}

	prefixLen := len(prompt)
	if prefixLen > 512 {
		prefixLen = 512
	}
	h := uint64(14695981039346656037)
	for i := 0; i < prefixLen; i++ {
		h ^= uint64(prompt[i])
		h *= 1099511628211
	}
	preferredIdx := int(h % uint64(len(workers)))

	minIdx := 0
	minDepth := workers[0].activeJobs.Load()
	for i := 1; i < len(workers); i++ {
		if d := workers[i].activeJobs.Load(); d < minDepth {
			minDepth = d
			minIdx = i
		}
	}

	prefDepth := workers[preferredIdx].activeJobs.Load()
	if prefDepth <= minDepth+2 {
		return workers[preferredIdx], nil
	}
	return workers[minIdx], nil
}

// JobStream represents an active generation subscription tied to one worker replica.
type JobStream struct {
	ReqID  string
	Events <-chan WorkerEvent

	worker *workerClient
	done   atomic.Bool
}

// Cancel notifies the worker to abort generation if still running.
func (j *JobStream) Cancel() {
	if !j.done.CompareAndSwap(false, true) {
		return
	}
	if err := j.worker.sendJSON(map[string]any{
		"op": "cancel",
		"id": j.ReqID,
	}); err != nil {
		log.Printf("[worker-%d] cancel request %s: %v", j.worker.index, j.ReqID, err)
	}
	j.worker.activeJobs.Add(-1)
	j.worker.unsubscribe(j.ReqID)
}

// Finish marks a normally completed stream so its job accounting decrements once.
func (j *JobStream) Finish() {
	if j.done.CompareAndSwap(false, true) {
		j.worker.activeJobs.Add(-1)
	}
}

// Enqueue submits an inference job to a specific worker replica (falling back
// to prefix-sticky selection when replicaIdx < 0).
func (p *WorkerPool) Enqueue(replicaIdx int, req EnqueueRequest) (*JobStream, error) {
	if req.ID == "" {
		req.ID = p.nextID("req")
	}
	var w *workerClient
	var err error
	if replicaIdx >= 0 {
		p.mu.RLock()
		if replicaIdx < len(p.workers) {
			w = p.workers[replicaIdx]
		}
		p.mu.RUnlock()
	}
	if w == nil {
		w, err = p.pickReplica(req.Prompt)
		if err != nil {
			return nil, err
		}
	}
	ch := w.subscribe(req.ID)
	w.activeJobs.Add(1)

	stop := req.Stop
	if stop == nil {
		stop = []string{}
	}
	sampling := req.Sampling
	if sampling == nil {
		sampling = map[string]any{}
	}
	payload := map[string]any{
		"op":           "enqueue",
		"id":           req.ID,
		"prompt":       req.Prompt,
		"max_tokens":   req.MaxTokens,
		"sampling":     sampling,
		"stop":         stop,
		"logprobs":     req.Logprobs,
		"top_logprobs": req.TopLogprobs,
	}
	if req.JSONSchema != nil {
		payload["json_schema"] = req.JSONSchema
	}
	if req.Grammar != "" {
		payload["grammar"] = req.Grammar
	}
	if len(req.Images) > 0 {
		payload["images"] = req.Images
	}

	if err := w.sendJSON(payload); err != nil {
		w.activeJobs.Add(-1)
		w.unsubscribe(req.ID)
		return nil, fmt.Errorf("enqueue job: %w", err)
	}
	return &JobStream{
		ReqID:  req.ID,
		Events: ch,
		worker: w,
	}, nil
}

func (p *WorkerPool) callWorker(ctx context.Context, w *workerClient, req map[string]any) (WorkerEvent, error) {
	id, _ := req["id"].(string)
	if id == "" {
		id = p.nextID("rpc")
		req["id"] = id
	}
	ch := w.subscribe(id)
	if err := w.sendJSON(req); err != nil {
		w.unsubscribe(id)
		return WorkerEvent{}, err
	}
	select {
	case ev, ok := <-ch:
		if !ok {
			return WorkerEvent{}, errors.New("worker closed before response")
		}
		if ev.Ev == "error" {
			return WorkerEvent{}, fmt.Errorf("%s: %s", ev.Code, ev.Message)
		}
		return ev, nil
	case <-ctx.Done():
		w.unsubscribe(id)
		return WorkerEvent{}, ctx.Err()
	}
}

func (p *WorkerPool) firstWorker() (*workerClient, error) {
	p.mu.RLock()
	defer p.mu.RUnlock()
	if len(p.workers) == 0 {
		return nil, errors.New("no model loaded")
	}
	return p.workers[0], nil
}

// Tokenize encodes text via the loaded ExLlamaV3 tokenizer.
func (p *WorkerPool) Tokenize(ctx context.Context, text string, addBOS bool) ([]int, error) {
	w, err := p.firstWorker()
	if err != nil {
		return nil, err
	}
	ev, err := p.callWorker(ctx, w, map[string]any{
		"op":      "tokenize",
		"text":    text,
		"add_bos": addBOS,
	})
	if err != nil {
		return nil, err
	}
	return ev.Tokens, nil
}

// Detokenize decodes token IDs via the loaded ExLlamaV3 tokenizer.
func (p *WorkerPool) Detokenize(ctx context.Context, tokens []int) (string, error) {
	w, err := p.firstWorker()
	if err != nil {
		return "", err
	}
	ev, err := p.callWorker(ctx, w, map[string]any{
		"op":     "detokenize",
		"tokens": tokens,
	})
	if err != nil {
		return "", err
	}
	return ev.Text, nil
}

// LoadLoRA applies a LoRA adapter across all live replicas.
func (p *WorkerPool) LoadLoRA(ctx context.Context, nameOrPath string, scaling float64) (*ActiveLoRA, error) {
	loraPath, err := p.cfg.ResolveLoRAPath(nameOrPath)
	if err != nil {
		return nil, err
	}
	if scaling == 0 {
		scaling = 1.0
	}
	p.mu.RLock()
	workers := append([]*workerClient(nil), p.workers...)
	p.mu.RUnlock()
	if len(workers) == 0 {
		return nil, errors.New("no model loaded")
	}
	var last *ActiveLoRA
	for _, w := range workers {
		ev, err := p.callWorker(ctx, w, map[string]any{
			"op":      "load_lora",
			"path":    loraPath,
			"scaling": scaling,
		})
		if err != nil {
			return nil, err
		}
		last = ev.ActiveLoRA
	}
	p.mu.Lock()
	if p.loaded != nil {
		p.loaded.ActiveLoRA = last
	}
	p.mu.Unlock()
	return last, nil
}

// UnloadLoRA clears active LoRAs across all live replicas.
func (p *WorkerPool) UnloadLoRA(ctx context.Context) error {
	p.mu.RLock()
	workers := append([]*workerClient(nil), p.workers...)
	p.mu.RUnlock()
	if len(workers) == 0 {
		return errors.New("no model loaded")
	}
	for _, w := range workers {
		if _, err := p.callWorker(ctx, w, map[string]any{"op": "unload_lora"}); err != nil {
			return err
		}
	}
	p.mu.Lock()
	if p.loaded != nil {
		p.loaded.ActiveLoRA = nil
	}
	p.mu.Unlock()
	return nil
}

// Stats queries live memory and cache stats from active worker replicas.
func (p *WorkerPool) Stats(ctx context.Context) ([]WorkerEvent, error) {
	p.mu.RLock()
	workers := append([]*workerClient(nil), p.workers...)
	p.mu.RUnlock()
	if len(workers) == 0 {
		return nil, nil
	}
	out := make([]WorkerEvent, 0, len(workers))
	for _, w := range workers {
		ev, err := p.callWorker(ctx, w, map[string]any{"op": "stats"})
		if err != nil {
			return nil, err
		}
		out = append(out, ev)
	}
	return out, nil
}
