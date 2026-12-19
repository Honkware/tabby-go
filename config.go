package tabby

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"time"

	"gopkg.in/yaml.v3"
)

// Config mirrors TabbyAPI's config.yml and api_tokens.yml layout with strict
// unknown-field checking and tabby-go scheduler/worker extensions.
type Config struct {
	Network    NetworkConfig    `yaml:"network"`
	Logging    LoggingConfig    `yaml:"logging"`
	Model      ModelConfig      `yaml:"model"`
	LoRA       LoRAConfig       `yaml:"lora"`
	DraftModel DraftModelConfig `yaml:"draft_model"`
	Embeddings EmbeddingsConfig `yaml:"embeddings"`
	Sampling   SamplingDefaults `yaml:"sampling"`
	Developer  DeveloperConfig  `yaml:"developer"`
	Auth       AuthConfig       `yaml:"auth"`
	LoopGuard  LoopGuardConfig  `yaml:"loop_guard"`
}

// NetworkConfig defines HTTP listener and authentication toggles.
type NetworkConfig struct {
	Host                 string   `yaml:"host"`
	Port                 int      `yaml:"port"`
	DisableAuth          bool     `yaml:"disable_auth"`
	CORS                 bool     `yaml:"cors"`
	APIServers           []string `yaml:"api_servers"`
	AllowedOrigins       []string `yaml:"allowed_origins"`
	DisableFetchRequests bool     `yaml:"disable_fetch_requests"`
	SendTracebacks       bool     `yaml:"send_tracebacks"`
	SSEPingInterval      int      `yaml:"sse_ping_interval"`
	AccessLog            bool     `yaml:"access_log"`
	EnableMetrics        *bool    `yaml:"enable_metrics"`
	EnableUI             *bool    `yaml:"enable_ui"`
}

// LoggingConfig mirrors TabbyAPI diagnostic logging flags.
type LoggingConfig struct {
	LogRequests         bool `yaml:"log_requests"`
	LogPrompt           bool `yaml:"log_prompt"`
	LogGenerationParams bool `yaml:"log_generation_params"`
}

// ModelConfig configures model loading, ExLlamaV3 cache, and concurrency.
type ModelConfig struct {
	ModelDir           string         `yaml:"model_dir"`
	ModelName          string         `yaml:"model_name"`
	MaxSeqLen          int            `yaml:"max_seq_len"`
	CacheMode          string         `yaml:"cache_mode"`
	KBits              int            `yaml:"k_bits"`
	VBits              int            `yaml:"v_bits"`
	GPUSplitAuto       bool           `yaml:"gpu_split_auto"`
	GPUSplit           []float64      `yaml:"gpu_split"`
	TensorParallel     bool           `yaml:"tensor_parallel"`
	MaxBatchSize          int            `yaml:"max_batch_size"`
	MaxChunkSize          int            `yaml:"max_chunk_size"`
	ChunkSize             int            `yaml:"chunk_size"`
	CacheSize             int            `yaml:"cache_size"`
	SharedChunkSize       int            `yaml:"shared_chunk_size"`
	PrefillCooldown       *int           `yaml:"prefill_cooldown"`
	FastLaneFraction      float64        `yaml:"fast_lane_fraction"`
	Replicas              int            `yaml:"replicas"`
	Devices               []int          `yaml:"devices"`
	CPUMoEBytes           int64          `yaml:"cpu_moe_bytes"`
	QSAEnabled            bool           `yaml:"qsa_enabled"`
	QSAHotTokens          int            `yaml:"qsa_hot_tokens"`
	SWAFull               bool           `yaml:"swa_full"`
	Warmup                bool           `yaml:"warmup"`
	EnableThinking        *bool          `yaml:"enable_thinking"`
	Reasoning             *bool          `yaml:"reasoning"`
	CanonicalizeTools     *bool          `yaml:"canonicalize_tools"`
	SpeculativeMode       string         `yaml:"speculative_mode"`
	PromptTemplate        string         `yaml:"prompt_template"`
	UseAsDefault          []string       `yaml:"use_as_default"`
	InlineModelLoading    bool           `yaml:"inline_model_loading"`
	UseDummyModels        bool           `yaml:"use_dummy_models"`
	DummyModelNames       []string       `yaml:"dummy_model_names"`
	Backend               string         `yaml:"backend"`
	TensorParallelBackend string         `yaml:"tensor_parallel_backend"`
	AutosplitReserve      []float64      `yaml:"autosplit_reserve"`
	RopeScale             float64        `yaml:"rope_scale"`
	RopeAlpha             *float64       `yaml:"rope_alpha"`
	OutputChunking        *bool          `yaml:"output_chunking"`
	Vision                bool           `yaml:"vision"`
	UseGenerationConfig   bool           `yaml:"use_generation_config"`
	VisionOffload         bool           `yaml:"vision_offload"`
	ExtraLoad             map[string]any `yaml:"extra_load"`
	ExtraCache            map[string]any `yaml:"extra_cache"`
	ExtraGenerator        map[string]any `yaml:"extra_generator"`
}

// LoRAEntry describes a preloaded LoRA adapter entry from config.yml.
type LoRAEntry struct {
	Name    string  `yaml:"name"`
	Scaling float64 `yaml:"scaling"`
}

// LoRAConfig specifies the LoRA directory and optional adapters to preload.
type LoRAConfig struct {
	LoRADir string      `yaml:"lora_dir"`
	LoRAs   []LoRAEntry `yaml:"loras"`
}

// DraftModelConfig configures optional speculative draft model loading.
type DraftModelConfig struct {
	DraftMode      string    `yaml:"draft_mode"`
	DraftModelDir  string    `yaml:"draft_model_dir"`
	DraftModelName string    `yaml:"draft_model_name"`
	DraftGPUSplit  []float64 `yaml:"draft_gpu_split"`
}

// EmbeddingsConfig holds reserved TabbyAPI embeddings keys for config parity.
type EmbeddingsConfig struct {
	EmbeddingsModelDir string `yaml:"embeddings_model_dir"`
}

// SamplingDefaults holds optional sampler defaults loaded from config.yml.
type SamplingDefaults struct {
	OverridePreset string `yaml:"override_preset"`
}

// DeveloperConfig configures Python runtime paths and worker lifecycle behavior.
type DeveloperConfig struct {
	Python           string `yaml:"python"`
	WorkerPath       string `yaml:"worker_path"`
	CleanKernelCache bool   `yaml:"clean_kernel_cache"`
	IdleUnloadSecs   int    `yaml:"idle_unload_secs"`
	UnsafeRequests   bool   `yaml:"unsafe_requests"`
}

// AuthConfig holds API and admin bearer tokens from api_tokens.yml or flags.
type AuthConfig struct {
	APIKey   string `yaml:"api_key"`
	AdminKey string `yaml:"admin_key"`
}

// LoopGuardConfig configures streaming repetition and thinking-loop detection.
type LoopGuardConfig struct {
	Enabled         bool `yaml:"enabled"`
	RecoverThinking bool `yaml:"recover_thinking"`
}

// CLIOverrides carries command-line overrides applied after config/env loading.
type CLIOverrides struct {
	ConfigPath  string
	TokensPath  string
	Host        string
	Port        int
	Model       string
	Python      string
	WorkerPath  string
	Replicas    int
	DisableAuth *bool
	MaxSeqLen   int
	MaxBatch    int
}

// DefaultConfig returns production defaults aligned with TabbyAPI expectations.
func DefaultConfig() Config {
	canon := true
	return Config{
		Network: NetworkConfig{
			Host:       "127.0.0.1",
			Port:       5000,
			CORS:       true,
			APIServers: []string{"OpenAI", "Anthropic"},
		},
		Model: ModelConfig{
			ModelDir:          "models",
			MaxSeqLen:         32768,
			CacheMode:         "FP16",
			GPUSplitAuto:      true,
			MaxBatchSize:      8,
			MaxChunkSize:      2048,
			FastLaneFraction:  0.20,
			Replicas:          1,
			CanonicalizeTools: &canon,
			SpeculativeMode:   "none",
		},
		LoRA: LoRAConfig{
			LoRADir: "loras",
		},
		DraftModel: DraftModelConfig{
			DraftModelDir: "models",
		},
		LoopGuard: LoopGuardConfig{
			Enabled:         true,
			RecoverThinking: true,
		},
	}
}

// LoadConfig loads config.yml (if present or explicitly given), api_tokens.yml,
// environment variables, and CLI overrides, validating unknown keys loudly.
func LoadConfig(cli CLIOverrides) (Config, error) {
	cfg := DefaultConfig()

	cfgPath := cli.ConfigPath
	if cfgPath == "" {
		if _, err := os.Stat("config.yml"); err == nil {
			cfgPath = "config.yml"
		}
	}
	if cfgPath != "" {
		raw, err := os.ReadFile(cfgPath)
		if err != nil {
			return cfg, fmt.Errorf("read config %q: %w", cfgPath, err)
		}
		if err := decodeStrictYAML(raw, &cfg); err != nil {
			return cfg, fmt.Errorf("parse config %q: %w", cfgPath, err)
		}
	}

	tokPath := cli.TokensPath
	if tokPath == "" {
		if _, err := os.Stat("api_tokens.yml"); err == nil {
			tokPath = "api_tokens.yml"
		}
	}
	if tokPath != "" {
		raw, err := os.ReadFile(tokPath)
		if err != nil {
			return cfg, fmt.Errorf("read tokens %q: %w", tokPath, err)
		}
		var tokens AuthConfig
		if err := decodeStrictYAML(raw, &tokens); err != nil {
			return cfg, fmt.Errorf("parse tokens %q: %w", tokPath, err)
		}
		if tokens.APIKey != "" {
			cfg.Auth.APIKey = tokens.APIKey
		}
		if tokens.AdminKey != "" {
			cfg.Auth.AdminKey = tokens.AdminKey
		}
	}

	applyEnvOverrides(&cfg)
	applyCLIOverrides(&cfg, cli)
	if err := cfg.NormalizeAndValidate(); err != nil {
		return cfg, err
	}
	return cfg, nil
}

func decodeStrictYAML(raw []byte, dst any) error {
	if len(bytes.TrimSpace(raw)) == 0 {
		return nil
	}
	dec := yaml.NewDecoder(bytes.NewReader(raw))
	dec.KnownFields(true)
	if err := dec.Decode(dst); err != nil {
		msg := err.Error()
		if strings.Contains(msg, "not found in type") {
			return fmt.Errorf("%w (check indentation and key spelling; pass upstream ExLlamaV3 kwargs via model.extra_load, model.extra_cache, or model.extra_generator)", err)
		}
		return err
	}
	return nil
}

func applyEnvOverrides(cfg *Config) {
	if v := os.Getenv("TABBY_HOST"); v != "" {
		cfg.Network.Host = v
	}
	if v := os.Getenv("TABBY_PORT"); v != "" {
		if p, err := strconv.Atoi(v); err == nil && p > 0 {
			cfg.Network.Port = p
		}
	}
	if v := os.Getenv("TABBY_MODEL"); v != "" {
		cfg.Model.ModelName = v
	}
	if v := os.Getenv("TABBY_API_KEY"); v != "" {
		cfg.Auth.APIKey = v
	}
	if v := os.Getenv("TABBY_ADMIN_KEY"); v != "" {
		cfg.Auth.AdminKey = v
	}
	if v := os.Getenv("TABBY_PYTHON"); v != "" {
		cfg.Developer.Python = v
	}
	if v := os.Getenv("TABBY_WORKER_PATH"); v != "" {
		cfg.Developer.WorkerPath = v
	}
	if v := os.Getenv("TABBY_REPLICAS"); v != "" {
		if n, err := strconv.Atoi(v); err == nil && n > 0 {
			cfg.Model.Replicas = n
		}
	}
}

func applyCLIOverrides(cfg *Config, cli CLIOverrides) {
	if cli.Host != "" {
		cfg.Network.Host = cli.Host
	}
	if cli.Port > 0 {
		cfg.Network.Port = cli.Port
	}
	if cli.Model != "" {
		cfg.Model.ModelName = cli.Model
	}
	if cli.Python != "" {
		cfg.Developer.Python = cli.Python
	}
	if cli.WorkerPath != "" {
		cfg.Developer.WorkerPath = cli.WorkerPath
	}
	if cli.Replicas > 0 {
		cfg.Model.Replicas = cli.Replicas
	}
	if cli.DisableAuth != nil {
		cfg.Network.DisableAuth = *cli.DisableAuth
	}
	if cli.MaxSeqLen > 0 {
		cfg.Model.MaxSeqLen = cli.MaxSeqLen
	}
	if cli.MaxBatch > 0 {
		cfg.Model.MaxBatchSize = cli.MaxBatch
	}
}

// NormalizeAndValidate fills missing defaults and validates ranges.
func (c *Config) NormalizeAndValidate() error {
	if c.Network.Port <= 0 || c.Network.Port > 65535 {
		return fmt.Errorf("invalid network.port: %d", c.Network.Port)
	}
	if c.Model.MaxSeqLen <= 0 {
		c.Model.MaxSeqLen = 32768
	}
	if c.Model.MaxBatchSize <= 0 {
		c.Model.MaxBatchSize = 8
	}
	if c.Model.ChunkSize > 0 && (c.Model.MaxChunkSize == 2048 || c.Model.MaxChunkSize <= 0) {
		c.Model.MaxChunkSize = c.Model.ChunkSize
	}
	if c.Model.MaxChunkSize <= 0 {
		c.Model.MaxChunkSize = 2048
	}
	if c.Model.EnableThinking == nil && c.Model.Reasoning != nil {
		c.Model.EnableThinking = c.Model.Reasoning
	}
	if c.Network.AccessLog {
		c.Logging.LogRequests = true
	}
	if c.Network.AllowedOrigins != nil {
		c.Network.CORS = len(c.Network.AllowedOrigins) > 0
	}
	if c.Model.FastLaneFraction < 0 || c.Model.FastLaneFraction > 0.8 {
		return fmt.Errorf("model.fast_lane_fraction must be between 0 and 0.8, got %v", c.Model.FastLaneFraction)
	}
	if c.Model.Replicas <= 0 {
		c.Model.Replicas = 1
	}
	for i, gb := range c.Model.GPUSplit {
		if gb < 0 {
			return fmt.Errorf("model.gpu_split[%d] must be >= 0, got %v", i, gb)
		}
	}
	for i, gb := range c.DraftModel.DraftGPUSplit {
		if gb < 0 {
			return fmt.Errorf("draft_model.draft_gpu_split[%d] must be >= 0, got %v", i, gb)
		}
	}
	if c.Model.SpeculativeMode == "" || c.Model.SpeculativeMode == "none" {
		switch strings.ToLower(strings.TrimSpace(c.DraftModel.DraftMode)) {
		case "disabled":
			c.Model.SpeculativeMode = "none"
		case "model":
			if c.DraftModel.DraftModelName != "" {
				c.Model.SpeculativeMode = "draft"
			}
		case "mtp", "ngram", "dspark":
			c.Model.SpeculativeMode = strings.ToLower(strings.TrimSpace(c.DraftModel.DraftMode))
		}
	}
	if c.Model.KBits == 0 && c.Model.VBits == 0 {
		kb, vb, err := parseCacheMode(c.Model.CacheMode)
		if err != nil {
			return err
		}
		c.Model.KBits = kb
		c.Model.VBits = vb
	}
	if c.Model.CanonicalizeTools == nil {
		t := true
		c.Model.CanonicalizeTools = &t
	}
	return nil
}

func parseCacheMode(mode string) (int, int, error) {
	switch strings.ToUpper(strings.TrimSpace(mode)) {
	case "", "FP16":
		return 16, 16, nil
	case "Q8":
		return 8, 8, nil
	case "Q6":
		return 6, 6, nil
	case "Q4":
		return 4, 4, nil
	case "K8V4":
		return 8, 4, nil
	case "K6V4":
		return 6, 4, nil
	default:
		return 0, 0, fmt.Errorf("unsupported model.cache_mode %q (expected FP16, Q8, Q6, Q4, K8V4, or set k_bits/v_bits explicitly)", mode)
	}
}

func expandHome(path string) string {
	trimmed := strings.TrimSpace(path)
	if trimmed == "~" {
		if home, err := os.UserHomeDir(); err == nil {
			return home
		}
		return trimmed
	}
	if strings.HasPrefix(trimmed, "~/") || strings.HasPrefix(trimmed, `~\`) {
		if home, err := os.UserHomeDir(); err == nil {
			return filepath.Join(home, trimmed[2:])
		}
	}
	return path
}

func isExecutableFile(path string) bool {
	info, err := os.Stat(path)
	return err == nil && !info.IsDir()
}

func pythonHasExLlamaV3(pyBin string) bool {
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
	defer cancel()
	cmd := exec.CommandContext(ctx, pyBin, "-c", "import importlib.util, sys; sys.exit(0 if importlib.util.find_spec('exllamav3') else 1)")
	return cmd.Run() == nil
}

// EffectivePython resolves the Python executable used to spawn workers, checking
// explicit config/env overrides first, then active virtual environments and PATH.
func (c *Config) EffectivePython() string {
	if c.Developer.Python != "" {
		return expandHome(c.Developer.Python)
	}

	var candidates []string
	seen := make(map[string]struct{}, 12)
	addCandidate := func(p string) {
		if p == "" {
			return
		}
		clean := filepath.Clean(p)
		if _, exists := seen[clean]; exists {
			return
		}
		if isExecutableFile(clean) {
			seen[clean] = struct{}{}
			candidates = append(candidates, clean)
		}
	}
	addEnvRoot := func(root string) {
		if root == "" {
			return
		}
		for _, rel := range []string{
			filepath.Join("bin", "python"),
			filepath.Join("bin", "python3"),
			filepath.Join("Scripts", "python.exe"),
			"python.exe",
		} {
			addCandidate(filepath.Join(root, rel))
		}
	}

	addEnvRoot(expandHome(os.Getenv("VIRTUAL_ENV")))
	addEnvRoot(expandHome(os.Getenv("CONDA_PREFIX")))
	for _, localVenv := range []string{".venv", "venv"} {
		addEnvRoot(localVenv)
	}
	if home, err := os.UserHomeDir(); err == nil {
		addCandidate(filepath.Join(home, ".local", "share", "tabby-go", "venv", "bin", "python"))
	}
	for _, cmdName := range []string{"python3", "python"} {
		if found, err := exec.LookPath(cmdName); err == nil {
			addCandidate(found)
		}
	}

	if len(candidates) == 0 {
		return "python3"
	}
	if c.Developer.WorkerPath == "" {
		for _, cand := range candidates {
			if pythonHasExLlamaV3(cand) {
				return cand
			}
		}
	}
	return candidates[0]
}

// ReplicaDevices assigns visible CUDA devices per replica index. When Devices
// is explicitly configured, it round-robins/slices per replica; otherwise each
// replica receives its own device index `[idx]` when Replicas > 1.
func (c *Config) ReplicaDevices(replicaIdx int) []int {
	if len(c.Model.Devices) > 0 {
		if c.Model.Replicas <= 1 {
			cp := make([]int, len(c.Model.Devices))
			copy(cp, c.Model.Devices)
			return cp
		}
		return []int{c.Model.Devices[replicaIdx%len(c.Model.Devices)]}
	}
	if c.Model.Replicas > 1 {
		return []int{replicaIdx}
	}
	return nil
}

// ResolveModelDir resolves a model directory from an explicit filesystem path,
// model_dir, or the local Hugging Face hub cache.
func (c *Config) ResolveModelDir(nameOrPath string) (string, error) {
	if strings.TrimSpace(nameOrPath) == "" {
		return "", errors.New("empty model name or path")
	}
	expandedInput := expandHome(nameOrPath)
	if info, err := os.Stat(expandedInput); err == nil && info.IsDir() {
		return filepath.Abs(expandedInput)
	}

	baseDir := expandHome(c.Model.ModelDir)
	candidates := []string{
		filepath.Join(baseDir, nameOrPath),
		filepath.Join(baseDir, strings.ReplaceAll(nameOrPath, "/", "--")),
		filepath.Join(baseDir, strings.ReplaceAll(nameOrPath, "/", "_")),
	}
	for _, cand := range candidates {
		if info, err := os.Stat(cand); err == nil && info.IsDir() {
			return filepath.Abs(cand)
		}
	}

	if snapDir := findHFCacheSnapshot(nameOrPath); snapDir != "" {
		return snapDir, nil
	}
	return "", fmt.Errorf("model %q not found as directory or inside model_dir %q", nameOrPath, baseDir)
}

// ResolveDraftModelDir resolves a draft model directory from an explicit path,
// draft_model.draft_model_dir, or falls back to ResolveModelDir.
func (c *Config) ResolveDraftModelDir(nameOrPath string) (string, error) {
	if strings.TrimSpace(nameOrPath) == "" {
		return "", errors.New("empty draft model name or path")
	}
	expandedInput := expandHome(nameOrPath)
	if info, err := os.Stat(expandedInput); err == nil && info.IsDir() {
		return filepath.Abs(expandedInput)
	}
	if strings.TrimSpace(c.DraftModel.DraftModelDir) != "" {
		baseDir := expandHome(c.DraftModel.DraftModelDir)
		for _, cand := range []string{
			filepath.Join(baseDir, nameOrPath),
			filepath.Join(baseDir, strings.ReplaceAll(nameOrPath, "/", "--")),
			filepath.Join(baseDir, strings.ReplaceAll(nameOrPath, "/", "_")),
		} {
			if info, err := os.Stat(cand); err == nil && info.IsDir() {
				return filepath.Abs(cand)
			}
		}
	}
	return c.ResolveModelDir(nameOrPath)
}

func findHFCacheSnapshot(repoID string) string {
	home, err := os.UserHomeDir()
	if err != nil {
		return ""
	}
	hubDir := filepath.Join(home, ".cache", "huggingface", "hub", "models--"+strings.ReplaceAll(repoID, "/", "--"), "snapshots")
	entries, err := os.ReadDir(hubDir)
	if err != nil {
		return ""
	}
	for _, entry := range entries {
		if entry.IsDir() {
			cand := filepath.Join(hubDir, entry.Name())
			if _, err := os.Stat(filepath.Join(cand, "config.json")); err == nil {
				return cand
			}
		}
	}
	return ""
}

// ResolveLoRAPath resolves a LoRA adapter path relative to lora.lora_dir.
func (c *Config) ResolveLoRAPath(nameOrPath string) (string, error) {
	if strings.TrimSpace(nameOrPath) == "" {
		return "", errors.New("empty lora path")
	}
	expandedInput := expandHome(nameOrPath)
	if info, err := os.Stat(expandedInput); err == nil && info.IsDir() {
		return filepath.Abs(expandedInput)
	}
	baseDir := expandHome(c.LoRA.LoRADir)
	cand := filepath.Join(baseDir, nameOrPath)
	if info, err := os.Stat(cand); err == nil && info.IsDir() {
		return filepath.Abs(cand)
	}
	return "", fmt.Errorf("lora %q not found in %q", nameOrPath, baseDir)
}

// WorkerPlan builds the JSON plan object consumed by workers/exl3_worker.py.
func (c *Config) WorkerPlan(replicaIdx int, overrideSpec string, draftDir string, loraPath string, loraScale float64) map[string]any {
	cacheSeq := c.Model.MaxSeqLen
	if c.Model.CacheSize > cacheSeq {
		cacheSeq = c.Model.CacheSize
	}
	cachePlan := map[string]any{
		"k_bits":         c.Model.KBits,
		"v_bits":         c.Model.VBits,
		"max_seq_len":    cacheSeq,
		"max_batch_size": c.Model.MaxBatchSize,
		"swa_full":       c.Model.SWAFull,
	}

	specMode := c.Model.SpeculativeMode
	if overrideSpec != "" {
		specMode = overrideSpec
	}
	specPlan := map[string]any{
		"mode": specMode,
	}
	if draftDir != "" {
		specPlan["dir"] = draftDir
		if specMode == "" || specMode == "none" {
			specPlan["mode"] = "draft"
		}
	}
	if len(c.DraftModel.DraftGPUSplit) > 0 {
		specPlan["gpu_split"] = c.DraftModel.DraftGPUSplit
	}

	qsaPlan := map[string]any{
		"enabled": c.Model.QSAEnabled,
	}
	if c.Model.QSAHotTokens > 0 {
		qsaPlan["hot_tokens"] = c.Model.QSAHotTokens
	}

	prefillCooldown := 0
	if c.Model.PrefillCooldown != nil && *c.Model.PrefillCooldown >= 0 {
		prefillCooldown = *c.Model.PrefillCooldown
	}

	plan := map[string]any{
		"cache":            cachePlan,
		"qsa":              qsaPlan,
		"speculative":      specPlan,
		"tensor_parallel":  c.Model.TensorParallel,
		"max_chunk_size":   c.Model.MaxChunkSize,
		"prefill_cooldown": prefillCooldown,
		"warmup":           c.Model.Warmup,
		"extra_load":       nonNilMap(c.Model.ExtraLoad),
		"extra_cache":      nonNilMap(c.Model.ExtraCache),
		"extra_generator":  nonNilMap(c.Model.ExtraGenerator),
	}
	if c.Model.SharedChunkSize > 0 {
		plan["shared_chunk_size"] = c.Model.SharedChunkSize
	}
	if len(c.Model.GPUSplit) > 0 {
		plan["gpu_split"] = c.Model.GPUSplit
	}
	if c.Model.CPUMoEBytes > 0 {
		plan["cpu_moe_bytes"] = c.Model.CPUMoEBytes
	}
	if devs := c.ReplicaDevices(replicaIdx); len(devs) > 0 {
		plan["devices"] = devs
	}
	if loraPath != "" {
		if loraScale == 0 {
			loraScale = 1.0
		}
		plan["lora"] = map[string]any{
			"path":    loraPath,
			"scaling": loraScale,
		}
	}
	return plan
}

func nonNilMap(m map[string]any) map[string]any {
	if m == nil {
		return map[string]any{}
	}
	return m
}
