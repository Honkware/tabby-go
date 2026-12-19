package tabby

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestLoadConfigStrictYAMLAndOverrides(t *testing.T) {
	dir := t.TempDir()
	cfgPath := filepath.Join(dir, "config.yml")
	tokPath := filepath.Join(dir, "api_tokens.yml")

	cfgYAML := `
network:
  host: 0.0.0.0
  port: 5005
model:
  model_dir: /tmp/models
  model_name: org/Demo-EXL3
  max_seq_len: 16384
  cache_mode: K8V4
  max_batch_size: 12
  replicas: 2
  devices: [0, 1]
  extra_load:
    no_flash_attn: true
loop_guard:
  enabled: false
`
	tokYAML := `
api_key: sk-user-123
admin_key: sk-admin-456
`
	if err := os.WriteFile(cfgPath, []byte(cfgYAML), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(tokPath, []byte(tokYAML), 0o600); err != nil {
		t.Fatal(err)
	}

	t.Setenv("TABBY_PORT", "5055")
	cfg, err := LoadConfig(CLIOverrides{
		ConfigPath: cfgPath,
		TokensPath: tokPath,
		MaxBatch:   10,
	})
	if err != nil {
		t.Fatalf("load config: %v", err)
	}
	if cfg.Network.Host != "0.0.0.0" || cfg.Network.Port != 5055 {
		t.Fatalf("unexpected network config: %+v", cfg.Network)
	}
	if cfg.Model.KBits != 8 || cfg.Model.VBits != 4 || cfg.Model.MaxBatchSize != 10 {
		t.Fatalf("unexpected model cache/batch: %+v", cfg.Model)
	}
	if cfg.Auth.APIKey != "sk-user-123" || cfg.Auth.AdminKey != "sk-admin-456" {
		t.Fatalf("unexpected auth config: %+v", cfg.Auth)
	}
	if d0 := cfg.ReplicaDevices(0); len(d0) != 1 || d0[0] != 0 {
		t.Fatalf("expected replica 0 device [0], got %v", d0)
	}
	if d1 := cfg.ReplicaDevices(1); len(d1) != 1 || d1[0] != 1 {
		t.Fatalf("expected replica 1 device [1], got %v", d1)
	}
	if cfg.LoopGuard.Enabled {
		t.Fatal("expected loop_guard.enabled false")
	}

	// Unknown YAML key must fail loudly with migration hint.
	badPath := filepath.Join(dir, "bad.yml")
	if err := os.WriteFile(badPath, []byte("model:\n  typo_param: 123\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	_, err = LoadConfig(CLIOverrides{ConfigPath: badPath})
	if err == nil || !strings.Contains(err.Error(), "extra_load") {
		t.Fatalf("expected strict yaml error with migration hint, got: %v", err)
	}
}

func TestResolveModelDirAndWorkerPlan(t *testing.T) {
	dir := t.TempDir()
	modelDir := filepath.Join(dir, "org--Demo-EXL3")
	if err := os.MkdirAll(modelDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(modelDir, "config.json"), []byte(`{}`), 0o644); err != nil {
		t.Fatal(err)
	}

	cfg := DefaultConfig()
	cfg.Model.ModelDir = dir
	cfg.Model.QSAEnabled = true
	cfg.Model.QSAHotTokens = 4096
	cfg.Model.CPUMoEBytes = 1024

	got, err := cfg.ResolveModelDir("org/Demo-EXL3")
	if err != nil {
		t.Fatalf("resolve model dir: %v", err)
	}
	if filepath.Base(got) != "org--Demo-EXL3" {
		t.Fatalf("resolved unexpected dir %q", got)
	}

	plan := cfg.WorkerPlan(0, "", "", "", 1.0)
	if plan["cpu_moe_bytes"] != int64(1024) {
		t.Fatalf("unexpected worker plan cpu_moe_bytes: %+v", plan)
	}
	if plan["prefill_cooldown"] != 0 {
		t.Fatalf("expected default prefill_cooldown 0, got %+v", plan["prefill_cooldown"])
	}

	ymlPath := filepath.Join(dir, "prefill.yml")
	if err := os.WriteFile(ymlPath, []byte("model:\n  shared_chunk_size: 1024\n  prefill_cooldown: 2\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	parsed, err := LoadConfig(CLIOverrides{ConfigPath: ymlPath})
	if err != nil {
		t.Fatalf("LoadConfig prefill overrides: %v", err)
	}
	p2 := parsed.WorkerPlan(0, "", "", "", 1.0)
	if p2["shared_chunk_size"] != 1024 || p2["prefill_cooldown"] != 2 {
		t.Fatalf("expected shared_chunk_size=1024 and prefill_cooldown=2, got %+v", p2)
	}
}

func TestEffectivePythonDiscoveryAndHomeExpansion(t *testing.T) {
	tmp := t.TempDir()
	fakeHome := filepath.Join(tmp, "home")
	workDir := filepath.Join(tmp, "work")
	homeModel := filepath.Join(fakeHome, "models", "demo-exl3")
	for _, d := range []string{fakeHome, workDir, homeModel} {
		if err := os.MkdirAll(d, 0o755); err != nil {
			t.Fatal(err)
		}
	}

	origWD, err := os.Getwd()
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if chErr := os.Chdir(origWD); chErr != nil {
			t.Logf("restore cwd: %v", chErr)
		}
	})
	if err := os.Chdir(workDir); err != nil {
		t.Fatal(err)
	}
	t.Setenv("HOME", fakeHome)

	cfg := DefaultConfig()
	cfg.Developer.Python = "~/custom-venv/bin/python"
	if got := cfg.EffectivePython(); got != filepath.Join(fakeHome, "custom-venv", "bin", "python") {
		t.Fatalf("expected tilde-expanded python path, got %q", got)
	}

	resolvedModel, err := cfg.ResolveModelDir("~/models/demo-exl3")
	if err != nil {
		t.Fatalf("ResolveModelDir tilde: %v", err)
	}
	resolvedEval, err := filepath.EvalSymlinks(resolvedModel)
	if err != nil {
		t.Fatal(err)
	}
	expectedEval, err := filepath.EvalSymlinks(homeModel)
	if err != nil {
		t.Fatal(err)
	}
	if resolvedEval != expectedEval {
		t.Fatalf("ResolveModelDir got %q, want %q", resolvedEval, expectedEval)
	}

	// Empty Developer.Python picks the first candidate with exllamav3 available.
	venvA := filepath.Join(tmp, "venv-no-exl3")
	venvB := filepath.Join(workDir, ".venv")
	for _, root := range []string{venvA, venvB} {
		if err := os.MkdirAll(filepath.Join(root, "bin"), 0o755); err != nil {
			t.Fatal(err)
		}
	}
	pyA := filepath.Join(venvA, "bin", "python")
	pyB := filepath.Join(venvB, "bin", "python")
	if err := os.WriteFile(pyA, []byte("#!/bin/sh\nexit 1\n"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(pyB, []byte("#!/bin/sh\nexit 0\n"), 0o755); err != nil {
		t.Fatal(err)
	}

	cfg.Developer.Python = ""
	cfg.Developer.WorkerPath = ""
	t.Setenv("VIRTUAL_ENV", venvA)
	t.Setenv("CONDA_PREFIX", "")

	if got := cfg.EffectivePython(); got != filepath.Join(".venv", "bin", "python") {
		t.Fatalf("expected auto-discovered ./.venv python with exllamav3, got %q", got)
	}

	// With custom WorkerPath, skip exllamav3 import probing and prefer VIRTUAL_ENV.
	cfg.Developer.WorkerPath = filepath.Join(workDir, "custom_worker.py")
	if got := cfg.EffectivePython(); got != pyA {
		t.Fatalf("expected VIRTUAL_ENV fallback %q, got %q", pyA, got)
	}
}

func TestStockTabbyAPIConfigCompatibility(t *testing.T) {
	dir := t.TempDir()
	stockPath := filepath.Join(dir, "config.yml")
	stockYAML := `
network:
  host: 127.0.0.1
  port: 5000
  disable_auth: true
  allowed_origins: []
  access_log: true
  enable_metrics: true
  enable_ui: false
  sse_ping_interval: 15
model:
  model_dir: models
  model_name: Qwen3-8B-exl3
  max_seq_len: 32768
  cache_size: 65536
  cache_mode: FP16
  chunk_size: 1024
  max_batch_size: 32
  reasoning: false
  autosplit_reserve: [96]
  output_chunking: true
`
	if err := os.WriteFile(stockPath, []byte(stockYAML), 0o600); err != nil {
		t.Fatal(err)
	}
	cfg, err := LoadConfig(CLIOverrides{ConfigPath: stockPath})
	if err != nil {
		t.Fatalf("load stock tabbyAPI config: %v", err)
	}
	if cfg.Model.MaxChunkSize != 1024 {
		t.Fatalf("expected chunk_size 1024 mapped to MaxChunkSize, got %d", cfg.Model.MaxChunkSize)
	}
	if cfg.Model.EnableThinking == nil || *cfg.Model.EnableThinking {
		t.Fatalf("expected reasoning:false mapped to EnableThinking=false, got %v", cfg.Model.EnableThinking)
	}
	if !cfg.Logging.LogRequests {
		t.Fatal("expected access_log:true to enable Logging.LogRequests")
	}
	if cfg.Network.CORS {
		t.Fatal("expected empty allowed_origins: [] to disable CORS")
	}
	plan := cfg.WorkerPlan(0, "", "", "", 1.0)
	cacheMap := plan["cache"].(map[string]any)
	if cacheMap["max_seq_len"] != 65536 {
		t.Fatalf("expected cache_size 65536 in WorkerPlan cache.max_seq_len, got %v", cacheMap["max_seq_len"])
	}
}

func TestDraftGPUPlacementAndEnvOrdering(t *testing.T) {
	dir := t.TempDir()
	draftBase := filepath.Join(dir, "drafts")
	draftModel := filepath.Join(draftBase, "org--Drafter-EXL3")
	if err := os.MkdirAll(draftModel, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(draftModel, "config.json"), []byte(`{}`), 0o644); err != nil {
		t.Fatal(err)
	}

	ymlPath := filepath.Join(dir, "draft.yml")
	yml := `
model:
  model_dir: ` + filepath.Join(dir, "models") + `
  gpu_split: [24, 0, 24]
draft_model:
  draft_mode: model
  draft_model_dir: ` + draftBase + `
  draft_model_name: org/Drafter-EXL3
  draft_gpu_split: [0, 8, 0]
`
	if err := os.WriteFile(ymlPath, []byte(yml), 0o600); err != nil {
		t.Fatal(err)
	}
	cfg, err := LoadConfig(CLIOverrides{ConfigPath: ymlPath})
	if err != nil {
		t.Fatalf("LoadConfig draft config: %v", err)
	}
	if cfg.Model.SpeculativeMode != "draft" {
		t.Fatalf("expected draft_mode=model with draft_model_name to map to speculative_mode=draft, got %q", cfg.Model.SpeculativeMode)
	}
	resolved, err := cfg.ResolveDraftModelDir("org/Drafter-EXL3")
	if err != nil {
		t.Fatalf("ResolveDraftModelDir: %v", err)
	}
	if filepath.Base(resolved) != "org--Drafter-EXL3" {
		t.Fatalf("unexpected resolved draft dir %q", resolved)
	}
	plan := cfg.WorkerPlan(0, "", resolved, "", 1.0)
	spec := plan["speculative"].(map[string]any)
	split, ok := spec["gpu_split"].([]float64)
	if !ok || len(split) != 3 || split[0] != 0 || split[1] != 8 || split[2] != 0 {
		t.Fatalf("expected speculative.gpu_split [0 8 0], got %+v", spec["gpu_split"])
	}

	badPath := filepath.Join(dir, "bad_split.yml")
	if err := os.WriteFile(badPath, []byte("draft_model:\n  draft_gpu_split: [0, -2]\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	if _, err := LoadConfig(CLIOverrides{ConfigPath: badPath}); err == nil || !strings.Contains(err.Error(), "draft_gpu_split") {
		t.Fatalf("expected negative draft_gpu_split rejection, got %v", err)
	}

	badModelSplit := filepath.Join(dir, "bad_model_split.yml")
	if err := os.WriteFile(badModelSplit, []byte("model:\n  gpu_split: [-1, 16]\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	if _, err := LoadConfig(CLIOverrides{ConfigPath: badModelSplit}); err == nil || !strings.Contains(err.Error(), "gpu_split") {
		t.Fatalf("expected negative model.gpu_split rejection, got %v", err)
	}

	envMap := func(env []string) (map[string]string, map[string]int) {
		vals := make(map[string]string, len(env))
		counts := make(map[string]int, len(env))
		for _, kv := range env {
			k, v, ok := strings.Cut(kv, "=")
			if ok {
				vals[k] = v
				counts[k]++
			}
		}
		return vals, counts
	}

	// Default PCI_BUS_ID and preserve user UUID CUDA_VISIBLE_DEVICES when gpu_split is set.
	env1 := buildWorkerEnv([]string{"PATH=/usr/bin", "CUDA_VISIBLE_DEVICES=GPU-abc,GPU-def"}, cfg, 0)
	v1, c1 := envMap(env1)
	if v1["CUDA_DEVICE_ORDER"] != "PCI_BUS_ID" {
		t.Fatalf("expected default CUDA_DEVICE_ORDER=PCI_BUS_ID, got %q", v1["CUDA_DEVICE_ORDER"])
	}
	if v1["CUDA_VISIBLE_DEVICES"] != "GPU-abc,GPU-def" || c1["CUDA_VISIBLE_DEVICES"] != 1 {
		t.Fatalf("expected UUID CUDA_VISIBLE_DEVICES preserved, got %q (count=%d)", v1["CUDA_VISIBLE_DEVICES"], c1["CUDA_VISIBLE_DEVICES"])
	}
	if v1["PYTHONUNBUFFERED"] != "1" {
		t.Fatalf("expected PYTHONUNBUFFERED=1, got %q", v1["PYTHONUNBUFFERED"])
	}

	// Respect explicit user CUDA_DEVICE_ORDER and replace CUDA_VISIBLE_DEVICES without duplicates.
	pinCfg := DefaultConfig()
	pinCfg.Model.Devices = []int{2}
	env2 := buildWorkerEnv([]string{"CUDA_DEVICE_ORDER=FASTEST_FIRST", "CUDA_VISIBLE_DEVICES=0,1"}, pinCfg, 0)
	v2, c2 := envMap(env2)
	if v2["CUDA_DEVICE_ORDER"] != "FASTEST_FIRST" || c2["CUDA_DEVICE_ORDER"] != 1 {
		t.Fatalf("expected explicit CUDA_DEVICE_ORDER preserved, got %q (count=%d)", v2["CUDA_DEVICE_ORDER"], c2["CUDA_DEVICE_ORDER"])
	}
	if v2["CUDA_VISIBLE_DEVICES"] != "2" || c2["CUDA_VISIBLE_DEVICES"] != 1 {
		t.Fatalf("expected CUDA_VISIBLE_DEVICES=2 with count 1, got %q (count=%d)", v2["CUDA_VISIBLE_DEVICES"], c2["CUDA_VISIBLE_DEVICES"])
	}
}
