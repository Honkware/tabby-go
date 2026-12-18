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
