package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"net"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"syscall"
	"testing"
	"time"
)

func reserveFreePort(t *testing.T) int {
	t.Helper()
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("reserve free port: %v", err)
	}
	port := ln.Addr().(*net.TCPAddr).Port
	if err := ln.Close(); err != nil {
		t.Fatalf("close temp listener: %v", err)
	}
	return port
}

func startCLIAndWaitHealth(t *testing.T, binPath string, port int, args ...string) (*exec.Cmd, *bytes.Buffer) {
	t.Helper()
	cmd := exec.Command(binPath, args...)
	var out bytes.Buffer
	cmd.Stdout = &out
	cmd.Stderr = &out
	if err := cmd.Start(); err != nil {
		t.Fatalf("start %s: %v", binPath, err)
	}

	healthURL := fmt.Sprintf("http://127.0.0.1:%d/health", port)
	deadline := time.Now().Add(10 * time.Second)
	for time.Now().Before(deadline) {
		resp, err := http.Get(healthURL)
		if err == nil {
			closeErr := resp.Body.Close()
			if closeErr == nil && resp.StatusCode == http.StatusOK {
				return cmd, &out
			}
		}
		time.Sleep(50 * time.Millisecond)
	}
	if err := cmd.Process.Kill(); err != nil {
		t.Logf("kill stale server process: %v", err)
	}
	if err := cmd.Wait(); err != nil {
		t.Logf("wait stale server process: %v", err)
	}
	t.Fatalf("server failed health check on port %d; output:\n%s", port, out.String())
	return nil, nil
}

func stopCLIAndCheckExit(t *testing.T, cmd *exec.Cmd, out *bytes.Buffer) {
	t.Helper()
	if err := cmd.Process.Signal(syscall.SIGTERM); err != nil {
		t.Fatalf("send SIGTERM: %v", err)
	}
	if err := cmd.Wait(); err != nil {
		t.Fatalf("CLI exit error after SIGTERM: %v\noutput:\n%s", err, out.String())
	}
}

func TestCLIStartupModes(t *testing.T) {
	tmp := t.TempDir()
	modelDir := filepath.Join(tmp, "models", "Qwen3-8B-exl3")
	if err := os.MkdirAll(modelDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(modelDir, "config.json"), []byte(`{}`), 0o644); err != nil {
		t.Fatal(err)
	}
	tmplCfg := `{"chat_template":"{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"}`
	if err := os.WriteFile(filepath.Join(modelDir, "tokenizer_config.json"), []byte(tmplCfg), 0o644); err != nil {
		t.Fatal(err)
	}

	mockWorker, err := filepath.Abs(filepath.Join("..", "..", "testdata", "mock_worker.py"))
	if err != nil {
		t.Fatal(err)
	}
	binPath := filepath.Join(tmp, "tabby-go")
	build := exec.Command("go", "build", "-o", binPath, ".")
	if buildOut, err := build.CombinedOutput(); err != nil {
		t.Fatalf("go build CLI binary: %v\n%s", err, buildOut)
	}

	t.Run("bare_cli_flags", func(t *testing.T) {
		port := reserveFreePort(t)
		cmd, out := startCLIAndWaitHealth(
			t, binPath, port,
			"--python", "python3",
			"--worker-path", mockWorker,
			"--model", modelDir,
			"--max-seq-len", "32768",
			"--max-batch-size", "64",
			"--port", fmt.Sprintf("%d", port),
		)

		resp, err := http.Get(fmt.Sprintf("http://127.0.0.1:%d/v1/model", port))
		if err != nil {
			stopCLIAndCheckExit(t, cmd, out)
			t.Fatalf("GET /v1/model: %v", err)
		}
		var modelMeta map[string]any
		decErr := json.NewDecoder(resp.Body).Decode(&modelMeta)
		closeErr := resp.Body.Close()
		if decErr != nil || closeErr != nil {
			stopCLIAndCheckExit(t, cmd, out)
			t.Fatalf("decode /v1/model: dec=%v close=%v", decErr, closeErr)
		}
		if modelMeta["id"] != "Qwen3-8B-exl3" || modelMeta["max_seq_len"] != float64(32768) {
			stopCLIAndCheckExit(t, cmd, out)
			t.Fatalf("unexpected /v1/model metadata: %+v", modelMeta)
		}

		reqBody := `{"model":"Qwen3-8B-exl3","messages":[{"role":"user","content":"hi"}],"max_tokens":16}`
		chatResp, err := http.Post(fmt.Sprintf("http://127.0.0.1:%d/v1/chat/completions", port), "application/json", bytes.NewBufferString(reqBody))
		if err != nil {
			stopCLIAndCheckExit(t, cmd, out)
			t.Fatalf("POST /v1/chat/completions: %v", err)
		}
		var chatOut map[string]any
		decErr = json.NewDecoder(chatResp.Body).Decode(&chatOut)
		closeErr = chatResp.Body.Close()
		if decErr != nil || closeErr != nil {
			stopCLIAndCheckExit(t, cmd, out)
			t.Fatalf("decode /v1/chat/completions: dec=%v close=%v", decErr, closeErr)
		}
		if chatOut["model"] != "Qwen3-8B-exl3" {
			stopCLIAndCheckExit(t, cmd, out)
			t.Fatalf("expected clean basename model id in response, got %+v", chatOut["model"])
		}

		stopCLIAndCheckExit(t, cmd, out)
	})

	t.Run("config_and_tokens_files", func(t *testing.T) {
		port := reserveFreePort(t)
		cfgPath := filepath.Join(tmp, "config.yml")
		tokPath := filepath.Join(tmp, "api_tokens.yml")
		cfgText := fmt.Sprintf(
			"network:\n  host: 127.0.0.1\n  port: %d\nmodel:\n  model_dir: %s\n  model_name: Qwen3-8B-exl3\n  max_seq_len: 32768\n  max_batch_size: 64\ndeveloper:\n  python: python3\n  worker_path: %s\n",
			port, filepath.Dir(modelDir), mockWorker,
		)
		if err := os.WriteFile(cfgPath, []byte(cfgText), 0o600); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(tokPath, []byte("api_key: sk-cli-user\nadmin_key: sk-cli-admin\n"), 0o600); err != nil {
			t.Fatal(err)
		}

		cmd, out := startCLIAndWaitHealth(t, binPath, port, "--config", cfgPath, "--tokens", tokPath)

		unauthResp, err := http.Get(fmt.Sprintf("http://127.0.0.1:%d/v1/model", port))
		if err != nil {
			stopCLIAndCheckExit(t, cmd, out)
			t.Fatalf("GET unauth /v1/model: %v", err)
		}
		if err := unauthResp.Body.Close(); err != nil {
			stopCLIAndCheckExit(t, cmd, out)
			t.Fatalf("close unauth /v1/model body: %v", err)
		}
		if unauthResp.StatusCode != http.StatusUnauthorized {
			stopCLIAndCheckExit(t, cmd, out)
			t.Fatalf("expected 401 without token, got %d", unauthResp.StatusCode)
		}

		req, err := http.NewRequest(http.MethodGet, fmt.Sprintf("http://127.0.0.1:%d/v1/model", port), nil)
		if err != nil {
			stopCLIAndCheckExit(t, cmd, out)
			t.Fatal(err)
		}
		req.Header.Set("Authorization", "Bearer sk-cli-user")
		authResp, err := http.DefaultClient.Do(req)
		if err != nil {
			stopCLIAndCheckExit(t, cmd, out)
			t.Fatalf("GET authed /v1/model: %v", err)
		}
		if err := authResp.Body.Close(); err != nil {
			stopCLIAndCheckExit(t, cmd, out)
			t.Fatalf("close authed /v1/model body: %v", err)
		}
		if authResp.StatusCode != http.StatusOK {
			stopCLIAndCheckExit(t, cmd, out)
			t.Fatalf("expected 200 with token, got %d", authResp.StatusCode)
		}

		stopCLIAndCheckExit(t, cmd, out)
	})

	t.Run("tilde_model_basename", func(t *testing.T) {
		t.Setenv("HOME", tmp)
		port := reserveFreePort(t)
		cmd, out := startCLIAndWaitHealth(
			t, binPath, port,
			"--python", "python3",
			"--worker-path", mockWorker,
			"--model", "~/models/Qwen3-8B-exl3",
			"--port", fmt.Sprintf("%d", port),
		)

		resp, err := http.Get(fmt.Sprintf("http://127.0.0.1:%d/v1/model", port))
		if err != nil {
			stopCLIAndCheckExit(t, cmd, out)
			t.Fatalf("GET /v1/model: %v", err)
		}
		var modelMeta map[string]any
		decErr := json.NewDecoder(resp.Body).Decode(&modelMeta)
		closeErr := resp.Body.Close()
		if decErr != nil || closeErr != nil {
			stopCLIAndCheckExit(t, cmd, out)
			t.Fatalf("decode /v1/model: dec=%v close=%v", decErr, closeErr)
		}
		if modelMeta["id"] != "Qwen3-8B-exl3" {
			stopCLIAndCheckExit(t, cmd, out)
			t.Fatalf("expected clean basename id for ~/ model path, got %+v", modelMeta["id"])
		}

		stopCLIAndCheckExit(t, cmd, out)
	})

	t.Run("version_flag", func(t *testing.T) {
		if err := run([]string{"--version"}); err != nil {
			t.Fatalf("run --version: %v", err)
		}
	})
}
