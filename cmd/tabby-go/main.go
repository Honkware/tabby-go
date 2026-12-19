package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"log"
	"net/http"
	"os"
	"os/signal"
	"syscall"
	"time"

	tabby "github.com/Honkware/tabby-go"
)

var version = "dev"

func main() {
	if err := run(os.Args[1:]); err != nil {
		fmt.Fprintf(os.Stderr, "tabby-go: %v\n", err)
		os.Exit(1)
	}
}

func run(args []string) error {
	if len(args) > 0 && args[0] == "serve" {
		args = args[1:]
	}

	fs := flag.NewFlagSet("tabby-go", flag.ContinueOnError)
	cfgPath := fs.String("config", "", "path to config.yml (defaults to ./config.yml if present)")
	tokPath := fs.String("tokens", "", "path to api_tokens.yml (defaults to ./api_tokens.yml if present)")
	host := fs.String("host", "", "bind address override")
	port := fs.Int("port", 0, "listen port override")
	model := fs.String("model", "", "model directory or name to load at startup")
	python := fs.String("python", "", "python executable path for worker processes")
	workerPath := fs.String("worker-path", "", "override embedded exl3_worker.py with external file")
	replicas := fs.Int("replicas", 0, "number of data-parallel worker replicas")
	maxSeqLen := fs.Int("max-seq-len", 0, "override model.max_seq_len")
	maxBatch := fs.Int("max-batch-size", 0, "override model.max_batch_size")
	disableAuth := fs.Bool("disable-auth", false, "disable API and admin key authentication")
	showVersion := fs.Bool("version", false, "print version and exit")

	if err := fs.Parse(args); err != nil {
		return err
	}
	if *showVersion {
		fmt.Println(version)
		return nil
	}
	if fs.NArg() > 0 && *model == "" {
		*model = fs.Arg(0)
	}

	var disablePtr *bool
	fs.Visit(func(f *flag.Flag) {
		if f.Name == "disable-auth" {
			v := *disableAuth
			disablePtr = &v
		}
	})

	cfg, err := tabby.LoadConfig(tabby.CLIOverrides{
		ConfigPath:  *cfgPath,
		TokensPath:  *tokPath,
		Host:        *host,
		Port:        *port,
		Model:       *model,
		Python:      *python,
		WorkerPath:  *workerPath,
		Replicas:    *replicas,
		MaxSeqLen:   *maxSeqLen,
		MaxBatch:    *maxBatch,
		DisableAuth: disablePtr,
	})
	if err != nil {
		return err
	}

	pool, err := tabby.NewWorkerPool(cfg)
	if err != nil {
		return err
	}
	sched := tabby.NewScheduler(cfg.Model.Replicas, cfg.Model.MaxBatchSize, cfg.Model.FastLaneFraction)
	srv := tabby.NewServer(cfg, pool, sched)
	defer srv.Close()

	if cfg.Model.ModelName != "" {
		loaded, err := srv.LoadModel(context.Background(), tabby.LoadOptions{ModelName: cfg.Model.ModelName})
		if err != nil {
			return fmt.Errorf("startup load %q: %w", cfg.Model.ModelName, err)
		}
		log.Printf("loaded model %s (%d tokens max_seq, %d replica(s), %.2fs)",
			loaded.ModelName, loaded.MaxSeqLen, pool.ActiveReplicas(), loaded.LoadSeconds)
	} else {
		log.Printf("starting in on-demand mode (no model loaded; POST /v1/model/load or pass model in request)")
	}

	addr := fmt.Sprintf("%s:%d", cfg.Network.Host, cfg.Network.Port)
	httpSrv := &http.Server{
		Addr:              addr,
		Handler:           srv.Handler(),
		ReadHeaderTimeout: 15 * time.Second,
	}

	errCh := make(chan error, 1)
	go func() {
		log.Printf("tabby-go listening on http://%s", addr)
		if err := httpSrv.ListenAndServe(); err != nil && !errors.Is(err, http.ErrServerClosed) {
			errCh <- err
		}
		close(errCh)
	}()

	sigCh := make(chan os.Signal, 1)
	signal.Notify(sigCh, syscall.SIGINT, syscall.SIGTERM)
	select {
	case sig := <-sigCh:
		log.Printf("received %s, shutting down", sig)
		ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
		defer cancel()
		return httpSrv.Shutdown(ctx)
	case err := <-errCh:
		return err
	}
}
