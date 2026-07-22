package main

import (
	"context"
	"crypto/rand"
	"encoding/base64"
	"fmt"
	"net/http"
	"net/url"
	"os"
	"os/signal"
	"path/filepath"
	"strings"
	"sync"
	"syscall"
	"time"

	"github.com/llmpy/flock/internal/agent"
	"github.com/llmpy/flock/internal/mesh"

	"gopkg.in/yaml.v3"
)

// cmdJoin connects this machine to an existing Flock cluster as a worker.
//
// Usage:
//
//	flock join http://leader:8080?token=sk-orc-...
func cmdJoin(args []string) {
	if wantsHelp(args) {
		showHelp(helpSpec{
			name:    "join",
			summary: "join this machine to an existing flock cluster as a worker",
			usage:   "flock join <leader-url>?token=<token>",
			examples: []string{
				"flock join http://leader.local:8080?token=sk-orc-...",
				"flock join https://flock.example.com?token=sk-orc-...",
			},
			notes: []string{
				"Generate the token on the leader: `flock token create --node`",
				"⚠️  Tokens grant access. Only join on a trusted network (LAN or Tailscale).",
			},
		})
	}
	if len(args) == 0 {
		die("usage: flock join <leader-url>?token=<token>  (run `flock join --help` for details)")
	}
	leader, token, err := parseJoinTarget(args[0])
	if err != nil {
		die("%v", err)
	}

	cfg := loadConfigOrExit()
	log := newLogger(cfg)

	caps := agent.Detect()
	addr, err := mesh.NewLAN().Address(8081) // workers default to :8081
	if err != nil {
		warn(os.Stdout, "could not determine local address: %v", err)
		addr = "0.0.0.0:8081"
	}
	// Honor an explicit advertise address. The auto-detected LAN IP is the
	// container/host default-route address (e.g. docker's 172.17.0.x), which the
	// leader can't reach for NAT'd/overlay workers. When the worker is on an
	// overlay or has multiple NICs, FLOCK_ADVERTISE_ADDR pins the address the
	// leader should dial (e.g. the tailnet IP:8081).
	if adv := strings.TrimSpace(os.Getenv("FLOCK_ADVERTISE_ADDR")); adv != "" {
		addr = adv
		log.Info("using advertised address from FLOCK_ADVERTISE_ADDR", "addr", addr)
	}
	// Keep a STABLE identity across container recreates/restarts so we don't
	// orphan a "stale · no heartbeat" registration on the leader every time.
	// Precedence: FLOCK_NODE_ID env (deterministic — Fleet sets one per machine) >
	// a persisted node.yaml from a prior run > a fresh random id.
	nodeID := generateNodeID()
	if v := strings.TrimSpace(os.Getenv("FLOCK_NODE_ID")); v != "" {
		nodeID = v
	} else if b, err := os.ReadFile(filepath.Join(cfg.DataDir, "node.yaml")); err == nil {
		var prev NodeConfig
		if yaml.Unmarshal(b, &prev) == nil && prev.NodeID != "" {
			nodeID = prev.NodeID
		}
	}

	// Persist node config so a subsequent `flock up` enters worker mode.
	nodeCfg := NodeConfig{
		NodeID:    nodeID,
		LeaderURL: leader,
		Token:     token,
		Address:   addr,
		JoinedAt:  time.Now().UTC().Format(time.RFC3339),
	}
	if err := nodeCfg.Save(filepath.Join(cfg.DataDir, "node.yaml")); err != nil {
		warn(os.Stdout, "could not persist node config: %v", err)
	}

	// Local engine — the worker proxies its inference requests to this.
	eng := newEngineFromConfig(cfg)

	a := &agent.Agent{
		NodeID:            nodeID,
		LeaderURL:         leader,
		Token:             token,
		Address:           addr,
		Capabilities:      caps,
		Engine:            eng,
		HTTP:              &http.Client{Timeout: 10 * time.Second},
		HeartbeatInterval: 5 * time.Second,
		Log:               log,
	}

	// Worker HTTP server — leader will call into here for inference AND
	// for launching/stopping shard processes (rpc-server etc).
	sup := agent.NewSupervisor(log)
	srv := &agent.Server{
		Engine:     eng,
		Token:      token,
		Supervisor: sup,
		// Models dir is shared with local engine storage — leader's GGUF
		// distribution writes here under sha256-verified filenames so
		// sharded models don't require manually scp'd weights.
		ModelsDir: cfg.Storage.ModelsDir,
	}
	defer sup.StopAll()

	ok(os.Stdout, "joining cluster at %s as %s", leader, nodeID)
	note(os.Stdout, "address: %s", addr)
	note(os.Stdout, "hardware: %s/%s · %d GB RAM", caps.OS, caps.Arch, caps.RAMGB)

	ctx, cancel := signal.NotifyContext(context.Background(), syscall.SIGINT, syscall.SIGTERM)
	defer cancel()

	var wg sync.WaitGroup
	wg.Add(2)

	// Heartbeat loop
	go func() {
		defer wg.Done()
		if err := a.Loop(ctx); err != nil && err != context.Canceled {
			log.Error("agent loop exited", "err", err)
			cancel()
		}
	}()

	// Worker HTTP server (binds to the tailnet/LAN address from mesh)
	go func() {
		defer wg.Done()
		if err := srv.Start(ctx, addr); err != nil && err != context.Canceled {
			log.Error("worker server exited", "err", err)
			cancel()
		}
	}()

	wg.Wait()
	ok(os.Stdout, "worker shutdown complete")
}

func parseJoinTarget(raw string) (leader, token string, err error) {
	if !strings.Contains(raw, "://") {
		raw = "http://" + raw
	}
	u, err := url.Parse(raw)
	if err != nil {
		return "", "", fmt.Errorf("invalid URL: %w", err)
	}
	q := u.Query()
	token = q.Get("token")
	if token == "" {
		return "", "", fmt.Errorf("token query param required")
	}
	// A bare host was upgraded to http:// above. Warn when the join token
	// would travel in cleartext to a non-local leader — it should go over
	// https (or a private tailnet) for anything but localhost.
	if host := u.Hostname(); u.Scheme == "http" &&
		host != "localhost" && host != "127.0.0.1" && host != "::1" {
		warn(os.Stderr, "joining %s over cleartext http — the join token will be sent unencrypted; prefer https for non-local leaders", host)
	}
	u.RawQuery = ""
	leader = strings.TrimRight(u.String(), "/")
	return leader, token, nil
}

func generateNodeID() string {
	buf := make([]byte, 6)
	_, _ = rand.Read(buf)
	return "n_" + base64.RawURLEncoding.EncodeToString(buf)
}

// NodeConfig is the per-worker config saved at ~/.flock/node.yaml.
type NodeConfig struct {
	NodeID    string `yaml:"node_id"`
	LeaderURL string `yaml:"leader_url"`
	Token     string `yaml:"token"`
	Address   string `yaml:"address"`
	JoinedAt  string `yaml:"joined_at"`
}

func (n *NodeConfig) Save(path string) error {
	data, err := yaml.Marshal(n)
	if err != nil {
		return err
	}
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return err
	}
	return os.WriteFile(path, data, 0o600)
}

// loadNodeConfig is intentionally unexported and currently unused; it's the
// piece a future "worker resumes from saved state on `flock up`" feature
// would call. Marked with `var _` so go vet / unused linters don't object.
//
//nolint:unused
func loadNodeConfig(path string) (*NodeConfig, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var n NodeConfig
	if err := yaml.Unmarshal(data, &n); err != nil {
		return nil, err
	}
	return &n, nil
}

var _ = loadNodeConfig // reserve for v0.5 worker resume
