# INSTALL — deployment runbook for AI agents

Step-by-step instructions for an AI agent (Claude Code, Codex, OpenCode, …)
to install **design-pattern-mcp** on the Linux host the agent runs on.
All steps are non-interactive: files are written with heredocs, every step has
a verification command with its expected output. Run commands from the repo
root unless noted.

Human-oriented background: [README.md](README.md) (configuration reference,
MCP client setup) and [systemd/README.md](systemd/README.md) (systemd
deep-dive).

## R0. Clone this repo (fresh host only)

Skip if `docker/docker-compose.yml` already exists (this file lives in the
repo, so its presence means the clone is done).

```bash
git clone https://github.com/olk/design-pattern-mcp
cd design-pattern-mcp
test -f INSTALL.md -a -f docker/docker-compose.yml -a -f pyproject.toml -a -f config/config.json \
  && echo "repo clone: OK"   # must print: repo clone: OK
```

SSH equivalent (`git@github.com:olk/design-pattern-mcp`) needs a deployed key;
prefer HTTPS for unattended runs.

## What gets installed

| Component | Image (Docker Hub — public registry) | Role |
|---|---|---|
| MCP server | `olkowa/design-pattern-mcp` | Tool server, streamable-http (container port 8050 both stacks) |
| TEI embedder (GPU lane) | `olkowa/pattern-tei-embed-gpu` | Qwen3-Embedding-0.6B sidecar; required for retrieval (CUDA, sm_61 minimum) |
| TEI reranker (GPU lane) | `olkowa/pattern-tei-rerank-gpu` | Reranker sidecar (`gte-reranker-modernbert-base`); required for retrieval (CUDA, sm_61 minimum) |
| TEI embedder (CPU lane) | `olkowa/pattern-tei-embed-cpu` | Same model, no GPU needed |
| TEI reranker (CPU lane) | `olkowa/pattern-tei-rerank-cpu` | Same model, no GPU needed |
| Style head | `olkowa/design-pattern-style-head` | Ch2 style seam (TF-IDF + linear SVM, CPU); versions with the MCP release |

Container ports (all stacks): MCP `8050`, TEI embed/rerank `8080`
(`GET /health` on each TEI sidecar), style head `8800` (`GET /health`).
Only the MCP port (plus the dev style-head loopback publish below) is
published to the host; TEI is reached over Docker DNS / the shared network.

Tags: `latest` plus a pinned release tag per image — the same version tag for
all of them, both TEI pairs included. Which pair is pulled depends on the lane
(step 0).
Use Docker Hub. Images are **linux/amd64 only**; sm_61 is the only GPU hardware
tested (sm_60 and below unsupported). `make docker-build-base` builds server +
GPU TEI pair + style head locally (it needs no GPU at build time — nvcc
cross-compiles — but the `-gpu` result still needs sm_61 CUDA at run time);
arm64 + CUDA is untested — CPU-only arm64 hosts must use the CPU lane.

Pick exactly ONE path, and within it exactly ONE lane (decide the lane in
step 0, before pulling anything):

| | Path A — Compose stack | Path B — systemd stack |
|---|---|---|
| Use when | evaluating / developing; no sudo available | persistent host service, starts at boot |
| Needs root | no (Docker group membership only) | yes (`sudo`, non-interactive) |
| Host port | 8822 (style head on 127.0.0.1:18800) | 8812 |
| TEI sidecars | own copies inside the compose project | shared `pattern-tei-infra` stack |
| Survives reboot | no (manual `up -d`) | yes (systemd unit) |

| Lane | TEI images | When |
|---|---|---|
| GPU (default) | Hub `-gpu:${TAG}` | `nvidia-smi -L` works AND a CDI device list exists (step 0) |
| CPU | Hub `-cpu:${TAG}` | no NVIDIA GPU / no CDI; same model repos, shared dense cache (cache build ~19 min CPU vs ~5 min GPU, only needed for local server builds) |

Both paths use fixed host ports (8822 dev, 8812 systemd), so dev and
systemd stacks run concurrently. Container names
and compose projects are already distinct
(`design-pattern-mcp-dev` vs `design-pattern-mcp`,
project `design-pattern-mcp-dev` vs `dpml-systemd`).
Expected containers after install — Path A (4): `design-pattern-mcp-dev`,
`design-pattern-tei-embed-dev`, `design-pattern-tei-rerank-dev`,
`design-pattern-style-head-dev`; Path B (2 + shared TEI):
`design-pattern-mcp`, `design-pattern-style-head`, plus `pattern-tei-embed` /
`pattern-tei-rerank` from the infra stack. The style head is a soft dependency
(not in any `depends_on`): the server runs without it and the seam degrades to
the LLM style (`DECISIONS_STYLE_ENABLED=false` stands it down).

## 0. Preconditions (both paths)

```bash
# Tooling — every line must print a path or version. Docker Engine + Compose
# plugin must be pre-installed (https://docs.docker.com/engine/install/);
# git/curl/python3/make come from your distro (apt/dnf/pacman).
command -v docker && docker compose version --short      # need compose >= 2.20
[ "$(printf '%s\n%s' 2.20.0 "$(docker compose version --short)" | sort -V | head -1)" = 2.20.0 ] \
  && echo "compose >=2.20: OK"   # must print: compose >=2.20: OK
command -v git && command -v curl && command -v python3 && command -v make && command -v ss
id -nG | tr ' ' '\n' | grep -qx docker && echo "docker group: OK"   # else: sudo usermod -aG docker "$(id -un)", then re-login
[ "$(id -un)" != root ] && echo "non-root user: OK"   # run as the login user; sudo per-command for Path B
python3 -m json.tool config/config.json > /dev/null && echo "config JSON: OK"

# Disk — numeric check, ≥ 18 GB free (MCP ≈ 1 GB with baked dense cache, TEI ≈ 14 GB
# on the GPU lane; the CPU lane needs ≈ 5 GB in total).
[ "$(df --output=avail -B1G /var/lib/docker | tail -1 | tr -d ' ')" -ge 18 ] && echo "disk >=18G: OK"

# Ports — must print "ports free: OK" on a fresh host. (On a re-install over a
# running stack the ports are busy by design — that is expected, not a failure.)
(ss -ltn | grep -Eq ':(8822|8812|18800)\b' && echo "PORTS BUSY — see note above") || echo "ports free: OK"

# GPU-vs-CPU lane decision — run BEFORE any pull/build. gpu = nvidia-smi works
# AND a CDI device list exists (both compose stacks reserve the GPU via CDI:
# driver cdi, nvidia.com/gpu=all). Anything else (no GPU, no
# /var/run/cdi/nvidia.yaml, no nvidia-container-toolkit) = cpu lane.
if nvidia-smi -L >/dev/null 2>&1 \
  && (test -f /var/run/cdi/nvidia.yaml || nvidia-ctk cdi list >/dev/null 2>&1); then
  export LANE=gpu
else
  export LANE=cpu
fi
echo "LANE=$LANE"   # A1, A2, A4, B0 and B2 read it; in a new shell, export the same value again
```

For Path B additionally:

```bash
systemctl is-system-running                 # expect "running" or "degraded"
sudo -n true && echo "non-interactive sudo: OK"   # must print OK; a password prompt hangs an unattended run
```

Generator LLM key (both paths): the deployed stack defaults to **DeepSeek V4.1
Flash** (via the OpenCode Go gateway, `https://opencode.ai/zen/go/v1`) as
generator LLM. OpenCode Go is a paid plan
([opencode.ai/docs/console/go](https://opencode.ai/docs/console/go)) and serves
DeepSeek only to workspaces that allow the region **Global** (OpenCode console,
Settings › Privacy). Obtaining the key is a
**human step** (from your OpenCode account) — an agent cannot mint it. Export
a real key before continuing; the `.env` steps below fail fast when it is
missing. To use another provider (OpenAI, MiniMax, DeepSeek, Ollama, …) see
[Switching the generator LLM](#switching-the-generator-llm) — the install
steps stay the same, only the key name changes. Without a valid key the server
still starts and retrieval works; each LLM call fails with `ERR_009` and the
pipeline takes its documented degraded paths.

```bash
export OPENCODE_API_KEY='paste-real-key-here'
test -n "$OPENCODE_API_KEY" && echo "generator key exported: OK"
```

## Path A — Compose stack (no root)

`docker/docker-compose.yml` has no `build:` sections; images are parameterized
(`MCP_IMAGE`, `TEI_IMAGE`, `TEI_RERANK_IMAGE`, `STYLE_HEAD_IMAGE`,
plus `TEI_IMAGE_CPU` / `TEI_RERANK_IMAGE_CPU` consumed only by the CPU
overlay) and resolved from an env file.

```bash
# A1. Resolve the release tag and pull the Hub images. One tag for all images —
#     the TEI pair carries the MCP release tag. Never mix tags across images.
VERSION=$(grep -m 1 '^version' pyproject.toml | sed -E 's/.*"([^"]+)".*/\1/') \
  && test -n "$VERSION" && echo "VERSION=$VERSION"   # expect e.g. VERSION=1.2.1
TAG="$VERSION"
: "${LANE:?export LANE=gpu or LANE=cpu (step 0)}"
for img in design-pattern-mcp design-pattern-style-head "pattern-tei-embed-${LANE}" "pattern-tei-rerank-${LANE}"; do
  docker pull "olkowa/${img}:${TAG}" || echo "PULL_FAILED=olkowa/${img}:${TAG}"
done
# ^ no PULL_FAILED line = done. If any PULL_FAILED (no published release for
# $VERSION — confirm at https://hub.docker.com/r/olkowa/design-pattern-mcp/tags):
# list Hub tags, then re-run ONLY the loop above with TAG=latest:
curl -fsS 'https://hub.docker.com/v2/repositories/olkowa/design-pattern-mcp/tags?page_size=100' \
  | python3 -c "import json,sys; print('\n'.join(r['name'] for r in json.load(sys.stdin)['results']))"
#   TAG=latest   # then re-run the pull loop above
# Local-build fallback instead of Hub (all lanes): server + GPU TEI pair + style head.
# GPU-less host: build the -cpu TEI pair and warm the cache through it FIRST so the
# server image bakes it (plain `make docker-build` would try the GPU sidecar):
#   make docker-build-tei-cpu embed-cache-cpu   # GPU-less hosts only
#   make docker-build-base # (or: make docker-build docker-build-style-head — skips the GPU-only TEI pair)
# then use the "local :latest builds" A2 variant below.
# If ONLY the style-head pull 404s (unpublished): make docker-build-style-head,
# then set STYLE_HEAD_IMAGE=design-pattern-style-head:latest in A2.

# A2. Write the env file next to the compose file (compose interpolation source).
#     Pick ONE variant: Hub tags (pulled above) or local :latest builds (built above).
[ -f docker/.env ] && cp -a docker/.env "docker/.env.bak.$(date +%Y%m%d%H%M%S)"   # never clobber a keyed .env
# Variant H (Hub):
cat > docker/.env <<EOF
MCP_IMAGE=olkowa/design-pattern-mcp:${TAG}
TEI_IMAGE=olkowa/pattern-tei-embed-gpu:${TAG}
TEI_RERANK_IMAGE=olkowa/pattern-tei-rerank-gpu:${TAG}
STYLE_HEAD_IMAGE=olkowa/design-pattern-style-head:${TAG}
TEI_IMAGE_CPU=olkowa/pattern-tei-embed-cpu:${TAG}
TEI_RERANK_IMAGE_CPU=olkowa/pattern-tei-rerank-cpu:${TAG}
OPENCODE_API_KEY=${OPENCODE_API_KEY:?Set OPENCODE_API_KEY to a real key before running A2}
GENERATOR_MODEL=openai/deepseek-v4.1-flash
EOF
# Variant L (local :latest builds) — replace the six Hub lines above with:
# MCP_IMAGE=design-pattern-mcp:latest
# TEI_IMAGE=design-pattern-tei-embed-gpu:latest
# TEI_RERANK_IMAGE=design-pattern-tei-rerank-gpu:latest
# STYLE_HEAD_IMAGE=design-pattern-style-head:latest
# TEI_IMAGE_CPU=design-pattern-tei-embed-cpu:latest
# TEI_RERANK_IMAGE_CPU=design-pattern-tei-rerank-cpu:latest
# (keep OPENCODE_API_KEY and GENERATOR_MODEL as in variant H)
chmod 600 docker/.env
grep -q 'REPLACE-ME' docker/.env && echo "PLACEHOLDER KEY STILL SET — fix A2" || echo "env key placeholder gone: OK"

# A3. Sanity check: interpolation resolved to the expected refs.
docker compose --env-file docker/.env -f docker/docker-compose.yml config | grep -E 'image:' | sort
# expect variant H (with your TAG):
#     image: olkowa/design-pattern-mcp:TAG
#     image: olkowa/design-pattern-style-head:TAG
#     image: olkowa/pattern-tei-embed-gpu:TAG
#     image: olkowa/pattern-tei-rerank-gpu:TAG
# expect variant L:
#     image: design-pattern-mcp:latest
#     image: design-pattern-style-head:latest
#     image: design-pattern-tei-embed-gpu:latest
#     image: design-pattern-tei-rerank-gpu:latest
# CPU lane: repeat with the overlay appended — the embed/rerank lines must read
# olkowa/pattern-tei-embed-cpu:TAG / olkowa/pattern-tei-rerank-cpu:TAG:
#   docker compose --env-file docker/.env -f docker/docker-compose.yml -f docker/docker-compose.cpu.yml config | grep -E 'image:' | sort

# A4. Start. TEI sidecars cold-start model weights; first start takes ~2 min.
#     (Published server images bake in the dense embedding cache; a locally
#     built cache-less image instead embeds the whole catalog at first start,
#     ~5 min via the GPU sidecar vs ~19 min via the CPU sidecar — full-catalog cache build only.)
if [ "${LANE:?export LANE=gpu or LANE=cpu (step 0)}" = cpu ]; then
  docker compose --env-file docker/.env -f docker/docker-compose.yml -f docker/docker-compose.cpu.yml up -d
else
  docker compose --env-file docker/.env -f docker/docker-compose.yml up -d
fi

# A5. Health — all four containers must reach "healthy". Two phases because the
#     server's first start can take much longer than the sidecars'.
# Phase 1 — sidecars (expect all healthy within ~2 min GPU / ~5 min CPU; if
# still starting/unhealthy after that, read the logs instead of waiting longer):
for i in $(seq 1 30); do
  out=$(docker inspect -f '{{.Name}} {{.State.Health.Status}}' design-pattern-tei-embed-dev design-pattern-tei-rerank-dev design-pattern-style-head-dev)
  echo "$out"; echo "$out" | grep -Eq 'starting|unhealthy' || break; sleep 10
done
# Phase 2 — server (baked cache: ~1 min; cache-less first start: ~5 min GPU /
# ~19 min CPU — the loop budget below covers the worst case):
for i in $(seq 1 40); do
  st=$(docker inspect -f '{{.State.Health.Status}}' design-pattern-mcp-dev); echo "attempt $i: $st"
  [ "$st" = healthy ] && break; sleep 30
done
docker inspect -f '{{.Name}} {{.State.Health.Status}}' \
  design-pattern-tei-embed-dev design-pattern-tei-rerank-dev design-pattern-mcp-dev design-pattern-style-head-dev
# ^ every line must end with "healthy". (The style head is best-effort: if you
# later remove it, the server keeps running and the seam degrades. Server-side
# off-switch: DECISIONS_STYLE_ENABLED=false.)

# A6. Probe the MCP endpoint — must print 200 with an initialize result.
#     (GET /health is 404 by design; the JSON-RPC initialize POST is the probe.)
for i in $(seq 1 12); do
  code=$(curl -s -o /tmp/dpml-probe.json -w '%{http_code}' -X POST "http://localhost:8822/mcp" \
    -H 'Content-Type: application/json' \
    -H 'Accept: application/json, text/event-stream' \
    -d '{"jsonrpc":"2.0","method":"initialize","params":{"protocolVersion":"2025-03-26","capabilities":{},"clientInfo":{"name":"probe","version":"0.0.0"}},"id":1}')
  echo "attempt $i: $code"; [ "$code" = 200 ] && break; sleep 10
done
echo "$code"   # must print: 200
grep -q '"result"' /tmp/dpml-probe.json && echo "initialize result: OK"
```

Installed endpoint: `http://localhost:8822/mcp` (streamable-http).

Stop / remove the stack (CPU lane: append `-f docker/docker-compose.cpu.yml`
to the `down` exactly as in A4):

```bash
docker compose --env-file docker/.env -f docker/docker-compose.yml down
rm -f docker/.env   # contains the API key — remove or keep as you prefer
```

Config in Path A is the repo file `config/config.json` (bind-mounted at
`/app/config`); after editing it, restart the server container to apply:

```bash
docker compose --env-file docker/.env -f docker/docker-compose.yml restart design-pattern-mcp
# CPU lane: append -f docker/docker-compose.cpu.yml as in A4
```

## Path B — systemd stack (persistent, sudo required)

Layout on the host:

| Path | Content |
|---|---|
| `/etc/pattern-tei-infra/` | TEI compose + CPU overlay (from the `pattern-tei-infra` repo) and `.env` (lane + image names, written by B0) |
| `/etc/systemd/system/pattern-tei-infra.service` | TEI stack unit |
| `/etc/design-pattern-mcp/` | MCP compose + CPU overlay + `.env` |
| `/etc/design-pattern-mcp/config/config.json` | MCP configuration |
| `/etc/systemd/system/design-pattern-mcp.service` | MCP stack unit |

Run all steps as the user that will own the services (must be in the `docker`
group, must NOT be root — `id -un` below must print that user). The unit
templates hardcode `User=graemer` (the author's username) — the `sed` below
substitutes the invoking user, and the `grep` after each one verifies it.

### B0 — shared TEI infra (prerequisite, once)

Skip B0 entirely when the shared stack is already installed and healthy (it is
shared with the sibling `architecture-pattern-mcp`, `agent-pattern-mcp`, and
`blockchain-pattern-mcp` servers):

```bash
if systemctl is-active -q pattern-tei-infra \
  && docker inspect -f '{{.State.Health.Status}}' pattern-tei-embed 2>/dev/null | grep -q healthy; then
  echo "shared TEI infra already running: skip rest of B0"
fi
docker network inspect pattern-tei-shared --format '{{.Name}}' 2>/dev/null || echo "pattern-tei-shared: absent (B0 will create it)"
```

Otherwise install it:

```bash
VERSION=$(grep -m 1 '^version' pyproject.toml | sed -E 's/.*"([^"]+)".*/\1/') \
  && test -n "$VERSION" && echo "VERSION=$VERSION"   # TEI images carry the MCP release tag; expect e.g. VERSION=1.2.1
TAG="$VERSION"
# Idempotent re-clone (rm first so retries never fail on "already exists").
# Unpinned main by design — record the SHA in the install log for traceability.
rm -rf /tmp/pattern-tei-infra
git clone --depth 1 https://github.com/olk/pattern-tei-infra /tmp/pattern-tei-infra
git -C /tmp/pattern-tei-infra rev-parse --short HEAD
test -f /tmp/pattern-tei-infra/systemd/docker-compose.yml \
  -a -f /tmp/pattern-tei-infra/systemd/pattern-tei-infra.service && echo "infra files: OK"

# Pull the image pair for the lane.
: "${LANE:?export LANE=gpu or LANE=cpu (step 0)}"
for img in "pattern-tei-embed-${LANE}" "pattern-tei-rerank-${LANE}"; do
  docker pull "olkowa/${img}:${TAG}" || echo "PULL_FAILED=olkowa/${img}:${TAG}"
done
# ^ on PULL_FAILED, list tags and re-run the loop with TAG=latest (same command as A1):
#   curl -fsS 'https://hub.docker.com/v2/repositories/olkowa/design-pattern-mcp/tags?page_size=100' | python3 -c "import json,sys; print('\n'.join(r['name'] for r in json.load(sys.stdin)['results']))"

sudo install -d /etc/pattern-tei-infra
sudo install -m 644 /tmp/pattern-tei-infra/systemd/docker-compose.yml /tmp/pattern-tei-infra/systemd/docker-compose.cpu.yml /etc/pattern-tei-infra/
# Lane + image names. The infra compose reads TEI_IMAGE / TEI_RERANK_IMAGE, with the CPU
# overlay TEI_IMAGE_CPU / TEI_RERANK_IMAGE_CPU, from this file. No retagging needed.
if [ "$LANE" = gpu ]; then
  printf 'TEI_IMAGE=olkowa/pattern-tei-embed-gpu:%s\nTEI_RERANK_IMAGE=olkowa/pattern-tei-rerank-gpu:%s\n' "$TAG" "$TAG"
else
  printf 'COMPOSE_FILE=docker-compose.yml:docker-compose.cpu.yml\nTEI_IMAGE_CPU=olkowa/pattern-tei-embed-cpu:%s\nTEI_RERANK_IMAGE_CPU=olkowa/pattern-tei-rerank-cpu:%s\n' "$TAG" "$TAG"
fi | sudo tee /etc/pattern-tei-infra/.env > /dev/null
(cd /etc/pattern-tei-infra && docker compose config --images)   # must print the two images pulled above
sed "s/^User=graemer$/User=$(id -un)/" /tmp/pattern-tei-infra/systemd/pattern-tei-infra.service \
  | sudo tee /etc/systemd/system/pattern-tei-infra.service > /dev/null
grep -q "^User=$(id -un)$" /etc/systemd/system/pattern-tei-infra.service && echo "infra User=: OK"
sudo chmod 644 /etc/systemd/system/pattern-tei-infra.service
sudo systemctl daemon-reload
sudo systemctl enable --now pattern-tei-infra.service

# Verify: the shared network exists and both containers reach "healthy"
# (cold start up to ~2 min GPU / ~5 min CPU).
docker network inspect pattern-tei-shared --format '{{.Name}}'   # must print: pattern-tei-shared
for i in $(seq 1 30); do
  out=$(docker inspect -f '{{.Name}} {{.State.Health.Status}}' pattern-tei-embed pattern-tei-rerank)
  echo "$out"; echo "$out" | grep -Eq 'starting|unhealthy' || break; sleep 10
done
docker inspect -f '{{.Name}} {{.State.Health.Status}}' pattern-tei-embed pattern-tei-rerank
# ^ both lines must end with "healthy"
```

### B1 — images under the local names the compose file uses

```bash
VERSION=$(grep -m 1 '^version' pyproject.toml | sed -E 's/.*"([^"]+)".*/\1/') \
  && test -n "$VERSION" && echo "VERSION=$VERSION"
TAG="$VERSION"
for img in design-pattern-mcp design-pattern-style-head; do
  docker pull "olkowa/${img}:${TAG}" || echo "PULL_FAILED=olkowa/${img}:${TAG}"
done
# ^ on PULL_FAILED (no published release yet): either re-run the loop with
# TAG=latest (list tags with the A1 curl|python3 command), or build locally and
# skip the retag — `make embed-cache-cpu` first on a GPU-less host so the server
# image bakes a warm cache, then `make docker-build-base`; the compose file uses the
# `:latest` tags, which the local builds already carry. (The GPU TEI pair that
# docker-build-base also builds is unused here — TEI is external in Path B.)
docker tag "olkowa/design-pattern-mcp:${TAG}" design-pattern-mcp:latest
docker tag "olkowa/design-pattern-style-head:${TAG}" design-pattern-style-head:latest
# Check both names now (fail here, not at B3):
docker image inspect design-pattern-mcp:latest design-pattern-style-head:latest > /dev/null \
  && echo "unit images: OK"   # must print: unit images: OK
```

### B2 — configuration files under `/etc/design-pattern-mcp/`

```bash
python3 -m json.tool config/config.json > /dev/null && echo "config JSON: OK"
sudo install -d /etc/design-pattern-mcp/config
# Back up any previous deployment before overwriting (re-install safe):
sudo sh -c 'for f in /etc/design-pattern-mcp/docker-compose.yml /etc/design-pattern-mcp/docker-compose.cpu.yml /etc/design-pattern-mcp/config/config.json /etc/design-pattern-mcp/.env; do [ -f "$f" ] && cp -a "$f" "$f.bak.$(date +%Y%m%d%H%M%S)"; done; echo "backup pass done"'
sudo install -m 644 systemd/docker-compose.yml /etc/design-pattern-mcp/
sudo install -m 644 systemd/docker-compose.cpu.yml /etc/design-pattern-mcp/   # CPU overlay; inert unless COMPOSE_FILE selects it
# The repo config is the canonical template ({env:VAR:-default} expansion;
# compose-provided env vars override it).
sudo install -m 644 config/config.json /etc/design-pattern-mcp/config/

# .env — read by the unit (EnvironmentFile) and by compose interpolation.
# root:docker 640: the service runs as a non-root docker-group user, which
# must be able to read the file; the docker group is effectively privileged.
# No comments after the values: systemd would make them part of the value.
sudo tee /etc/design-pattern-mcp/.env > /dev/null <<EOF
OPENCODE_API_KEY=${OPENCODE_API_KEY:?Set OPENCODE_API_KEY to a real key before running B2}
GENERATOR_MODEL=openai/deepseek-v4.1-flash
MCP_HOST_PORT=8812
COMPOSE_PROJECT_NAME=dpml-systemd
EOF
# CPU lane: enable the overlay (this stack itself never needs a GPU; the only
# lane difference here is the client batch size for the CPU TEI pair).
if [ "${LANE:?export LANE=gpu or LANE=cpu (step 0)}" = cpu ]; then
  echo 'COMPOSE_FILE=docker-compose.yml:docker-compose.cpu.yml' | sudo tee -a /etc/design-pattern-mcp/.env > /dev/null
fi
sudo chown root:docker /etc/design-pattern-mcp/.env
sudo chmod 640 /etc/design-pattern-mcp/.env
stat -c '%U:%G %a' /etc/design-pattern-mcp/.env   # must print: root:docker 640
```

### B3 — install and enable the unit

```bash
sed "s/^User=graemer$/User=$(id -un)/" systemd/design-pattern-mcp.service \
  | sudo tee /etc/systemd/system/design-pattern-mcp.service > /dev/null
grep -q "^User=$(id -un)$" /etc/systemd/system/design-pattern-mcp.service && echo "mcp User=: OK"
sudo chmod 644 /etc/systemd/system/design-pattern-mcp.service
sudo systemctl daemon-reload
sudo systemctl enable --now design-pattern-mcp.service
```

### B4 — verify

```bash
systemctl is-active design-pattern-mcp   # must print: active
systemctl show design-pattern-mcp -p SubState --value   # must print: exited (Type=oneshot + RemainAfterExit — correct)
# Health — server + style head (baked cache: ~1 min; cache-less first start
# re-embeds once: ~5 min GPU / ~19 min CPU — the loop covers the worst case):
for i in $(seq 1 40); do
  out=$(docker inspect -f '{{.Name}} {{.State.Health.Status}}' design-pattern-mcp design-pattern-style-head)
  echo "$out"; echo "$out" | grep -Eq 'starting|unhealthy' || break; sleep 30
done
docker inspect -f '{{.Name}} {{.State.Health.Status}}' design-pattern-mcp design-pattern-style-head
# ^ both lines must end with "healthy"
for i in $(seq 1 12); do
  code=$(curl -s -o /tmp/dpml-probe.json -w '%{http_code}' -X POST "http://localhost:8812/mcp" \
    -H 'Content-Type: application/json' \
    -H 'Accept: application/json, text/event-stream' \
    -d '{"jsonrpc":"2.0","method":"initialize","params":{"protocolVersion":"2025-03-26","capabilities":{},"clientInfo":{"name":"probe","version":"0.0.0"}},"id":1}')
  echo "attempt $i: $code"; [ "$code" = 200 ] && break; sleep 10
done
echo "$code"   # must print: 200
grep -q '"result"' /tmp/dpml-probe.json && echo "initialize result: OK"
# TEI reachability from inside the server container (TEI serves 8080 on the
# shared network; the MCP container image ships `python` with stdlib urllib):
docker exec design-pattern-mcp python -c "import urllib.request; print(urllib.request.urlopen('http://pattern-tei-embed:8080/health', timeout=10).status)"   # must print: 200
```

Installed endpoint: `http://localhost:8812/mcp` (streamable-http).

### B5 — day-2 operations

```bash
sudo systemctl stop     design-pattern-mcp   # compose down
sudo systemctl start    design-pattern-mcp   # compose up -d
sudo systemctl reload   design-pattern-mcp   # re-read .env, recreate containers after editing
                                             # /etc/design-pattern-mcp/ compose or .env (incl. COMPOSE_FILE changes)
# Update to a newer release: re-run B1 pull+retag, then
sudo systemctl reload design-pattern-mcp
# Logs (compose-free: no -f/cwd trap)
journalctl -u design-pattern-mcp -n 50
docker logs --tail 50 design-pattern-mcp
docker logs --tail 20 design-pattern-style-head
```

## Dense-embedding cache (restart durability)

**On by default**: `dense_cache.mode=auto` with `write=true` (Pydantic defaults,
`config/config.json`, and both compose stacks) — the serving path always passes the
cache, so neither deployment path has to enable anything (host `uv run` needs the
`DENSE_CACHE_PATH` export shown in the README's Run from Source block,
because the image default does not exist on a workstation). Off switches:
`DENSE_CACHE_MODE=off` (compose stack or host run), `mode: off` in a config file.

The dense retrieval leg embeds one `document_text` per catalog record (486) at startup
(~19 min via the CPU TEI sidecar, ~5 min via the GPU sidecar — full-catalog cache build only). That matrix is snapshotted to
`DENSE_CACHE_PATH` (`/app/data/dense-cache` in the image) as
`manifest.json` + `vectors.npy` and reloaded on the next start, so a restart costs one
probe embedding instead of a full corpus pass.

- **Every stack mounts a NAMED volume there** —
  `design-pattern-mcp-dev-dense-cache` (Path A) /
  `design-pattern-mcp-systemd-dense-cache` (Path B). The snapshot then survives image
  upgrades, container recreation and `docker compose down`; `make docker-down` keeps it.
  It is deliberately not inside the config bind mount, so a config re-install cannot
  take it with it.
- **A fresh volume is seeded from the image's baked snapshot** (Docker copies the image
  directory into an empty named volume once), so a *first* install of a re-pulled image
  starts warm. An **existing** volume keeps its own snapshot: after a rebuild that
  changes the catalogue or the model, delete it first
  (`docker volume rm design-pattern-mcp-systemd-dense-cache` resp.
  `design-pattern-mcp-dev-dense-cache`, or `docker compose down -v`) — otherwise the
  fingerprint guards force one re-embed (~19 min via CPU, ~5 min via GPU) and rewrite the volume. For a
  genuinely cold cache use a cache-less image (`make docker-build-nocache`) or switch
  the cache off: `DENSE_CACHE_MODE=off` in the stack's env (compose forwards the host
  value; a host run reads the same name). A bare `docker run` gets no volume; pass
  `-v <your-cache-volume>:/app/data/dense-cache` to keep the cache — a new volume name
  is a separate, cold cache (one re-embed), the two stack volumes are the shared ones.
- **Invalidated automatically** by a changed embedding function (model string, text
  instruction, declared `model_repo`/`onnx_variant`), a changed catalog (record count,
  name order, any `document_text`), an absent/shape-invalid/off-norm `vectors.npy`, or a
  probe-vector mismatch (a redeployed TEI sidecar serving a different model behind an
  unchanged config). Each change costs exactly one re-embed — the write-back stores a
  snapshot with the new identity, so the next restart hits (a snapshot baked by an older
  release misses once for the same reason). Every decision is logged with the directory
  it used: `Dense cache hit` (`path`, `records`, `mode`), `Dense cache miss` (`reason`,
  `path`), `Dense cache written` (`path`, `records`, `dimension`),
  `Dense cache disabled` (`mode`, `path`), `Dense cache write failed` (`path`,
  `reason`), plus the retriever's summary `Dense vectors resolved` (`source`,
  `documents`).
- **Writability**: `/app/data` is copied `1000:1000` in the image and the volume inherits
  that ownership — a fresh volume is writable without a chown step. A root-owned
  read-only directory logs `Dense cache write failed` and the server runs cacheless;
  write-back never fails the start.
- **Single writer**: no locking — run one server process per cache directory (dev and
  systemd use separate volumes).
- **Upgrading from a pre-volume deployment**: the older compose file has no mount — the
  cache then lives in the container layer and dies with the container. Re-install the
  compose files for your path — Path B:
  `sudo install -m 644 systemd/docker-compose.yml /etc/design-pattern-mcp/` (B2);
  Path A: re-run A1/A2 with the new TAG (or `make docker-build` for local builds) —
  then recreate the container
  (`docker compose up -d` / `sudo systemctl reload design-pattern-mcp`). Path B runs
  compose from `/etc`, so without that install the deployed stack keeps the old
  container-layer cache and gains nothing. The first start after that re-embeds once and
  writes into the volume; later restarts are warm.
- **Inspect**: the logged path is the *in-container* view. Use
  `docker exec <container> ls -l /app/data/dense-cache`, or
  `docker volume inspect --format '{{.Mountpoint}}' design-pattern-mcp-dev-dense-cache`
  (resp. `-systemd-`) for the host side, and
  `docker inspect -f '{{json .Mounts}}' <container>` to verify the mount.

## Switching the generator LLM

Both compose files read the generator settings from the env file (Path A:
`docker/.env`, Path B: `/etc/design-pattern-mcp/.env`) and default to DeepSeek
V4.1 Flash on the OpenCode Go gateway. To use another LiteLLM provider, replace
the `OPENCODE_API_KEY` and `GENERATOR_MODEL` lines there — e.g. for OpenAI:

```ini
GENERATOR_PROVIDER=openai
GENERATOR_MODEL=openai/MODEL-NAME
GENERATOR_BASE_URL=https://api.openai.com/v1
GENERATOR_API_KEY=sk-...
```

`GENERATOR_MODEL` uses LiteLLM syntax (`provider/model`). The model must be able
to answer with JSON in a given structure. Then recreate (A: run A4 again; B:
`sudo systemctl reload design-pattern-mcp`).
Re-run the A6/B4 probe to confirm the server is up, then make one real tool
call: `401`/`502` or `ERR_009` in the logs means the new key/endpoint is
wrong. Full provider list:
[LiteLLM providers](https://docs.litellm.ai/docs/providers).

## Troubleshooting

| Symptom | Cause → fix |
|---|---|
| `GET /health` returns 404 | Expected — FastMCP streamable-http exposes no GET /health. Probe `POST /mcp` (A6/B4). |
| `pull access denied for design-pattern-mcp` (unit start) | B1 retag step missed or used a different tag. Re-run the last line of B1. |
| `network pattern-tei-shared not found` | TEI infra not running: check `docker network ls \| grep pattern-tei-shared`, then `sudo systemctl start pattern-tei-infra.service` and re-run the B0 verify block. |
| MCP container unhealthy; logs show TEI connection errors | TEI still cold-starting (start_period 120 s) — recheck health after ~2 min; if persistent, verify B0 (Path B) or the dev sidecars (Path A). |
| MCP container unhealthy for many minutes; logs show dense-cache re-embed | Cache-less image, empty volume, or an invalidated snapshot embeds the whole catalog at first start (~19 min via CPU, ~5 min via GPU — full-catalog cache build only; healthcheck start_period 1800 s). Wait, or rebuild with `make docker-build` (bakes the cache; `docker-build-all` builds the same server image plus the sidecars). A reset volume re-seeds from the image, so the re-embed happens once per new catalogue/model. |
| Dense cache seems missing on the host although the log shows a cache hit | Expected — the logged path is the *in-container* view of the named volume. Inspect `docker exec <container> ls -l /app/data/dense-cache`, or `docker volume inspect --format '{{.Mountpoint}}' design-pattern-mcp-dev-dense-cache` (resp. `-systemd-`); verify the mount with `docker inspect -f '{{json .Mounts}}' <container>`. |
| Log shows `Dense cache write failed` but startup continues | By design (best-effort write-back): the cache directory is read-only/root-owned or full. Fix ownership or point `DENSE_CACHE_PATH` at a writable directory; the run keeps the vectors it just embedded. |
| Style-head container missing/unhealthy | Server keeps running (soft dependency) and the seam degrades to the LLM style. Check `docker logs design-pattern-style-head-dev` (Path A) / `docker logs design-pattern-style-head` (Path B); stand the seam down with `DECISIONS_STYLE_ENABLED=false` if you removed the sidecar on purpose. |
| Container healthy but design tool calls fail with 401/502, or every LLM call returns `ERR_009` | Generator API key wrong/missing in the env file, or provider env block mismatched — see generator section. An env file written for an older release still uses the removed `DESIGN_PATTERN_` prefix (`DESIGN_PATTERN_GENERATOR_API_KEY`, `DESIGN_PATTERN_DENSE_CACHE_MODE`, …): strip it from every key, and reinstall `config/config.json` in the same step — its `{env:...}` placeholders carry the variable names. |
| Design tool calls fail with 410 / `ModelDeprecated` | The provider retired the model (the default of release v1.2.0 is gone). Set a current `GENERATOR_MODEL` in the env file and recreate — see generator section. |
| Tool calls rejected for ~60 s after 3 transport failures | Circuit breaker open (`..._CIRCUIT_BREAKER_*` knobs); check the provider key/endpoint, then wait out the cooldown. |
| Unit fails reading environment file | `/etc/design-pattern-mcp/.env` missing or unreadable: recreate per B2 (`root:docker 640`, user in `docker` group). |
| `start request repeated too quickly` | Earlier start failed; inspect `journalctl -u design-pattern-mcp -n 50`, fix, then `systemctl reset-failed design-pattern-mcp` and start again. |
| Reranker HTTP 429 "Model is overloaded" | One full-text rerank request already saturates the CPU sidecar's token buffer — keep `RETRIEVAL_MAX_CONCURRENT_PARTS=1` (shipped default). |
| Image pull fails for `${TAG}` | Tag not published; run the A1 tag-listing `curl \| python3` line and re-pull with `TAG=latest` (A1/B0/B1 loops). |

## Uninstall

```bash
# Path B
sudo systemctl disable --now design-pattern-mcp.service
sudo rm -f /etc/systemd/system/design-pattern-mcp.service
sudo rm -rf /etc/design-pattern-mcp
# TEI infra — ONLY if no other pattern MCP server on this host uses it.
# Decide with evidence, not memory:
systemctl list-units 'pattern-*.service' --no-legend   # any other pattern-* units still installed?
docker ps --format '{{.Names}}' | grep -E 'pattern-tei|pattern-mcp' || echo "no pattern containers left"
# (stop remaining MCP stacks first: removing TEI breaks their connectivity)
sudo systemctl disable --now pattern-tei-infra.service
sudo rm -f /etc/systemd/system/pattern-tei-infra.service
sudo rm -rf /etc/pattern-tei-infra
docker network rm pattern-tei-shared 2>/dev/null || true
sudo systemctl daemon-reload

# Path A (CPU lane: append -f docker/docker-compose.cpu.yml to the down)
docker compose --env-file docker/.env -f docker/docker-compose.yml down
rm -f docker/.env

# Dense-cache volumes (both paths) — keeps ~2 MB of vectors per stack
docker volume rm design-pattern-mcp-dev-dense-cache design-pattern-mcp-systemd-dense-cache 2>/dev/null || true
```
