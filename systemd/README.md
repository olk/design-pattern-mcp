# systemd integration

This directory ships the files that run **design-pattern-mcp** as a systemd-managed
Docker Compose stack that starts on boot.

| File | Purpose |
|---|---|
| `design-pattern-mcp.service` | systemd unit template (installed to `/etc/systemd/system/`; `User=graemer` is replaced with the installing user) |
| `docker-compose.yml` | **Production / systemd**: server + style head, no `build:`, TEI reached over the shared `pattern-tei-shared` network (installed to `/etc/design-pattern-mcp/`) |
| `docker-compose.cpu.yml` | CPU lane overlay (`EMBEDDER_BATCH_SIZE=4`), selected by `COMPOSE_FILE` in the installed `.env` |

The dev stack (`docker/docker-compose.yml`) runs its own TEI sidecars on port 8822; the
systemd stack uses port 8812 (`MCP_HOST_PORT` in its `.env`) and the shared TEI infra. Don't
edit one expecting the other to pick up the change.

## Install

**Follow [INSTALL.md — Path B](../INSTALL.md#path-b--systemd-stack-persistent-sudo-required).**
It is the only install procedure: B0 shared TEI infra → B1 image pull + retag → B2 files and
`.env` under `/etc/design-pattern-mcp/` → B3 unit install → B4 verification. This document
explains the result and covers day-2 operations.

## File layout on the host

| Path | Content |
|---|---|
| `/etc/design-pattern-mcp/docker-compose.yml` | production compose (copy of `systemd/docker-compose.yml`) |
| `/etc/design-pattern-mcp/docker-compose.cpu.yml` | CPU overlay (inert unless `.env` selects it) |
| `/etc/design-pattern-mcp/config/config.json` | MCP configuration (copy of the repo's `config/config.json`) |
| `/etc/design-pattern-mcp/.env` | `OPENCODE_API_KEY`, `GENERATOR_MODEL`, `MCP_HOST_PORT=8812`, `COMPOSE_PROJECT_NAME=dpml-systemd`, on CPU-only hosts `COMPOSE_FILE=...` — `root:docker 640` |
| `/etc/systemd/system/design-pattern-mcp.service` | the unit |
| `/etc/pattern-tei-infra/` | shared TEI compose + `.env` (lane, image names) — written by INSTALL.md B0 |

The unit exports the variables in `.env` to `docker compose`. Keep comments there on lines of
their own: systemd makes a comment after a value part of the value.

## Verify

```bash
systemctl status design-pattern-mcp        # active (exited) once the unit ran
journalctl -u design-pattern-mcp -n 50
curl -s -o /dev/null -w '%{http_code}\n' -X POST "http://localhost:8812/mcp" \
  -H 'Content-Type: application/json' \
  -H 'Accept: application/json, text/event-stream' \
  -d '{"jsonrpc":"2.0","method":"initialize","params":{"protocolVersion":"2025-03-26","capabilities":{},"clientInfo":{"name":"probe","version":"0.0.0"}},"id":1}'   # 200
```

## Sidecars: where each one lives

| Sidecar | Stack | Why there |
|---|---|---|
| TEI embed / rerank | external `pattern-tei-infra` (`pattern-tei-shared`) | shared GPU/CPU infra, one copy for all pattern servers |
| style head (Ch2) | in this stack (`design-pattern-style-head`) | CPU-only, no GPU, no port — the seam ships on and must resolve |

## Style head

`docker-compose.yml` runs MCP + style head (Ch2 on, floor 0.6) with TEI external; no overlay is needed. To run another head build, set `STYLE_HEAD_IMAGE=olkowa/design-pattern-style-head:<tag>` in `/etc/design-pattern-mcp/.env`, then `sudo systemctl reload design-pattern-mcp`. To stand the seam down, set `DECISIONS_STYLE_ENABLED=false` in the same file.

## CPU lane

`LANE=cpu` in INSTALL.md (step 0) sets up both sides:

- **Infra side** (B0): `/etc/pattern-tei-infra/.env` holds
  `COMPOSE_FILE=docker-compose.yml:docker-compose.cpu.yml` and `TEI_IMAGE_CPU` /
  `TEI_RERANK_IMAGE_CPU` (the published `-cpu` images).
- **This stack** (B2): the same `COMPOSE_FILE` line in `/etc/design-pattern-mcp/.env` selects
  `docker-compose.cpu.yml`.

The overlay only lowers `EMBEDDER_BATCH_SIZE` to 4 (candle-on-CPU cap; the base default 8 assumes the GPU pair) — the server and style head are CPU-only in both lanes, and the dense cache is shared, so switching never re-embeds. An explicit `EMBED_CLIENT_BATCH_SIZE` in `.env` overrides the overlay default in both lanes. To switch lanes later, edit these variables on both sides and run `sudo systemctl reload pattern-tei-infra design-pattern-mcp`.

## Updating

```bash
# Published release: re-run INSTALL.md B1 (pull + retag), then
sudo systemctl reload design-pattern-mcp
# Local build from source:
make docker-build docker-build-style-head
sudo systemctl reload design-pattern-mcp
# Changed compose / config templates: re-run INSTALL.md B2, then
sudo systemctl reload design-pattern-mcp
```

## Uninstall

Follow [INSTALL.md — Uninstall](../INSTALL.md#uninstall). It also removes the shared TEI infra,
but only when no other pattern server uses it.
