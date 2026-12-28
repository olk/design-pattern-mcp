# design-pattern-mcp

[![CI](https://img.shields.io/github/actions/workflow/status/olk/design-pattern-mcp/ci.yml?branch=main)](https://github.com/olk/design-pattern-mcp/actions)
[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](#license)
[![M8ven Score](https://m8ven.ai/badge/mcp/olk/design-pattern-mcp)](https://m8ven.ai/mcp/olk/design-pattern-mcp?s=readme)

An MCP (Model Context Protocol) server that provides design-pattern selection expertise to AI coding agents. Given a free-text description of a system, it analyses the problem, retrieves matching design patterns (from **486 built-in patterns, each realized in 13 concrete languages plus a generic binding**), generates a concrete design with a primary pattern, supporting patterns, participants, interactions, implementation steps, and language-bound variants, and evaluates it against eight design-level quality axes (testability, extensibility, maintainability, simplicity, performance, reliability, security, scalability). The pipeline (analyze → weights ∥ retrieval → generate → evaluate → bounded refine) and its wire contract are specified in [docs/implementation-guide.md](docs/implementation-guide.md).

---

## Table of Contents

- [⚡ Quickstart](#-quickstart)
  - [Look up patterns: no Docker, no API key](#look-up-patterns-no-docker-no-api-key)
  - [Run the full server: recommendations and designs](#run-the-full-server-recommendations-and-designs)
- [Install via AI Agent](#install-via-ai-agent)
- [🔌 Connect Your Agent](#-connect-your-agent)
  - [Claude Code](#claude-code)
  - [OpenCode](#opencode)
  - [Codex CLI](#codex-cli)
- [🧑‍🏫 SKILL for AI Agents](#-skill-for-ai-agents)
- [🧪 Use the Tools](#-use-the-tools)
- [🛠️ Tools at a Glance](#️-tools-at-a-glance)
- [💬 Prompts](#-prompts)
- [📖 Pattern Catalog](#-pattern-catalog)
- [Working Together with the Other Pattern Servers](#working-together-with-the-other-pattern-servers)
- [Install Alternatives](#install-alternatives)
  - [Build the Images Yourself](#build-the-images-yourself)
  - [Which stack to run](#which-stack-to-run)
  - [Run from Source (uv)](#run-from-source-uv)
- [Configuration](#configuration)
  - [Decision models (linear style head, the Ch2 seam)](#decision-models-linear-style-head-the-ch2-seam)
- [Structured Reasoning](#structured-reasoning)
- [Long-running tools & timeouts](#long-running-tools--timeouts)
- [Benchmarks & Verification](#benchmarks--verification)
- [Troubleshooting](#troubleshooting)
- [Building & Development](#building--development)
- [Publishing](#publishing)
- [systemd Service (Linux)](#systemd-service-linux)
- [License](#license)

---

## ⚡ Quickstart

### Look up patterns: no Docker, no API key

The fastest way to see what the catalog knows. You need git and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/olk/design-pattern-mcp.git && cd design-pattern-mcp
uv sync
uv run design-pattern-mcp --health     # loads the whole catalog and prints OK

# Connect Claude Code (for Codex and OpenCode, see Connect Your Agent)
claude mcp add --scope user --env REASONING_ENABLED=false --transport stdio design-patterns \
  -- uv run --directory "$PWD" design-pattern-mcp --offline --transport stdio
```

Then ask your agent:

> Look up the circuit-breaker pattern in design-patterns. What does it cost me, and when should I avoid it?

`--offline` replaces the search models with plain word matching. That doesn't affect lookups, but recommendations need the full server.

### Run the full server: recommendations and designs

You need Docker with Compose 2.20 or newer on 64-bit x86 Linux, and an API key for an LLM provider. The images come ready-made from Docker Hub, so nothing is built on your machine. The GPU version also needs a GTX 10 series card or newer, the NVIDIA Container Toolkit 1.18 or newer, and Docker 28.3 or newer. `nvidia-ctk cdi list` must show `nvidia.com/gpu=all`.

```bash
# 1. Get the compose files (skip this if you cloned above)
git clone https://github.com/olk/design-pattern-mcp.git && cd design-pattern-mcp

# 2. Create the settings file, then put your LLM provider's API key into docker/.env
cp docker/.env.example docker/.env

# 3. Start the server, its two search models and the style model. Pick one:
make docker-up-cpu     # any machine, 2.3 GB download
make docker-up-gpu     # NVIDIA GPU, 6.4 GB download

# 4. Check: prints 200 once the server is ready
curl -s -o /dev/null -w '%{http_code}\n' -X POST http://localhost:8822/mcp \
  -H 'Content-Type: application/json' -H 'Accept: application/json, text/event-stream' \
  -d '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-03-26","capabilities":{},"clientInfo":{"name":"check","version":"0"}}}'

# 5. Try it without an agent (needs uv)
make client-analyze    # a recommendation, takes 1 to 2 minutes with a GPU
make client-async      # a full design as a background job
```

The server answers at `http://localhost:8822/mcp`. [Connect your agent](#-connect-your-agent) to that address.

Without a GPU, lookups are just as fast, but recommendations take longer. The search needs about half a minute for each decision in your task on 16 CPU cores, and about a minute on 4 cores. We measured that on a server processor from 2016. A task usually has 1 to 5 decisions. The containers use about 6 GB of memory together.

---

## Install via AI Agent

To have an AI coding agent install the Docker stack from prebuilt images (no local build), point it at **[INSTALL.md](INSTALL.md)** — the non-interactive agent runbook (copy-paste commands, expected outputs, verification probes).

```text
Install design-pattern-mcp by following Path A of
https://raw.githubusercontent.com/olk/design-pattern-mcp/main/INSTALL.md
The API key is in the environment variable OPENCODE_API_KEY.
```

Pick one path in `INSTALL.md`:

- **Path A — Compose stack** (`:8822`): evaluating / developing, no sudo needed. Own TEI sidecar copies.
- **Path B — systemd stack** (`:8812`): persistent host service, starts at boot, needs `sudo`. Uses the shared `pattern-tei-infra` TEI stack.

The agent needs Docker with Compose ≥ v2.20 and group membership, ~18 GB free (GPU images; about 5 GB for the CPU images), an `OPENCODE_API_KEY` (or another provider per `INSTALL.md#switching-the-generator-llm`), and linux/amd64 (on arm64 it builds locally via `make docker-build-all`). Dev and systemd stacks run concurrently on their default host ports (8822 vs 8812). After install, continue with [Connect Your Agent](#-connect-your-agent) below.

---

## 🔌 Connect Your Agent

Connect to the full server over HTTP. The API key stays in the server's settings, so clients don't need it. For a systemd install, use port 8812 instead of 8822.

Without Docker, let the client start the offline server itself. `--directory` must be the full path of your clone, because the server finds its catalog relative to its own folder. It takes about 15 seconds to start.

### Claude Code

```bash
# Full server
claude mcp add --scope user --transport http design-patterns http://localhost:8822/mcp

# Or without Docker, lookups only
claude mcp add --scope user --env REASONING_ENABLED=false --transport stdio design-patterns \
  -- uv run --directory /path/to/design-pattern-mcp design-pattern-mcp --offline --transport stdio

claude mcp list
```

`--scope user` adds the server for all your projects. Without it, only the folder you're in gets it. Use `--scope project` to share it with your team through `.mcp.json`. If Claude Code reports a startup timeout, start it with `MCP_TIMEOUT=60000 claude`.

### OpenCode

```bash
# Full server
opencode mcp add design-patterns --global --url http://localhost:8822/mcp

# Or without Docker, lookups only
opencode mcp add design-patterns --global --env REASONING_ENABLED=false \
  -- uv run --directory /path/to/design-pattern-mcp design-pattern-mcp --offline --transport stdio

opencode mcp list
```

`--global` adds the server for all your projects, in `~/.config/opencode/opencode.json`. Without it, the entry goes into the `opencode.json` of the folder you're in. It looks like this (OpenCode 1 leaves out the `servers` level):

```json
{
  "$schema": "https://opencode.ai/config.json",
  "mcp": {
    "servers": {
      "design-patterns": {
        "type": "remote",
        "url": "http://localhost:8822/mcp"
      }
    }
  }
}
```

### Codex CLI

```bash
codex mcp add design-patterns --url http://localhost:8822/mcp
codex mcp list
```

Codex stops a tool call after 60 seconds by default, and a recommendation can take longer. Raise the limit in `~/.codex/config.toml` to the server's own, 30 minutes:

```toml
[mcp_servers.design-patterns]
url = "http://localhost:8822/mcp"
tool_timeout_sec = 1800
```

Without Docker, lookups only:

```toml
[mcp_servers.design-patterns]
command = "uv"
args = ["run", "--directory", "/path/to/design-pattern-mcp", "design-pattern-mcp", "--offline", "--transport", "stdio"]
startup_timeout_sec = 60

[mcp_servers.design-patterns.env]
REASONING_ENABLED = "false"
```

---

## 🧑‍🏫 SKILL for AI Agents

The SKILL in `skills/design-pattern-mcp/` is written for **Oh My Pi (OMP)**, where this server's tools are reached as `xd://mcp__design_pattern_local_*` devices and every MCP request is bounded by a deadline (`OMP_MCP_TIMEOUT_MS` → per-server `timeout` → 30 s). It teaches the agent which entry point fits that deadline, how to read the results, and the full workflow recipes.

```
skills/design-pattern-mcp/
├── SKILL.md                 # OMP constraints, entry-point decision guide, device quick reference
└── references/
    ├── tools.md             # 9 tool signatures, arg shapes, status codes
    └── workflows.md         # workflow recipes, result interpretation, troubleshooting
```

**Install for OMP** — copy the skill directory into OMP's user skills root:

```bash
cp -r skills/design-pattern-mcp ~/.omp/agent/skills/
```

The skill then tells the agent:

- Which entry point fits OMP's 30 s deadline: the async job trio by default; `select_design_patterns` (full pipeline) takes 2–10 min
- Which path fits the job: `analyze_design` when the agent writes the code itself (decisions and rationale, no generated design), the full pipeline when the caller wants the design
- That `job_id` is the only durable handle — persist it (SQLite job store, `JOBS_DB`)
- How to phrase `description` (component names + responsibilities + constraints), and `language`, `paradigm`, `focus` as separate structured arguments
- How to interpret `overview.score` (0–100), `findings[]`, and per-part selections

The tool schemas in `references/` are client-agnostic; only the deadline/device guidance is OMP-specific.

---

## 🧪 Use the Tools

All pipeline tools take a free-text `description` as the primary argument. The examples below show the exact tool call shape so you can use them in any MCP client or API consumer.

### Design your first selection

In Claude Code (or any MCP client), paste the natural-language instruction:

```
We're building the ingestion path of an IoT platform: a Kafka consumer
service parses 10k events/sec, an enricher adds geolocation from Redis,
and a writer persists to InfluxDB and S3. Components: consumer, parser,
enricher, sink. Constraints: at-least-once delivery, backpressure, Python.
```

Your agent calls `select_design_patterns` internally. The server returns the `DesignResult`: `overview` (primary pattern, supporting patterns, principles, score, reasoning), `applications[]` (participants, interactions, implementation_steps, code_sketch, language_binding with the bound variant), `interactions[]`, `quality_attributes`, `test_strategy`, and `risks[]`.

**Coding agents that write the code themselves should call `analyze_design` instead.** It runs the same ANALYZE phase (§1–§8: brief repair → decision parts → per-part retrieval → quality weights → selection) and stops there: you get the repaired brief, the decision parts and one selection per part (primary, supporting patterns, ranked alternatives, veto ledger, weights) with no generated applications and no evaluation. The selection names *what* to apply per part, not *how* — participants, implementation steps,
code sketches and language bindings are materialized by `generate_design` from that payload (or
read via `get_design_pattern` per pattern); implement from the applications, never from the
bare pattern names. `select_design_patterns` remains the design path — it continues through GENERATE → EVALUATE, where the bulk of a full run's wall clock goes. Either way, the decisions come from the same ANALYZE stage — a fresh LLM analysis per call, so neither path is idempotent; pass the `analyze_design` payload to `generate_design` if you later want the materialized applications.

**Or call tools directly** from your agent:

```
Call select_design_patterns with:
  description: "IoT ingestion path: Kafka consumer (10k events/sec) → JSON parse
               → Redis geo-enrich → InfluxDB + S3 sink. At-least-once, backpressure."
  language: "python"

Call list_design_patterns()                       # all 486 patterns
Call list_design_patterns(category="workflow-messaging")
Call get_design_pattern(name="process-manager")
```

### Async job pattern: `submit_design_job` + `get_design_status`

For clients with short request timeouts. `submit_design_job` returns a `job_id` immediately; poll `get_design_status` until done:

```
# Step 1: start the job
Call submit_design_job with:
  description: "IoT ingestion path: Kafka consumer → parse → Redis enrich → InfluxDB + S3"

# Step 2: poll every 10-30 seconds
Call get_design_status with:
  job_id: "<job_id from step 1>"

# → status is "pending" | "running" | "completed" | "failed" | "cancelled"
# When status is "completed", the full DesignResult is in result
# When status is "failed", the error is in error
```

In Python (via the MCP client API — see `examples/design_pattern_client_async.py`):

```python
import asyncio
from fastmcp import Client

SERVER = "http://localhost:8822/mcp"
POLL_EVERY = 15  # seconds

async def main():
    client = Client(SERVER)
    async with client:
        # Step 1: start the job
        result = await client.call_tool(
            "submit_design_job",
            {"description": "IoT ingestion: Kafka → parse → enrich → sink"},
        )
        job_id = result.data["job_id"]
        print(f"Job started: {job_id}")

        # Step 2: poll until terminal state
        while True:
            await asyncio.sleep(POLL_EVERY)
            status = await client.call_tool("get_design_status", {"job_id": job_id})
            data = status.data
            print(f"  status={data['status']}")
            if data["status"] in ("completed", "failed", "cancelled"):
                break

        print(data.get("result", data))  # full DesignResult when completed

asyncio.run(main())
```

See `examples/design_pattern_client_async.py` for the complete runnable example. Run it with:

```bash
make docker-up-cpu      # or docker-up-gpu, see Quickstart
make client-async
```

---

## 🛠️ Tools at a Glance

| Tool | Description |
|---|---|
| `select_design_patterns` | Design path for callers that want the generated design: full pipeline (analyze → weights ∥ retrieval → generate → evaluate → refine, `LOOP_MAX_TRIES` attempts), returning applications with participants, implementation steps, bound variants, quality attributes, a test strategy and risks. *Long-running (2–10 min). Heartbeat-defended.* |
| `analyze_design` | Analysis-only path for coding agents that write the code themselves: requirements → brief, decision parts and per-part selection (primary, supporting, alternatives, vetoes, weights) with no generated design. Follow with `generate_design` (same payload) for participants, steps and language bindings before coding. *Long-running (~1 min).* |
| `generate_design` | Materialize applications from a prior `analyze_design` payload or explicitly named patterns. *Long-running (~1 min).* |
| `evaluate_design` | Score an existing design JSON against the eight quality axes. *Long-running (~30 s).* |
| `submit_design_job` | Start a background selection job and return a `job_id` immediately (SQLite-backed, survives server restart). For short-timeout clients. |
| `get_design_status` | Poll job status; returns the full `DesignResult` when `completed`. |
| `cancel_design` | Cancel a running job (best-effort; takes effect at the next pipeline stage boundary). |
| `list_design_patterns` | List patterns with name/category/description; filter by `category` and/or `language`. |
| `get_design_pattern` | Full pattern JSON for one name (loader-resolvable, alias-aware). |

**Description, language, paradigm, focus are structured parameters** — pass them as separate tool arguments, not embedded in the description text. Variant selection is signal-based: there is no catalog-wide `variant_id` enum (variant ids are per-(pattern, language) and change with catalog edits; valid ids are discoverable via the `design-patterns://variants` resource and previous runs' `bound_variant`).

---

## 💬 Prompts

This server also exposes four user-invoked workflow prompts (slash commands in MCP clients). Unlike tools, the LLM does not autonomously invoke prompts — the user selects one and fills in its arguments. Each prompt encodes a tested tool-orchestration recipe, and none hardcode pattern names (category guidance quotes the live catalog's own structure).

| Prompt | Args | What it does |
|---|---|---|
| `/select_design_patterns_workflow` | description\*, language, architecture_style, paradigm, focus | Guided end-to-end selection workflow |
| `/explore_pattern_catalog` | `category` | Live catalog discovery via the `design-patterns://variants` resource + decision probes |
| `/evaluate_my_design` | description\* | Compare the catalog's selection against an existing design |
| `/compare_pattern_candidates` | decision\*, candidates\* | Two or three named patterns side-by-side for one decision; one selection run per candidate |

\* = required argument

### Tool-only clients

Clients that only support the tools protocol (no native `prompts/list` or `prompts/get`) can access all four workflow prompts via the generated `list_prompts` and `get_prompt` tools, which route through the server's middleware chain exactly as native prompt calls do.

---

## 📖 Pattern Catalog

### Via MCP tools (recommended — works in all clients)

```
list_design_patterns()                                        # all 486 patterns
list_design_patterns(category="concurrency-resilience")       # filter by category
get_design_pattern(name="acceptor-connector")                 # full pattern JSON
```

Valid `category` values (the nine decision groups, catalog sections 1–9): `domain-modeling`, `construction-composition`, `behavior-selection`, `interaction-boundary`, `workflow-messaging`, `persistence-state`, `concurrency-resilience`, `security-verification`, `specialized-components`.

33 of the 486 records are background knowledge: principles such as DRY, anti-patterns such as God Object, and team-level concepts such as Bounded Context. You can look them up like any other record, but the server never recommends them, because they aren't something you can build into a component.

### Via MCP resources

```
mcp_read_resource(uri="design-patterns://variants")
```

Groups every pattern's language realizations by language, then pattern — the realization vocabulary for `language`/`paradigm`/`focus` hints and variant selection.

### What one pattern record contains

The loader (`src/patterns/loader.py`) joins each record from **14 files**: one generic entry plus one per concrete language (13 languages: C, C++, C#, Go, Java, JavaScript, Kotlin, Python, Ruby, Rust, Scala, Swift, TypeScript). Each language binding carries `support` (`native` / `idiomatic` / `discouraged`), `idiom_name`, `implementation_notes`, an optional `code_sketch`, `pitfalls`, and — for `discouraged` support — a required `alternative`. Language bindings can declare `variants[]` (per-language realizations, 4,953 across the catalog) with a `default_variant`. Each record also declares `related_patterns` (loader-resolvable canonical names only) and `related_patterns_notes` (per-link prose distinctions).

Alias resolution is built in: the loader turns **993 raw alias entries → 978 distinct after case-folding → 966 indexed alias mappings**, dropping ambiguous aliases (an alias that is itself another record's name or claimed by two records; the `ambiguous_aliases` health field lists them), so `get_design_pattern(name="circuit-breaker")` and its alias spellings resolve to the same record. Startup fails fast when the catalog's enums drift from `docs/pattern-schema.json` (`assert_enums_in_sync`).

---

## Working Together with the Other Pattern Servers

Four servers cover four kinds of decisions. Each one runs on its own port, and none of them needs another.

| Server | Question it answers | Patterns | Port (Docker) | Port (systemd) |
|---|---|---|---|---|
| **design-pattern-mcp** (this one) | How should the code inside a component be structured? | 486 | 8822 | 8812 |
| [architecture-pattern-mcp](https://github.com/olk/architecture-pattern-mcp) | How should the system be split up? | 128 | 8820 | 8810 |
| [agent-pattern-mcp](https://github.com/olk/agent-pattern-mcp) | How should AI agents be arranged and kept safe? | 68 | 8821 | 8811 |
| [blockchain-pattern-mcp](https://github.com/olk/blockchain-pattern-mcp) | How should an on-chain protocol be built, and how is it attacked? | 109 | 8823 | 8813 |

The most common pair is this server and [architecture-pattern-mcp](https://github.com/olk/architecture-pattern-mcp). An **architecture pattern** structures the whole system — its components, their relationships, and its API/data/event contracts (e.g. `event-driven`, `pipe-and-filter`, `microservices`, chosen from the sibling's 128-pattern catalog). A **design pattern** solves one recurring implementation problem inside a single component — its participants, interactions, and language-bound code (e.g. `observer`, `process-manager`, `circuit-breaker`, chosen from the 486-pattern catalog above with 13 language bindings each).

Recommended order — macro first, micro second:

```
1. Call the sibling's design_architecture with:
     requirements: "ETL pipeline for IoT: Kafka → JSON → Redis geo-enrich → InfluxDB + S3"
     domain: "data-processing"
   # → components (Kafka source, parser filter, enricher, sinks),
   #   relationships, API contracts, data models, event contracts
   # Keep design_architecture for callers that want the design: the sibling's LLM
   # generates the architecture artifact (5–10 min) rather than only advising.

2. For each component with non-trivial internal logic, ask for the pattern decisions:
   - coding agent writes the code itself → analyze_design with:
       description: "<component name + responsibilities + constraints from step 1>"
       language: "python"
     # → decision parts + per-part selection with rationale; no generated applications
   - caller wants the generated pattern design → select_design_patterns with:
       description: "<component name + responsibilities + constraints from step 1>"
       language: "python"
     # → primary + supporting patterns, participants, implementation_steps,
     #   code_sketch with the bound language variant
```

Both pattern calls run the same ANALYZE stage (§1–§8); `analyze_design` stops there, before generation and evaluation. Each call runs its own LLM analysis (neither tool is idempotent), so two calls can select differently on the same description.

Concrete handoff on the IoT example: the sibling emits the `pipe-and-filter` architecture (Kafka source → JSON parser filter → geolocation enricher → InfluxDB/S3 sinks, with at-least-once delivery and backpressure in the contracts). The geolocation enricher's cache-miss path then comes here: `analyze_design` returns the `circuit-breaker` + `retry` decision with its rationale when your agent writes the enricher, while `select_design_patterns` additionally materializes the applications (participants, `implementation_steps`, a Python `code_sketch`) when the caller wants the generated design — internals the architecture-level component contract references but never implements.
On the `analyze_design` path, run `generate_design` on the returned payload (or
`get_design_pattern("circuit-breaker")` for the Python binding and pitfalls) before writing
the enricher code.

Either order works for exploration, but architecture-first keeps component boundaries stable while this server fills in the internals.

## Install Alternatives

### Build the Images Yourself

Useful after code changes, and on machines the published linux/amd64 images don't cover.

```bash
# NVIDIA GPU: server (dense vector cache generated and baked in), search models, style head
make docker-build-all

# No GPU: build the search models first; the server image bakes the cache they produce (~19 min)
make docker-build-tei-cpu embed-cache-cpu
make docker-build docker-build-style-head
```

Then remove the image lines from `docker/.env` and start with `make docker-up-gpu` or `make docker-up-cpu`. Without those lines, Compose uses the images you built.

### Which stack to run

| Stack | Build | Start | What runs |
|---|---|---|---|
| Any host (default) | none (published images) or `make docker-build-base` | `make docker-up-gpu` or `make docker-up-cpu` | server + TEI pair (CUDA `-gpu`, sm_61 minimum; `-cpu` is the benchmarked lane) + style head |
| Style off | same as above | `DECISIONS_STYLE_ENABLED=false make docker-up-gpu` (or `-cpu`) | same stack, Ch2 stands down to the LLM sample |
| Production host | [INSTALL.md, Path B](INSTALL.md#path-b--systemd-stack-persistent-sudo-required) | `systemctl enable --now design-pattern-mcp` | systemd stack: server + style head in-stack, TEI external |

`make decisions-smoke` asserts the style head's wire contract on 18800.

Both compose stacks back that cache directory with a **named Docker volume**
(`design-pattern-mcp-dev-dense-cache` / `design-pattern-mcp-systemd-dense-cache`,
mounted at `/app/data/dense-cache`). A fresh volume is seeded from the image's baked
snapshot, and every later write-back lands in the volume — so a restarted or recreated
container reloads the vectors instead of re-embedding the catalog (one probe embedding
instead of ~486 document embeddings). `docker compose down` keeps the volume.

Two operational consequences: an **existing** volume shadows a newer baked snapshot
after an image rebuild, and the fingerprint guards then force exactly one re-embed — so
after a catalogue- or model-changing rebuild delete the volume first
(`docker volume rm design-pattern-mcp-dev-dense-cache`) and let `up -d` re-seed it.
And `DENSE_CACHE_MODE=off` disables the cache entirely — the compose stacks forward the
host value into the container, and a host run reads it directly. Details:
[Dense embedding cache](#dense-embedding-cache-restart-durable-retrieval).

### Run from Source (uv)

**Prerequisites:** Python 3.12+, [uv](https://github.com/astral-sh/uv), and Docker for the search models (not needed with `--offline`).

```bash
# Install
make install

# Start the search models on 127.0.0.1:18081 (embedder) and 127.0.0.1:18082 (reranker).
# They use the images named in docker/.env (see Quickstart). Pick one:
make benchmark-sidecars-up-cpu     # no GPU
make benchmark-sidecars-up         # NVIDIA GPU
export EMBEDDER_BASE_URL=http://localhost:18081/v1 EMBEDDER_API_KEY=not-needed
export RERANKER_BASE_URL=http://localhost:18082

# Configure — the shipped wire config with {env:...} placeholders
export GENERATOR_PROVIDER=opencode-go
export GENERATOR_MODEL=openai/deepseek-v4.1-flash
export GENERATOR_BASE_URL=https://opencode.ai/zen/go/v1
export GENERATOR_API_KEY=your_key
export GENERATOR_SESSION_ID=design-pattern-mcp
export DECISIONS_STYLE_ENABLED=false     # the style model runs only in the Docker stack
# Take the ready-made embeddings of the catalog out of the published image. Without them,
# the first start computes them itself (~5 min on a GPU, ~19 min on a CPU).
docker run --rm --entrypoint tar olkowa/design-pattern-mcp:latest -C /app/data -c dense-cache | tar -x -C data
export DENSE_CACHE_PATH="$PWD/data/dense-cache"

# Run the server
uv run design-pattern-mcp --health                                  # offline readiness check
uv run design-pattern-mcp --transport streamable-http --port 8050   # http://localhost:8050/mcp

# Afterwards: stop the search models
make docker-down
```

Or use the installed console script (after `make install`): `design-pattern-mcp`.

The TEI sidecars are required for full retrieval quality: a dense leg (Qwen3-Embedding-0.6B via the embed sidecar) and a BM25 leg are fused at startup (`service_healthy` ordering guarantees the embedder is up before the server accepts requests — a failed index warm-up refuses server start). The reranker sidecar (`gte-reranker-modernbert-base`) reranks candidate patterns. Without reachable sidecars, start with `--offline` (deterministic lexical-only retrieval, no network).

> **TEI startup:** both sidecar images (`docker/Dockerfile.tei-embed-gpu`, `docker/Dockerfile.tei-rerank-gpu`, with `-cpu` mates for GPU-less hosts) ship a self-built TEI router (v1.9.4 + unmerged [PR #884](https://github.com/huggingface/text-embeddings-inference/pull/884)) with `WARMUP_TOKENS=0` by default — this skips the synthetic warmup pass (measured ~131 s embed / ~78 s rerank) so containers become ready after weight load only. Override per sidecar via `TEI_WARMUP_TOKENS` / `TEI_RERANK_WARMUP_TOKENS` (positive N warms with N tokens instead; values > `MAX_BATCH_TOKENS` are rejected at startup).

**GPU TEI:** both sidecars are CUDA images (`cuda-1.9` base) with a self-built router built for sm_61 as the minimum — this host's GTX 1080 Ti (compute capability 6.1) sits below the stock image's 75 floor, so the router is compiled from the same TEI tag with the non-flash CUDA feature set and overwrites the stock binary. The embedded PTX JIT-compiles on newer cards, so the same image serves sm >= 61 (Ampere/Ada/Hopper/Blackwell); sm_60 and below are unsupported. First model load on a newer card pays a one-time JIT compile, and sm_61 is the only hardware tested so far. Both serve safetensors weights through candle (no ONNX). `make docker-up` requires an NVIDIA GPU via the container toolkit (CDI reservation in `docker/docker-compose.yml`). GPU-less hosts use the CPU pair instead (`docker/Dockerfile.tei-*-cpu`, same models, published like the `-gpu` pair) via `make docker-up-cpu`, or build it with `make docker-build-tei-cpu`; the dense cache is shared between lanes, so switching never re-embeds. Measured lane difference is the full-catalog dense-cache build only: ~5 min via the GPU sidecar vs ~19 min via the CPU sidecar; no e2e retrieval/inference GPU benchmark exists.

**Already-running embedder/reranker:** when embedding and reranking endpoints already run on other servers, point the MCP server at them via `EMBEDDER_BASE_URL` (OpenAI-compatible route, `http://<host>:8080/v1`) plus `RERANKER_BASE_URL` (`http://<host>:8080`) and skip the sidecars. The embedder forwards `EMBEDDER_MODEL` (default `openai//data/embedding-model`) and `EMBEDDER_API_KEY` through LiteLLM — provider/model syntax is documented in the [LiteLLM embedding docs](https://docs.litellm.ai/docs/embedding/supported_embedding). The reranker is **not** a LiteLLM client — it POSTs `{base_url}/rerank` directly (`src/patterns/safe_tei_rerank.py`), so `RERANKER_MODEL` (default `Alibaba-NLP/gte-reranker-modernbert-base`) is a TEI model name, not a LiteLLM model string. A remote embedder serving a different model invalidates the baked dense cache — regenerate it with `make embed-cache` so vectors match the serving model.

---

## Configuration

### config.json

The server reads `config/config.json` relative to the repo (override with `--config-path` or `CONFIG_PATH`). Every value is a `{env:VAR:-default}` placeholder that expands at load time, so the shipped file doubles as the env-var reference. The schema (abridged):

```json
{
  "logging_level": "{env:LOGGING_LEVEL:-INFO}",
  "transport": "{env:TRANSPORT:-stdio}",
  "host": "{env:HOST:-0.0.0.0}",
  "port": "{env:PORT:-8050}",
  "generator": {
    "provider": "{env:GENERATOR_PROVIDER:-openai}",
    "config": {
      "model": "{env:GENERATOR_MODEL:-gpt-4o-mini}",
      "base_url": "{env:GENERATOR_BASE_URL:-https://api.openai.com/v1}",
      "api_key": "{env:GENERATOR_API_KEY:-}",
      "session_id": "{env:GENERATOR_SESSION_ID:-}",
      "temperature": "{env:GENERATOR_TEMPERATURE:-0.1}",
      "timeout_seconds": "{env:GENERATOR_TIMEOUT_SECONDS:-120.0}",
      "generation_batch_size": "{env:GENERATOR_GENERATION_BATCH_SIZE:-5}",
      "generation_max_concurrency": "{env:GENERATION_MAX_CONCURRENCY:-2}",
      "circuit_breaker_failure_threshold": "{env:GENERATOR_CIRCUIT_BREAKER_FAILURE_THRESHOLD:-3}",
      "circuit_breaker_cooldown_seconds": "{env:GENERATOR_CIRCUIT_BREAKER_COOLDOWN_SECONDS:-60.0}"
    }
  },
  "embedder":  { "provider": "{env:EMBEDDER_PROVIDER:-tei}", "config": { "base_url": "{env:EMBEDDER_BASE_URL:-http://design-pattern-tei-embed:8080}" } },
  "retrieval": { "bm25_weight": "{env:RETRIEVAL_BM25_WEIGHT:-0.3}", "dense_weight": "{env:RETRIEVAL_DENSE_WEIGHT:-0.7}", "max_concurrent_parts": "{env:RETRIEVAL_MAX_CONCURRENT_PARTS:-1}" },
  "reranker":  { "rerank_text": "{env:RERANK_TEXT:-full}", "rerank_top_n": "{env:RERANK_TOP_N:-10}" },
  "reasoning": { "enabled": "{env:REASONING_ENABLED:-true}", "per_phase": { "analyze": { "enabled": "{env:REASONING_ANALYZE_ENABLED:-true}" }, "weights": { "enabled": "{env:REASONING_WEIGHTS_ENABLED:-true}" }, "generate": { "enabled": "{env:REASONING_GENERATE_ENABLED:-true}" }, "evaluate": { "enabled": "{env:REASONING_EVALUATE_ENABLED:-true}" } }, "max_injected_chars": "{env:REASONING_MAX_INJECTED_CHARS:-}" },
  "validation": { "max_retries": "{env:VALIDATION_MAX_RETRIES:-1}", "retry_on_fail": "{env:VALIDATION_RETRY_ON_FAIL:-true}", "truncation_rerun": "{env:VALIDATION_TRUNCATION_RERUN:-repair}", "truncation_boost_max_completion_tokens": "{env:VALIDATION_TRUNCATION_BOOST_TOKENS:-65536}" },
  "prompts": { "stable_prefix_first": "{env:PROMPT_STABLE_PREFIX:-false}" },
  "loop":  { "max_tries": "{env:LOOP_MAX_TRIES:-2}", "min_quality_score": "{env:LOOP_MIN_QUALITY_SCORE:-50}" },
  "tasks": { "deadline_seconds": "{env:TASKS_DEADLINE_SECONDS:-1800.0}", "heartbeat_enabled": "{env:TASKS_HEARTBEAT_ENABLED:-true}", "heartbeat_interval_seconds": "{env:TASKS_HEARTBEAT_INTERVAL_SECONDS:-30}" },
  "jobs":  { "db_path": "{env:JOBS_DB:-~/.config/design-pattern-mcp/jobs.db}" }
}
```

### Generator LLM (LlamaIndex LiteLLM)

The generator LLM is accessed through the **LlamaIndex LiteLLM integration**. All provider settings follow **LiteLLM's model syntax**: `<provider>/<model>`. The dev stack and benchmark harness default to DeepSeek V4.1 Flash via the OpenCode Go gateway (OpenAI-compatible chat completions; the `openai/` prefix routes LiteLLM's OpenAI handler at the custom `api_base`):

| Config / env | Dev-stack default |
|---|---|
| `GENERATOR_PROVIDER` | `opencode-go` |
| `GENERATOR_MODEL` | `openai/deepseek-v4.1-flash` |
| `GENERATOR_BASE_URL` | `https://opencode.ai/zen/go/v1` |
| `GENERATOR_API_KEY` | falls back to `OPENCODE_API_KEY` (host env or `.env`) |
| `GENERATOR_SESSION_ID` | `design-pattern-mcp` (sent as `x-opencode-session`; the gateway rejects calls without it) |

Provider list and syntax: [LiteLLM Providers documentation](https://docs.litellm.ai/docs/providers). `temperature`, `top_p`, `top_k`, `timeout_seconds`, and the circuit-breaker knobs map to the corresponding LiteLLM/provider parameters.

### Dense embedding cache (restart-durable retrieval)

**On by default.** The shipped configuration resolves to `dense_cache.mode=auto` with
`write=true` (Pydantic defaults *and* `config/config.json`; both compose stacks set the
same values explicitly), and the serving path always passes the cache — the container
stacks need no cache configuration at all, and a host run needs exactly one export
(`DENSE_CACHE_PATH`, see [Run from Source](#run-from-source-uv)). It is switched off
only deliberately: `DENSE_CACHE_MODE=off` (compose stack or host run), `mode=off` in a
config file, the
`--offline`/`--health` paths (deterministic embedder, no cache), and the benchmark
compose override (cold-start measurement).
`tests/unit/test_config.py::test_dense_cache_defaults` and
`::test_shipped_config_validates` pin the defaults.

The dense retrieval leg embeds one `document_text` per catalog record (486) at startup
and indexes the 453 records that can be recommended. The 486 vectors are snapshotted to disk next to a
manifest and reloaded on the next start, so a restart costs **one probe embedding**
instead of a full corpus pass (~5 min via the GPU embed sidecar vs ~19 min via the CPU sidecar — full-catalog cache build only).

- **Path**: `DENSE_CACHE_PATH` (`/app/data/dense-cache` in the image).
  Contents: `manifest.json` (the commit marker) + `vectors.npy`. A directory without a
  usable manifest is an ordinary miss; `mode=require` turns a miss into a startup
  error (`ERR_008`), `mode=off` skips the cache read entirely.
- **Written** immediately after a cold embed (`DENSE_CACHE_WRITE=true`),
  so the snapshot is on disk before any later startup step can fail. The vectors file is
  written before the manifest, so a crash mid-write leaves a directory the next start
  treats as a miss.
- **Containers persist it in a named volume**
  (`design-pattern-mcp-dev-dense-cache` / `design-pattern-mcp-systemd-dense-cache`) —
  the snapshot then survives container recreation, `docker compose down` and image
  upgrades. A **fresh** volume is seeded from the image's baked snapshot; an **existing**
  one keeps its own, so after a catalogue- or model-changing rebuild delete it
  (`docker volume rm <name>`) before `up -d`, otherwise the guards force one re-embed
  (~19 min via CPU, ~5 min via GPU — full-catalog cache build only) and rewrite the volume. A genuinely cold cache needs a cache-less image
  (`make docker-build-nocache`) or `mode=off` — `DENSE_CACHE_MODE=off` covers both the
  compose stacks and host runs.
- **Rebuilt automatically** when the embedding function changes (model string, text
  instruction, declared `model_repo`/`onnx_variant`), when the catalog changes (record
  count, name order or any `document_text` — `corpus_sha256`), when `vectors.npy` is
  absent/shape-invalid/off-norm, or when a probe vector shows a *different model behind
  an unchanged configuration* (a redeployed TEI sidecar; cosine below
  `dense_cache.probe_min_cosine`). Each such change costs exactly one re-embed: the
  rebuilt snapshot is written back with the new identity, so the next restart hits again
  (a cache baked by an older release, e.g. without `EMBED_MODEL_REPO`, misses once for
  the same reason). Every decision is logged with the directory it used (JSON logger
  fields in the compose stacks): `Dense cache hit` (`path`, `records`, `mode`),
  `Dense cache miss` (`reason`, `path`), `Dense cache written` (`path`, `records`,
  `dimension`), `Dense cache disabled` (`mode`, `path`), `Dense cache write failed`
  (`path`, `reason`) — plus the retriever's summary `Dense vectors resolved`
  (`source` = `cache-hit` / `embedded` / `disabled`, `documents`).
- **Best-effort writes**: a read-only or full cache directory logs `Dense cache write
  failed` and the run keeps the vectors it just embedded — the cache never fails a start.
- **Single writer**: no locking. Run one server process per cache directory (dev and
  systemd stacks use separate volumes; the benchmark harness pins its own disposable
  `data/dense-cache` and refuses a cold cache unless `mode=off`).
- **Host runs** (`uv run python -m src.main`) must point `DENSE_CACHE_PATH`
  at a writable directory — the shipped default `/app/data/dense-cache` only exists in
  the image. Either `export DENSE_CACHE_PATH=$PWD/data/dense-cache` so a
  `make embed-cache` snapshot is reused, or point it at
  `~/.config/design-pattern-mcp/dense-cache` and let the first start write it.

### Decision models (linear style head, the Ch2 seam)

`design-pattern-style-head` serves the Ch2 architecture-style substitution over the
TypeSafe-compatible `POST /v1/systemone`: one unsharded 36-criterion `choice` question over
a TF-IDF(1-2gram) + CalibratedClassifierCV(LinearSVC) head — ~450 MB, **no GPU
and no network at run time**, ~8 ms per decision. It exists because the task turned out to be a
lexical read — measured on the same 138-row family-disjoint holdout as both removed neural
providers, it scores **0.8333** top-1 where they scored 0.5072 / 0.4565, and it is the only
arm that yields a qualifying confidence floor. A neural decision-model lane (a 4B gateway sidecar behind the rerank, weights, category and reasoning-gate seams) was measured over 2026-11 and removed 2026-11-26: it bought no selection quality at any measured scale and cost roughly two minutes per call on CPU; `docs/linear-style-head.md` §1 keeps the numbers.

```bash
make docker-build-style-head            # CPU, ~20 s; the training RUN *is* the accuracy gate
make docker-up                          # base stack, style head included (GPU pair; -cpu pair via make docker-up-cpu)
make style-head-calibrate               # floor + repeat/order probes -> models/style-head-calibration.json
make benchmark-style-ab                 # style on against style off (needs the sidecar and a GPU)
```

The seam, endpoint, model name and floor all follow from the provider (always `linear`).
The head itself needs no GPU (CPU, in the base compose file), but `make docker-up` reserves the GPU for the TEI sidecars (`docker-up-cpu` runs the `-cpu` pair instead).
The seam ships on
(`DECISIONS_STYLE_ENABLED=true`): set it to `false` to stand it down to the LLM style.

Measurement, the recipe correction it forced, and the operating procedure:
[docs/linear-style-head.md](docs/linear-style-head.md).

### Key environment variables

A config file copied from an earlier release may still carry the removed lane's keys (`reranker` provider fields, `decisions.weights`, `decisions.category`, `decisions.reasoning_gate`); `ServerConfig` rejects unknown keys, so delete those blocks before upgrading.

| Variable | Default | Description |
|---|---|---|
| `GENERATOR_API_KEY` | *(required)* | Generator API key (dev stack falls back to `OPENCODE_API_KEY`) |
| `GENERATOR_PROVIDER` | `openai` | LiteLLM provider prefix (`opencode-go`, `minimax`, `openai`, `anthropic`, `openrouter`, …) |
| `GENERATOR_MODEL` | `gpt-4o-mini` | Model name. Always set it: [OpenAI shuts `gpt-4o-mini` down on 14 January 2027](https://developers.openai.com/api/docs/deprecations). The Docker stacks set `openai/deepseek-v4.1-flash` (all committed benchmark arms were measured on MiniMax-M2.7) |
| `GENERATOR_BASE_URL` | `https://api.openai.com/v1` | API base URL (LiteLLM `api_base`) |
| `GENERATOR_SESSION_ID` | *(empty)* | Session id sent as `x-opencode-session` (required by the OpenCode Go gateway) |
| `GENERATOR_TEMPERATURE` | `0.1` | Sampling temperature |
| `GENERATOR_TIMEOUT_SECONDS` | `120.0` | Bounds ONE HTTP request to the model |
| `GENERATOR_GENERATION_BATCH_SIZE` | `5` | Patterns per GENERATE batch |
| `GENERATION_MAX_CONCURRENCY` | `2` | GENERATE batches in flight at once |
| `GENERATOR_CIRCUIT_BREAKER_FAILURE_THRESHOLD` | `3` | Consecutive qualifying provider failures (timeout, connection, 408/429/5xx, empty response) opening the circuit; auth/configuration 4xx never count |
| `GENERATOR_CIRCUIT_BREAKER_COOLDOWN_SECONDS` | `60.0` | Open-state window before one half-open probe |
| `EMBEDDER_BASE_URL` | `http://design-pattern-tei-embed:8080` | TEI embedder endpoint |
| `EMBEDDER_BATCH_SIZE` | `16` | Embedding batch size |
| `DENSE_CACHE_PATH` | `/app/data/dense-cache` (image) | Dense-leg snapshot directory (`manifest.json` + `vectors.npy`): reloaded on restart with zero corpus embed calls, rebuilt on any embedder/corpus/probe change. Host runs override it with a writable path |
| `DENSE_CACHE_MODE` | `auto` | `auto` (a miss re-embeds), `require` (a miss raises `ERR_008` at startup), `off` (the cache is never read or written) |
| `DENSE_CACHE_WRITE` | `true` | Persist a re-embedded corpus (best-effort — a failed write logs `Dense cache write failed` and the run keeps its vectors) |
| `RETRIEVAL_DENSE_WEIGHT` | `0.7` | Dense-leg fusion weight (must sum with `..._BM25_WEIGHT` to 1.0 ± 1e-3 — config-validated; a leg below 0.05 logs a warning) |
| `RETRIEVAL_BM25_WEIGHT` | `0.3` | BM25-leg fusion weight |
| `RETRIEVAL_MAX_CONCURRENT_PARTS` | `1` | Per-part rerank concurrency. Cap-2 saturates the TEI rerank sidecar's 16,384-token buffer (HTTP 429) — leave at 1 unless you measured your sidecar |
| `RERANK_TEXT` | `full` | Rerank input text: `full` (rankings as documented) or `capsule` (3.6–4.3× faster, diverging rankings — opt-in) |
| `RERANK_TOP_N` | `10` | Rerank top N |
| `RERANKER_PROVIDER` | `tei` | Rerank scorer: `tei` (the cross-encoder sidecar) and the only legal value |
| `DECISIONS_STYLE_ENABLED` | `true` | Ch2 seam: the linear head replaces the LLM-sampled style when its answer clears the floor |
| `DECISIONS_STYLE_PROVIDER` | `linear` | Ch2 wire: pinned to `linear` (CPU linear head, `/v1/systemone` on the `/v1` root). Provider, endpoint and model must move together — the config refuses a half-switched pair |
| `DECISIONS_STYLE_BASE_URL` | sidecar service names | Per-seam endpoint (any provider speaking the same wire) |
| `DECISIONS_STYLE_MODEL` | `style-linear` | Served model identity, recorded in the startup log |
| `DECISIONS_STYLE_CONFIDENCE_FLOOR` | `0.6` | Ch2 act threshold: the A/B-winning operating point (65 % act @ 1.000 on the holdout) |
| `DECISIONS_STYLE_API_KEY_ENV` | unset | Name of the env var holding a bearer key; unset = no `Authorization` header (local sidecars) |
| `DECISIONS_STYLE_TIMEOUT_SECONDS` | `10` | Per-call bound; expiry degrades to the non-model path |
| `REASONING_ENABLED` | `true` | Master switch for the pre-LLM reasoning layer |
| `REASONING_{ANALYZE,WEIGHTS,GENERATE,EVALUATE}_ENABLED` | `true` | Per-phase reasoning switches; a disabled phase contributes an empty reasoning context (no generator call, no subprocess, no cache entry), while an *outage* in an enabled phase degrades silently to the in-prompt scaffold |
| `REASONING_{...}_THOUGHTS` | `2` / phase | Reasoning steps before each phase's main call |
| `REASONING_STEP_TIMEOUT_SECONDS` | `20` | Per-thought tool-call timeout |
| `REASONING_MAX_TOTAL_STEPS` | `8` | Hard cap on reasoning steps per phase |
| `REASONING_MAX_INJECTED_CHARS` | uncapped | Cap on the rendered reasoning trace injected into downstream prompts; overflow is cut and marked `(reasoning trace truncated at N chars)` (measured latency lever) |
| `REASONING_FAIL_FAST` | `false` | Fail server startup when a reasoning tool is unreachable (default: degrade, log ERROR) |
| `REASONING_QUIET_STDERR` | `true` | Silence reasoning-subprocess stderr; set `false` to debug spawn failures |
| `VALIDATION_MAX_RETRIES` | `1` | Structured-output repair budget (model-output failures only — provider errors are re-raised, never repair-prompted) |
| `VALIDATION_TRUNCATION_RERUN` | `repair` | Truncation handling: `repair` (default), `boost` (truncation-first: one rerun with the boost cap, no repair into the same ceiling), `off` |
| `VALIDATION_TRUNCATION_BOOST_TOKENS` | `65536` | `max_completion_tokens` of the boost rerun (MiniMax M2.x recommended cap) |
| `PROMPT_STABLE_PREFIX` | `false` | Reorder each operation's user prompt so the static response-contract block leads and per-run payload trails (MiniMax passive prompt-cache optimization; content-identical either way) |
| `LOOP_MAX_TRIES` | `2` | Design-loop GENERATE→EVALUATE attempts |
| `LOOP_MIN_QUALITY_SCORE` | `50.0` | Early-stop score threshold |
| `TASKS_DEADLINE_SECONDS` | `1800.0` | Whole-run budget for one tool call / job; on expiry the run ends with `ERR_014` (the pipeline's internal llama-index Workflow timeout is 0.9× this) |
| `TASKS_HEARTBEAT_INTERVAL_SECONDS` | `30` | Progress-notification interval (keep below the client's idle timeout) |
| `JOBS_DB` | `~/.config/design-pattern-mcp/jobs.db` | SQLite path for the async job trio |
| `PATTERN_DIRECTORY` | `pattern/` | Pattern files directory |
| `LOGGING_LEVEL` | `INFO` | `DEBUG` captures every reasoning thought + per-step tool response |
| `TRANSPORT` | `stdio` | `stdio` or `streamable-http` |
| `PORT` | `8050` | HTTP bind port (container `8050`; dev host `8822`, systemd host `8812`) |
| `CONFIG_PATH` | `config/config.json` | Config file path |

### CLI flags

| Flag | Description |
|---|---|
| `--config-path` | Path to the config file (default: `config/config.json`) |
| `--transport {stdio,streamable-http}` | Override transport mode |
| `--host` | Override HTTP bind host (default: `0.0.0.0`) |
| `--port` | Override HTTP port (default: `8050`) |
| `--health` | Run the offline readiness check (config + catalog + index) and exit |
| `--offline` | Serve with the deterministic offline embedder/reranker (no network; lexical-only retrieval) |

---

## Structured Reasoning

Before each prompted LLM phase call (analyze / weights / generate / evaluate), the server runs a bounded **ThoughtGenerator loop**: each step is authored with the generator LLM (one completion per step) and submitted to the [shannonthinking](https://github.com/olaservo/shannon-thinking) and/or [code-reasoning](https://github.com/mettamatt/code-reasoning) MCP servers — structured thinking scratchpads that validate, number, and record each step. The resulting trace is injected into the phase prompt as a `<reasoning_context>` block. Contract: **each thought = 1 LLM completion + 1 MCP tool call**, capped by `REASONING_MAX_TOTAL_STEPS` (default 8). The tools list per phase defaults to both scratchpads; startup health-checks exactly the tools the enabled phases use.

Key properties:

- **Embedded in Docker** — the image bakes both npm packages into the image; the runtime invokes them directly via `node` (no network, no npx).
- **Auto-fallback to npx** outside Docker — missing embedded entry points fall back to `npx -y <pkg>` (first call downloads).
- **Silent per-call degradation** — any spawn/timeout/tool failure in an *enabled* phase logs a WARNING and the phase proceeds with a degraded in-prompt thinking scaffold; a reasoning outage never fails a tool call. A phase disabled via `REASONING_<PHASE>_ENABLED=false` instead contributes an empty reasoning context — no generator call, no subprocess, no cache entry.
- **Loud startup, soft failure** — the lifespan health-check reports reasoning health; set `REASONING_FAIL_FAST=true` to make a broken tool fail startup instead.
- **Trace caching** — analyze and generate traces are computed once per design request and reused across design-loop attempts; weights and evaluate traces are per-run.
- **`REASONING_MAX_INJECTED_CHARS`** — the rendered trace injected downstream can be capped (default uncapped) to cut input tokens on every downstream call.

Latency note: a full run issues 8 reasoning tool calls (2 per phase) as serial subprocesses; reasoning is a material share of end-to-end latency. Measured on the Stage-0 benchmark (MiniMax-M2.7 generator, 18 scenarios, `NO_WARMUP=1`): shipping config (all phases on) p50 **288.4 s** / p95 439.6 s; with `REASONING_WEIGHTS_ENABLED=false REASONING_EVALUATE_ENABLED=false` p50 **253.0 s** / p95 413.9 s — both arms passed the quality gate (overall hit ≥ baseline Wilson low). The per-phase toggles are the documented way to opt in.

---

## Long-running tools & timeouts

`select_design_patterns` runs a multi-stage pipeline that **takes minutes per call**. This is inherent to the workload: the generator LLM processes the fused retrieval candidates, per-part quality weights, and the full output of every previous stage, and produces a large, strictly structured JSON document one token at a time. The design loop repeats generate → evaluate up to `LOOP_MAX_TRIES` times. If the caller only needs the pattern decisions (the agent writes the code itself), `analyze_design` runs §1–§8 alone and skips the generate → evaluate loop.

### Four bounds govern a run — do not confuse them

| Bound | Default | Scope |
|---|---|---|
| `GENERATOR_TIMEOUT_SECONDS` | 120 s | ONE HTTP request to the model |
| `VALIDATION_MAX_RETRIES` | 1 | Repair re-issues exactly one call, and only for model-output failures |
| `LOOP_MAX_TRIES` | 2 | GENERATE→EVALUATE design-loop attempts |
| `TASKS_DEADLINE_SECONDS` | 1800 s | The whole run; expiry cancels in-flight work and ends with `ERR_014` |

### The heartbeat defence (applied by default)

Every long-running tool emits `progress` notifications from a parallel coroutine every 30 seconds (`TASKS_HEARTBEAT_INTERVAL_SECONDS`). Clients whose idle timers reset on any received data stay alive for the full pipeline duration.

> **TS-SDK clients (Claude Desktop, Cursor) do not reset their timeout on progress notifications.**

### The async job trio (for timeout-constrained clients)

```
submit_design_job(description, language?, ...)  → job_id
get_design_status(job_id)                       → {status, result | error}
cancel_design(job_id)                           → best-effort, next stage boundary
```

`submit_design_job` returns a `job_id` in milliseconds; the pipeline runs in a background task and the store is SQLite (`JOBS_DB`). Poll every 10–30 seconds. **This is the fix that works for TS-SDK clients.**

### Bypassing client timeouts with a direct HTTP client

`examples/design_pattern_client.py` is a direct Python HTTP client with **no client-side idle timeout** — one blocking request, full response regardless of duration:

```bash
make docker-up-cpu      # or docker-up-gpu
make client-analyze     # analyze_design only
make client-design      # select_design_patterns, the long synchronous call
```

Both targets drive the same direct client (`--tool analyze|design`). `make client-design` demonstrates that the server **correctly completes** long requests — the timeout issue is purely a client-side problem. Host applications that wrap MCP (Claude Desktop, Cursor, …) impose their own timeouts; use the async job trio there.

---

## Benchmarks & Verification

This repo treats selection quality and pipeline latency as measured properties, not claims.

**Benchmark harness** (`tests/benchmark/`, `make benchmark-*`): an 18-scenario corpus with holdout split; `make benchmark-live NO_WARMUP=1 OUT=benchmarks/<arm> RUN_ID=<id>` runs the full pipeline in-process with per-stage attribution (reasoning.*, llm.*, rerank, embed — calls, latency, chars/s, repair counters). `make benchmark-analyze` runs the same seams and stops after ANALYZE (selection hit/recall/score, no generation); `make benchmark-compare` accepts an analyze/live pair and reports the hit-rate Newcombe interval, the selection metric deltas and the hit flips, with the p95 latency rule marked inapplicable because the e2e delta is the skipped generation work. `make benchmark-selfcheck` hand-verifies every metric formula. `make benchmark-compare A=<baseline> B=<candidate>` applies the preregistered rule — *candidate wins iff holdout p95 e2e improves ≥ 15 % AND candidate overall acceptable-primary hit rate ≥ the baseline's overall Wilson lower bound* — and **exits 1 on candidate-loss**. The e2e mode measures the deployed compose stack and is not comparable with the in-process mode.

**Reference arms** (committed under `benchmarks/`, all MiniMax-M2.7, 18 scenarios):

| Arm | Configuration | e2e p50 | e2e p95 |
|---|---|---|---|
| `base-fresh` | shipped defaults (reasoning all phases on) | 288.4 s | 439.6 s |
| `cfg-reasoning` | + weights/evaluate reasoning off (opt-in env) | 253.0 s | 413.9 s |
| `code-levers` | + L5 truncation-boost, L6 trace cap, L7 stable-prefix (all default-off, env-driven) | 223.6 s | 379.2 s |
| `analyze-20261025` | analyze-only arm (no generate/evaluate), same config/env as `live-20261025` | 161.5 s | 378.1 s |
| `live-20261025` | full pipeline, `NO_WARMUP=1`, shipped defaults | 273.0 s | 474.6 s |

The analyze-vs-live pair (2026-10-25, baseline `live-20261025`, candidate `analyze-20261025`)
measured **12/18 vs 12/18** overall acceptable-primary hits (Newcombe Δ +0.000 [−0.286, +0.286]);
holdout 4/6 vs 5/6 (Δ −0.167 [−0.558, +0.295]), recall@5 0.378 vs 0.367. Two scenarios flip in
each direction (4 total), so the equal totals are different scenarios; the intervals cover zero on
every split. No default was changed on this evidence.

The code levers are shipped as opt-in env configuration, not defaults: the cumulative win claim passed the preregistered gate against `base-fresh` (holdout p95 410.9 → 297.5 s = 27.6 % ≥ 15 %, overall 13/18 ≥ floor), but the attribution comparison against `cfg-reasoning` recorded a candidate-loss (+12.5 % < 15 %), so defaults stay behavior-neutral. To opt in:

```bash
export VALIDATION_TRUNCATION_RERUN=boost
export REASONING_MAX_INJECTED_CHARS=4000
export PROMPT_STABLE_PREFIX=true
```

**Verification layers** (the repo's differentiator):

| Layer | What | Where |
|---|---|---|
| L1 | Unit tests (418 collected, 362 test functions) | `tests/unit/` |
| L2 | Hypothesis property oracles (15 in `test_config_properties.py`; 115 verification tests collected total) | `tests/verification/` |
| L3 | Spec gardens (FG-* mutants) | `verify/`, `make verify-fizz-garden` |
| L4 | Exhaustive FizzBee models (8 specs: jobs runner/protocol, pipeline control, design loop, reasoning retry, TEI fallback, retrieval fusion, dense cache) | `verify/fizz/`, `make verify-fizz` |
| — | Mutation ratchet (`mutmut` baseline; new survivors fail `make test-mutations`, advisory in nightly CI) | `verify/mutmut-baseline.json`, `make test-mutations` |
| — | Ledger (gating) + cross-consistency (advisory NL-doc triage) | `make verify-ledger`, `make verify-cross-consistency` |

Every `.fizz` assertion must kill at least one spec-garden mutant or carry a `# spec-explains:` justification; a change to a decision module updates the matching `.fizz` model in the same PR. The normative pipeline spec is [docs/implementation-guide.md](docs/implementation-guide.md) (§-numbered, mirrored in German as `docs/selektions-process-de.md`); the wire contract of the tool result is `docs/result-schema.json`, the catalog record contract is `docs/pattern-schema.json`.

---

## Troubleshooting

### Server starts but tools are not visible

1. Check the agent's MCP connection: Claude Code `/mcp`, OpenCode `opencode mcp list`, Codex `codex mcp list`
2. Verify the server process started and the catalog loaded: `uv run design-pattern-mcp --health` prints `OK` plus a JSON readiness report (records, language files, aliases)
3. Confirm the TEI embedder is healthy: `docker compose -f docker/docker-compose.yml ps` (healthchecks with 120 s embed-model start period)

### "pull access denied for design-pattern-tei-..."

Compose is looking for images you haven't built. Create `docker/.env` from `docker/.env.example` to use the published ones ([Quickstart](#run-the-full-server-recommendations-and-designs)), or [build them yourself](#build-the-images-yourself).

### "Connection refused" or startup failure

Index warm-up refuses server start when the embedder is unreachable (fail-fast rather than breaking your first request):

```bash
docker compose -f docker/docker-compose.yml logs design-pattern-tei-embed
```

Local non-Docker runs must point `EMBEDDER_BASE_URL` / `RERANKER_BASE_URL` at reachable endpoints — or start with `--offline`.

### LLM provider errors (401 / 410 / 502)

- 410 or `ModelDeprecated`: the provider retired the model. Set a current one as `GENERATOR_MODEL` in `docker/.env` and run the start command again
- Confirm `GENERATOR_API_KEY` (or `OPENCODE_API_KEY` on the dev stack) is set and not expired
- Verify `GENERATOR_BASE_URL` matches your provider's endpoint
- After 3 consecutive transport failures the circuit opens for 60 s (`..._CIRCUIT_BREAKER_*` knobs); auth/configuration 4xx never count toward it

### `ERR_012` / `ERR_014`

- `ERR_012` = cancelled (via `cancel_design` or a client disconnect at the next stage boundary)
- `ERR_014` = whole-run deadline exceeded (`TASKS_DEADLINE_SECONDS`); raise it explicitly for legitimately longer runs — the in-flight provider coroutine is cancelled, partial results are discarded

### Reranker 429s

One full-text rerank request already saturates the TEI sidecar's 16,384-token inference buffer (`MAX_BATCH_TOKENS=8192` interacts with request packing; measured 2026-09-25): a cap-2 `retrieve_many` leg fails outright with HTTP 429 "Model is overloaded". Keep `RETRIEVAL_MAX_CONCURRENT_PARTS=1` (shipped default); the server-side invariant also keeps `dense_top_k + bm25_top_k` ≤ the sidecar's `MAX_CLIENT_BATCH_SIZE` (48).

### Pattern JSON files not loading

- Records are joined from 14 files per pattern (`pattern/<name>.generic.json` + 13 `<language>.json`); the generic file is required
- Validate the catalog with `./scripts/verify-patterns.sh` (both schemas plus the ajv-inexpressible variant checks; map agreement/orphans are enforced by the startup gate)
- Startup fails on enum drift from the schema (`assert_enums_in_sync`) — that is intentional; fix the data, not the guard

---

## Building & Development

**Common make targets:**

| Target | Description |
|---|---|
| `make install` | Sync dependencies into `.venv` |
| `make install-mcps` | Install the reasoning MCP servers globally (local dev; Docker embeds them) |
| `make check-lint` | ruff |
| `make check-static-typing` | mypy `--strict` on `src/` (60 files) |
| `make check-deadcode` / `make check-depcheck` | vulture / deptry |
| `make check-all` | All four check gates |
| `make test-unit` | Unit tests (`tests/unit/`) |
| `make test-oracles` | Executable oracles: L1 canary, L2 property oracles, spec-garden replay (`test_fizz_garden`); `test_fizz_traces`/`test_fizz_conformance` planned, not landed |
| `make test-mutations` | mutmut ratchet against `verify/mutmut-baseline.json` |
| `make verify-fizz` | Exhaustive FizzBee model checks (L4) |
| `make verify-ledger` / `make verify-cross-consistency` | Ledger + NL-doc consistency gates |
| `make benchmark-live` / `make benchmark-analyze` / `make benchmark-compare` / `make benchmark-selfcheck` | Benchmark harness (see above) |
| `make embed-cache` | Force-regenerate `data/dense-cache/` |
| `make docker-build-all` | Build every image: server, TEI pair, style head (dense cache baked in) |
| `make docker-up-gpu` (alias `docker-up`) / `make docker-up-cpu` / `make docker-down` | Start the dev stack with or without a GPU / stop it |
| `make client-analyze` / `make client-design` / `make client-async` | Demo clients against `http://localhost:8822/mcp` |
| `make docker-publish` | Push the server image to Docker Hub + GHCR (+ git tag) |

**Development workflow:**

```bash
make install               # first-time setup
uv run pre-commit install  # First-time setup: commit hook
make check-all             # before pushing
make test-unit             # behavioral oracle
uv run mypy --strict       # src/ is strict; must exit 0
make docker-build-all && make docker-up   # after image-affecting changes (without image lines in docker/.env)
```

Ground rules (from `AGENTS.md`): `src/` is mypy-strict; schema changes change `docs/implementation-guide.md` + the schema + the code in the same commit; pipeline control-flow changes update the matching FizzBee model in the same PR.

---

## Publishing

This repo publishes the MCP server and the style head. The search models are shared by all four pattern servers and published from [pattern-tei-infra](https://github.com/olk/pattern-tei-infra) under the same version tag:

| Image | Docker Hub | GHCR | Published from |
|---|---|---|---|
| MCP server | `olkowa/design-pattern-mcp` | `ghcr.io/olk/design-pattern-mcp` | this repo |
| Style head | `olkowa/design-pattern-style-head` | `ghcr.io/olk/design-pattern-style-head` | this repo |
| TEI embedder | `olkowa/pattern-tei-embed-gpu`, `olkowa/pattern-tei-embed-cpu` | `ghcr.io/olk/pattern-tei-embed-*` | pattern-tei-infra |
| TEI reranker | `olkowa/pattern-tei-rerank-gpu`, `olkowa/pattern-tei-rerank-cpu` | `ghcr.io/olk/pattern-tei-rerank-*` | pattern-tei-infra |

Every image is tagged with `$(DOCKER_TAG)` (the version from `pyproject.toml`) and `latest`.

### Prerequisites

**Docker Hub** — already authenticated locally (`docker login`).

**GitHub Container Registry** — requires a [classic PAT](https://github.com/settings/tokens/new?scopes=write:packages) with `write:packages` scope. 2FA is not an issue — PATs bypass it. After login the token is discarded; the credential persists in `~/.docker/config.json` until you log out.

### Publish (one-time setup + per-session)

```bash
# 1. Login to GHCR (interactive — paste token at the password prompt)
docker login ghcr.io -u olk

# 2. Build, tag and push the MCP image and the style head, and create the git tag
make docker-publish-all

# 3. Logout from GHCR immediately after publishing
#    (removes the ghcr.io credential from ~/.docker/config.json)
docker logout ghcr.io
```

On subsequent publishes repeat steps 1–3. If your PAT has expired, generate a new one at the link above. `make docker-publish` pushes only the MCP server image (plus the `v$(DOCKER_TAG)` git tag and the MCP Registry entry via `mcp-publisher`); `make docker-publish-style-head` pushes only the style head.

### Docker Hub pages

Docker Hub doesn't read this repository, so update both pages by hand after a release. Paste the file into **Repository overview**, and set the description and the categories *Developer tools* and *Machine learning & AI*:

| Image | File | Description |
|---|---|---|
| `olkowa/design-pattern-mcp` | [docs/dockerhub.md](docs/dockerhub.md) | `MCP server with 486 design patterns in 13 languages for Claude Code, Codex and other coding agents` |
| `olkowa/design-pattern-style-head` | [docs/dockerhub-style-head.md](docs/dockerhub-style-head.md) | `Small CPU text classifier that picks the architecture style for the design-pattern-mcp server` |

### First push — set packages public (GHCR only)

GHCR packages default to **private**. After the first `make docker-publish-all`, flip every package to public:

| Package | Settings URL |
|---|---|
| MCP server | `https://github.com/users/olk/packages/container/design-pattern-mcp/settings` |
| Style head | `https://github.com/users/olk/packages/container/design-pattern-style-head/settings` |

Set each to **Public** and save.

### Partial failure recovery

If the push fails mid-way (e.g., GHCR auth was not configured), Docker Hub layers are already uploaded. After fixing auth, re-running `make docker-publish-all` is safe — each registry reports a cache hit for already-uploaded layers and completes the remaining push. For a targeted retry, push the style head with `make docker-publish-style-head`.

---

## systemd Service (Linux)

The server can run as a systemd service on any systemd-based Linux host. It starts the Docker Compose stack automatically at boot. Full agent-runbook install: [INSTALL.md](INSTALL.md#path-b--systemd-stack-persistent-sudo-required) (Path B). `systemd/` contains:

| File | Purpose |
|---|---|
| `systemd/design-pattern-mcp.service` | The systemd unit |
| `systemd/docker-compose.yml` | Production compose variant (no `build:`, absolute paths, container port 8050) |
| `systemd/docker-compose.cpu.yml` | CPU lane overlay for GPU-less TEI hosts |
| `systemd/README.md` | How the stack works, day-2 operations |

The production compose is the deployment variant of the dev file: pre-built images only, absolute paths, deployable to `/etc/design-pattern-mcp/`. The TEI sidecars live in the shared [pattern-tei-infra](https://github.com/olk/pattern-tei-infra) stack; this stack joins its Docker network and reaches them by DNS name. INSTALL.md Path B installs both, in the right order.

Day-to-day: `systemctl start|stop|restart design-pattern-mcp`, logs via `journalctl -u design-pattern-mcp -f`. Full details in `systemd/README.md`.

---

## License

MIT License. Copyright (c) 2026 Oliver Kowalke. See the license headers in the source files.
