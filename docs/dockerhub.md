# Design Pattern MCP Server

A catalog of 486 design patterns for your coding agent, from circuit breaker and builder to process manager and strategy. It works with Claude Code, Codex, OpenCode, VS Code and other MCP clients.

Your agent can:

- **Look up a pattern:** what it gives you, what it costs, and when to avoid it. This needs no API key.
- **Get a recommendation:** the server splits your task into single decisions and names a pattern for each, with alternatives and reasons.
- **Get a complete design:** participants, steps, a test strategy, risks, and code sketches in your language: C, C++, C#, Go, Java, JavaScript, Kotlin, Python, Ruby, Rust, Scala, Swift or TypeScript.

## What an answer looks like

Ask your agent:

> Look up the circuit-breaker pattern in design-patterns. What does it cost me, and when should I avoid it?

The catalog entry says, among other things:

**What it costs**

- Threshold tuning is the pattern's real cost: too sensitive and the circuit flaps, rejecting healthy traffic; too lax and it never trips.
- The breaker bounds willingness, not duration: a call it admits can still hang for the dependency's own timeout, so without an accompanying timeout (and usually a bulkhead) threads and connections still pile up.

**When to avoid it**

- The dependency is in-process or local (in-memory structures, local computation): a breaker only adds bookkeeping and can trip on application errors.
- Failures are genuinely transient and a bounded retry with backoff plus a timeout recovers them; add the breaker when the retry budget is repeatedly exhausted, not by default.

## Start it

You need Docker with Compose 2.20 or newer on 64-bit x86 Linux, and about 5 GB of free disk space.

```bash
git clone https://github.com/olk/design-pattern-mcp.git && cd design-pattern-mcp
cp docker/.env.example docker/.env     # put your LLM provider's API key into docker/.env
make docker-up-cpu                     # downloads 2.3 GB
```

The clone is only for the Compose files; the images come ready-made from Docker Hub. The first start takes a minute or two after the download. Then the server answers at `http://localhost:8822/mcp`. Stop it with `make docker-down`.

**With an NVIDIA GPU,** run `make docker-up-gpu` instead. It downloads 6.4 GB and needs 18 GB of free disk space, a GTX 10 series card or newer, the NVIDIA Container Toolkit 1.18 or newer, and Docker 28.3 or newer. `nvidia-ctk cdi list` must show `nvidia.com/gpu=all`.

**Without a GPU,** lookups are just as fast, but recommendations and designs take longer. The search needs about half a minute for each decision in your task on 16 CPU cores, and about a minute on 4 cores. We measured that on a server processor from 2016. A task usually has 1 to 5 decisions. The containers use about 6 GB of memory together.

**Or let your coding agent install it.** Give it this:

```text
Install design-pattern-mcp by following Path A of
https://raw.githubusercontent.com/olk/design-pattern-mcp/main/INSTALL.md
The API key is in the environment variable OPENCODE_API_KEY.
```

**Only want lookups?** Then you need neither Docker nor an API key. The README shows [how to start the server without them](https://github.com/olk/design-pattern-mcp#look-up-patterns-no-docker-no-api-key).

## Connect your agent

```bash
# Claude Code
claude mcp add --scope user --transport http design-patterns http://localhost:8822/mcp

# Codex
codex mcp add design-patterns --url http://localhost:8822/mcp

# OpenCode
opencode mcp add design-patterns --global --url http://localhost:8822/mcp
```

For VS Code, save this as `.mcp.json` in your project folder:

```json
{
  "mcpServers": {
    "design-patterns": {
      "type": "http",
      "url": "http://localhost:8822/mcp",
      "tools": ["*"]
    }
  }
}
```

Codex stops a call after 60 seconds, which is too short for a complete design. Raise the limit in `~/.codex/config.toml`:

```toml
[mcp_servers.design-patterns]
url = "http://localhost:8822/mcp"
tool_timeout_sec = 1800
```

## Tools

| Tool | What you get | Takes, with a GPU |
|---|---|---|
| `list_design_patterns` | The patterns, all of them or by category and language | under a second |
| `get_design_pattern` | One pattern in full | under a second |
| `analyze_design` | A pattern for each decision in your task, with alternatives and reasons | 1 to 2 minutes |
| `select_design_patterns` | A complete design with a review | 2 to 10 minutes |
| `generate_design` | A design from patterns you choose, or from the result of `analyze_design` | about a minute |
| `evaluate_design` | A review of an existing design | about half a minute |
| `submit_design_job`, `get_design_status`, `cancel_design` | The complete design as a background job | 2 to 10 minutes |

The first two need no LLM. The background job is for clients that stop long calls, such as Cursor and Claude Desktop.

## Choose the LLM

Lookups work without an LLM. Recommendations and designs need one. The settings file is prepared for DeepSeek V4.1 Flash on [OpenCode Go](https://opencode.ai/docs/console/go), a paid plan. It serves DeepSeek only to workspaces that allow the region "Global". You can switch that on in the OpenCode console under Settings > Privacy.

To use another provider, replace `OPENCODE_API_KEY` and `GENERATOR_MODEL` in `docker/.env` with these four lines:

```ini
GENERATOR_PROVIDER=openai
GENERATOR_MODEL=openai/MODEL-NAME
GENERATOR_BASE_URL=https://api.openai.com/v1
GENERATOR_API_KEY=sk-...
```

Any provider [LiteLLM](https://docs.litellm.ai/docs/providers) supports will do. The model must be able to answer with JSON in a given structure. Run the `make` command again to apply the change.

## If something goes wrong

- **`ERR_009`:** the call to the LLM provider failed. Check the key and the model in `docker/.env`.
- **HTTP 410 or `ModelDeprecated`:** the provider retired the model. Set a current one with `GENERATOR_MODEL`.
- **Your agent doesn't see the tools:** `docker ps` must show the four containers as `healthy`, and the address must end in `/mcp`.
- **404 on `/health`:** that's normal. The server only answers on `/mcp`.

The README has a longer [troubleshooting list](https://github.com/olk/design-pattern-mcp#troubleshooting).

## Images

Compose starts four containers:

| Image | What it does |
|---|---|
| `olkowa/design-pattern-mcp` | The MCP server |
| `olkowa/pattern-tei-embed` [`-cpu`](https://hub.docker.com/r/olkowa/pattern-tei-embed-cpu) or [`-gpu`](https://hub.docker.com/r/olkowa/pattern-tei-embed-gpu) | Finds patterns that could fit your requirements |
| `olkowa/pattern-tei-rerank` [`-cpu`](https://hub.docker.com/r/olkowa/pattern-tei-rerank-cpu) or [`-gpu`](https://hub.docker.com/r/olkowa/pattern-tei-rerank-gpu) | Sorts them by how well they fit |
| [`olkowa/design-pattern-style-head`](https://hub.docker.com/r/olkowa/design-pattern-style-head) | Decides which architecture style your request describes, so the LLM doesn't have to. `DECISIONS_STYLE_ENABLED=false` in `docker/.env` switches it off |

All images are built for linux/amd64. Each has the tag `latest` and one tag per release. All four pattern servers use the same two search images, so you download those only once.

## More

- [Source code, documentation and issues](https://github.com/olk/design-pattern-mcp)
- [Installation guide](https://github.com/olk/design-pattern-mcp/blob/main/INSTALL.md), which also covers running the server permanently with systemd
- The other pattern servers: [architecture-pattern-mcp](https://hub.docker.com/r/olkowa/architecture-pattern-mcp) (128 patterns for splitting up a system), [agent-pattern-mcp](https://hub.docker.com/r/olkowa/agent-pattern-mcp) (68 patterns for building AI agents), [blockchain-pattern-mcp](https://hub.docker.com/r/olkowa/blockchain-pattern-mcp) (109 patterns for on-chain protocols)
- License: [MIT](https://github.com/olk/design-pattern-mcp/blob/main/LICENSE)
