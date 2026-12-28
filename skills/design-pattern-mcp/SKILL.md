---
name: design-pattern-mcp
description: "Selects design patterns for a described system via the design-pattern MCP server. 486 patterns across 9 categories; per-decision-part retrieval, phased analyze/generate/evaluate path, async job trio, catalog reads, variant resources, and 4 workflow prompts. Triggers on: select design patterns for X, which patterns fit a concern, compare pattern A vs pattern B, evaluate my design, improve testability of my code, best patterns for a language and component."
---

# design-pattern-mcp

Design-pattern selection pipeline exposed as MCP tools by the `design-pattern` server.

## OMP constraints

### 1. OMP is a short-timeout client → the async job trio is the default entry point

OMP applies one MCP request deadline (env → `~/.omp/agent/mcp.json` `timeout` field → ~30 s default).
This server has no `timeout` entry, so the short deadline applies. Blocking behavior per path:

| Call | Behavior |
|------|----------|
| `submit_design_job` / `get_design_status` / `cancel_design` | <1 s each; the OMP-safe path |
| `list_design_patterns` / `get_design_pattern` | <1 s catalog reads |
| `list_prompts` / `get_prompt` / `list_resources` / `read_resource` | <1 s metadata reads |
| `analyze_design` | blocking ANALYZE phase only; may exceed the deadline on slow stacks |
| `generate_design` / `evaluate_design` | blocking single phases |
| `select_design_patterns` | full pipeline (analyze → generate → evaluate → bounded refine); minutes |

Use the job trio for the full pipeline. If `select_design_patterns` times out, retry it via the job trio (same `description` + hints). `analyze_`/`generate_`/`evaluate_design` have no job counterpart — on timeout, raise the per-server timeout or re-issue the phase call.

### 2. Tools are `xd://` devices

```
write  xd://mcp__design_pattern_<tool>   JSON args → tool result
read   xd://mcp__design_pattern_<tool>   device doc + input schema
```

Device prefix = `mcp__` + the `~/.omp/agent/mcp.json` server key with `-` → `_`.
Default key is `design-pattern`, hence `mcp__design_pattern_*`. Invalid args echo the schema.

### 3. Job ids are the only durable handle

`submit_design_job` returns a `job_id` persisted in SQLite
(`~/.config/design-pattern-mcp/jobs.db`, override `JOBS_DB`). Keep the `job_id` — write it to a scratch file.

## Entry-point decision guide

```
Existing code/design to score?
├── YES → evaluate_design (design_json + requirements)
└── NO
    ├── Explore the catalog first   → list_design_patterns (category?/language?) → get_design_pattern(name)
    ├── Agent writes the code       → analyze_design → generate_design(analysis): selections,
    │   itself                        then bound applications (participants, steps, sketch,
    │                                 variant) — implement from the applications
    ├── Caller wants the design     → job trio: submit_design_job → get_design_status
    │                                 (full pipeline: analyze → generate → evaluate → refine)
    ├── Known patterns              → generate_design (explicit pattern names + description)
    └── Compare 2–3 candidates      → compare_pattern_candidates prompt, or one probe call each
```

## Shared input contract

`select_design_patterns`, `analyze_design`, `submit_design_job` take the same five inputs:

- `description` (required, 40–100 000 printable chars): component names + responsibilities + cross-component flows + constraints. Architecture-level choices alone are not enough.
- `architecture_style?`, `language?`, `paradigm?`, `focus?`: optional hints. `focus` can quote a verbatim `variant_id` from the variants resource to bind that realization exactly.

`language`: `generic|c|cplusplus|csharp|go|java|javascript|kotlin|python|ruby|rust|scala|swift|typescript` (absent/unknown → generic mode).
`paradigm`: `oo|functional|concurrent|data-oriented|declarative|procedural` (unknown → ignored).

## Job trio recipe

1. **Submit** — `write xd://mcp__design_pattern_submit_design_job` with `{"description": "..."}`
2. **Persist the `job_id`**
3. **Poll** — `write xd://mcp__design_pattern_get_design_status` with `{"job_id": "..."}` every 10–30 s

| Status | Action |
|--------|--------|
| `pending` | poll again |
| `running` | poll again |
| `completed` | read `result` |
| `failed` | read `error` |
| `cancelled` | report |

4. **Cancel** — `write xd://mcp__design_pattern_cancel_design` with `{"job_id": "..."}` (best-effort; reports `cancelled: true/false`)

## Result interpretation

- `DesignResult` (`select`/`generate`/job `result`): `overview` (primary pattern, supporting patterns with roles, principles, reasoning), `applications[]` (one per decision part: participants, interactions, implementation steps, code sketch, `language_binding` with `bound_variant`), `quality_attributes`, `test_strategy`, `risks[]`. `overview.score` is the 0–100 evaluation-stage score, `null` on unevaluated drafts.
- `analyze_design` payload: `design_brief`, `decision_parts[]`, `selections{}` (primary, supporting, alternatives, veto ledger, weights) + `selected_patterns` + `categories`. No `applications[]` — call `generate_design` with this payload before implementing. A true `is_fallback` (or per-part `fallback_reason`) marks a selection with no eligible primary: fallback guidance, not a real match.

## Catalog and workflow aids
- 486 patterns, 9 categories; `get_design_pattern` resolves aliases (`dto` → `data-transfer-object`). 33 of them are background knowledge (principles, anti-patterns, strategic DDD): readable, never recommended.
- Resources: `design-patterns://variants` (language → pattern → realizations) and `design-patterns://variants/{pattern}` (per-pattern slice); also reachable as `list_resources` / `read_resource` tools.
- Prompts (also reachable as `list_prompts` / `get_prompt` tools): `select_design_patterns_workflow`, `explore_pattern_catalog`, `evaluate_my_design`, `compare_pattern_candidates`.

## References

- [Tool, resource, and prompt reference](references/tools.md) — every tool's exact parameters, resources, prompts, error codes
- [Workflows](references/workflows.md) — phased recipes with grounded `xd://` invocations
- [Examples](references/examples.md) — copy-paste JSON for each entry point
