# Design Pattern tools, resources, and prompts

9 tools, 2 resources (+2 resource-tools), 4 prompts (+2 prompt-tools).

## Pipeline tools (blocking)

### `select_design_patterns`

Design path for callers that want the generated design: full pipeline (analyze →
weights ∥ retrieval → generate → evaluate → bounded refine), returning
applications with participants, implementation steps, code sketches and bound
variants, plus quality attributes, a test strategy and risks. Long-running
(minutes) — prefer the job trio under short timeouts.

**Args:** `description!` (40–100 000 chars), `architecture_style?`, `language?`,
`paradigm?`, `focus?` (a verbatim `variant_id` here binds that realization exactly).

**Returns:** `DesignResult` (`overview`, `applications[]`, … — `docs/result-schema.json`).

### `analyze_design`

Analysis-only path for coding agents that write the code themselves: the same
ANALYZE phase (§1–§8) as `select_design_patterns`, stopping before generation
and evaluation. Returns the repaired brief, the decision parts and one selection
per part (primary, supporting patterns with roles, ranked alternatives, veto
ledger, weights); no `applications[]`.

**Args:** same five as `select_design_patterns`.

**Returns:** `AnalysisResult` (`design_brief`, `decision_parts[]`, `selections{}`)
plus `selected_patterns` (deduplicated primaries), `categories`, and
`effective_language`. A true `is_fallback` (or per-part `fallback_reason`) marks a
selection with no eligible primary. The selection carries no implementation
material: call `generate_design` with this payload to materialize the
applications (participants, steps, code sketches, bound variants) before
implementing; `get_design_pattern` returns the catalog record when generation is
not wanted.

### `generate_design`

Materialize applications from a prior `analyze_design` payload or explicit
pattern names. Unknown names raise `ERR_003`.

**Args:** `{"analysis": {...}}` (prior payload; `description` ignored) **or**
`{"patterns": ["producer-consumer", ...], "description": "… (≥40 chars)", "language"?}`.

**Returns:** `DesignResult` draft (`overview.score` is `null` — unevaluated).

### `evaluate_design`

Score a caller-supplied design draft (e.g. from `generate_design`) against the
requirement text. No applications → `ERR_004`; malformed draft → `ERR_002`.

**Args:** `{"design_json": {...}, "requirements": "… (40–100 000 chars)", "analysis"?}`
(`analysis`: optional prior `analyze_design` payload; its decision parts drive axis weighting.)

**Returns:** `{"score": 0–100, "summary", "metrics": {axis: 0–100}, "quality_metrics"?, "findings": [...], "integrity_findings": [...]}`.
A `selection` finding names the offending pattern and drives reselection upstream.

## Async job trio (OMP default, each <1 s)

### `submit_design_job`

Start the full pipeline in the background. Same five args as `select_design_patterns`.

**Args:** `{"description": "…", "architecture_style"?, "language"?, "paradigm"?, "focus"?}`

**Returns:** `{"job_id": "…", "status": "pending", "message": "…"}`

### `get_design_status`

Poll job status or retrieve result. Unknown id → `ERR_404`.

**Args:** `{"job_id": "…"}`

**Returns:** `{"job_id", "status": "pending|running|completed|failed|cancelled", "message", "created_at", "updated_at", "result"? (when completed), "error"? (when failed)}`

### `cancel_design`

Best-effort cancel of a pending/running job (stops at the next stage boundary).
A job that already reached a terminal state is never re-cancelled: the prior
status is reported as-is.

**Args:** `{"job_id": "…"}`

**Returns:** `{"job_id", "status", "cancelled": bool, "message"}` — `cancelled`
is `true` when the outcome is `cancelled` (fresh cancel, prior cancel, or a
cancel that won a race); an already-`completed`/`failed` job reports
`cancelled: false` with its prior status.

## Catalog tools (<1 s)

### `list_design_patterns`

List patterns, optionally filtered by category and/or language.

**Args:** `{"category"?: str, "language"?: str}` — category must be a
`PatternCategory` value (see below); unknown category **or** language returns `[]`.

**Returns:** `[{name, category, description}]` (description truncated to 120 chars).

### `get_design_pattern`
Full pattern JSON by name; aliases resolve (`dto` → `data-transfer-object`). Unknown name → `ERR_013`.

**Args:** `{"name": "…"}`

**Returns:** complete record: intent, problem, context, benefits, tradeoffs,
`quality_attributes`, participants, use/avoid scopes, related patterns, principles,
pitfalls, sources, paradigms, provenance, and per-language implementations with variants.

## Resources

- `design-patterns://variants` — per-(language, pattern) `variant_id` realization
  vocabulary (language → pattern → variants); each application binds one as `bound_variant`.
- `design-patterns://variants/{pattern}` — per-pattern slice across languages, for targeted reads.

Both are also exposed as tools via the `ResourcesAsTools` transform:
`list_resources`, `read_resource` (use these when the client cannot fetch `design-patterns://` URIs directly).

## Prompts (workflow recipes; bodies quote only real tools/resources above)

| Prompt | Args |
|---|---|
| `select_design_patterns_workflow` | `description`, `language?`, `architecture_style?`, `paradigm?`, `focus?` |
| `explore_pattern_catalog` | `category?` |
| `evaluate_my_design` | `description` |
| `compare_pattern_candidates` | `decision`, `candidates` (2–3 named patterns) |

Also exposed as tools via the `PromptsAsTools` transform: `list_prompts`, `get_prompt`.

## Enums

- **Categories (9):** `domain-modeling`, `construction-composition`,
  `behavior-selection`, `interaction-boundary`, `workflow-messaging`,
  `persistence-state`, `concurrency-resilience`, `security-verification`,
  `specialized-components` (decision groups, not architectural layers).
- **Languages (13 + generic):** `generic`, `c`, `cplusplus`, `csharp`, `go`,
  `java`, `javascript`, `kotlin`, `python`, `ruby`, `rust`, `scala`, `swift`, `typescript`.
- **Paradigms (6):** `oo`, `functional`, `concurrent`, `data-oriented`, `declarative`, `procedural`.

## Error codes (`ERR_x` prefix on the `ToolError` message)

| Code | Meaning | Seen on |
|---|---|---|
| `ERR_001` / `ERR_002` | description too short / invalid | any `description`/`requirements` input |
| `ERR_003` | unknown pattern name(s) | `generate_design`, explicit path |
| `ERR_004` | design has no application to evaluate | `evaluate_design` |
| `ERR_404` | unknown `job_id` | `get_design_status`, `cancel_design` |
| `ERR_012` | job cancelled | job result `error` |
| `ERR_013` | unknown pattern name / catalog unavailable | `get_design_pattern`, resources, prompts |
| `ERR_005`–`ERR_011`, `ERR_014`, `ERR_999` | pipeline/infrastructure failures (too many parts, no primary, generation failed, retrieval/LLM/config/catalog/deadline, unexpected) | `error` detail |
