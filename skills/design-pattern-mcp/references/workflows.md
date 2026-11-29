# Design Pattern workflows

Device prefix below is `mcp__design_pattern_` (server key `design-pattern` in
`~/.omp/agent/mcp.json`); adjust if the key differs.

## Analysis-only (the agent writes the code)

```
analyze_design → brief + decision parts + per-part selections → generate_design → applications
```

1. `write xd://mcp__design_pattern_analyze_design` with
   `{"description": "… (≥40 chars: components, responsibilities, flows, constraints)", "language": "python"}` —
   costs the ANALYZE phase only, no generation or evaluation.
2. `write xd://mcp__design_pattern_generate_design` with `{"analysis": <payload>}` —
   materializes the bound applications: participants mapped to your components,
   `implementation_steps`, `code_sketch`, one bound language variant per pattern.
   The selection alone carries none of this — implement from the applications,
   not from the pattern names.
3. Familiar pattern and no generation wanted?
   `write xd://mcp__design_pattern_get_design_pattern` with `{"name": <primary>}`
   returns the full record — participants, language bindings, pitfalls — to
   implement from; `selected_patterns` lists the deduplicated primaries.
4. Honor `is_fallback` / per-part `fallback_reason`: fallback guidance, not a real match.

## Job trio (OMP default)

```
submit_design_job → poll get_design_status → read result
```

1. `write xd://mcp__design_pattern_submit_design_job` with `{"description": "…"}`
   (same optional hints as `select_design_patterns`) → `{"job_id": "<uuid>", …}`
2. Persist the `job_id` (SQLite: `~/.config/design-pattern-mcp/jobs.db`, `JOBS_DB` override).
3. Poll `write xd://mcp__design_pattern_get_design_status` with `{"job_id": "…"}` every 10–30 s.
4. When `status: "completed"`, read `result` (a `DesignResult`); on `failed`, read `error`.
5. Abort with `write xd://mcp__design_pattern_cancel_design` — `{"job_id", "status", "cancelled", "message"}`; `cancelled: false` only when the job had already `completed`/`failed`.

## Evaluate an existing design

```
generate_design (or prior result) → evaluate_design(design_json + requirements)
```

1. Obtain a design draft with `applications[]` (a bare overview is rejected with `ERR_004`).
2. `write xd://mcp__design_pattern_evaluate_design` with
   `{"design_json": <draft>, "requirements": "… (≥40 chars)"}` — add the prior
   `{"analysis": <analyze payload>}` when available so axis weighting follows the decision parts.
3. Read `score` (0–100), per-axis `metrics`, and `findings`; a `selection`
   finding names the offending pattern — reselect it upstream rather than patching around it.

## Catalog → generate

1. `write xd://mcp__design_pattern_list_design_patterns` with
   `{"category": "concurrency-resilience"}` (unknown category/language → `[]`).
2. `write xd://mcp__design_pattern_get_design_pattern` with `{"name": "producer-consumer"}`
   (aliases resolve; unknown name → `ERR_013`).
3. `write xd://mcp__design_pattern_generate_design` with
   `{"description": "… (≥40 chars)", "patterns": ["producer-consumer"], "language": "python"}`.

## Compare candidates (2–3 patterns, one decision)

Prefer the `compare_pattern_candidates` prompt (`decision` + `candidates`), which
runs one selection probe worded toward each candidate and diffs fit scores plus
adjustment ledgers. Without prompt support, emulate it: one `analyze_design` per
candidate with the same situation worded toward that candidate's mechanism, then
compare primaries, fit gaps (small gaps → either works), and veto reasons.

## Variant rebinding

1. Read `design-patterns://variants` (`read_resource` tool where URIs are unsupported)
   for the realization vocabulary (language → pattern → `variant_id`s).
2. If an application's `bound_variant` does not fit the toolchain, re-call
   `select_design_patterns` (or `submit_design_job`) with
   `{"focus": "bind variant '<variant_id>'"}`.
