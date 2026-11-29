# Invocation examples

All payloads use `write xd://mcp__design_pattern_<tool>`. Descriptions are
abbreviated — real calls need ≥40 chars naming components, responsibilities,
flows, and constraints.

## Full design, async (OMP default)

```
→ submit_design_job
{"description": "Event-driven ingestion service: an HTTP gateway receives sensor batches, a router fans them out to per-tenant queues, workers deduplicate and persist to Postgres; at-least-once delivery, backpressure under bursts.", "language": "python", "paradigm": "concurrent"}
← {"job_id": "3f2a…", "status": "pending", "message": "…"}

→ get_design_status
{"job_id": "3f2a…"}
← {"job_id": "3f2a…", "status": "completed", "message": "…", "created_at": "…", "updated_at": "…", "result": { "overview": {…}, "applications": […] }}
```

## Analysis-only, then generate (agent writes the code)

```
→ analyze_design
{"description": "Checkout API: a cart service, a pricing service, and a payment gateway adapter; retries on gateway timeouts, idempotent order creation.", "language": "typescript"}
← {"design_brief": {…}, "decision_parts": […], "selections": {…}, "selected_patterns": ["retry", "idempotent-receiver", …], "categories": ["concurrency-resilience", …], "effective_language": "typescript", "is_fallback": false}

→ generate_design
{"analysis": <entire analyze payload>}
← {"overview": {…}, "applications": […], "interactions": […], "quality_attributes": {…}, "test_strategy": {…}, "risks": […]}
```
## Explicit patterns

```
→ generate_design
{"description": "Background report worker: jobs queue in Redis, a pool of consumers renders PDFs and uploads them to S3; poison-message quarantine required.", "patterns": ["producer-consumer", "dead-letter-channel"], "language": "go"}
```

## Evaluate a draft

```
→ evaluate_design
{"design_json": <generate/select result>, "requirements": "Checkout API must survive gateway timeouts and never double-charge; p99 under 800 ms."}
← {"score": 78.0, "summary": {…}, "metrics": {"testability": 82.0, …}, "findings": […], "integrity_findings": []}
```

## Catalog reads

```
→ list_design_patterns
{"category": "concurrency-resilience", "language": "rust"}
← [{"name": "bulkhead", "category": "concurrency-resilience", "description": "…"}, …]

→ get_design_pattern
{"name": "dto"}
← {"name": "data-transfer-object", "category": "interaction-boundary", …}
```

## Variant rebinding

```
→ read_resource (or fetch the URI directly)
{"uri": "design-patterns://variants/circuit-breaker"}
← {"python": {…variants with variant_id…}, …}

→ submit_design_job
{"description": "…", "language": "python", "focus": "bind variant '<variant_id>'"}
```

## Workflow prompts

```
→ list_prompts
← [{"name": "select_design_patterns_workflow", "description": "…", "arguments": […]}, {"name": "explore_pattern_catalog", …}, {"name": "evaluate_my_design", …}, {"name": "compare_pattern_candidates", …}]

→ get_prompt
{"name": "compare_pattern_candidates", "arguments": {"decision": "retry vs circuit-breaker for the payment gateway adapter", "candidates": "retry, circuit-breaker"}}
```
