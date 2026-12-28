# design-pattern-mcp Helm chart

Deploys the **design-pattern-mcp** MCP server (streamable HTTP transport) into namespace `ai`.

- Image: Docker Hub `docker.io/olkowa/design-pattern-mcp:1.2.1` (public, no pull secret).
  `[Observed: design-pattern-mcp/Makefile DOCKER_HUB_REPO; pyproject.toml version 1.2.1; server.json identifier; README.md Publishing table]`
- Shared TEI services from `helm-pattern-tei-infra` in namespace `ai`: `pattern-tei-embed:8080` and `pattern-tei-rerank:8080`.
  `[Observed: helm-pattern-tei-infra/values.yaml embed.name/embed.service.port, rerank.name/rerank.service.port; design-pattern-mcp/systemd/docker-compose.yml EMBEDDER_BASE_URL, RERANKER_BASE_URL]`
- Generator LLM: **Deepseek -4.1-flash** through the OpenCode Go OpenAI-compatible gateway (`https://opencode.ai/inference/go/v1`).
  `[Observed: helm-architecture-pattern/values.yaml llm.provider, llm.model, llm.baseUrl; helm-architecture-pattern/templates/configmap.yaml GENERATOR_*]`
- Exposure: `ClusterIP` Service only (no Ingress, NodePort or LoadBalancer).

| Workload | Service | In-cluster URL (same namespace `ai`) | FQDN |
|---|---|---|---|
| design-pattern-mcp | `design-pattern-mcp` (ClusterIP, port `8050`) | `http://design-pattern-mcp:8050/mcp` | `design-pattern-mcp.ai.svc.cluster.local:8050` |
| TEI embedder (dependency) | `pattern-tei-embed` (ClusterIP, port `8080`) | `http://pattern-tei-embed:8080` | `pattern-tei-embed.ai.svc.cluster.local:8080` |
| TEI reranker (dependency) | `pattern-tei-rerank` (ClusterIP, port `8080`) | `http://pattern-tei-rerank:8080` | `pattern-tei-rerank.ai.svc.cluster.local:8080` |

`[Documented: Kubernetes Service DNS for ClusterIP services; design-pattern-mcp systemd README uses POST http://localhost:<port>/mcp; helm-pattern-tei-infra/README.md access table]`

The chart root is this repository (`~/Projekte/kubernetes/helm-desing-pattern`); the chart/object name is `design-pattern-mcp`, matching the observed application and Docker Hub image names.

## Prerequisites

- A Kubernetes cluster and Helm 3.
- Namespace `ai`:

  ```bash
  kubectl get namespace ai || kubectl create namespace ai
  ```

- `helm-pattern-tei-infra` installed in namespace `ai` with both Deployments Ready (its GPU cold start can take up to ~270 s for the embedder and ~210 s for the reranker). `[Observed: helm-pattern-tei-infra/README.md]` The MCP server performs an embedding probe during startup warmup and fails startup if `pattern-tei-embed` is unreachable; it calls `pattern-tei-rerank` on retrieval. `[Observed: design-pattern-mcp/systemd/docker-compose.yml comments; server.json EMBEDDER_BASE_URL/RERANKER_BASE_URL required]`
- An OpenCode Go API key in the shell variable `OPENCODE_API_KEY` (never commit it or pass it to Helm).
- Network access to Docker Hub to pull `docker.io/olkowa/design-pattern-mcp:1.2.1`.

The chart must be installed into namespace `ai`; template guards reject any other namespace, any `service.type` other than `ClusterIP`, an invalid `service.sessionAffinity`, an empty `llm.baseUrl` / `llm.model`, a non-absolute `app.denseCachePath`, and a `decisions.style.baseUrl` without the `/v1` root.

## API key Secret

The API key is stored only in a Kubernetes Secret. The chart does **not** create the Secret and never receives the key value, so it is not in `values.yaml` and not stored in Helm release data. `[Observed: helm-architecture-pattern/README.md API key Secret; design-pattern-mcp/server.json GENERATOR_API_KEY isRequired+isSecret; design-pattern-mcp/systemd/README.md .env GENERATOR_API_KEY]`

The Deployment reads the key from the pre-existing Secret named by `opencodeApiKey.name` (default `design-pattern-mcp-opencode-api-key`) at key `opencodeApiKey.key` (default `OPENCODE_API_KEY`) and exposes it to the app as env `GENERATOR_API_KEY`.

Create the Secret before installing, or update it to rotate the key:

```bash
read -rsp "OPENCODE_API_KEY: " OPENCODE_API_KEY; echo; export OPENCODE_API_KEY

kubectl -n ai create secret generic design-pattern-mcp-opencode-api-key \
  --from-literal=OPENCODE_API_KEY="$OPENCODE_API_KEY" \
  --dry-run=client -o yaml | kubectl apply -f -

unset OPENCODE_API_KEY
```

The key may be shared with another chart: point `opencodeApiKey.name` at an existing Secret in namespace `ai` with `--set opencodeApiKey.name=<secret-name>` instead of creating a second copy.

## Install

```bash
cd ~/Projekte/kubernetes/helm-desing-pattern

helm lint . --namespace ai
helm install dpm . --namespace ai

kubectl -n ai rollout status deploy/design-pattern-mcp
kubectl -n ai get pods -l app.kubernetes.io/instance=dpm -o wide
kubectl -n ai logs deploy/design-pattern-mcp
```

The release name only affects labels (`app.kubernetes.io/instance`); object names are fixed by `fullnameOverride: design-pattern-mcp`, so the Service DNS name is independent of the release name. Install only one release of this chart into namespace `ai`.

Lint / render without installing (namespace `ai` is required for both):

```bash
helm lint . --namespace ai
helm template dpm . --namespace ai
```

## Access from other pods

The Service is `ClusterIP` only and reachable from any pod in the cluster:

| Caller | MCP URL |
|---|---|
| Pod in namespace `ai` | `http://design-pattern-mcp:8050/mcp` |
| Pod in any other namespace | `http://design-pattern-mcp.ai.svc.cluster.local:8050/mcp` |

The MCP endpoint is streamable HTTP at `/mcp`. `[Observed: design-pattern-mcp/systemd/README.md verify command; systemd compose TRANSPORT=streamable-http, PORT=8050]` The probes use a TCP connect on port `8050`: the server binds the port only after startup warmup, so a successful connect means fully ready. `[Observed: design-pattern-mcp/Dockerfile HEALTHCHECK comment; systemd/docker-compose.yml healthcheck comment]`

An integration probe from a pod in namespace `ai`:

```bash
kubectl -n ai run curl-check --rm -i --restart=Never --image=curlimages/curl -- \
  curl -s -o /dev/null -w '%{http_code}\n' -X POST http://design-pattern-mcp:8050/mcp \
    -H 'Content-Type: application/json' -H 'Accept: application/json, text/event-stream' \
    -d '{"jsonrpc":"2.0","method":"initialize","params":{"protocolVersion":"2025-03-26","capabilities":{},"clientInfo":{"name":"probe","version":"0.0.0"}},"id":1}'
```

Expect HTTP `200` and an `mcp-session-id` response header.

Local access with port-forward:

```bash
kubectl -n ai port-forward svc/design-pattern-mcp 8050:8050
```

## Configuration

All defaults are in [`values.yaml`](./values.yaml). The image bakes `config/config.json` whose settings are `{env:VAR:-default}` placeholders; the chart renders the non-secret settings into the ConfigMap `design-pattern-mcp-config` (consumed by the Deployment via `envFrom`) and reads the API key from the pre-existing Secret as `GENERATOR_API_KEY`. Changing values and running `helm upgrade` updates the ConfigMap and rolls the pod (checksum annotation on the ConfigMap). `[Observed: design-pattern-mcp/Dockerfile COPY config/config.json; config/config.json placeholders; systemd/docker-compose.yml env list]`

### Core values

| Value | Default | Purpose |
|---|---|---|
| `namespace` | `ai` | Required install namespace; the render fails for any other namespace. `[Observed: helm-pattern-tei-infra/values.yaml namespace; helm-architecture-pattern/values.yaml namespace]` |
| `fullnameOverride` | `design-pattern-mcp` | Fixed Deployment/Service/ConfigMap base name and in-cluster DNS. |
| `image.repository` | `docker.io/olkowa/design-pattern-mcp` | Docker Hub repository. `[Observed: Makefile DOCKER_HUB_REPO; server.json identifier]` |
| `image.tag` | `1.2.1` | Published Docker Hub release tag (upstream also publishes `latest`). `[Observed: pyproject.toml version; server.json; README Publishing table]` |
| `image.pullPolicy` | `IfNotPresent` | Image pull policy. |
| `replicaCount` | `1` | Pods. Keep `1`: MCP sessions and the SQLite job store are pod-local. `[Observed: design-pattern-mcp config jobs.db_path; systemd/docker-compose.yml]` |
| `containerPort` | `8050` | Container port (`PORT`); matches image serving port and Dockerfile HEALTHCHECK. `[Observed: systemd/docker-compose.yml PORT; config.json port default; Dockerfile HEALTHCHECK]` |
| `service.type` | `ClusterIP` | Fixed to `ClusterIP` (other values fail the render). |
| `service.port` | `8050` | Service port. |
| `service.sessionAffinity` | `ClientIP` | Pins each client IP to one pod when `replicaCount > 1`; `None` disables. |
| `service.sessionAffinityTimeoutSeconds` | `10800` | ClientIP affinity timeout. |
| `embedder.baseUrl` | `http://pattern-tei-embed:8080/v1` | TEI embedder base URL (OpenAI-compatible `/v1` route) from `helm-pattern-tei-infra`. `[Observed: design-pattern-mcp/systemd/docker-compose.yml EMBEDDER_BASE_URL; helm-pattern-tei-infra/values.yaml]` |
| `embedder.batchSize` | `8` | `EMBEDDER_BATCH_SIZE`; use `4` on the CPU lane. `[Observed: systemd/docker-compose.yml; helm-pattern-tei-infra/values.yaml CPU-lane comment]` |
| `reranker.baseUrl` | `http://pattern-tei-rerank:8080` | TEI reranker base URL from `helm-pattern-tei-infra`. `[Observed: systemd/docker-compose.yml RERANKER_BASE_URL; helm-pattern-tei-infra/values.yaml]` |
| `llm.provider` | `openai` | LiteLLM provider prefix (`GENERATOR_PROVIDER`). `[Observed: helm-architecture-pattern/values.yaml llm.provider]` |
| `llm.model` | `openai/deepseek-v4.1-flash` | Deepseek -4.1-flash model string (`GENERATOR_MODEL`). `[Observed: helm-architecture-pattern/values.yaml llm.model]` |
| `llm.baseUrl` | `https://opencode.ai/inference/go/v1` | OpenCode Go gateway base URL (`GENERATOR_BASE_URL`). `[Observed: helm-architecture-pattern/values.yaml llm.baseUrl]` |
| `llm.sessionId` | `design-pattern-mcp` | Sent as `x-opencode-session` (`GENERATOR_SESSION_ID`); required by the gateway. `[Observed: design-pattern-mcp systemd GENERATOR_SESSION_ID default; helm-architecture-pattern/values.yaml llm.sessionId]` |
| `opencodeApiKey.name` / `.key` | `design-pattern-mcp-opencode-api-key` / `OPENCODE_API_KEY` | Pre-existing Secret and key for `GENERATOR_API_KEY`. |
| `resources` | requests `100m`/`512Mi`, limits `1`/`1Gi` | Pod resources (sizing placeholder; tune to observed usage). |
| `podSecurityContext` / `securityContext` | uid/gid `1000`, non-root, all caps dropped | Matches image user `mcpuser` (1000:1000). `[Observed: design-pattern-mcp/Dockerfile useradd and USER 1000:1000]` |

### LLM settings

The chart defaults configure the generator for OpenCode Go's **Deepseek -4.1-flash** model using the configuration shape from `helm-architecture-pattern`:

- `llm.provider: openai` — LiteLLM OpenAI-compatible provider prefix (`GENERATOR_PROVIDER`). `[Observed: helm-architecture-pattern/values.yaml:98; templates/configmap.yaml:39]`
- `llm.model: openai/deepseek-v4.1-flash` — model string (`GENERATOR_MODEL`). `[Observed: helm-architecture-pattern/values.yaml:99; templates/configmap.yaml:40]`
- `llm.baseUrl: https://opencode.ai/inference/go/v1` — OpenCode Go gateway (`GENERATOR_BASE_URL`). `[Observed: helm-architecture-pattern/values.yaml:100; templates/configmap.yaml:41]`
- `llm.sessionId: design-pattern-mcp` — sent as `x-opencode-session` (`GENERATOR_SESSION_ID`); required by the gateway. `[Observed: design-pattern-mcp systemd/docker-compose.yml:44; README.md:672; helm-architecture-pattern/templates/configmap.yaml:42]`
- `llm.temperature`, `llm.topP`, `llm.topK` — sampling settings (`GENERATOR_TEMPERATURE`, `GENERATOR_TOP_P`, `GENERATOR_TOP_K`). `[Observed: helm-architecture-pattern/values.yaml:104-107; templates/configmap.yaml:43-45]`
- `llm.timeoutSeconds`, `llm.generationBatchSize`, `llm.generationMaxConcurrency`, circuit-breaker values — generator reliability knobs from design-pattern-mcp's `config/config.json` and systemd compose (`GENERATOR_TIMEOUT_SECONDS`, `GENERATOR_GENERATION_BATCH_SIZE`, `GENERATION_MAX_CONCURRENCY`, `GENERATOR_CIRCUIT_BREAKER_FAILURE_THRESHOLD`, `GENERATOR_CIRCUIT_BREAKER_COOLDOWN_SECONDS`). `[Observed: design-pattern-mcp/config/config.json:17-21; systemd/docker-compose.yml:51-53]`
- `GENERATOR_STREAM` from `helm-architecture-pattern/templates/configmap.yaml` is intentionally not rendered: design-pattern-mcp's `config/config.json` has no `{env:GENERATOR_STREAM}` placeholder, and systemd compose warns that such names are silently ignored. `[Observed: design-pattern-mcp/config/config.json env placeholders; systemd/docker-compose.yml:16-20; helm-architecture-pattern/templates/configmap.yaml:46]`

`GENERATOR_API_KEY` comes from the pre-existing Secret and is required for Deepseek -4.1-flash/OpenCode Go; without it the server still starts and retrieval works, but each LLM call fails and the pipeline takes its degraded paths. `[Observed: design-pattern-mcp/systemd/docker-compose.yml:33-37; server.json GENERATOR_API_KEY isRequired+isSecret]`

### TEI settings

- `embedder.baseUrl: http://pattern-tei-embed:8080/v1` — Service `pattern-tei-embed` (port `8080`) of `helm-pattern-tei-infra`; the `/v1` suffix selects TEI's OpenAI-compatible embeddings route. `[Observed: helm-pattern-tei-infra/values.yaml embed.name/embed.service.port; design-pattern-mcp/systemd/docker-compose.yml:55-61]`
- `reranker.baseUrl: http://pattern-tei-rerank:8080` — Service `pattern-tei-rerank` (port `8080`) of `helm-pattern-tei-infra`. `[Observed: helm-pattern-tei-infra/values.yaml rerank.name/rerank.service.port; design-pattern-mcp/systemd/docker-compose.yml:63]`
- `reranker.maxBatchSize: "48"` matches the reranker's `MAX_CLIENT_BATCH_SIZE`; `reranker.timeout: "300.0"` and `reranker.rerankTopN: "10"` follow design-pattern-mcp's `config/config.json` defaults (the config comment notes a 30 s bound would time out a full batch). `[Observed: design-pattern-mcp/config/config.json:40,47-48; helm-pattern-tei-infra/values.yaml rerank.env.MAX_CLIENT_BATCH_SIZE]`
- **CPU lane**: if `helm-pattern-tei-infra` runs `lane: cpu`, set `embedder.batchSize=4` (`--set embedder.batchSize=4` or a values file); the CPU embedder caps client batches at 4. The GPU lane default is `8`. `[Observed: helm-pattern-tei-infra/values.yaml:8-9; design-pattern-mcp/systemd/docker-compose.yml:56-60]`

### Style seam, dense cache and storage

- **Ch2 style seam**: design-pattern-mcp's systemd stack runs a CPU `design-pattern-style-head:8800` sidecar and ships the seam on; that sidecar is not part of this chart and the app degrades to the LLM style when the endpoint is absent, so `decisions.style.enabled` defaults to `"false"`. Point `decisions.style.baseUrl` at a deployed style head and set it to `"true"` to use the seam. `[Observed: design-pattern-mcp/systemd/docker-compose.yml:92-100,141-147; README.md:690-696; systemd/README.md Style head]`
- **Dense cache**: the image bakes the dense cache snapshot at `/app/data/dense-cache` (`manifest.json` + `vectors.npy`); this chart mounts no volume by default, so the baked snapshot is used and runtime cache writes are ephemeral. Enabling `persistence.enabled` mounts a PVC there (or the existing claim named by `persistence.existingClaim`); a fresh PVC is empty and hides the baked snapshot, so the first start re-embeds the catalogue from `pattern-tei-embed` once and then persists it. `[Observed: design-pattern-mcp/Dockerfile:44-46,92-100; README.md:595-611; config/config.json:61-66; systemd/docker-compose.yml:65-79,114-121]`
- **Jobs DB**: the async job store is SQLite at `JOBS_DB`, default `/home/mcpuser/.config/design-pattern-mcp/jobs.db`; it is pod-local and not persistent across pod replacement. Keep `replicaCount: 1` unless the job/session model is reconsidered. `[Observed: design-pattern-mcp/config/config.json:95-96; src/config.py:233-238; src/tools/jobs.py:26-38; Dockerfile useradd mcpuser]`
- The Deployment mounts an optional dense-cache volume only when `persistence.enabled` is true. Probes are TCP connects on port `http` (`8050`): startup allows up to 1800 s (180 × 10 s), matching the Dockerfile `HEALTHCHECK --start-period=1800s` and systemd compose `start_period: 1800s`; readiness 10 s period, liveness 30 s period. `[Observed: design-pattern-mcp/Dockerfile:135-136; systemd/docker-compose.yml:123-139]`

## Update

```bash
helm upgrade dpm . --namespace ai --reset-then-reuse-values
kubectl -n ai rollout status deploy/design-pattern-mcp
```

`--reset-then-reuse-values` applies the chart defaults, reuses the previous release's overrides, and merges any `--set`/`-f` overrides from this command. No API key is passed through Helm. The rolling update (`maxSurge: 1`, `maxUnavailable: 0`) interrupts in-flight MCP sessions and design jobs; a new pod starts from the image's baked dense cache (or re-embeds once if a fresh PVC is mounted).

### Rotate the API key

```bash
read -rsp "new OPENCODE_API_KEY: " OPENCODE_API_KEY; echo; export OPENCODE_API_KEY

kubectl -n ai create secret generic design-pattern-mcp-opencode-api-key \
  --from-literal=OPENCODE_API_KEY="$OPENCODE_API_KEY" --dry-run=client -o yaml | kubectl apply -f -
unset OPENCODE_API_KEY

# Secret env vars load only at container start, so restart the pod
kubectl -n ai rollout restart deploy/design-pattern-mcp
kubectl -n ai rollout status deploy/design-pattern-mcp
```

### Change image tag, model or TEI lane

```bash
helm upgrade dpm . --namespace ai --reset-then-reuse-values --set image.tag=1.2.1
# CPU TEI lane:
helm upgrade dpm . --namespace ai --reset-then-reuse-values --set embedder.batchSize=4
```

## Troubleshooting

- **Pod `CrashLoopBackOff`, startup log shows a connection error** — `pattern-tei-embed` is not reachable. Install `helm-pattern-tei-infra` into namespace `ai` first and wait for its Deployments, then check `kubectl -n ai get svc pattern-tei-embed pattern-tei-rerank`. `[Observed: design-pattern-mcp/systemd/docker-compose.yml startup dependency comments; helm-pattern-tei-infra/README.md]`
- **Pod `CreateContainerConfigError`** — the API key Secret is missing. Create it (see "API key Secret") or point `opencodeApiKey.name` at an existing Secret.
- **401/502 on tool calls** — generator API key invalid/expired or gateway mismatch; verify the `opencodeApiKey` Secret and `llm.baseUrl`.
- **Pod stays `NotReady`** — startup warmup is still running (up to the 1800 s startup probe budget, or ~19 min on CPU if the dense cache must be rebuilt); check `kubectl -n ai logs deploy/design-pattern-mcp`. `[Observed: design-pattern-mcp/README.md:590-593; Dockerfile HEALTHCHECK start-period]`
- **Second release clashes** — object names are fixed (`fullnameOverride`); only one release of this chart per namespace.
- **Session errors (`Session not found`)** — (re)initialize the MCP session; with more than one replica, keep `service.sessionAffinity: ClientIP` so a client stays on its pod.
- **Style seam logs a degradation warning** — `DECISIONS_STYLE_ENABLED` is true but no style-head Service answers at `decisions.style.baseUrl`; set it to `"false"` or deploy a style head.

## Delete

```bash
helm uninstall dpm --namespace ai

# Helm does not own the external Secret; delete it explicitly if no longer needed
kubectl -n ai delete secret design-pattern-mcp-opencode-api-key --ignore-not-found

# Verify
helm list -n ai
kubectl -n ai get deploy,svc,configmap,pods 2>/dev/null | grep design-pattern-mcp || true
```

## Chart files

```text
helm-desing-pattern/
├── Chart.yaml
├── README.md
├── values.yaml
├── .helmignore
└── templates/
    ├── _helpers.tpl
    ├── configmap.yaml
    ├── deployment.yaml
    ├── pvc.yaml
    ├── service.yaml
    └── NOTES.txt
```
