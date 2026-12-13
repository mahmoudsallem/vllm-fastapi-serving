# vLLM + FastAPI Serving Template

A production-shaped reference architecture for serving an open-weight LLM with
[vLLM](https://github.com/vllm-project/vllm) behind a FastAPI gateway, packaged
for Docker and Kubernetes/OpenShift.

> This is a generic template with placeholder configuration — no proprietary
> code, models, or data. Point it at any Hugging Face model ID to run it.

## Architecture

```
client ──► FastAPI gateway ──► vLLM engine (PagedAttention, continuous batching)
              │                        │
              ├─ request validation    └─ GPU: tensor-parallel shards
              ├─ API-key auth
              ├─ bounded concurrency / timeouts
              └─ /healthz  /readyz  /metrics (Prometheus)
```

Why a gateway in front of vLLM instead of exposing vLLM's OpenAI server
directly: auth, per-tenant rate limits, request shaping, and a stable API
contract that survives engine upgrades.

## Quick start (Docker)

```bash
cp .env.example .env          # set MODEL_ID, API_KEYS, GPU settings
docker compose up --build     # gateway on :8000, vLLM internal only
curl localhost:8000/healthz
curl -H "Authorization: Bearer dev-key" -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"Hello"}]}' \
  localhost:8000/v1/chat/completions
```

## Kubernetes / OpenShift

Manifests in `k8s/` (Deployment, Service, ConfigMap; Secret and the GPU
vLLM Deployment are environment-specific placeholders). On OpenShift, the same manifests apply; add a
Route instead of the Ingress and request GPUs via the NVIDIA GPU Operator.

```bash
kubectl apply -k k8s/
```

## Layout

```
app/
  main.py        FastAPI app: auth, validation, proxying, health/metrics
  config.py      env-based settings (pydantic-settings)
Dockerfile       gateway image (slim, non-root)
docker-compose.yml  gateway + vLLM (GPU) for local dev
k8s/             kustomize base for Kubernetes/OpenShift
```

## Production notes

- **Continuous batching + PagedAttention** are where vLLM earns its keep:
  throughput scales with batch occupancy, so size `--max-num-seqs` to your
  latency budget, not to the GPU's memory limit.
- **Prefix caching** (`--enable-prefix-caching`) pays off when many requests
  share a system prompt — common in RAG and agent workloads.
- **Quantisation**: AWQ/GPTQ 4-bit roughly halves VRAM with small quality
  loss; benchmark on your own eval set before shipping it.
- **Timeouts & backpressure**: the gateway rejects with `429`/`503` instead
  of queueing unboundedly — a bounded queue protects p99 latency.
- **Observability**: `/metrics` exposes request count and a latency histogram;
  alert on queue depth and time-to-first-token (from the engine's own metrics).

## License

MIT

## Implemented vs planned

Implemented in this template: API-key auth, request validation, bounded
concurrency with 429 backpressure, upstream timeouts, /healthz, /readyz,
Prometheus /metrics, Docker Compose stack, Kubernetes manifests for the
gateway.

Planned / not included: per-tenant rate limiting, HPA autoscaling, the GPU
vLLM Deployment manifest, load-test numbers. Treat the production notes
above as design guidance, not measured results from this repo.
