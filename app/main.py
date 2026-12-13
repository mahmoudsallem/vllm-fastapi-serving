"""FastAPI gateway in front of a vLLM OpenAI-compatible server.

Responsibilities: API-key auth, request validation, bounded concurrency
(backpressure), timeouts, health/readiness, Prometheus metrics.
The vLLM engine itself is never exposed directly.
"""
import asyncio
import time

import httpx
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from pydantic import BaseModel, Field
from starlette.responses import Response

from .config import settings

app = FastAPI(title="LLM Gateway", version="0.1.0")

REQUESTS = Counter("gateway_requests_total", "Requests by status", ["status"])
LATENCY = Histogram("gateway_request_seconds", "End-to-end latency")

_semaphore = asyncio.Semaphore(settings.max_concurrency)
_client = httpx.AsyncClient(base_url=settings.vllm_base_url,
                            timeout=settings.request_timeout_s)


class ChatMessage(BaseModel):
    role: str = Field(pattern="^(system|user|assistant)$")
    content: str = Field(max_length=32_000)


class ChatRequest(BaseModel):
    messages: list[ChatMessage] = Field(min_length=1, max_length=64)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    max_tokens: int = Field(default=512, ge=1, le=4096)


def require_api_key(authorization: str = Header(default="")) -> None:
    key = authorization.removeprefix("Bearer ").strip()
    if key not in settings.api_keys:
        raise HTTPException(status_code=401, detail="invalid API key")


@app.get("/healthz")
async def healthz() -> dict:
    return {"status": "ok"}


@app.get("/readyz")
async def readyz() -> JSONResponse:
    try:
        r = await _client.get("/health", timeout=2.0)
        ok = r.status_code == 200
    except httpx.HTTPError:
        ok = False
    return JSONResponse({"ready": ok}, status_code=200 if ok else 503)


@app.get("/metrics")
async def metrics() -> Response:
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/v1/chat/completions", dependencies=[Depends(require_api_key)])
async def chat(req: ChatRequest, request: Request) -> JSONResponse:
    if _semaphore.locked():
        REQUESTS.labels(status="rejected").inc()
        raise HTTPException(status_code=429, detail="gateway at capacity, retry later")
    async with _semaphore:
        start = time.perf_counter()
        try:
            r = await _client.post("/v1/chat/completions", json={
                "model": settings.model_id,
                "messages": [m.model_dump() for m in req.messages],
                "temperature": req.temperature,
                "max_tokens": req.max_tokens,
            })
        except httpx.TimeoutException:
            REQUESTS.labels(status="timeout").inc()
            raise HTTPException(status_code=504, detail="upstream timeout")
        finally:
            LATENCY.observe(time.perf_counter() - start)
    REQUESTS.labels(status=str(r.status_code)).inc()
    return JSONResponse(r.json(), status_code=r.status_code)
