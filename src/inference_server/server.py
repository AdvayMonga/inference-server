"""FastAPI server — accepts text, generates LLM responses via the backend."""

import asyncio
import gc
import json
import logging
import os
import time
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Response
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, StrictInt

from inference_server import prometheus_metrics
from inference_server.backends import create_backend
from inference_server.backends.base import InferenceBackend
from inference_server.config import Settings, settings, print_hardware_summary
from inference_server.logging_config import setup_logging
from inference_server.sampling import SamplingParams
from inference_server.scheduler import (
    ContinuousBatchScheduler,
    QueueFullError,
    RequestTooLargeError,
    ScheduledRequest,
)
from inference_server.scheduling_policy import create_scheduling_policy
from inference_server.openai_shim import check_context, router as openai_router
from inference_server.telemetry import RowStore
from inference_server.timeline import Timeline
from inference_server.tokenizer import Tokenizer

logger = logging.getLogger(__name__)


class GenerateRequest(BaseModel):
    """Request body for the /generate endpoint."""
    text: str
    max_tokens: int = settings.max_tokens
    stream: bool = settings.stream_by_default
    thinking: bool = True
    session_id: str = "default"
    priority: int = 0
    temperature: float = 0.0
    top_p: float = 1.0
    top_k: int = 0
    trace_id: str = ""      # client-supplied correlation id; generated when empty
    turn_index: int = 0


class GenerateResponse(BaseModel):
    """Response body for non-streaming /generate requests."""
    text: str
    tokens_generated: int
    ttft_ms: float
    total_ms: float
    prompt_tokens: int
    cache_hit_tokens: int | None
    trace_id: str


_gc_t0 = [0.0]


def _gc_watch(phase: str, info: dict) -> None:
    """Log any collection that stalls the process (the heap is frozen at startup to keep them short)."""
    if phase == "start":
        _gc_t0[0] = time.perf_counter()
        return
    d = time.perf_counter() - _gc_t0[0]
    if d > 0.02:
        logger.warning("gc generation %d took %.0f ms (%d collected)", info["generation"], d * 1e3, info["collected"])


gc.callbacks.append(_gc_watch)


def build_backend(settings: Settings) -> InferenceBackend:
    """Backend with weights loaded. The lab uses this too, so a profile measures what is served."""
    backend = create_backend(settings.backend)
    backend.load_model(settings.model_name)
    return backend


def build_scheduler(backend: InferenceBackend, settings: Settings, *,
                    timeline: Timeline | None = None) -> ContinuousBatchScheduler:
    """The served scheduler configuration; `timeline` overrides TIMELINE_DIR."""
    if timeline is None and settings.timeline_dir:
        timeline = Timeline(settings.timeline_dir)
    mode = settings.prefill_mode
    if not mode and settings.prefill_chunk_size <= 0:
        if hasattr(backend, "prefill_chunk_batch"):
            mode = "mixed"      # unset: mixed where the backend has it (H200 2026-10-16: saturated 1.11 → 1.87 req/s)
        elif hasattr(backend, "prefill_batch"):
            mode = "batched"
    return ContinuousBatchScheduler(
        backend,
        max_batch_size=settings.max_batch_size,
        max_queue_size=settings.max_queue_size,
        max_active_kv_tokens=settings.max_active_kv_tokens,
        prefill_chunk_size=settings.prefill_chunk_size,
        max_prefill_tokens=settings.max_prefill_tokens,
        prefill_step_tokens=settings.prefill_step_tokens,
        prefill_step_rows=settings.prefill_step_rows,
        prefill_joint=settings.prefill_joint,
        prefill_mode=mode or None,
        wave_window_mult=settings.wave_window_mult,
        max_queue_wait_s=settings.max_queue_wait_s,
        async_decode=settings.async_decode,
        policy=create_scheduling_policy(settings.scheduling_policy),
        telemetry=RowStore(settings.telemetry_dir) if settings.telemetry_dir else None,
        timeline=timeline,
    )


def raise_fd_limit(logger: logging.Logger | None = None) -> int:
    """Lift the open-files soft limit to the hard limit: a stream is a socket for its whole answer, and at 1,024
    concurrent streams the default soft limit (1024) made the server drop connections and the telemetry writer fail
    to open its file (H200, 2026-10-20: 542 of 1,593 requests got no response at 53 req/s of long answers)."""
    import resource
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    want = hard if hard != resource.RLIM_INFINITY else max(soft, 1 << 20)
    if want > soft:
        try:
            resource.setrlimit(resource.RLIMIT_NOFILE, (want, hard))
            soft = want
        except (ValueError, OSError) as e:                       # a container may refuse: keep what we have
            if logger:
                logger.warning("could not raise the open-files limit from %d: %s", soft, e)
    return soft


@asynccontextmanager
async def lifespan(app):
    """Load model, tokenizer, cache, and batcher at startup."""
    setup_logging(settings.log_format, getattr(logging, settings.log_level.upper(), logging.INFO))
    app.state.ready = False
    logging.getLogger(__name__).info("open-files limit %d", raise_fd_limit(logging.getLogger(__name__)))
    print_hardware_summary(settings)

    tokenizer = Tokenizer(settings.model_name, settings.context_window)
    loop = asyncio.get_event_loop()
    if settings.engine_process:                    # the engine in a child process (engine_process.py)
        from inference_server.engine_process import EngineClient
        scheduler = EngineClient()
        await loop.run_in_executor(None, scheduler.launch)
        scheduler.start()
        backend = scheduler.backend
    else:
        backend = await loop.run_in_executor(None, build_backend, settings)
        scheduler = build_scheduler(backend, settings)
        scheduler.start()

    app.state.backend = backend
    app.state.tokenizer = tokenizer
    app.state.model_name = settings.model_name
    app.state.scheduler = scheduler
    gc.collect()
    gc.freeze()          # this process's startup heap (tokenizer, app) is never walked again: gen-2 stalls of 120-225 ms mid-stream
    app.state.ready = True

    yield

    app.state.ready = False
    await scheduler.stop()


app = FastAPI(lifespan=lifespan)
app.include_router(openai_router)

@app.get("/")
async def root():
    """Service index. There is no built-in UI — point a chat frontend at /v1/chat/completions."""
    return {
        "service": "inference-server",
        "model": settings.model_name,
        "generate": "/generate",
        "openai": ["/v1/completions", "/v1/chat/completions", "/v1/models"],
        "metrics": "/metrics",
        "stats": ["/scheduler/stats", "/cache/stats"],
    }


@app.get("/health")
async def health():
    """Liveness — process is up. Cheap; touches no state."""
    return {"status": "ok"}


@app.get("/ready")
async def ready():
    """Readiness — 200 once model + scheduler are up, 503 otherwise."""
    if not getattr(app.state, "ready", False):
        raise HTTPException(status_code=503, detail="not ready")
    return {"status": "ready"}


async def event_stream(
    req: ScheduledRequest, tokenizer,
    prompt_token_count: int, start_time: float,
) -> AsyncGenerator[str, None]:
    """SSE stream sourced from an already-enqueued request's token_queue."""
    first = True
    ended = False
    try:
        while True:
            tok_id = await req.token_queue.get()
            if tok_id is None:
                ended = True
                break
            text = tokenizer.decode_token(tok_id)
            if first:
                ttft = (time.perf_counter() - start_time) * 1000
                meta = {
                    "ttft_ms": round(ttft, 1),
                    "prompt_tokens": prompt_token_count,
                    "cache_hit_tokens": req.cache_hit_tokens,
                    "trace_id": req.trace_id,
                }
                yield f"data: {json.dumps(meta)}\n\n"
                first = False
            if text:
                yield f"data: {text}\n\n"
        if req.future.done() and req.future.exception():
            raise req.future.exception()  # type: ignore[misc]
    finally:
        req.cancelled = not ended      # client went away mid-stream: the scheduler stops the row
        yield "data: [DONE]\n\n"


@app.post("/generate")
async def generate(request: GenerateRequest):
    """Generate text — routes through the continuous-batch scheduler."""
    arrival = time.perf_counter()
    scheduler = app.state.scheduler
    tokenizer = app.state.tokenizer
    loop = asyncio.get_running_loop()

    token_ids = await loop.run_in_executor(None, tokenizer.encode_chat, request.text, request.thinking)
    check_context(len(token_ids), request.max_tokens, tokenizer)

    sampling = SamplingParams(
        temperature=request.temperature, top_p=request.top_p, top_k=request.top_k,
    )

    if request.stream:
        token_queue: asyncio.Queue = asyncio.Queue()
        req = ScheduledRequest(
            token_ids=token_ids, max_tokens=request.max_tokens,
            session_id=request.session_id, future=loop.create_future(),
            token_queue=token_queue, priority=request.priority,
            sampling=sampling, trace_id=request.trace_id, turn_index=request.turn_index,
            arrival_ts=arrival,
        )
        try:
            scheduler.enqueue(req)
        except QueueFullError as e:
            raise HTTPException(status_code=429, detail=str(e))
        except RequestTooLargeError as e:
            raise HTTPException(status_code=400, detail=str(e))
        start_time = time.perf_counter()
        return StreamingResponse(
            event_stream(req, tokenizer, len(token_ids), start_time),
            media_type="text/event-stream",
        )

    req = ScheduledRequest(
        token_ids=token_ids, max_tokens=request.max_tokens,
        session_id=request.session_id, future=loop.create_future(),
        priority=request.priority, sampling=sampling,
        trace_id=request.trace_id, turn_index=request.turn_index, arrival_ts=arrival,
    )
    start_time = time.perf_counter()
    try:
        generated_ids = await scheduler.submit(req)
    except QueueFullError as e:
        raise HTTPException(status_code=429, detail=str(e))
    except RequestTooLargeError as e:
        raise HTTPException(status_code=400, detail=str(e))
    total_time = time.perf_counter() - start_time

    output_text = await loop.run_in_executor(None, tokenizer.decode, generated_ids)

    return GenerateResponse(
        text=output_text,
        tokens_generated=len(generated_ids),
        ttft_ms=0,
        total_ms=total_time * 1000,
        prompt_tokens=len(token_ids),
        cache_hit_tokens=req.cache_hit_tokens,
        trace_id=req.trace_id,
    )


@app.get("/cache/stats")
async def cache_stats():
    """Prefix cache statistics."""
    prefix_cache = getattr(getattr(app.state, "backend", None), "prefix_cache", None)
    return {"prefix_cache": prefix_cache.stats() if prefix_cache is not None else None}


@app.get("/scheduler/stats")
async def scheduler_stats():
    """Return scheduler depth, throughput counters, and rejection count."""
    return app.state.scheduler.stats()


@app.post("/scheduler/settings")
async def scheduler_settings(values: dict[str, StrictInt]):
    """With LIVE_SETTINGS=1: set scheduler settings while serving (ContinuousBatchScheduler.LIVE); returns them."""
    if os.environ.get("LIVE_SETTINGS") != "1":
        raise HTTPException(status_code=404)
    try:
        return await asyncio.get_running_loop().run_in_executor(None, app.state.scheduler.set_live, values)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/metrics")
async def metrics():
    """Prometheus exposition (pull-based, scrapable). Aggregate metrics; per-session detail is
    in /scheduler/stats. Refreshes live gauges from the scheduler before rendering."""
    scheduler = getattr(app.state, "scheduler", None)
    if scheduler is not None:
        prometheus_metrics.set_scheduler_gauges(scheduler.stats())
    body, content_type = prometheus_metrics.render()
    return Response(content=body, media_type=content_type)


class _TimingMiddleware:
    """Time every HTTP request to its response's start -> per-endpoint histogram + structured log line, labelled by
    the matched route template (not the raw path) to keep cardinality low. Plain ASGI: as `@app.middleware("http")` it
    re-piped every streamed chunk through an anyio memory stream, ~30% of the HTTP process under overload, whose event
    loop was the bottleneck (py-spy, H200 2026-11-03)."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        start = time.perf_counter()

        async def timed(message):
            if message["type"] == "http.response.start":
                duration = time.perf_counter() - start
                endpoint = getattr(scope.get("route"), "path", scope["path"])
                if endpoint != "/metrics":  # don't let scrapes pollute their own histogram
                    prometheus_metrics.HTTP_DURATION.labels(
                        method=scope["method"], endpoint=endpoint, status=message["status"],
                    ).observe(duration)
                    logger.info("http_request", extra={
                        "method": scope["method"], "endpoint": endpoint,
                        "status": message["status"], "duration_ms": round(duration * 1000, 2),
                    })
            await send(message)

        await self.app(scope, receive, timed)


app.add_middleware(_TimingMiddleware)


