import secrets
from asyncio import to_thread
from collections import deque
from datetime import UTC, datetime
from pathlib import Path
from threading import Lock
from time import perf_counter
from typing import Annotated

from fastapi import Depends, FastAPI, Header, HTTPException, Request, Response
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)

from sentinel import __version__
from sentinel.model import ArtifactUnavailable
from sentinel.schema import Decision, LabelBatch, ScoreBatch, Transaction
from sentinel.service import Scorer
from sentinel.settings import Settings
from sentinel.store import Conflict, InvalidLabel, Store, UnknownEvent
from sentinel.workflow import Workflow

STATIC = Path(__file__).with_name("static")


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings()
    store = Store(settings.database)
    scorer = Scorer(settings, store)
    workflow = Workflow(settings, store, scorer)
    metrics = CollectorRegistry()
    requests = Counter(
        "sentinel_http_requests",
        "Scoring and label HTTP requests",
        ["route", "status"],
        registry=metrics,
    )
    latency = Histogram(
        "sentinel_http_request_seconds",
        "Wall time inside the scoring and label endpoints",
        ["route"],
        buckets=(0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.2, 0.5, 1, 2.5),
        registry=metrics,
    )
    decisions = Counter(
        "sentinel_transactions",
        "New scored events grouped by decision",
        ["action"],
        registry=metrics,
    )
    replays = Counter(
        "sentinel_replayed_transactions", "Returned idempotent decisions", registry=metrics
    )
    labels_received = Counter(
        "sentinel_feedback", "Feedback accepted by the service", ["outcome"], registry=metrics
    )
    ready_gauge = Gauge("sentinel_model_ready", "Active model can serve requests", registry=metrics)
    app = FastAPI(
        title="Sentinel Fraud Ops",
        description="Card transaction scoring with delayed feedback and versioned model decisions.",
        version=__version__,
    )
    recent_latencies: deque[float] = deque(maxlen=2000)
    metric_lock = Lock()
    monitored = {"/v1/score": "score", "/v1/score/batch": "batch", "/v1/labels/batch": "labels"}

    def authorize(authorization: Annotated[str | None, Header()] = None) -> None:
        if settings.api_key is None:
            return
        expected = f"Bearer {settings.api_key}".encode()
        supplied = (authorization or "").encode()
        if not secrets.compare_digest(supplied, expected):
            raise HTTPException(401, "valid write token required", {"WWW-Authenticate": "Bearer"})

    @app.middleware("http")
    async def instrument(request: Request, call_next):
        route = monitored.get(request.url.path)
        if route is None or request.method != "POST":
            return await call_next(request)
        started = perf_counter()
        status_code = 500
        try:
            response = await call_next(request)
            status_code = response.status_code
            return response
        finally:
            elapsed = perf_counter() - started
            latency.labels(route).observe(elapsed)
            requests.labels(route, str(status_code)).inc()
            if status_code == 200 and route in {"score", "batch"}:
                with metric_lock:
                    recent_latencies.append(elapsed * 1000)

    @app.exception_handler(Conflict)
    async def conflict(_request: Request, error: Conflict) -> JSONResponse:
        return JSONResponse({"detail": str(error)}, 409)

    @app.exception_handler(UnknownEvent)
    async def unknown_event(_request: Request, error: UnknownEvent) -> JSONResponse:
        return JSONResponse({"detail": str(error)}, 404)

    @app.exception_handler(InvalidLabel)
    async def invalid_label(_request: Request, error: InvalidLabel) -> JSONResponse:
        return JSONResponse({"detail": str(error)}, 422)

    @app.exception_handler(ArtifactUnavailable)
    async def unavailable(_request: Request, error: ArtifactUnavailable) -> JSONResponse:
        return JSONResponse({"detail": str(error)}, 503)

    @app.get("/healthz", tags=["system"])
    def health() -> dict:
        return {"status": "ok"}

    @app.get("/readyz", tags=["system"])
    def readiness() -> dict:
        return {"status": "ready", "model_version": scorer.active().version}

    def record(scored: list[Decision]) -> None:
        repeated = sum(decision.replayed for decision in scored)
        flagged = sum(decision.action == "review" and not decision.replayed for decision in scored)
        replays.inc(repeated)
        decisions.labels("review").inc(flagged)
        decisions.labels("approve").inc(len(scored) - flagged - repeated)

    @app.post("/v1/score", tags=["scoring"], dependencies=[Depends(authorize)])
    def score(transaction: Transaction) -> Decision:
        scored = scorer.score([transaction])
        record(scored)
        return scored[0]

    @app.post("/v1/score/batch", tags=["scoring"], dependencies=[Depends(authorize)])
    def batch(payload: ScoreBatch) -> list[Decision]:
        scored = scorer.score(payload.transactions)
        record(scored)
        return scored

    @app.post("/v1/labels/batch", tags=["feedback"], dependencies=[Depends(authorize)])
    def label(payload: LabelBatch) -> dict:
        result = store.save_labels(payload.labels, datetime.now(UTC))
        for outcome, count in result.items():
            labels_received.labels(outcome).inc(count)
        return result

    @app.get("/v1/operations", tags=["system"])
    async def operations() -> dict:
        state = await to_thread(workflow.operations)
        with metric_lock:
            samples = sorted(recent_latencies)
        state["api_latency"] = {
            "p95_ms": samples[(95 * len(samples) - 1) // 100] if samples else None,
            "requests": len(samples),
        }
        return state

    @app.get("/metrics", include_in_schema=False)
    def prometheus() -> Response:
        try:
            scorer.active()
        except ArtifactUnavailable:
            ready_gauge.set(0)
        else:
            ready_gauge.set(1)
        return Response(generate_latest(metrics), headers={"Content-Type": CONTENT_TYPE_LATEST})

    if STATIC.is_dir():
        app.mount("/assets", StaticFiles(directory=STATIC), name="assets")

    @app.get("/", include_in_schema=False)
    def dashboard() -> FileResponse:
        return FileResponse(
            STATIC / "index.html",
            headers={
                "Cache-Control": "no-cache",
                "Content-Security-Policy": "default-src 'self'; frame-ancestors 'none'",
                "X-Content-Type-Options": "nosniff",
            },
        )

    return app
