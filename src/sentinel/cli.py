import argparse
import asyncio
import json
import os
import sys
import time
from collections.abc import Iterable
from datetime import UTC, datetime, timedelta
from itertools import batched
from pathlib import Path
from uuid import uuid4

import httpx
import numpy as np
import uvicorn

from sentinel.api import create_app
from sentinel.model import ArtifactUnavailable, InsufficientData
from sentinel.schema import BATCH_LIMIT
from sentinel.service import Scorer
from sentinel.settings import Settings
from sentinel.simulation import Sample, simulate
from sentinel.store import Conflict, Store, from_epoch
from sentinel.workflow import Workflow


def emit(value: dict) -> None:
    print(json.dumps(value, indent=2, default=str), flush=True)


def summarize(result: dict) -> dict:
    summary = {
        key: result[key] for key in ("outcome", "version", "reason", "previous") if key in result
    }
    if "holdout" in result:
        summary["holdout"] = result["holdout"]
        summary["incumbent_holdout"] = (result["compared_to"] or {}).get("holdout")
        summary["gates"] = result["gates"]
    if "context" in result:
        summary["context"] = result["context"]
    return summary


def replay(scorer: Scorer, samples: Iterable[Sample], *, label: bool) -> int:
    total = 0
    for batch in batched(samples, BATCH_LIMIT):
        scorer.score([sample.transaction for sample in batch])
        if label:
            now = datetime.now(UTC)
            ready = [sample.label for sample in batch if sample.label.observed_at <= now]
            if ready:
                scorer.store.save_labels(ready, now)
        total += len(batch)
    return total


def demo(workflow: Workflow) -> dict:
    initial = workflow.bootstrap(80_000, 41)
    if initial["outcome"] == "rejected":
        return {"outcome": "bootstrap_rejected", "bootstrap": summarize(initial)}
    bootstrap_runs = [
        run
        for run in workflow.store.history(limit=100, source="bootstrap")
        if run["outcome"] == "promoted"
    ]
    if not bootstrap_runs:
        raise ValueError("demo requires a registered bootstrap version")
    anchor = from_epoch(bootstrap_runs[-1]["as_of_us"])
    historical_anchor = anchor.replace(hour=0, minute=0, second=0, microsecond=0)
    replayed = replay(
        workflow.scorer,
        simulate(
            76_000,
            seed=72,
            prefix="shift",
            start=historical_anchor - timedelta(days=17),
            shifted=True,
        ),
        label=True,
    )
    result = workflow.cycle()
    pulse = replay(
        workflow.scorer,
        simulate(
            3_400,
            seed=94,
            prefix="pulse",
            start=anchor - timedelta(hours=26),
            days=1,
            shifted=True,
            varied_traffic=True,
        ),
        label=True,
    )
    return {
        "outcome": "ready",
        "bootstrap": summarize(initial),
        "historical_replay_rows": replayed,
        "recent_replay_rows": pulse,
        "retraining": summarize(result),
        "champion": workflow.store.registry().champion,
    }


async def bench(args: argparse.Namespace, settings: Settings) -> dict:
    case_id = uuid4().hex[:10]
    total = args.requests * args.batch_size
    payloads = [
        {"transactions": [sample.transaction.model_dump(mode="json") for sample in group]}
        for group in batched(
            simulate(
                total + args.batch_size,
                seed=92,
                prefix=f"bench-{case_id}",
                start=datetime.now(UTC) - timedelta(days=1),
                days=1,
            ),
            args.batch_size,
        )
    ]
    headers = {"Authorization": f"Bearer {settings.api_key}"} if settings.api_key else {}
    latencies = []
    versions = set()
    limits = httpx.Limits(
        max_connections=args.concurrency, max_keepalive_connections=args.concurrency
    )
    async with httpx.AsyncClient(
        base_url=args.url,
        headers=headers,
        limits=limits,
        timeout=30,
        trust_env=False,
    ) as client:
        (await client.get("/readyz")).raise_for_status()

        async def send(payload: dict, *, record: bool) -> None:
            started = time.perf_counter()
            response = await client.post("/v1/score/batch", json=payload)
            response.raise_for_status()
            output = response.json()
            if len(output) != args.batch_size or any(decision["replayed"] for decision in output):
                raise ValueError("benchmark received an unexpected scoring response")
            if record:
                versions.update(decision["model_version"] for decision in output)
                latencies.append((time.perf_counter() - started) * 1000)

        async def shard(index: int) -> None:
            for payload in payloads[index : args.requests : args.concurrency]:
                await send(payload, record=True)

        await send(payloads[-1], record=False)
        started = time.perf_counter()
        await asyncio.gather(*(shard(index) for index in range(args.concurrency)))
        elapsed = time.perf_counter() - started
    p50, p95, p99 = np.percentile(latencies, [50, 95, 99])
    return {
        "target": args.url,
        "requests": args.requests,
        "concurrency": args.concurrency,
        "batch_size": args.batch_size,
        "transactions": total,
        "elapsed_seconds": round(elapsed, 3),
        "transactions_per_second": round(total / elapsed, 1),
        "request_latency_ms": {"p50": round(p50, 2), "p95": round(p95, 2), "p99": round(p99, 2)},
        "model_versions": sorted(versions),
    }


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(prog="sentinel", description="Sentinel fraud operations")
    root.add_argument("--state-dir", type=Path, default=None)
    commands = root.add_subparsers(dest="command", required=True)
    bootstrap = commands.add_parser("bootstrap", help="train the initial model")
    bootstrap.add_argument("--rows", type=int, default=80_000)
    bootstrap.add_argument("--seed", type=int, default=41)
    serve = commands.add_parser("serve", help="start the dashboard and scoring API")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument("--no-access-log", action="store_true")
    showcase = commands.add_parser("demo", help="run a complete seeded lifecycle")
    showcase.add_argument("--serve", action="store_true")
    showcase.add_argument("--port", type=int, default=8000)
    retrain = commands.add_parser("retrain", help="evaluate one retraining cycle")
    retrain.add_argument("--force", action="store_true", help="bypass trigger preconditions")
    worker = commands.add_parser("worker", help="check drift and feedback on an interval")
    worker.add_argument("--interval", type=float, default=60)
    rollback = commands.add_parser("rollback", help="restore a previously promoted version")
    rollback.add_argument("version")
    commands.add_parser("status", help="print operations and model evidence as JSON")
    benchmark = commands.add_parser("bench", help="measure the live batch endpoint")
    benchmark.add_argument("--url", default="http://127.0.0.1:8000")
    benchmark.add_argument("--batch-size", type=int, default=128)
    benchmark.add_argument("--requests", type=int, default=200)
    benchmark.add_argument("--concurrency", type=int, default=2)
    return root


def main() -> int:
    args = parser().parse_args()
    if args.state_dir is not None:
        os.environ["SENTINEL_STATE_DIR"] = str(args.state_dir)
    settings = Settings()
    try:
        if args.command == "bench":
            if not (1 <= args.batch_size <= BATCH_LIMIT and 1 <= args.concurrency <= args.requests):
                raise ValueError(
                    f"require batch size 1–{BATCH_LIMIT} and 1 ≤ concurrency ≤ requests"
                )
            emit(asyncio.run(bench(args, settings)))
            return 0
        if args.command == "serve":
            uvicorn.run(
                create_app(settings),
                host=args.host,
                port=args.port,
                access_log=not args.no_access_log,
            )
            return 0
        store = Store(settings.database)
        workflow = Workflow(settings, store, Scorer(settings, store))
        if args.command == "bootstrap":
            result = workflow.bootstrap(args.rows, args.seed)
            emit(summarize(result))
            return int(result["outcome"] == "rejected")
        if args.command == "demo":
            result = demo(workflow)
            emit(result)
            if result["outcome"] != "ready":
                return 1
            if args.serve:
                uvicorn.run(create_app(settings), host="127.0.0.1", port=args.port)
        elif args.command == "retrain":
            emit(summarize(workflow.cycle(force=args.force)))
        elif args.command == "worker":
            if args.interval <= 0:
                raise ValueError("interval must be positive")
            while True:
                try:
                    emit(summarize(workflow.cycle()))
                except (ArtifactUnavailable, Conflict) as error:
                    emit({"outcome": "retry", "reason": str(error)})
                time.sleep(args.interval)
        elif args.command == "rollback":
            emit(workflow.rollback(args.version))
        elif args.command == "status":
            emit(workflow.operations())
    except (ValueError, ArtifactUnavailable, InsufficientData, httpx.HTTPError, OSError) as error:
        print(f"sentinel: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
    return 0
