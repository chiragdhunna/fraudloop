<p align="center">
  <img src="docs/fraudloop-logo.png" alt="FraudLoop logo" width="144" height="144">
</p>

<h1 align="center">FraudLoop</h1>

<p align="center"><strong>Real-time card fraud detection and MLOps</strong></p>

<p align="center">
  <a href="#run-the-demo">Run the demo</a> ·
  <a href="#what-the-replay-demonstrated">Model results</a> ·
  <a href="#measured-serving-performance">Benchmarks</a> ·
  <a href="#system-design">Architecture</a>
</p>

FraudLoop serves a versioned risk model, records each card transaction decision, and joins delayed fraud outcomes. When traffic shifts, it trains a challenger and promotes it only after it passes evaluation gates against the serving model on the same chronological holdout.

![Operations console showing transaction activity, model status, and scoring decisions](docs/console.png)

## Run the demo

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then clone the repository and start the demo.

```sh
git clone https://github.com/chiragdhunna/fraudloop.git
cd fraudloop
uv sync --locked
uv run sentinel demo --serve
```

Open the [operations console](http://127.0.0.1:8000) or the [interactive API reference](http://127.0.0.1:8000/docs). The first run trains the initial model, replays 76,000 shifted transactions with delayed feedback, evaluates a challenger, and seeds the console with recent traffic. State persists in `var/`. Use `uv run sentinel --state-dir var/another-demo demo --serve` for an independent run.

1. Click **Score sample** and select **High-velocity card testing** to send a synthetic event through the live API.
2. Open **Model registry** to see the two runs, promotion checks, and precision–recall curves against the logistic baseline.
3. Open **Drift & feedback** to compare the current PSI window with the shift that triggered retraining.

## What the replay demonstrated

The simulator injects roughly 0.17% fraud and introduces a shifted cohort with more low-value card-testing attempts. The candidate and incumbent below were evaluated on the **same 15,200 synthetic transactions**, including 31 fraud cases. Each model used its previously chosen threshold.

| Shifted holdout | Incumbent | Promoted candidate |
| --- | ---: | ---: |
| Fraud caught | 14 of 31 | **19 of 31** |
| Fraud recall | 45.2% | **61.3%** |
| Review precision | 5.0% | **95.0%** |
| Transactions sent to review | 278 | **20** |
| Average precision | 0.131 | **0.722** |
| Simulated policy cost per 1,000 events | $204.34 | **$121.05** |

The review policy chooses a threshold on validation data under a 1.2% review budget. The evaluation reports review precision, recall, false negatives, average precision, and cost under an illustrative $150 missed-fraud and $2 review policy. These results describe the seeded simulator. Generalization to real payment traffic remains unmeasured.

## Measured serving performance

A single Uvicorn process on a Windows laptop with an Intel Core i5-10300H processed **4,437 transactions per second at 92 ms p95** with two concurrent clients and 128 events per request. With 256-event requests sent serially, it processed **5,715 transactions per second at 54 ms p95**. These loopback measurements cover successful HTTP requests with inference and durable SQLite writes. The [benchmark table](docs/architecture.md#benchmark-method) includes higher-concurrency runs and their tail latency.

## System design

```mermaid
flowchart LR
    C[Card transaction] --> A[FastAPI score endpoint]
    A --> M[Active model bundle]
    A --> S[(SQLite decision log)]
    L[Delayed outcomes] --> S
    S --> W[Retraining worker]
    M --> W
    W --> E[Chronological evaluation]
    E --> G{Promotion gates}
    G -->|Pass| R[Atomic registry update]
    G -->|Fail| H[Rejected run evidence]
    R --> M
    A --> P[Prometheus]
    S --> D[Operations console]
```

- **Serving** — FastAPI single and batch scoring with up to 512 events per request. Stable event IDs make retries idempotent and preserve the original decision and model version.
- **Training** — Class-weighted histogram gradient boosting, a logistic benchmark, chronological evaluation with delayed-label cutoffs, and a validation-tuned review threshold.
- **Automation** — The worker checks population stability index and mature label volume, then evaluates a candidate against the incumbent. The registry records rejected runs, verifies model artifacts by SHA-256, and supports live rollback.
- **Observability** — The console shows serving activity and labeled outcomes. Prometheus exports request latency, errors, decision counts, and model readiness with example alert rules.

See the [architecture and runbook](docs/architecture.md) for the API contract, promotion rules, benchmark method, and rollback commands.

## Run the container stack

```sh
docker compose up --build -d
```

Compose initializes the demo, starts the scoring API and periodic retraining worker, and exposes [Prometheus](http://127.0.0.1:9090). The API and Prometheus ports bind to loopback. For local development on the host, run the worker in a second terminal with the same state directory as the API.

```sh
uv run sentinel worker --interval 60
```

## Verify

```sh
uv run --locked ruff check .
uv run --locked pytest
uv run --locked sentinel bench --batch-size 128 --requests 200 --concurrency 2
```

Run the benchmark against a demo or test state because it writes new scored transactions. [GitHub Actions](https://github.com/chiragdhunna/fraudloop/actions) runs the Windows and Ubuntu test matrix, builds the Python distribution, and checks the Docker Compose stack.
