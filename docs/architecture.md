# Architecture and runbook

## Serving contract

| Method and path | Contract |
| --- | --- |
| `GET /healthz` | Confirms the HTTP process is responding |
| `GET /readyz` | Returns the serving model version or HTTP 503 |
| `POST /v1/score` | Scores one event |
| `POST /v1/score/batch` | Scores up to 512 distinct events in input order |
| `POST /v1/labels/batch` | Attaches up to 512 observed outcomes atomically |
| `GET /v1/operations` | Returns live windows, active model evidence, and recent training runs |
| `GET /metrics` | Exposes the Prometheus metrics |

The [interactive OpenAPI reference](http://127.0.0.1:8000/docs) describes every field. Try this transaction in `POST /v1/score`, changing the event ID when you want a fresh decision.

```json
{
  "event_id": "walkthrough-001",
  "event_time": "2026-12-12T12:00:00Z",
  "amount_usd": 7.40,
  "transactions_1h": 17,
  "spend_24h_usd": 98.10,
  "account_age_days": 400,
  "device_age_days": 1,
  "distance_km": 63,
  "merchant_risk": 0.91,
  "cross_border": false,
  "card_present": false
}
```

Scoring returns the event ID, model version, risk score, threshold, decision, scoring time, and replay flag. `review` means flag the event for human review. The score ranks risk and the training weights make it unsuitable as a calibrated fraud probability.

A retry with equivalent inputs returns the persisted result with `replayed: true`, even after a model change. Reusing the ID with different data returns HTTP 409. Validation rejects duplicate IDs within a batch. SQLite WAL and a transaction-level conflict check guard concurrent writes, and the API acknowledges new decisions after the transaction commits. New events within one request use a single model snapshot.

Feedback carries `event_id`, `is_fraud`, and an `observed_at` timestamp between the event and the time of receipt. The endpoint returns HTTP 404 for an unscored event and HTTP 409 for a conflicting outcome. Repeating an identical outcome is safe.

Set `SENTINEL_API_KEY` to require a bearer token on the scoring and feedback endpoints. The reference deployment exposes the dashboard and operational read endpoints on loopback. Keep the state directory private. The model loader accepts registered joblib bundles whose checksums match the registry, and joblib deserialization requires trusted artifact storage.

## Training and promotion

1. The simulator generates labeled events over time with a configured fraud rate of 0.17%. The seeded shift changes legitimate transaction patterns and increases low-value card-testing fraud. The application stores engineered features and joins separately received fraud outcomes by event ID.
2. The retraining worker selects labeled events from the last 60 days, up to 200,000 rows, at least 24 hours old. It considers only labels received by the training snapshot. It sorts by event time and takes chronological 60% / 20% / 20% splits. It removes training and validation rows whose labels were observed at or after the next split began.
3. Training fits histogram gradient boosting with square-root balanced sample weights and a class-weighted logistic baseline. Each threshold minimizes modeled decision cost within a 1.2% validation review budget, keeping tied scores together. Holdout rows are used for evaluation.
4. The same holdout scores the candidate, the logistic baseline, and the incumbent if one exists. The candidate needs at least 35% recall and no more than 1.8% held-out review volume. Relative to the incumbent, recall can fall by at most 5 percentage points, average precision by at most 0.03, and modeled cost cannot increase.
5. Each run records its dataset fingerprint, split sizes, policy, reference comparison, gates, and artifact checksum. The registry checks its revision before accepting a run so a concurrent promotion or rollback cannot be overwritten. A passed run updates the champion pointer in the same SQLite transaction. The API loads the new bundle on the next request for new events.

The worker triggers when at least one feature reaches PSI 0.20 over the most recent 5,000 scored events, with at least 500 observations. It also requires 12,000 new mature labels and at least 10 new fraud outcomes. PSI uses the active model’s frozen training bins. New mature labels include labels received since the last feedback run and previously received labels whose events crossed the maturity cutoff. A completed evaluation advances this comparison point whether the candidate passes or fails.

The labeled decision window reports coverage alongside observed recall. The simulator supplies outcomes for both approved and reviewed events. A real feedback pipeline must account for unresolved events, selection bias, and chargeback attribution before treating observed recall as population recall.

## Operating the system

```sh
uv run sentinel status
uv run sentinel retrain
uv run sentinel retrain --force
uv run sentinel rollback <previously-promoted-version>
```

`retrain --force` bypasses drift and new-label triggers. The data-support and promotion checks still apply. Rollback validates a previously promoted artifact, updates the active pointer, and appends a transition to the registry. Use `status` to locate versions and compare evidence. Compose users can replace `uv run sentinel` with `docker compose exec api sentinel`.

Prometheus collects request counters and latency histograms by endpoint. Transactions and feedback use finite labels for decision and outcome. The included rules detect unavailability, sustained p95 above 200 ms, and sustained server errors. The local stack exposes rule state through Prometheus.

SQLite WAL, local artifacts, and one serving process keep this deployment reproducible on one machine. Multiple hosts require a shared transactional event store, coordinated registry, durable artifact storage, and a front door with transport security and separate access policies. Review capacity, cost assumptions, drift thresholds, and feedback attribution would need to be validated on the intended traffic.

## Benchmark method

```sh
uv run sentinel --state-dir var/bench demo
uv run sentinel --state-dir var/bench serve --port 8001 --no-access-log
# In a second terminal
uv run sentinel bench --url http://127.0.0.1:8001 --batch-size 128 --requests 200 --concurrency 2
```

The load client prepares synthetic inputs outside the timer, warms the endpoint with a separate batch, and sends unique IDs over HTTP. Timing covers encoding, validation, inference, durable writes, and response decoding. The report gives successful transactions per wall-clock second and client-observed p50, p95, and p99 per request. Batch size and concurrency are explicit so throughput and tail latency can be compared together.

| Batch size | Concurrent clients | Scored events | Transactions/s | p50 | p95 | p99 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 2 | 25,600 | 4,437 | 54.64 ms | 91.89 ms | 112.60 ms |
| 256 | 1 | 30,720 | 5,715 | 44.28 ms | 53.74 ms | 56.07 ms |
| 128 | 4 | 30,720 | 3,438 | 142.51 ms | 230.94 ms | 280.47 ms |
| 128 | 8 | 30,720 | 4,405 | 213.05 ms | 396.05 ms | 447.68 ms |

These are individual runs with one local Uvicorn process on a Windows laptop with an Intel Core i5-10300H and Python 3.12.10. The client and server shared the host, and runs wrote into the same benchmark database. The results show where higher concurrency exceeded the 200 ms objective on this machine. A multi-host deployment and sustained production load remain unmeasured.
