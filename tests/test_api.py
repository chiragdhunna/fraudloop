from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import UTC, datetime, timedelta, timezone
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from sentinel.api import create_app
from sentinel.schema import BATCH_LIMIT, Transaction
from sentinel.settings import Settings
from sentinel.simulation import simulate


@pytest.fixture
def transaction() -> Transaction:
    return next(
        simulate(
            1, seed=7, prefix=f"test-{uuid4().hex}", start=datetime.now(UTC) - timedelta(days=1)
        )
    ).transaction


def test_uninitialized_api_remains_live(tmp_path, transaction):
    settings = Settings(state_dir=tmp_path, api_key=None)
    with TestClient(create_app(settings)) as client:
        assert client.get("/healthz").status_code == 200
        assert client.get("/readyz").status_code == 503
        assert client.post("/v1/score", json=transaction.model_dump(mode="json")).status_code == 503
        assert client.get("/v1/operations").json()["health"] == "awaiting_model"
        assert "sentinel_model_ready 0.0" in client.get("/metrics").text


def test_authorization_and_idempotent_scoring(lifecycle, transaction):
    settings = replace(lifecycle.workflow.settings, api_key="test-key")
    with TestClient(create_app(settings)) as client:
        payload = transaction.model_dump(mode="json")
        assert client.post("/v1/score", json=payload).status_code == 401
        headers = {"Authorization": "Bearer test-key"}
        first = client.post("/v1/score", json=payload, headers=headers)
        assert first.status_code == 200
        assert first.json()["replayed"] is False
        offset = timezone(timedelta(hours=5, minutes=30))
        payload["event_time"] = transaction.event_time.astimezone(offset).isoformat()
        retry = client.post("/v1/score", json=payload, headers=headers)
        assert retry.json() == first.json() | {"replayed": True}
        payload["amount_usd"] += 10
        assert client.post("/v1/score", json=payload, headers=headers).status_code == 409
        metrics = client.get("/metrics").text
        assert "sentinel_model_ready 1.0" in metrics
        assert "sentinel_replayed_transactions_total 1.0" in metrics


def test_scoring_batch_validation_order_and_atomic_conflict(lifecycle, transaction):
    settings = lifecycle.workflow.settings
    with TestClient(create_app(settings)) as client:
        first = transaction.model_dump(mode="json")
        second = first | {"event_id": f"{first['event_id']}-2"}
        bad = first | {"event_id": "invalid", "amount_usd": -1}
        assert (
            client.post("/v1/score/batch", json={"transactions": [first, first]}).status_code == 422
        )
        assert (
            client.post("/v1/score/batch", json={"transactions": [first, bad]}).status_code == 422
        )
        assert (
            client.post(
                "/v1/score/batch", json={"transactions": [first] * (BATCH_LIMIT + 1)}
            ).status_code
            == 422
        )
        response = client.post("/v1/score/batch", json={"transactions": [second, first]})
        assert response.status_code == 200
        assert [row["event_id"] for row in response.json()] == [
            second["event_id"],
            first["event_id"],
        ]
        assert len({row["model_version"] for row in response.json()}) == 1
        assert all(not row["replayed"] for row in response.json())
        third = first | {"event_id": f"{first['event_id']}-3"}
        changed = second | {"amount_usd": 17.23}
        assert (
            client.post("/v1/score/batch", json={"transactions": [third, changed]}).status_code
            == 409
        )
        assert client.post("/v1/score", json=third).json()["replayed"] is False


def test_labels_require_scored_ids_and_are_immutable(lifecycle, transaction):
    payload = transaction.model_dump(mode="json")
    observed = (transaction.event_time + timedelta(hours=8)).isoformat()
    label = {"event_id": transaction.event_id, "is_fraud": True, "observed_at": observed}
    with TestClient(create_app(lifecycle.workflow.settings)) as client:
        assert client.post("/v1/score", json=payload).status_code == 200
        invalid = label | {"observed_at": (transaction.event_time - timedelta(hours=1)).isoformat()}
        assert client.post("/v1/labels/batch", json={"labels": [invalid]}).status_code == 422
        unknown = label | {"event_id": "unknown"}
        assert client.post("/v1/labels/batch", json={"labels": [label, unknown]}).status_code == 404
        assert client.post("/v1/labels/batch", json={"labels": [label]}).json() == {
            "accepted": 1,
            "replayed": 0,
        }
        assert client.post("/v1/labels/batch", json={"labels": [label]}).json() == {
            "accepted": 0,
            "replayed": 1,
        }
        assert (
            client.post(
                "/v1/labels/batch", json={"labels": [label | {"is_fraud": False}]}
            ).status_code
            == 409
        )


def test_concurrent_retries_write_one_decision(lifecycle, transaction):
    scorer = lifecycle.workflow.scorer
    with ThreadPoolExecutor(max_workers=6) as pool:
        batches = list(pool.map(scorer.score, [[transaction]] * 6))
    assert sum(not batch[0].replayed for batch in batches) == 1
    assert len({batch[0].scored_at for batch in batches}) == 1
