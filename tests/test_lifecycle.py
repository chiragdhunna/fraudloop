from dataclasses import replace

import pytest
from fastapi.testclient import TestClient

from sentinel.api import create_app
from sentinel.service import Scorer
from sentinel.store import Conflict, Registry
from sentinel.workflow import Workflow


def test_demo_retrains_and_promotes(lifecycle):
    result = lifecycle.result
    workflow = lifecycle.workflow
    assert result["outcome"] == "ready"
    promoted = result["retraining"]
    assert promoted["outcome"] == "promoted"
    assert workflow.store.registry().champion == promoted["version"]
    assert promoted["context"]["drift"]["status"] == "shift"
    assert promoted["context"]["new_mature_labels"] == 76_000
    assert all(promoted["gates"].values())
    incumbent = promoted["incumbent_holdout"]
    candidate = promoted["holdout"]
    assert candidate["fraud"] == incumbent["fraud"] >= 10
    assert candidate["recall"] > incumbent["recall"]
    assert candidate["average_precision"] > incumbent["average_precision"]
    assert candidate["reviewed"] < incumbent["reviewed"]
    registered = workflow.store.run(promoted["version"])
    assert registered["report"]["dataset"]["rows"] == 76_000
    assert registered["report"]["dataset"]["fraud"] == 129
    assert len(registered["report"]["dataset"]["sha256"]) == 64
    assert len(registered["digest"]) == 64
    assert workflow.cycle()["outcome"] == "waiting"


def test_rejection_records_evidence_and_preserves_champion(isolated_workflow):
    store = isolated_workflow.store
    previous = store.registry()
    strict = replace(isolated_workflow.settings, min_heldout_recall=1.0)
    workflow = Workflow(strict, store, Scorer(strict, store))
    rejected = workflow.cycle(force=True)
    assert rejected["outcome"] == "rejected"
    assert rejected["gates"]["minimum_holdout_recall"] is False
    assert store.registry().champion == previous.champion
    assert store.registry().generation == previous.generation + 1
    assert store.run(rejected["version"])["outcome"] == "rejected"
    with pytest.raises(Conflict):
        workflow.rollback(rejected["version"])


def test_rollback_hot_reloads_without_changing_stored_decisions(isolated_workflow):
    workflow = isolated_workflow
    active = workflow.store.registry().champion
    original = workflow.store.history(source="bootstrap")[0]["version"]
    stored = workflow.store.recent(1)[0]
    with TestClient(create_app(workflow.settings)) as client:
        assert client.get("/readyz").json()["model_version"] == active
        assert workflow.rollback(original)["previous"] == active
        assert client.get("/readyz").json()["model_version"] == original
        assert workflow.store.last_transition()["action"] == "rollback"
    unchanged = workflow.store.recent(1)[0]
    assert dict(unchanged) == dict(stored)


def test_stale_promotion_cannot_overwrite_registry(isolated_workflow):
    workflow = isolated_workflow
    previous = workflow.store.registry()
    original = workflow.store.history(source="bootstrap")[0]["version"]
    workflow.rollback(original)
    with pytest.raises(Conflict, match="registry changed"):
        workflow.store.rollback(previous.champion, previous)
    assert workflow.store.registry() == Registry(previous.generation + 1, original)


def test_corrupt_artifact_fails_closed_on_cold_start(isolated_workflow):
    version = isolated_workflow.store.registry().champion
    artifact = isolated_workflow.settings.artifacts / f"{version}.joblib"
    with artifact.open("ab") as handle:
        handle.write(b"tampered")
    with TestClient(create_app(isolated_workflow.settings)) as client:
        assert client.get("/healthz").status_code == 200
        result = client.get("/readyz")
        assert result.status_code == 503
        assert "integrity" in result.json()["detail"]
        assert client.get("/v1/operations").json()["health"] == "degraded"
