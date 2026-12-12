import hashlib
import json
import sqlite3
from collections.abc import Iterable, Sequence
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import uuid4

import numpy as np

from sentinel.model import (
    ArtifactUnavailable,
    Bundle,
    Dataset,
    InsufficientData,
    feature_drift,
    fit,
    policy_metrics,
    save_bundle,
)
from sentinel.service import Scorer
from sentinel.settings import Settings
from sentinel.simulation import Sample, simulate
from sentinel.store import Registry, Store, epoch_us, from_epoch

HOUR_US = 3_600_000_000


def simulated_dataset(samples: Iterable[Sample]) -> Dataset:
    vectors, labels, events, observed = [], [], [], []
    for sample in samples:
        vectors.append(sample.transaction.features())
        labels.append(sample.label.is_fraud)
        events.append(epoch_us(sample.transaction.event_time))
        observed.append(epoch_us(sample.label.observed_at))
    return Dataset(
        np.asarray(vectors),
        np.asarray(labels, dtype=np.int64),
        np.asarray(events, dtype=np.int64),
        np.asarray(observed, dtype=np.int64),
    )


def labeled_dataset(rows: Sequence[sqlite3.Row]) -> Dataset:
    return Dataset(
        np.asarray([json.loads(row["features"]) for row in rows]),
        np.asarray([row["fraud"] for row in rows], dtype=np.int64),
        np.asarray([row["event_us"] for row in rows], dtype=np.int64),
        np.asarray([row["observed_us"] for row in rows], dtype=np.int64),
    )


class Workflow:
    def __init__(self, settings: Settings, store: Store, scorer: Scorer) -> None:
        self.settings = settings
        self.store = store
        self.scorer = scorer

    def train_and_register(
        self,
        *,
        data: Dataset,
        as_of: datetime,
        expected: Registry,
        champion: Bundle | None,
        source: str,
        context: dict,
    ) -> dict[str, Any]:
        version = f"fd-{as_of:%y%m%d}-{uuid4().hex[:6]}"
        bundle, report = fit(data, version, self.settings, champion)
        fingerprint = hashlib.sha256()
        for array in (data.features, data.labels, data.events, data.observed):
            fingerprint.update(array.tobytes())
        report["dataset"] = {
            **data.counts(),
            "event_start": from_epoch(int(data.events[0])).isoformat(),
            "event_end": from_epoch(int(data.events[-1])).isoformat(),
            "sha256": fingerprint.hexdigest(),
        }
        report["context"] = context
        promote = all(report["gates"].values())
        digest = save_bundle(self.settings.artifacts, bundle)
        try:
            self.store.register(
                version=version,
                digest=digest,
                report=report,
                source=source,
                promote=promote,
                expected=expected,
                as_of=as_of,
            )
        except Exception:
            # Check the committed state before removing an artifact after an interrupted write.
            if self.store.run(version) is None:
                (self.settings.artifacts / f"{version}.joblib").unlink(missing_ok=True)
            raise
        return {"outcome": "promoted" if promote else "rejected", "version": version, **report}

    def bootstrap(self, rows: int, seed: int, *, as_of: datetime | None = None) -> dict:
        expected = self.store.registry()
        if expected.champion is not None:
            return {"outcome": "skipped", "reason": "champion exists", "version": expected.champion}
        now = as_of or datetime.now(UTC)
        anchor = now.replace(hour=0, minute=0, second=0, microsecond=0)
        data = simulated_dataset(
            simulate(rows, seed=seed, prefix="bootstrap", start=anchor - timedelta(days=32))
        )
        return self.train_and_register(
            data=data,
            as_of=now,
            expected=expected,
            champion=None,
            source="bootstrap",
            context={"trigger": "bootstrap", "seed": seed, "synthetic": True},
        )

    def eligibility(self, as_of: datetime) -> dict[str, int]:
        return {
            "oldest": epoch_us(as_of - timedelta(days=self.settings.training_window_days)),
            "mature": epoch_us(as_of - timedelta(hours=self.settings.min_label_age_hours)),
            "as_of": epoch_us(as_of),
        }

    def drift(self, rows: Sequence[sqlite3.Row], champion: Bundle) -> dict:
        threshold = self.settings.drift_threshold
        if len(rows) < self.settings.min_drift_samples:
            return {
                "status": "collecting",
                "rows": len(rows),
                "threshold": threshold,
                "features": [],
            }
        sample = np.asarray([json.loads(row["features"]) for row in rows])
        features = feature_drift(champion.reference, sample)
        actionable = any(item["psi"] >= threshold for item in features)
        return {
            "status": "shift" if actionable else "stable",
            "rows": len(rows),
            "threshold": threshold,
            "features": features,
        }

    def cycle(self, *, force: bool = False, as_of: datetime | None = None) -> dict:
        now = as_of or datetime.now(UTC)
        expected = self.store.registry()
        if expected.champion is None:
            return {"outcome": "waiting", "reason": "bootstrap a champion first"}
        champion = self.scorer.load(expected.champion)
        window = self.eligibility(now)
        new_rows, new_fraud = self.store.available_labels(**window)
        drift = self.drift(self.store.recent(self.settings.drift_window), champion)
        context = {
            "trigger": "manual" if force else "feature_drift",
            "drift": drift,
            "new_mature_labels": new_rows,
            "new_fraud_labels": new_fraud,
        }
        if not force and (
            new_rows < self.settings.min_retrain_labels
            or new_fraud < self.settings.min_test_positives
        ):
            return {"outcome": "waiting", "reason": "insufficient new mature labels", **context}
        if not force and drift["status"] != "shift":
            return {"outcome": "waiting", "reason": "no actionable feature drift", **context}

        rows = self.store.training_rows(**window, limit=self.settings.max_training_rows)
        try:
            return self.train_and_register(
                data=labeled_dataset(rows),
                as_of=now,
                expected=expected,
                champion=champion,
                source="feedback",
                context=context,
            )
        except InsufficientData as error:
            return {"outcome": "waiting", "reason": str(error), **context}

    def rollback(self, version: str) -> dict:
        expected = self.store.registry()
        self.scorer.load(version)
        self.store.rollback(version, expected)
        return {"outcome": "rolled_back", "version": version, "previous": expected.champion}

    @staticmethod
    def traffic(rows: Sequence[sqlite3.Row]) -> list[dict]:
        if not rows:
            return []
        last = max(row["event_us"] for row in rows) // HOUR_US
        first = last - 23
        bins = [
            {"hour": from_epoch(hour * HOUR_US).isoformat(), "scored": 0, "reviewed": 0}
            for hour in range(first, last + 1)
        ]
        for row in rows:
            position = row["event_us"] // HOUR_US - first
            if 0 <= position < len(bins):
                bins[position]["scored"] += 1
                bins[position]["reviewed"] += row["action"] == "review"
        return bins

    def operations(self) -> dict:
        now = datetime.now(UTC)
        rows = self.store.recent(self.settings.drift_window)
        labeled = [row for row in rows if row["fraud"] is not None]
        registry = self.store.registry()
        model = self.store.run(registry.champion) if registry.champion else None
        health = "ready"
        try:
            champion = self.scorer.cached(registry.champion) if registry.champion else None
        except ArtifactUnavailable:
            champion = None
            health = "degraded"
        else:
            if champion is None:
                health = "awaiting_model"
        new_rows, new_fraud = self.store.available_labels(**self.eligibility(now))
        feedback_runs = self.store.history(limit=1, source="feedback")
        last_retraining = (
            {"version": feedback_runs[0]["version"], **feedback_runs[0]["report"]["context"]}
            if feedback_runs
            else None
        )
        return {
            "as_of": now,
            "health": health,
            "model": model,
            "transition": self.store.last_transition(),
            "last_retraining": last_retraining,
            "history": [
                {
                    "version": run["version"],
                    "source": run["source"],
                    "outcome": run["outcome"],
                    "as_of": from_epoch(run["as_of_us"]),
                    "gates": run["report"]["gates"],
                    "recall": run["report"]["holdout"]["recall"],
                    "average_precision": run["report"]["holdout"]["average_precision"],
                    "trigger": run["report"]["context"]["trigger"],
                }
                for run in self.store.history()
            ],
            "window": {
                "scored": len(rows),
                "capacity": self.settings.drift_window,
                "reviewed": sum(row["action"] == "review" for row in rows),
                "labeled": len(labeled),
                "feedback": policy_metrics(
                    np.asarray([row["fraud"] for row in labeled], dtype=np.int64),
                    np.asarray([row["action"] == "review" for row in labeled], dtype=bool),
                    self.settings,
                ),
            },
            "retraining": {
                "new_mature_labels": new_rows,
                "new_fraud_labels": new_fraud,
                "minimum_new_labels": self.settings.min_retrain_labels,
                "minimum_age_hours": self.settings.min_label_age_hours,
            },
            "drift": self.drift(rows, champion)
            if champion
            else {
                "status": "collecting",
                "rows": len(rows),
                "threshold": self.settings.drift_threshold,
                "features": [],
            },
            "traffic": self.traffic(rows),
            "recent": [
                {
                    "event_id": row["event_id"],
                    "event_time": from_epoch(row["event_us"]),
                    "amount_usd": row["amount"],
                    "action": row["action"],
                    "risk_score": row["score"],
                    "model_version": row["version"],
                    "is_fraud": None if row["fraud"] is None else bool(row["fraud"]),
                }
                for row in rows[:12]
            ],
        }
