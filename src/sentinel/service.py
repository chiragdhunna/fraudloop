import hashlib
from datetime import UTC, datetime
from threading import Lock

import numpy as np

from sentinel.model import ArtifactUnavailable, Bundle, load_bundle
from sentinel.schema import Decision, Transaction
from sentinel.settings import Settings
from sentinel.store import ScoredEvent, Store, epoch_us


class Scorer:
    def __init__(self, settings: Settings, store: Store) -> None:
        self.settings = settings
        self.store = store
        self._bundle: Bundle | None = None
        self._lock = Lock()

    def load(self, version: str) -> Bundle:
        run = self.store.run(version)
        if run is None:
            raise ArtifactUnavailable(f"model {version} is not registered")
        return load_bundle(self.settings.artifacts, version, run["digest"])

    def active(self) -> Bundle:
        return self.cached(self.store.registry().champion)

    def cached(self, version: str | None) -> Bundle:
        with self._lock:
            if version is None:
                raise ArtifactUnavailable("no champion has been promoted")
            if self._bundle is None or self._bundle.version != version:
                self._bundle = self.load(version)
            return self._bundle

    def score(self, transactions: list[Transaction]) -> list[Decision]:
        digests = {}
        for transaction in transactions:
            canonical = transaction.model_copy(
                update={"event_time": transaction.event_time.astimezone(UTC)}
            )
            digests[transaction.event_id] = hashlib.sha256(
                canonical.model_dump_json().encode()
            ).hexdigest()
        decisions = self.store.existing(digests)
        pending = [tx for tx in transactions if tx.event_id not in decisions]
        if pending:
            bundle = self.active()
            features = [tx.features() for tx in pending]
            scores = bundle.predict(np.asarray(features))
            now = datetime.now(UTC)
            scored = [
                ScoredEvent(
                    decision=Decision(
                        event_id=tx.event_id,
                        model_version=bundle.version,
                        risk_score=float(score),
                        threshold=bundle.threshold,
                        action="review" if score >= bundle.threshold else "approve",
                        scored_at=now,
                    ),
                    digest=digests[tx.event_id],
                    event_us=epoch_us(tx.event_time),
                    amount=tx.amount_usd,
                    features=vector,
                )
                for tx, vector, score in zip(pending, features, scores, strict=True)
            ]
            decisions.update(self.store.save_decisions(scored))
        return [decisions[tx.event_id] for tx in transactions]
