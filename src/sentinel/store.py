import json
import sqlite3
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from threading import Lock
from typing import Any

from sentinel.schema import Decision, Label


class Conflict(ValueError):
    """An immutable event or registry revision conflicts with this write."""


class UnknownEvent(ValueError):
    """A label refers to an event that has not yet been scored."""


class InvalidLabel(ValueError):
    """A label was observed before its corresponding event."""


def epoch_us(value: datetime) -> int:
    return round(value.timestamp() * 1_000_000)


def from_epoch(value: int) -> datetime:
    return datetime.fromtimestamp(value / 1_000_000, UTC)


@dataclass(frozen=True)
class ScoredEvent:
    decision: Decision
    digest: str
    event_us: int
    amount: float
    features: tuple[float, ...]


@dataclass(frozen=True)
class Registry:
    generation: int
    champion: str | None


class Store:
    def __init__(self, path: Path) -> None:
        self.path = path
        self._writer = Lock()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript("""
                CREATE TABLE IF NOT EXISTS events (
                    event_id TEXT PRIMARY KEY,
                    digest TEXT NOT NULL,
                    event_us INTEGER NOT NULL,
                    amount REAL NOT NULL,
                    features TEXT NOT NULL,
                    version TEXT NOT NULL,
                    score REAL NOT NULL,
                    threshold REAL NOT NULL,
                    action TEXT NOT NULL,
                    scored_us INTEGER NOT NULL
                );
                CREATE INDEX IF NOT EXISTS events_scored ON events(scored_us DESC, event_id DESC);
                CREATE INDEX IF NOT EXISTS events_time ON events(event_us DESC, event_id DESC);
                CREATE TABLE IF NOT EXISTS labels (
                    event_id TEXT PRIMARY KEY REFERENCES events(event_id),
                    fraud INTEGER NOT NULL CHECK (fraud IN (0, 1)),
                    observed_us INTEGER NOT NULL,
                    received_us INTEGER NOT NULL
                );
                CREATE TABLE IF NOT EXISTS runs (
                    version TEXT PRIMARY KEY,
                    digest TEXT NOT NULL,
                    outcome TEXT NOT NULL CHECK (outcome IN ('promoted', 'rejected')),
                    source TEXT NOT NULL CHECK (source IN ('bootstrap', 'feedback')),
                    as_of_us INTEGER NOT NULL,
                    report TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS transitions (
                    revision INTEGER PRIMARY KEY,
                    version TEXT NOT NULL REFERENCES runs(version),
                    action TEXT NOT NULL CHECK (action IN ('promote', 'rollback')),
                    changed_us INTEGER NOT NULL
                );
                CREATE TABLE IF NOT EXISTS registry (
                    singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
                    generation INTEGER NOT NULL,
                    champion TEXT REFERENCES runs(version)
                );
                INSERT OR IGNORE INTO registry VALUES (1, 0, NULL);
            """)

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        db = sqlite3.connect(self.path, timeout=15)
        db.row_factory = sqlite3.Row
        try:
            db.execute("PRAGMA foreign_keys=ON")
            with db:
                yield db
        finally:
            db.close()

    @contextmanager
    def write(self) -> Iterator[sqlite3.Connection]:
        # SQLite serializes writes across processes. Queue local requests before opening
        # the transaction so they do not spend latency on SQLite's lock backoff.
        with self._writer, self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            yield db

    @staticmethod
    def registry_in(db: sqlite3.Connection) -> Registry:
        row = db.execute("SELECT generation, champion FROM registry WHERE singleton = 1").fetchone()
        return Registry(row["generation"], row["champion"])

    def registry(self) -> Registry:
        with self.connect() as db:
            return self.registry_in(db)

    @staticmethod
    def decision(row: sqlite3.Row, *, replayed: bool = False) -> Decision:
        return Decision(
            event_id=row["event_id"],
            model_version=row["version"],
            risk_score=row["score"],
            threshold=row["threshold"],
            action=row["action"],
            scored_at=from_epoch(row["scored_us"]),
            replayed=replayed,
        )

    @staticmethod
    def select_events(db: sqlite3.Connection, ids: Sequence[str]) -> dict[str, sqlite3.Row]:
        if not ids:
            return {}
        placeholders = ", ".join("?" for _ in ids)
        return {
            row["event_id"]: row
            for row in db.execute(f"SELECT * FROM events WHERE event_id IN ({placeholders})", ids)
        }

    def existing(self, digests: dict[str, str]) -> dict[str, Decision]:
        with self.connect() as db:
            rows = self.select_events(db, tuple(digests))
        self.check_digests(rows, digests)
        return {event_id: self.decision(row, replayed=True) for event_id, row in rows.items()}

    @staticmethod
    def check_digests(rows: dict[str, sqlite3.Row], digests: dict[str, str]) -> None:
        for event_id, row in rows.items():
            if digests[event_id] != row["digest"]:
                raise Conflict(f"{event_id} was already scored with a different transaction")

    def save_decisions(self, scored: list[ScoredEvent]) -> dict[str, Decision]:
        if not scored:
            return {}
        digests = {event.decision.event_id: event.digest for event in scored}
        with self.write() as db:
            existing = self.select_events(db, tuple(digests))
            self.check_digests(existing, digests)
            pending = [event for event in scored if event.decision.event_id not in existing]
            db.executemany(
                "INSERT INTO events VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [
                    (
                        event.decision.event_id,
                        event.digest,
                        event.event_us,
                        event.amount,
                        json.dumps(event.features, separators=(",", ":")),
                        event.decision.model_version,
                        event.decision.risk_score,
                        event.decision.threshold,
                        event.decision.action,
                        epoch_us(event.decision.scored_at),
                    )
                    for event in pending
                ],
            )
        result = {event_id: self.decision(row, replayed=True) for event_id, row in existing.items()}
        result.update((event.decision.event_id, event.decision) for event in pending)
        return result

    def save_labels(self, labels: list[Label], now: datetime) -> dict[str, int]:
        ids = [label.event_id for label in labels]
        placeholders = ", ".join("?" for _ in ids)
        received_us = epoch_us(now)
        with self.write() as db:
            events = self.select_events(db, ids)
            known = {
                row["event_id"]: row
                for row in db.execute(
                    f"SELECT * FROM labels WHERE event_id IN ({placeholders})", ids
                )
            }
            pending = []
            for label in labels:
                if label.event_id not in events:
                    raise UnknownEvent(f"{label.event_id} has no scored transaction")
                observed_us = epoch_us(label.observed_at)
                if not events[label.event_id]["event_us"] <= observed_us <= received_us:
                    raise InvalidLabel("observed_at must be between event_time and receipt")
                if previous := known.get(label.event_id):
                    if (previous["fraud"], previous["observed_us"]) != (
                        label.is_fraud,
                        observed_us,
                    ):
                        raise Conflict(f"{label.event_id} already has a different label")
                else:
                    pending.append((label.event_id, label.is_fraud, observed_us, received_us))
            db.executemany("INSERT INTO labels VALUES (?, ?, ?, ?)", pending)
        return {"accepted": len(pending), "replayed": len(known)}

    def training_rows(
        self, *, oldest: int, mature: int, as_of: int, limit: int
    ) -> list[sqlite3.Row]:
        with self.connect() as db:
            rows = db.execute(
                """
                SELECT e.event_us, e.features, l.fraud, l.observed_us
                FROM events AS e JOIN labels AS l USING (event_id)
                WHERE e.event_us BETWEEN ? AND ? AND l.received_us <= ?
                ORDER BY e.event_us DESC, e.event_id DESC
                LIMIT ?
                """,
                (oldest, mature, as_of, limit),
            ).fetchall()
        return rows[::-1]

    def available_labels(self, *, oldest: int, mature: int, as_of: int) -> tuple[int, int]:
        with self.connect() as db:
            previous = db.execute(
                "SELECT MAX(as_of_us) FROM runs WHERE source = 'feedback'"
            ).fetchone()[0]
            row = db.execute(
                """
                SELECT COUNT(*), COALESCE(SUM(l.fraud), 0)
                FROM events AS e JOIN labels AS l USING (event_id)
                WHERE e.event_us BETWEEN ? AND ? AND l.received_us <= ?
                    AND (l.received_us > ? OR e.event_us > ?)
                """,
                (
                    oldest,
                    mature,
                    as_of,
                    previous or 0,
                    previous - (as_of - mature) if previous is not None else 0,
                ),
            ).fetchone()
        return row[0], row[1]

    def recent(self, limit: int) -> list[sqlite3.Row]:
        with self.connect() as db:
            return db.execute(
                """
                SELECT e.*, l.fraud FROM events AS e LEFT JOIN labels AS l USING (event_id)
                ORDER BY e.scored_us DESC, e.event_id DESC LIMIT ?
                """,
                (limit,),
            ).fetchall()

    def run(self, version: str) -> dict[str, Any] | None:
        with self.connect() as db:
            row = db.execute("SELECT * FROM runs WHERE version = ?", (version,)).fetchone()
        return self.decode_run(row) if row else None

    @staticmethod
    def decode_run(row: sqlite3.Row) -> dict[str, Any]:
        result = dict(row)
        result["report"] = json.loads(row["report"])
        return result

    def history(self, limit: int = 10, *, source: str | None = None) -> list[dict[str, Any]]:
        with self.connect() as db:
            rows = db.execute(
                """
                SELECT * FROM runs WHERE (? IS NULL OR source = ?)
                ORDER BY as_of_us DESC, rowid DESC LIMIT ?
                """,
                (source, source, limit),
            ).fetchall()
        return [self.decode_run(row) for row in rows]

    def last_transition(self) -> dict[str, Any] | None:
        with self.connect() as db:
            row = db.execute("SELECT * FROM transitions ORDER BY revision DESC LIMIT 1").fetchone()
        return dict(row) if row else None

    def register(
        self,
        *,
        version: str,
        digest: str,
        report: dict[str, Any],
        source: str,
        promote: bool,
        expected: Registry,
        as_of: datetime,
    ) -> None:
        with self.write() as db:
            if self.registry_in(db) != expected:
                raise Conflict(
                    "registry changed during training, run again against the new champion"
                )
            db.execute(
                "INSERT INTO runs VALUES (?, ?, ?, ?, ?, ?)",
                (
                    version,
                    digest,
                    "promoted" if promote else "rejected",
                    source,
                    epoch_us(as_of),
                    json.dumps(report, allow_nan=False),
                ),
            )
            if promote:
                db.execute(
                    "INSERT INTO transitions VALUES (?, ?, 'promote', ?)",
                    (expected.generation + 1, version, epoch_us(datetime.now(UTC))),
                )
            db.execute(
                "UPDATE registry SET generation = ?, champion = ? WHERE singleton = 1",
                (expected.generation + 1, version if promote else expected.champion),
            )

    def rollback(self, version: str, expected: Registry) -> None:
        with self.write() as db:
            if self.registry_in(db) != expected:
                raise Conflict("registry changed during rollback, retry against the new champion")
            row = db.execute("SELECT outcome FROM runs WHERE version = ?", (version,)).fetchone()
            if row is None or row["outcome"] != "promoted" or version == expected.champion:
                raise Conflict("rollback requires a previously promoted, inactive version")
            db.execute(
                "INSERT INTO transitions VALUES (?, ?, 'rollback', ?)",
                (expected.generation + 1, version, epoch_us(datetime.now(UTC))),
            )
            db.execute(
                "UPDATE registry SET generation = ?, champion = ? WHERE singleton = 1",
                (expected.generation + 1, version),
            )
