import os
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    state_dir: Path = field(
        default_factory=lambda: Path(os.environ.get("SENTINEL_STATE_DIR", "var"))
    )
    api_key: str | None = field(default_factory=lambda: os.environ.get("SENTINEL_API_KEY") or None)
    alert_budget: float = 0.012
    missed_fraud_cost: float = 150.0
    review_cost: float = 2.0
    drift_threshold: float = 0.20
    drift_window: int = 5_000
    min_drift_samples: int = 500
    min_retrain_labels: int = 12_000
    min_training_positives: int = 45
    min_validation_positives: int = 10
    min_test_positives: int = 10
    min_heldout_recall: float = 0.35
    min_label_age_hours: int = 24
    training_window_days: int = 60
    max_training_rows: int = 200_000

    @property
    def database(self) -> Path:
        return self.state_dir / "sentinel.sqlite3"

    @property
    def artifacts(self) -> Path:
        return self.state_dir / "models"
