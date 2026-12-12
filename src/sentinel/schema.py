from datetime import UTC, datetime
from math import cos, log1p, sin, tau
from typing import Annotated, Literal, Self

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, StringConstraints, model_validator

EventId = Annotated[str, StringConstraints(min_length=1, max_length=96, pattern=r"^[\w.:-]+$")]
RiskAction = Literal["approve", "review"]
BATCH_LIMIT = 512
FEATURE_NAMES = (
    "log_amount",
    "transactions_1h",
    "log_spend_24h",
    "log_account_age",
    "log_device_age",
    "log_distance",
    "merchant_risk",
    "cross_border",
    "card_present",
    "hour_sin",
    "hour_cos",
)


class Transaction(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    event_id: EventId
    event_time: AwareDatetime
    amount_usd: float = Field(gt=0, le=100_000)
    transactions_1h: int = Field(ge=0, le=1_000)
    spend_24h_usd: float = Field(ge=0, le=1_000_000)
    account_age_days: int = Field(ge=0, le=36_600)
    device_age_days: int = Field(ge=0, le=36_600)
    distance_km: float = Field(ge=0, le=25_000)
    merchant_risk: float = Field(ge=0, le=1)
    cross_border: bool
    card_present: bool

    def features(self) -> tuple[float, ...]:
        event_time = self.event_time.astimezone(UTC)
        hour = tau * (event_time.hour * 60 + event_time.minute) / (24 * 60)
        return (
            log1p(self.amount_usd),
            float(self.transactions_1h),
            log1p(self.spend_24h_usd),
            log1p(self.account_age_days),
            log1p(self.device_age_days),
            log1p(self.distance_km),
            self.merchant_risk,
            float(self.cross_border),
            float(self.card_present),
            sin(hour),
            cos(hour),
        )


class Label(BaseModel):
    model_config = ConfigDict(extra="forbid")

    event_id: EventId
    is_fraud: bool = Field(strict=True)
    observed_at: AwareDatetime


class Batch(BaseModel):
    @staticmethod
    def require_unique(items: list[Transaction] | list[Label]) -> None:
        if len({item.event_id for item in items}) != len(items):
            raise ValueError("event_id must be unique within a batch")


class ScoreBatch(Batch):
    transactions: list[Transaction] = Field(min_length=1, max_length=BATCH_LIMIT)

    @model_validator(mode="after")
    def check_ids(self) -> Self:
        self.require_unique(self.transactions)
        return self


class LabelBatch(Batch):
    labels: list[Label] = Field(min_length=1, max_length=BATCH_LIMIT)

    @model_validator(mode="after")
    def check_ids(self) -> Self:
        self.require_unique(self.labels)
        return self


class Decision(BaseModel):
    event_id: EventId
    model_version: str
    risk_score: float
    threshold: float
    action: RiskAction
    scored_at: datetime
    replayed: bool = False
