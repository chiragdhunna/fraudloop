from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime, timedelta

import numpy as np

from sentinel.schema import Label, Transaction

FRAUD_RATE = 0.0017


@dataclass(frozen=True)
class Sample:
    transaction: Transaction
    label: Label


def simulate(
    rows: int,
    *,
    seed: int,
    prefix: str,
    start: datetime,
    days: int = 14,
    shifted: bool = False,
    varied_traffic: bool = False,
) -> Iterator[Sample]:
    """Generate event-time-ordered traffic with a reproducible, rare positive class."""
    rng = np.random.default_rng(seed)
    is_fraud = np.zeros(rows, dtype=bool)
    is_fraud[rng.choice(rows, size=round(rows * FRAUD_RATE), replace=False)] = True
    volume = rng.lognormal(3.65 if shifted else 3.30, 1.02, rows)
    velocity = rng.poisson(1.55 if shifted else 0.95, rows)
    spend = rng.lognormal(4.6 if shifted else 4.2, 1.15, rows)
    tenure = rng.lognormal(5.75, 1.35, rows)
    device = np.minimum(tenure, rng.lognormal(4.15 if shifted else 4.85, 1.7, rows))
    distance = rng.lognormal(3.05 if shifted else 2.60, 1.6, rows)
    risk = rng.beta(2.0 if shifted else 1.7, 7.0, rows)
    cross_border = rng.random(rows) < (0.12 if shifted else 0.07)
    present = rng.random(rows) < (0.38 if shifted else 0.58)
    delays = rng.integers(180, 18 * 60, rows)
    offsets = np.arange(rows) / rows
    if varied_traffic:
        offsets = np.interp(
            offsets,
            [0, 0.09, 0.15, 0.29, 0.43, 0.67, 0.83, 0.95, 1],
            [0, 0.12, 0.28, 0.40, 0.48, 0.60, 0.71, 0.87, 1],
        )

    # Legitimate travelers and bursts overlap with the suspicious feature ranges.
    travelers = rng.random(rows) < 0.018
    cross_border[travelers] = True
    distance[travelers] *= 16
    device[travelers] *= 0.20
    bursts = rng.random(rows) < 0.012
    velocity[bursts] += rng.integers(3, 10, np.count_nonzero(bursts))
    device[bursts] *= 0.12

    for index in np.flatnonzero(is_fraud):
        archetype = rng.random()
        if shifted and archetype < 0.72:
            # Low-value bursts against risky merchants dominate the shifted cohort.
            volume[index] = rng.lognormal(2.05, 0.6)
            velocity[index] += rng.integers(4, 14)
            risk[index] = rng.beta(6, 3)
            device[index] *= 0.10
            present[index] = False
        elif archetype < 0.90:
            volume[index] *= rng.uniform(3.5, 9.0)
            risk[index] = rng.beta(4, 3)
            distance[index] *= rng.uniform(12, 40)
            device[index] *= 0.035
            cross_border[index] = rng.random() < 0.72
            present[index] = rng.random() < 0.08
        else:
            risk[index] = rng.beta(3, 5)
            velocity[index] += rng.integers(1, 4)
            present[index] = False

    for index, fraud in enumerate(is_fraud):
        event_id = f"{prefix}-{index:07d}"
        event_time = start + timedelta(days=days * float(offsets[index]))
        observed_at = event_time + timedelta(minutes=int(delays[index]))
        yield Sample(
            transaction=Transaction(
                event_id=event_id,
                event_time=event_time,
                amount_usd=round(float(np.clip(volume[index], 0.25, 100_000)), 2),
                transactions_1h=int(velocity[index]),
                spend_24h_usd=round(float(np.clip(spend[index], 0, 1_000_000)), 2),
                account_age_days=int(min(tenure[index], 36_600)),
                device_age_days=int(min(device[index], 36_600)),
                distance_km=round(float(np.clip(distance[index], 0, 25_000)), 2),
                merchant_risk=round(float(risk[index]), 5),
                cross_border=bool(cross_border[index]),
                card_present=bool(present[index]),
            ),
            label=Label(event_id=event_id, is_fraud=bool(fraud), observed_at=observed_at),
        )
