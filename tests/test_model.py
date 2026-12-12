from dataclasses import replace

import numpy as np
import pytest

from sentinel.model import (
    Dataset,
    InsufficientData,
    choose_threshold,
    drift_reference,
    feature_drift,
    temporal_split,
)
from sentinel.schema import FEATURE_NAMES
from sentinel.settings import Settings


def test_temporal_split_excludes_labels_from_later_partitions():
    events = np.arange(200)
    data = Dataset(
        np.zeros((200, len(FEATURE_NAMES))),
        (events % 7 == 0).astype(int),
        events,
        events + 11,
    )
    settings = replace(
        Settings(), min_training_positives=2, min_validation_positives=2, min_test_positives=2
    )
    train, validation, holdout = temporal_split(data, settings)
    assert train.events[-1] == 108
    assert validation.events[0] == 120
    assert validation.events[-1] == 148
    assert holdout.events[0] == 160
    assert train.observed.max() < validation.events.min()
    assert validation.observed.max() < holdout.events.min()


def test_insufficient_fraud_support_rejects_evaluation():
    data = Dataset(
        np.zeros((200, len(FEATURE_NAMES))),
        np.zeros(200, dtype=int),
        np.arange(200),
        np.arange(200),
    )
    with pytest.raises(InsufficientData, match="train"):
        temporal_split(data, Settings())


def test_threshold_respects_review_budget_without_splitting_ties():
    labels = np.array([1, 0, 0, 1, 0, 0])
    scores = np.array([0.95, 0.95, 0.2, 0.72, 0.2, 0.1])
    policy = Settings(alert_budget=0.25)
    threshold = choose_threshold(labels, scores, policy)
    assert np.count_nonzero(scores >= threshold) == 0
    larger_policy = replace(policy, alert_budget=0.5)
    threshold = choose_threshold(labels, scores, larger_policy)
    assert threshold == 0.72
    assert np.count_nonzero(scores >= threshold) == 3


def test_drift_detects_change_in_a_previously_constant_feature():
    reference_values = np.zeros((5_000, len(FEATURE_NAMES)))
    reference = drift_reference(reference_values)
    assert feature_drift(reference, reference_values)[0]["psi"] == 0
    shifted = reference_values.copy()
    shifted[:, 0] = 3
    features = feature_drift(reference, shifted)
    assert features[0]["feature"] == "log_amount"
    assert features[0]["psi"] > 0.20
