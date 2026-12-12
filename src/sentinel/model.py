import hashlib
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from uuid import uuid4

import joblib
import numpy as np
import sklearn
from numpy.typing import NDArray
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight
from threadpoolctl import threadpool_limits

from sentinel.schema import FEATURE_NAMES
from sentinel.settings import Settings

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]
DRIFT_FEATURES = FEATURE_NAMES[:9]


@dataclass(frozen=True)
class Dataset:
    features: FloatArray
    labels: IntArray
    events: IntArray
    observed: IntArray

    def select(self, mask: NDArray[np.bool_]) -> "Dataset":
        return Dataset(
            self.features[mask], self.labels[mask], self.events[mask], self.observed[mask]
        )

    def counts(self) -> dict[str, int]:
        return {"rows": len(self.labels), "fraud": int(self.labels.sum())}


@dataclass
class Bundle:
    version: str
    estimator: HistGradientBoostingClassifier
    threshold: float
    reference: dict[str, dict[str, list[float]]]
    feature_names: tuple[str, ...]
    sklearn_version: str

    def predict(self, features: FloatArray) -> FloatArray:
        return self.estimator.predict_proba(features)[:, 1]


class InsufficientData(ValueError):
    """A chronological split lacks sufficient class support."""


class ArtifactUnavailable(RuntimeError):
    """The requested model bundle could not be verified and loaded."""


def temporal_split(data: Dataset, settings: Settings) -> tuple[Dataset, Dataset, Dataset]:
    if len(data.labels) < 100:
        raise InsufficientData("at least 100 labeled events are required")
    validation_start = data.events[int(len(data.events) * 0.60)]
    test_start = data.events[int(len(data.events) * 0.80)]
    train = data.select((data.events < validation_start) & (data.observed < validation_start))
    validation = data.select(
        (data.events >= validation_start)
        & (data.events < test_start)
        & (data.observed < test_start)
    )
    test = data.select(data.events >= test_start)
    minimums = (
        ("train", train, settings.min_training_positives),
        ("validation", validation, settings.min_validation_positives),
        ("holdout", test, settings.min_test_positives),
    )
    for name, partition, minimum in minimums:
        positives = int(partition.labels.sum())
        if positives < minimum or positives == len(partition.labels):
            raise InsufficientData(f"{name} requires at least {minimum} fraud labels and negatives")
    return train, validation, test


def choose_threshold(labels: IntArray, scores: FloatArray, settings: Settings) -> float:
    order = np.argsort(-scores, kind="stable")
    ordered_scores = scores[order]
    ends = np.flatnonzero(np.r_[ordered_scores[:-1] != ordered_scores[1:], True])
    review_counts = np.r_[0, ends + 1]
    caught = np.r_[0, np.cumsum(labels[order])[ends]]
    costs = (labels.sum() - caught) * settings.missed_fraud_cost
    costs += review_counts * settings.review_cost
    valid = review_counts <= int(len(scores) * settings.alert_budget)
    # Counts are sorted, so a cost tie goes to the smaller review queue.
    best = int(np.argmin(np.where(valid, costs, np.inf)))
    if best == 0:
        return float(np.nextafter(ordered_scores[0], np.inf))
    return float(ordered_scores[ends[best - 1]])


def policy_metrics(labels: IntArray, review: NDArray[np.bool_], settings: Settings) -> dict:
    positives = labels.astype(bool)
    caught = int(np.count_nonzero(review & positives))
    total_fraud = int(positives.sum())
    reviewed = int(review.sum())
    missed = total_fraud - caught
    rows = len(labels)
    return {
        "rows": rows,
        "fraud": total_fraud,
        "reviewed": reviewed,
        "true_positives": caught,
        "false_positives": reviewed - caught,
        "true_negatives": rows - reviewed - missed,
        "false_negatives": missed,
        "recall": caught / total_fraud if total_fraud else None,
        "precision": caught / reviewed if reviewed else None,
        "review_rate": reviewed / rows if rows else None,
        "cost_per_1000": (
            1000 * (missed * settings.missed_fraud_cost + reviewed * settings.review_cost) / rows
            if rows
            else None
        ),
    }


def evaluate(labels: IntArray, scores: FloatArray, threshold: float, settings: Settings) -> dict:
    metrics = policy_metrics(labels, scores >= threshold, settings)
    metrics["average_precision"] = float(average_precision_score(labels, scores))
    metrics["roc_auc"] = float(roc_auc_score(labels, scores))
    return metrics


def pr_points(labels: IntArray, scores: FloatArray) -> list[list[float]]:
    precision, recall, _ = precision_recall_curve(labels, scores)
    unique, inverse = np.unique(recall, return_inverse=True)
    best = np.zeros(len(unique))
    np.maximum.at(best, inverse.flatten(), precision)
    selected = np.unique(np.linspace(0, len(unique) - 1, min(len(unique), 100)).astype(int))
    return [[float(unique[index]), float(best[index])] for index in selected]


def proportions(values: FloatArray, edges: FloatArray) -> FloatArray:
    bins = np.searchsorted(edges, values, side="right")
    smoothed = np.bincount(bins, minlength=len(edges) + 1) + 0.5
    return smoothed / smoothed.sum()


def drift_reference(features: FloatArray) -> dict[str, dict[str, list[float]]]:
    reference = {}
    for index, name in enumerate(DRIFT_FEATURES):
        values = features[:, index]
        unique = np.unique(values)
        if len(unique) <= 10:
            edges = (unique[:-1] + unique[1:]) / 2
            if len(unique) == 1:
                edges = np.array(
                    [np.nextafter(unique[0], -np.inf), np.nextafter(unique[0], np.inf)]
                )
        else:
            edges = np.unique(np.quantile(values, np.arange(0.1, 1, 0.1)))
            edges = edges[edges > unique[0]]
        reference[name] = {"edges": edges.tolist(), "shares": proportions(values, edges).tolist()}
    return reference


def feature_drift(
    reference: dict[str, dict[str, list[float]]], features: FloatArray
) -> list[dict[str, float | str]]:
    result = []
    for index, name in enumerate(DRIFT_FEATURES):
        edges = np.asarray(reference[name]["edges"])
        expected = np.asarray(reference[name]["shares"])
        actual = proportions(features[:, index], edges)
        psi = float(np.sum((actual - expected) * np.log(actual / expected)))
        result.append({"feature": name, "psi": psi})
    return sorted(result, key=lambda row: row["psi"], reverse=True)


def fit(
    data: Dataset, version: str, settings: Settings, champion: Bundle | None
) -> tuple[Bundle, dict[str, Any]]:
    train, validation, test = temporal_split(data, settings)
    candidate = HistGradientBoostingClassifier(
        learning_rate=0.075,
        max_iter=135,
        max_leaf_nodes=19,
        min_samples_leaf=24,
        l2_regularization=2.5,
        early_stopping=False,
        random_state=41,
    )
    baseline = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced"))
    weights = np.sqrt(compute_sample_weight("balanced", train.labels))
    with threadpool_limits(limits=1):
        candidate.fit(train.features, train.labels, sample_weight=weights)
        baseline.fit(train.features, train.labels)
        validation_scores = candidate.predict_proba(validation.features)[:, 1]
        heldout_scores = candidate.predict_proba(test.features)[:, 1]
        baseline_validation = baseline.predict_proba(validation.features)[:, 1]
        baseline_scores = baseline.predict_proba(test.features)[:, 1]
        champion_scores = champion.predict(test.features) if champion else None

    threshold = choose_threshold(validation.labels, validation_scores, settings)
    baseline_threshold = choose_threshold(validation.labels, baseline_validation, settings)
    heldout = evaluate(test.labels, heldout_scores, threshold, settings)
    champion_metrics = (
        evaluate(test.labels, champion_scores, champion.threshold, settings)
        if champion is not None and champion_scores is not None
        else None
    )
    gates = {
        "minimum_holdout_recall": heldout["recall"] >= settings.min_heldout_recall,
        "holdout_review_capacity": heldout["review_rate"] <= settings.alert_budget * 1.5,
    }
    if champion_metrics is not None:
        gates.update(
            recall_non_regression=heldout["recall"] >= champion_metrics["recall"] - 0.05,
            average_precision_non_regression=(
                heldout["average_precision"] >= champion_metrics["average_precision"] - 0.03
            ),
            policy_cost_non_regression=(
                heldout["cost_per_1000"] <= champion_metrics["cost_per_1000"]
            ),
        )
    report = {
        "policy": {
            "threshold": threshold,
            "validation_review_budget": settings.alert_budget,
            "holdout_review_ceiling": settings.alert_budget * 1.5,
            "review_cost_usd": settings.review_cost,
            "missed_fraud_cost_usd": settings.missed_fraud_cost,
        },
        "partitions": {
            "train": train.counts(),
            "validation": validation.counts(),
            "holdout": test.counts(),
        },
        "validation": evaluate(validation.labels, validation_scores, threshold, settings),
        "holdout": heldout,
        "linear_baseline": evaluate(test.labels, baseline_scores, baseline_threshold, settings),
        "compared_to": {"version": champion.version, "holdout": champion_metrics}
        if champion
        else None,
        "precision_recall": {
            "candidate": pr_points(test.labels, heldout_scores),
            "baseline": pr_points(test.labels, baseline_scores),
        },
        "gates": gates,
    }
    return Bundle(
        version,
        candidate,
        threshold,
        drift_reference(train.features),
        FEATURE_NAMES,
        sklearn.__version__,
    ), report


def save_bundle(directory: Path, bundle: Bundle) -> str:
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / f"{bundle.version}.joblib"
    temporary = directory / f".{uuid4().hex}.tmp"
    try:
        joblib.dump(bundle, temporary, compress=3)
        with temporary.open("rb+") as file:
            digest = hashlib.file_digest(file, "sha256").hexdigest()
            os.fsync(file.fileno())
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)
    return digest


def load_bundle(directory: Path, version: str, digest: str) -> Bundle:
    try:
        with (directory / f"{version}.joblib").open("rb") as file:
            if hashlib.file_digest(file, "sha256").hexdigest() != digest:
                raise ArtifactUnavailable(f"model {version} failed artifact integrity validation")
            file.seek(0)
            bundle = joblib.load(file)
    except (OSError, ValueError, EOFError, ImportError) as error:
        raise ArtifactUnavailable(f"model {version} could not be loaded") from error
    if (
        not isinstance(bundle, Bundle)
        or bundle.version != version
        or bundle.feature_names != FEATURE_NAMES
        or bundle.sklearn_version != sklearn.__version__
    ):
        raise ArtifactUnavailable(f"model {version} is incompatible with the scoring runtime")
    return bundle
