from collections.abc import Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def _validated_inputs(
    labels: Sequence[int],
    scores: Sequence[float],
) -> tuple[np.ndarray, np.ndarray]:
    y_true = np.asarray(labels)
    y_scores = np.asarray(scores, dtype=float)
    if y_true.ndim != 1 or y_scores.ndim != 1 or len(y_true) != len(y_scores):
        raise ValueError("Labels and scores must be one-dimensional and equal length")
    if not len(y_true):
        raise ValueError("Metrics require at least one evaluated title")
    if pd.isna(y_true).any() or not np.isin(y_true, [0, 1]).all():
        raise ValueError("Labels must contain only non-null 0/1 values")
    if not np.isfinite(y_scores).all():
        raise ValueError("Prediction scores must all be finite")
    return y_true.astype(int), y_scores

def roc_auc(labels: Sequence[int], scores: Sequence[float]) -> float:
    """Calculate ROC AUC; require both classes to be present."""
    y_true, y_scores = _validated_inputs(labels, scores)
    if np.unique(y_true).size != 2:
        raise ValueError("ROC AUC requires both positive and negative labels")
    return float(roc_auc_score(y_true, y_scores))


def top_k_pick_probabilities(scores: Sequence[float], k: int) -> np.ndarray:
    """Return each item's top-k selection probability under uniform tie-breaking."""
    y_scores = np.asarray(scores, dtype=float)
    if y_scores.ndim != 1 or not len(y_scores):
        raise ValueError("Scores must be a non-empty one-dimensional sequence")
    if not np.isfinite(y_scores).all():
        raise ValueError("Prediction scores must all be finite")
    if not isinstance(k, int) or isinstance(k, bool) or k < 1:
        raise ValueError("k must be a positive integer")

    probabilities = np.zeros(len(y_scores), dtype=float)
    order = np.argsort(-y_scores, kind="stable")
    remaining = min(k, len(y_scores))
    start = 0
    while remaining and start < len(order):
        end = start + 1
        while end < len(order) and y_scores[order[end]] == y_scores[order[start]]:
            end += 1
        group = order[start:end]
        selected_from_group = min(remaining, len(group))
        probabilities[group] = selected_from_group / len(group)
        remaining -= selected_from_group
        start = end
    return probabilities


def precision_at_k(
    labels: Sequence[int],
    scores: Sequence[float],
    k: int,
) -> float:
    """Compute expected precision@k under uniform random selection within ties."""
    y_true, y_scores = _validated_inputs(labels, scores)
    probabilities = top_k_pick_probabilities(y_scores, k)
    expected_hits = float(np.dot(y_true, probabilities))
    return expected_hits / min(k, len(y_true))


def pooled_metrics(
    predictions: pd.DataFrame,
    k: int,
    model_name: str,
) -> dict[str, object]:
    """Pool ranking metrics while keeping AUC comparisons within each year."""
    required = {
        "test_year",
        "actual",
        "prediction_score",
        "top_k_pick_probability",
    }
    missing = required.difference(predictions.columns)
    if missing:
        raise ValueError(
            "Predictions are missing required columns: " + ", ".join(sorted(missing))
        )
    if predictions.empty:
        raise ValueError("Cannot pool metrics for an empty predictions table")
    if not isinstance(k, int) or isinstance(k, bool) or k < 1:
        raise ValueError("k must be a positive integer")
    labels = predictions["actual"].to_numpy()
    if pd.isna(labels).any() or not np.isin(labels, [0, 1]).all():
        raise ValueError("Prediction labels must contain only non-null 0/1 values")
    if not np.isfinite(predictions["prediction_score"].to_numpy(dtype=float)).all():
        raise ValueError("Prediction scores must all be finite")
    probabilities = predictions["top_k_pick_probability"].to_numpy(dtype=float)
    if (
        not np.isfinite(probabilities).all()
        or (probabilities < 0).any()
        or (probabilities > 1).any()
    ):
        raise ValueError("Top-k pick probabilities must be finite values from 0 to 1")

    total_titles = len(predictions)
    total_liked = int(labels.sum())
    total_expected_hits = float(np.dot(labels, probabilities))
    total_picks = sum(
        min(k, len(group))
        for _, group in predictions.groupby("test_year", sort=False)
    )
    pair_count = 0
    weighted_auc_sum = 0.0
    for _, group in predictions.groupby("test_year", sort=False):
        year_labels, year_scores = _validated_inputs(
            group["actual"], group["prediction_score"]
        )
        positive_count = int(year_labels.sum())
        negative_count = len(year_labels) - positive_count
        year_pair_count = positive_count * negative_count
        if year_pair_count:
            weighted_auc_sum += roc_auc(year_labels, year_scores) * year_pair_count
            pair_count += year_pair_count

    base_rate = total_liked / total_titles
    precision = total_expected_hits / total_picks
    return {
        "model_name": model_name,
        "test_year": "pooled",
        "train_titles": np.nan,
        "test_titles": total_titles,
        "liked_test_titles": total_liked,
        "base_rate": base_rate,
        "expected_top_k_hits": total_expected_hits,
        "top_k_picks": total_picks,
        f"precision_at_{k}": precision,
        "lift": precision / base_rate if base_rate else np.nan,
        "lift_status": "ok" if base_rate else "undefined: base rate is zero",
        "roc_auc": weighted_auc_sum / pair_count if pair_count else np.nan,
        "roc_auc_status": "weighted within-year pairs"
        if pair_count
        else "undefined: no within-year positive-negative pairs",
        "auc_pair_count": pair_count,
    }
