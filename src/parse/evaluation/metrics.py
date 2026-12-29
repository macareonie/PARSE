from collections.abc import Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def _validate(labels: Sequence[int], scores: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
    actual = np.asarray(labels)
    predicted = np.asarray(scores, dtype=float)
    if actual.ndim != 1 or predicted.ndim != 1 or len(actual) != len(predicted):
        raise ValueError("Labels and scores must be one-dimensional and the same length")
    if not len(actual):
        raise ValueError("Metrics require at least one title")
    if pd.isna(actual).any() or not np.isin(actual, [0, 1]).all():
        raise ValueError("Labels must contain only non-null 0/1 values")
    if not np.isfinite(predicted).all():
        raise ValueError("Scores must all be finite")
    return actual.astype(int), predicted


def roc_auc(labels: Sequence[int], scores: Sequence[float]) -> float:
    """Return ROC AUC, or NaN when the labels contain only one class."""
    actual, predicted = _validate(labels, scores)
    if np.unique(actual).size != 2:
        return np.nan
    return float(roc_auc_score(actual, predicted))


def rank_order(scores: Sequence[float], seed: int) -> np.ndarray:
    """Return candidate indexes ordered by descending score with seeded tie breaks."""
    predicted = np.asarray(scores, dtype=float)
    if predicted.ndim != 1 or not len(predicted):
        raise ValueError("Scores must be a non-empty one-dimensional sequence")
    if not np.isfinite(predicted).all():
        raise ValueError("Scores must all be finite")

    rng = np.random.default_rng(seed)
    order = np.argsort(-predicted, kind="stable")
    ranked = []
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and predicted[order[end]] == predicted[order[start]]:
            end += 1
        ranked.extend(rng.permutation(order[start:end]))
        start = end
    return np.asarray(ranked, dtype=int)


def precision_at_k(
    labels: Sequence[int],
    scores: Sequence[float],
    k: int,
    seed: int,
) -> float:
    """Calculate Precision@k with reproducible random ordering for score ties."""
    actual, predicted = _validate(labels, scores)
    if not isinstance(k, int) or isinstance(k, bool) or k < 1:
        raise ValueError("k must be a positive integer")

    selected = rank_order(predicted, seed)[:k]
    return float(actual[selected].mean())


def pooled_metrics(yearly: pd.DataFrame, model_name: str, k: int) -> dict:
    """Summarize years equally for precision/base rate, and pair-weight their AUCs."""
    required = {
        "test_titles",
        "liked_titles",
        "base_rate",
        f"precision_at_{k}",
        "roc_auc",
        "auc_pairs",
    }
    missing = required.difference(yearly.columns)
    if missing:
        raise ValueError(
            "Yearly metrics are missing columns: " + ", ".join(sorted(missing))
        )
    if yearly.empty:
        raise ValueError("Cannot pool an empty set of yearly metrics")

    pair_count = int(yearly["auc_pairs"].sum())
    valid_auc = yearly["roc_auc"].notna()
    pooled_auc = (
        float(
            (yearly.loc[valid_auc, "roc_auc"] * yearly.loc[valid_auc, "auc_pairs"]).sum()
            / pair_count
        )
        if pair_count
        else np.nan
    )
    precision = float(yearly[f"precision_at_{k}"].mean())
    base_rate = float(yearly["base_rate"].mean())
    return {
        "model_name": model_name,
        "test_year": "pooled",
        "train_titles": np.nan,
        "test_titles": int(yearly["test_titles"].sum()),
        "liked_titles": int(yearly["liked_titles"].sum()),
        "base_rate": base_rate,
        f"precision_at_{k}": precision,
        "lift": precision / base_rate if base_rate else np.nan,
        "roc_auc": pooled_auc,
        "auc_pairs": pair_count,
    }
