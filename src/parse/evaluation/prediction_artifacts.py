from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd

from ..models.feature_utils import anilist_ids
from .metrics import rank_order


def _prequel_known_flags(train: pd.DataFrame, test: pd.DataFrame) -> pd.Series:
    required = {"anilist_id", "prequel_anilist_ids"}
    if not required.issubset(train.columns) or "prequel_anilist_ids" not in test:
        return pd.Series(pd.NA, index=test.index, dtype="boolean")

    training_ids = {
        identifier
        for value in train["anilist_id"]
        for identifier in anilist_ids(value)
    }
    known_flags = []
    own_ids = test["anilist_id"] if "anilist_id" in test.columns else [()] * len(test)
    for own_value, prequel_value in zip(own_ids, test["prequel_anilist_ids"]):
        own_ids_for_title = set(anilist_ids(own_value))
        known_flags.append(
            any(
                identifier in training_ids and identifier not in own_ids_for_title
                for identifier in anilist_ids(prequel_value)
            )
        )
    return pd.Series(known_flags, index=test.index, dtype="boolean")


def build_prediction_table(
    train: pd.DataFrame,
    test: pd.DataFrame,
    *,
    model_name: str,
    run_id: str,
    test_year: int,
    random_seed: int,
    labels_shuffled: bool,
    actual_scores: pd.Series,
    actual_labels: pd.Series,
    predicted_scores: np.ndarray,
    top_k: int,
) -> pd.DataFrame:
    order = rank_order(predicted_scores, random_seed + test_year)
    ranks = np.empty(len(order), dtype=int)
    ranks[order] = np.arange(1, len(order) + 1)

    predictions = test.drop(columns=["score"]).copy()
    predictions["run_id"] = run_id
    predictions["model_name"] = model_name
    predictions["test_year"] = test_year
    predictions["random_seed"] = random_seed
    predictions["labels_shuffled"] = labels_shuffled
    predictions["actual_score"] = actual_scores.to_numpy()
    predictions["actual_liked"] = actual_labels.to_numpy()
    predictions["predicted_score"] = predicted_scores
    predictions["rank"] = ranks
    predictions[f"selected_at_{top_k}"] = ranks <= top_k
    predictions["prequel_known"] = _prequel_known_flags(train, test)
    return predictions


def build_recommendation_table(
    candidates: pd.DataFrame,
    training_titles: pd.DataFrame,
    predicted_scores: np.ndarray,
    *,
    model_name: str,
    run_id: str,
    season: str,
    season_year: int,
    random_seed: int,
) -> pd.DataFrame:
    order = rank_order(predicted_scores, random_seed + season_year)
    ranks = np.empty(len(order), dtype=int)
    ranks[order] = np.arange(1, len(order) + 1)

    recommendations = candidates.copy()
    recommendations["run_id"] = run_id
    recommendations["model_name"] = model_name
    recommendations["season"] = season.upper()
    recommendations["season_year"] = season_year
    recommendations["random_seed"] = random_seed
    recommendations["predicted_score"] = predicted_scores
    recommendations["rank"] = ranks
    recommendations["prequel_known"] = _prequel_known_flags(
        training_titles,
        candidates,
    )
    return recommendations.sort_values("rank", ignore_index=True)


def save_predictions(predictions: pd.DataFrame, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        raise FileExistsError(f"Prediction file already exists: {output_path}")
    temporary_path = output_path.with_name(
        f".{output_path.stem}.{uuid4().hex}.tmp.parquet"
    )
    try:
        predictions.to_parquet(temporary_path, index=False)
        temporary_path.replace(output_path)
    finally:
        temporary_path.unlink(missing_ok=True)
