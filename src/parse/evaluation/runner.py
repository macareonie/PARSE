import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
import pandas as pd

from ..models.constant import ConstantModel
from ..project_config import get_positive_integer_setting
from .metrics import pooled_metrics, precision_at_k, roc_auc, top_k_pick_probabilities
from .rolling_origin import rolling_origin_splits


RECEPTION_COLUMN_MARKERS = {
    "average",
    "audience",
    "community",
    "popularity",
    "public",
    "rating",
    "reception",
}


class RankingModel(Protocol):
    name: str
    allowed_columns: tuple[str, ...]
    allow_reception_features: bool

    def fit(self, titles: pd.DataFrame, labels: pd.Series) -> object: ...

    def predict_scores(self, titles: pd.DataFrame) -> np.ndarray: ...


def _labels(titles: pd.DataFrame, rating_threshold: int) -> pd.Series:
    scores = pd.to_numeric(titles["score"], errors="raise")
    if scores.isna().any():
        raise ValueError("All training and test titles must have a score")
    return scores.ge(rating_threshold).astype(int)


@dataclass(frozen=True)
class EvaluationResults:
    predictions: pd.DataFrame
    metrics: pd.DataFrame


def _model_input(titles: pd.DataFrame, model: RankingModel) -> pd.DataFrame:
    allowed_columns = tuple(model.allowed_columns)
    if any(column.casefold() == "score" for column in allowed_columns):
        raise ValueError("Models may not declare the target column 'score' as input")
    reception_columns = [
        column
        for column in allowed_columns
        if any(marker in column.casefold() for marker in RECEPTION_COLUMN_MARKERS)
    ]
    if reception_columns and getattr(model, "allow_reception_features", False) is not True:
        raise ValueError(
            "Reception columns require allow_reception_features = True: "
            + ", ".join(sorted(reception_columns))
        )
    missing = set(allowed_columns).difference(titles.columns)
    if missing:
        raise ValueError(
            "Model input is missing declared columns: " + ", ".join(sorted(missing))
        )
    return titles.loc[:, list(allowed_columns)]


def evaluate_rolling_origin(
    titles: pd.DataFrame,
    model_factory: Callable[[], RankingModel] = ConstantModel,
    test_years: Sequence[int] | None = None,
) -> EvaluationResults:
    """Evaluate each rolling split and return predictions plus pooled metrics."""
    rating_threshold = get_positive_integer_setting("rating_threshold")
    top_k = get_positive_integer_setting("top_k")
    yearly_metrics = []
    prediction_frames = []

    for year, train, test in rolling_origin_splits(titles, test_years):
        if test.empty:
            raise ValueError(f"Rolling-origin test set for {year} is empty")
        model = model_factory()
        model_name = getattr(model, "name", type(model).__name__)
        train_labels = _labels(train, rating_threshold)
        test_labels = _labels(test, rating_threshold)
        model.fit(_model_input(train, model), train_labels)
        scores = np.asarray(
            model.predict_scores(_model_input(test, model)),
            dtype=float,
        )
        if len(scores) != len(test):
            raise ValueError(
                f"Model returned {len(scores)} predictions for {len(test)} "
                f"test titles in {year}"
            )

        pick_probabilities = top_k_pick_probabilities(scores, top_k)
        year_predictions = pd.DataFrame(
            {
                "model_name": model_name,
                "test_year": year,
                "mal_id": test["mal_id"].to_numpy(),
                "actual": test_labels.to_numpy(),
                "prediction_score": scores,
                "top_k_pick_probability": pick_probabilities,
            }
        )
        year_predictions["expected_hit"] = (
            year_predictions["actual"] * year_predictions["top_k_pick_probability"]
        )
        prediction_frames.append(year_predictions)

        has_both_classes = test_labels.nunique() == 2
        positive_count = int(test_labels.sum())
        negative_count = len(test_labels) - positive_count
        base_rate = positive_count / len(test_labels)
        expected_hits = float(year_predictions["expected_hit"].sum())
        top_k_picks = min(top_k, len(test_labels))
        precision = precision_at_k(test_labels, scores, top_k)
        yearly_metrics.append(
            {
                "model_name": model_name,
                "test_year": year,
                "train_titles": len(train),
                "test_titles": len(test),
                "liked_test_titles": positive_count,
                "base_rate": base_rate,
                "expected_top_k_hits": expected_hits,
                "top_k_picks": top_k_picks,
                f"precision_at_{top_k}": precision,
                "lift": precision / base_rate if base_rate else np.nan,
                "lift_status": "ok" if base_rate else "undefined: base rate is zero",
                "roc_auc": roc_auc(test_labels, scores)
                if has_both_classes
                else np.nan,
                "roc_auc_status": "ok"
                if has_both_classes
                else "undefined: test set contains one class",
                "auc_pair_count": positive_count * negative_count,
            }
        )

    predictions = pd.concat(prediction_frames, ignore_index=True)
    metrics = pd.DataFrame(yearly_metrics)
    metrics = pd.concat(
        [
            metrics,
            pd.DataFrame([pooled_metrics(predictions, top_k, model_name)]),
        ],
        ignore_index=True,
    )
    return EvaluationResults(predictions=predictions, metrics=metrics)


def _append_metrics(metrics: pd.DataFrame, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        existing = pd.read_csv(output_path)
        if "model_name" not in existing:
            if "constant" not in set(metrics["model_name"].astype(str)):
                raise ValueError(
                    f"{output_path} has no model_name column and can only be "
                    "migrated by the constant baseline"
                )
            existing.insert(0, "model_name", "constant")
    else:
        existing = pd.DataFrame()

    model_names = set(metrics["model_name"].astype(str))
    if not existing.empty:
        existing = existing.loc[
            ~existing["model_name"].astype(str).isin(model_names)
        ]
    combined = pd.concat([existing, metrics], ignore_index=True, sort=False)
    temporary_path = output_path.with_name(f"{output_path.stem}.tmp{output_path.suffix}")
    combined.to_csv(temporary_path, index=False)
    temporary_path.replace(output_path)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate the constant baseline using rolling-origin splits."
    )
    parser.add_argument(
        "--titles",
        type=Path,
        default=Path("data/processed/rated_titles.parquet"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/constant_baseline.csv"),
    )
    parser.add_argument(
        "--predictions-output",
        type=Path,
    )
    args = parser.parse_args()

    results = evaluate_rolling_origin(pd.read_parquet(args.titles))
    _append_metrics(results.metrics, args.output)
    model_name = str(results.metrics["model_name"].iloc[0])
    predictions_path = args.predictions_output or Path(
        f"results/{model_name}_baseline_predictions.csv"
    )
    predictions_path.parent.mkdir(parents=True, exist_ok=True)
    results.predictions.to_csv(predictions_path, index=False)
    print(results.metrics.to_string(index=False))
    print(f"Appended metrics to {args.output}")
    print(f"Saved predictions to {predictions_path}")


if __name__ == "__main__":
    main()
