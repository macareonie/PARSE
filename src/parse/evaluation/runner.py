import argparse
from collections.abc import Sequence
from datetime import datetime, timezone
from functools import partial
from pathlib import Path
from typing import Callable, Protocol

import numpy as np
import pandas as pd

from ..models.constant import ConstantModel
from ..models.genre import GenreModel
from ..models.logistic import LogisticModel
from ..models.overlap import OverlapModel
from ..models.prequel import PrequelModel
from ..models.reception import ReceptionPopularityModel, ReceptionScoreModel
from ..project_config import get_random_seed, get_forbidden_columns, get_positive_integer_setting, get_reception_prefix, get_regularization_C
from .metrics import pooled_metrics, precision_at_k, roc_auc
from .rolling_origin import rolling_origin_splits

class RankingModel(Protocol):
    name: str
    allowed_columns: tuple[str, ...]
    allow_reception_features: bool

    def fit(self, titles: pd.DataFrame, labels: pd.Series) -> object: ...

    def predict_scores(self, titles: pd.DataFrame) -> Sequence[float]: ...


MODEL_REGISTRY: dict[str, Callable[[], RankingModel]] = {
    "constant": ConstantModel,
    "genre": GenreModel,
    "logistic_a": partial(LogisticModel, "A"),
    "logistic_b": partial(LogisticModel, "B"),
    "logistic_c": partial(LogisticModel, "C"),
    "logistic_d": partial(LogisticModel, "D"),
    "logistic_p": partial(LogisticModel, "P"),
    "logistic_np": partial(LogisticModel, "NP"),
    "overlap": OverlapModel,
    "prequel": PrequelModel,
    "reception_score": ReceptionScoreModel,
    "reception_popularity": ReceptionPopularityModel,
}


def _model_input(titles: pd.DataFrame, model: RankingModel) -> pd.DataFrame:
    columns = tuple(model.allowed_columns)
    FORBIDDEN_FEATURES = set(get_forbidden_columns())
    forbidden = FORBIDDEN_FEATURES.intersection(columns)
    if forbidden:
        raise ValueError(f"Forbidden model input columns: {', '.join(sorted(forbidden))}")

    RECEPTION_PREFIX = get_reception_prefix()
    reception_columns = [column for column in columns if column.startswith(RECEPTION_PREFIX)]
    if reception_columns and model.allow_reception_features is not True:
        raise ValueError(
            "Reception features require allow_reception_features = True: "
            + ", ".join(reception_columns)
        )

    missing = set(columns).difference(titles.columns)
    if missing:
        raise ValueError("Missing model input columns: " + ", ".join(sorted(missing)))
    return titles.loc[:, list(columns)]


def evaluate_rolling_origin(
    titles: pd.DataFrame,
    model_name: str = "constant",
    test_years: Sequence[int] | None = None,
    *,
    shuffle_labels: bool = False,
    random_seed: int | None = None,
) -> pd.DataFrame:
    """Return yearly and pooled metrics, optionally fitting on shuffled labels."""
    if model_name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model {model_name!r}; choose from {sorted(MODEL_REGISTRY)}")

    rating_threshold = get_positive_integer_setting("rating_threshold")
    top_k = get_positive_integer_setting("top_k")
    seed = get_random_seed() if random_seed is None else random_seed
    if type(seed) is not int:
        raise ValueError("random_seed must be an integer")
    if type(shuffle_labels) is not bool:
        raise ValueError("shuffle_labels must be a boolean")
    yearly = []

    model = None

    for year, train, test in rolling_origin_splits(titles, test_years):
        if test.empty:
            raise ValueError(f"Rolling-origin test set for {year} is empty")
        train_scores = pd.to_numeric(train["score"], errors="raise")
        test_scores = pd.to_numeric(test["score"], errors="raise")
        if train_scores.isna().any() or test_scores.isna().any():
            raise ValueError("All training and test titles must have a score")
        train_labels = train_scores.ge(rating_threshold).astype(int)
        test_labels = test_scores.ge(rating_threshold).astype(int)

        model = MODEL_REGISTRY[model_name]()
        fit_labels = train_labels
        if shuffle_labels:
            shuffled = np.random.default_rng(seed + year).permutation(
                train_labels.to_numpy()
            )
            fit_labels = pd.Series(shuffled, index=train_labels.index)
        model.fit(_model_input(train, model), fit_labels)
        predictions = np.asarray(
            model.predict_scores(_model_input(test, model)),
            dtype=float,
        )
        if len(predictions) != len(test):
            raise ValueError(
                f"Model {model_name!r} returned {len(predictions)} scores "
                f"for {len(test)} titles in {year}"
            )
        if not np.isfinite(predictions).all():
            raise ValueError(f"Model {model_name!r} returned non-finite scores")

        positive_count = int(test_labels.sum())
        negative_count = len(test_labels) - positive_count
        base_rate = positive_count / len(test_labels)
        precision = precision_at_k(test_labels, predictions, top_k, seed + year)
        yearly.append(
            {
                "model_name": model_name,
                "test_year": year,
                "train_titles": len(train),
                "test_titles": len(test),
                "liked_titles": positive_count,
                "base_rate": base_rate,
                f"precision_at_{top_k}": precision,
                "lift": precision / base_rate if base_rate else np.nan,
                "roc_auc": roc_auc(test_labels, predictions),
                "auc_pairs": positive_count * negative_count,
                "random_seed": seed,
                "C": get_regularization_C(),
            }
        )

    results = pd.DataFrame(yearly)
    results = pd.concat(
        [results, pd.DataFrame([pooled_metrics(results, model_name, top_k)])],
        ignore_index=True,
    )
    results["random_seed"] = seed
    results["labels_shuffled"] = shuffle_labels

    print(model.get_coefficients().sort_values(by="absolute_coefficient", ascending=False).head(10).to_string(index=False) if model else "No model coefficients available")
    return results


def append_results(
    results: pd.DataFrame,
    output_path: Path,
    run_sn: int = 0,
) -> None:
    """Append a run to the results history without replacing earlier runs."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    current = results.copy()
    current.insert(0, "run_id", datetime.now(timezone.utc).isoformat())
    current.insert(1, "run_sn", run_sn)
    if output_path.exists():
        history = pd.read_csv(output_path)
        combined = pd.concat([history, current], ignore_index=True, sort=False)
    else:
        combined = current

    temporary_path = output_path.with_name(
        f"{output_path.stem}.tmp{output_path.suffix}"
    )
    combined.to_csv(temporary_path, index=False)
    temporary_path.replace(output_path)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate a registered model with rolling-origin splits."
    )
    parser.add_argument("--model", choices=sorted(MODEL_REGISTRY), default="constant")
    parser.add_argument(
        "--titles",
        type=Path,
        default=Path("data/processed/rated_titles.parquet"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/model_results.csv"),
    )

    parser.add_argument(
        "--shuffle-labels",
        action="store_true",
        help="Shuffle training labels for a label-randomization control run.",
    )

    parser.add_argument(
        "--repeat",
        type=int,
        default=1,
        help="Number of evaluations to run with successive random seeds.",
    )

    parser.add_argument(
        "--control-output",
        type=Path,
        default=Path("results/control_results.csv"),
    )

    args = parser.parse_args()

    if args.repeat < 1:
        parser.error("--repeat must be a positive integer")
    titles = pd.read_parquet(args.titles)
    seed = get_random_seed()
    output_path = args.control_output if args.shuffle_labels else args.output
    for run_sn in range(1, args.repeat + 1):
        run_seed = seed + run_sn - 1
        results = evaluate_rolling_origin(
            titles,
            model_name=args.model,
            shuffle_labels=args.shuffle_labels,
            random_seed=run_seed,
        )
        append_results(results, output_path, run_sn=run_sn)
        # print(results.to_string(index=False))
        print(f"Appended {len(results)} rows to {output_path}")


if __name__ == "__main__":
    main()
