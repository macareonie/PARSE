import argparse
from collections.abc import Sequence
from datetime import datetime, timezone
from functools import partial
from pathlib import Path
from typing import Callable, Protocol
from uuid import uuid4

import numpy as np
import pandas as pd

from ..models.constant import ConstantModel
from ..models.genre import GenreModel
from ..models.logistic import LogisticModel
from ..models.overlap import OverlapModel
from ..models.prequel import PrequelModel
from ..models.reception import ReceptionPopularityModel, ReceptionScoreModel
from ..models.feature_utils import anilist_ids
from ..project_config import get_random_seed, get_forbidden_columns, get_positive_integer_setting, get_reception_prefix, get_regularization_C
from .metrics import pooled_metrics, precision_at_k, rank_order, roc_auc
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
    "logistic_e": partial(LogisticModel, "E"),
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


def _new_run_id() -> str:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    return f"{timestamp}-{uuid4().hex[:8]}"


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
    own_ids_available = "anilist_id" in test.columns
    own_ids = test["anilist_id"] if own_ids_available else [()] * len(test)
    for own_value, prequel_value in zip(own_ids, test["prequel_anilist_ids"]):
        own_ids_for_title = set(anilist_ids(own_value))
        known_flags.append(
            any(
                identifier in training_ids and identifier not in own_ids_for_title
                for identifier in anilist_ids(prequel_value)
            )
        )
    return pd.Series(known_flags, index=test.index, dtype="boolean")


def _save_predictions(predictions: pd.DataFrame, output_path: Path) -> None:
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


def evaluate_rolling_origin(
    titles: pd.DataFrame,
    model_name: str = "constant",
    test_years: Sequence[int] | None = None,
    *,
    shuffle_labels: bool = False,
    random_seed: int | None = None,
    predictions_path: Path | None = None,
    run_id: str | None = None,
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
    prediction_rows = []
    if predictions_path is not None and run_id is None:
        run_id = _new_run_id()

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
        if predictions_path is not None:
            order = rank_order(predictions, seed + year)
            ranks = np.empty(len(order), dtype=int)
            ranks[order] = np.arange(1, len(order) + 1)
            prediction_table = test.drop(columns=["score"]).copy()
            prediction_table["run_id"] = run_id
            prediction_table["model_name"] = model_name
            prediction_table["test_year"] = year
            prediction_table["random_seed"] = seed
            prediction_table["labels_shuffled"] = shuffle_labels
            prediction_table["actual_score"] = test_scores.to_numpy()
            prediction_table["actual_liked"] = test_labels.to_numpy()
            prediction_table["predicted_score"] = predictions
            prediction_table["rank"] = ranks
            prediction_table[f"selected_at_{top_k}"] = ranks <= top_k
            prediction_table["prequel_known"] = _prequel_known_flags(
                train,
                test,
            )
            prediction_rows.append(prediction_table)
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

    if predictions_path is not None:
        _save_predictions(
            pd.concat(prediction_rows, ignore_index=True),
            predictions_path,
        )

    get_coefficients = getattr(model, "get_coefficients", None)
    if callable(get_coefficients):
        print(get_coefficients().head(10).to_string(index=False))
    return results


def append_results(
    results: pd.DataFrame,
    output_path: Path,
    run_sn: int = 0,
    run_id: str | None = None,
) -> str:
    """Append a run to the results history without replacing earlier runs."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    current = results.copy()
    run_id = run_id or _new_run_id()
    current.insert(0, "run_id", run_id)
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
    return run_id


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
    parser.add_argument(
        "--predictions-dir",
        type=Path,
        default=Path("results/predictions"),
        help="Directory for one Parquet prediction table per evaluation run.",
    )

    args = parser.parse_args()

    if args.repeat < 1:
        parser.error("--repeat must be a positive integer")
    titles = pd.read_parquet(args.titles)
    seed = get_random_seed()
    output_path = args.control_output if args.shuffle_labels else args.output
    for run_sn in range(1, args.repeat + 1):
        run_seed = seed + run_sn - 1
        run_id = _new_run_id()
        control_prefix = "control_" if args.shuffle_labels else ""
        predictions_path = (
            args.predictions_dir
            / f"{control_prefix}{args.model}_{run_id}.parquet"
        )
        results = evaluate_rolling_origin(
            titles,
            model_name=args.model,
            shuffle_labels=args.shuffle_labels,
            random_seed=run_seed,
            predictions_path=predictions_path,
            run_id=run_id,
        )
        append_results(results, output_path, run_sn=run_sn, run_id=run_id)
        # print(results.to_string(index=False))
        print(f"Appended {len(results)} rows to {output_path}")
        print(f"Saved predictions to {predictions_path}")

if __name__ == "__main__":
    main()
