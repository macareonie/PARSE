import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from ..data_prep.fetch_season import fetch_season
from ..data_prep.season_candidates import load_season_candidates
from ..models.feature_utils import anilist_ids
from ..project_config import (
    get_evaluation_years,
    get_positive_integer_setting,
    get_random_seed,
    get_regularization_C,
)
from .metrics import pooled_metrics, precision_at_k, roc_auc
from .prediction_artifacts import (
    build_prediction_table,
    build_recommendation_table,
    save_predictions,
)
from .run_history import append_results, new_run_id
from .runner import MODEL_REGISTRY, _model_input, evaluate_rolling_origin


MODEL_NAME = "logistic_c"


def _read_titles(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(
            f"Processed title table not found: {path}. "
            "Run parse.data_prep.prepare_tables first."
        )
    return pd.read_parquet(path)


def run_backtest(
    development_titles_path: Path,
    year: int | None = None,
    *,
    results_path: Path = Path("results/model_results.csv"),
    predictions_dir: Path = Path("results/predictions"),
) -> pd.DataFrame:
    """Run the same rolling split as the evaluation runner for one year."""
    titles = _read_titles(development_titles_path)
    run_id = new_run_id()
    predictions_path = predictions_dir / f"{MODEL_NAME}_{run_id}.parquet"
    results = evaluate_rolling_origin(
        titles,
        model_name=MODEL_NAME,
        test_years=[year] if year is not None else None,
        random_seed=get_random_seed(),
        predictions_path=predictions_path,
        run_id=run_id,
    )
    append_results(results, results_path, run_sn=1, run_id=run_id)
    print(f"Backtest metrics appended to {results_path}")
    print(f"Backtest predictions saved to {predictions_path}")
    return results


def _fit_labels(titles: pd.DataFrame) -> pd.Series:
    scores = pd.to_numeric(titles["score"], errors="raise")
    if scores.empty or scores.isna().any():
        raise ValueError("Training titles must all have a non-empty numeric score")
    return scores.ge(get_positive_integer_setting("rating_threshold")).astype(int)


def run_holdout(
    all_titles_path: Path,
    *,
    results_path: Path = Path("results/holdout_results.csv"),
    predictions_dir: Path = Path("results/predictions"),
) -> pd.DataFrame:
    """Fit once on pre-holdout titles, then score each configured holdout year."""
    titles = _read_titles(all_titles_path)
    required = {"release_year", "eval_eligible", "score"}
    missing = required.difference(titles.columns)
    if missing:
        raise ValueError(
            "All-title table is missing columns: " + ", ".join(sorted(missing))
        )

    _, holdout_years = get_evaluation_years()
    if not holdout_years:
        raise ValueError("No holdout years are configured")
    holdout_start = min(holdout_years)
    release_year = pd.to_numeric(titles["release_year"], errors="coerce")
    train = titles.loc[release_year.lt(holdout_start)].copy()
    test_mask = release_year.isin(holdout_years) & titles[
        "eval_eligible"
    ].fillna(False).astype(bool)
    holdout = titles.loc[test_mask].copy()
    if train.empty or holdout.empty:
        raise ValueError("Holdout requires non-empty training and test title sets")

    model = MODEL_REGISTRY[MODEL_NAME]()
    model.fit(_model_input(train, model), _fit_labels(train))
    run_id = new_run_id()
    seed = get_random_seed()
    top_k = get_positive_integer_setting("top_k")
    yearly_rows = []
    prediction_rows = []

    for year in sorted(holdout_years):
        test = holdout.loc[release_year.loc[holdout.index].eq(year)].copy()
        if test.empty:
            continue
        actual_scores = pd.to_numeric(test["score"], errors="raise")
        if actual_scores.isna().any():
            raise ValueError(f"Holdout titles in {year} must all have scores")
        labels = actual_scores.ge(
            get_positive_integer_setting("rating_threshold")
        ).astype(int)
        predictions = np.asarray(
            model.predict_scores(_model_input(test, model)),
            dtype=float,
        )
        if len(predictions) != len(test) or not np.isfinite(predictions).all():
            raise ValueError(f"Model returned invalid predictions for holdout year {year}")

        liked_count = int(labels.sum())
        base_rate = liked_count / len(labels)
        precision = precision_at_k(labels, predictions, top_k, seed + year)
        yearly_rows.append(
            {
                "model_name": MODEL_NAME,
                "test_year": year,
                "train_titles": len(train),
                "test_titles": len(test),
                "liked_titles": liked_count,
                "base_rate": base_rate,
                f"precision_at_{top_k}": precision,
                "lift": precision / base_rate if base_rate else np.nan,
                "roc_auc": roc_auc(labels, predictions),
                "auc_pairs": liked_count * (len(labels) - liked_count),
                "random_seed": seed,
                "C": get_regularization_C(),
            }
        )
        prediction_rows.append(
            build_prediction_table(
                train,
                test,
                model_name=MODEL_NAME,
                run_id=run_id,
                test_year=year,
                random_seed=seed,
                labels_shuffled=False,
                actual_scores=actual_scores,
                actual_labels=labels,
                predicted_scores=predictions,
                top_k=top_k,
            )
        )

    if not yearly_rows:
        raise ValueError("No eligible titles found in the configured holdout years")
    yearly = pd.DataFrame(yearly_rows)
    results = pd.concat(
        [
            yearly,
            pd.DataFrame([pooled_metrics(yearly, MODEL_NAME, top_k)]),
        ],
        ignore_index=True,
    )
    results["random_seed"] = seed
    results["C"] = get_regularization_C()
    results["labels_shuffled"] = False

    predictions_path = predictions_dir / f"holdout_{MODEL_NAME}_{run_id}.parquet"
    save_predictions(pd.concat(prediction_rows, ignore_index=True), predictions_path)
    append_results(results, results_path, run_sn=1, run_id=run_id)
    print(f"Holdout metrics appended to {results_path}")
    print(f"Holdout predictions saved to {predictions_path}")
    return results


def _unrated_candidates(
    candidates: pd.DataFrame,
    training_titles: pd.DataFrame,
) -> pd.DataFrame:
    rated_mal_ids = set(
        pd.to_numeric(training_titles["mal_id"], errors="coerce").dropna().astype(int)
    )
    rated_anilist_ids = {
        identifier
        for value in training_titles.get("anilist_id", pd.Series(dtype=object))
        for identifier in anilist_ids(value)
    }
    unrated = candidates.loc[
        ~pd.to_numeric(candidates["mal_id"], errors="coerce").isin(rated_mal_ids)
        & ~candidates["anilist_id"].isin(rated_anilist_ids)
    ].copy()
    return unrated


def run_season(
    all_titles_path: Path,
    season: str,
    year: int,
    *,
    data_dir: Path = Path("data"),
    recommendations_dir: Path = Path("results/recommendations"),
) -> pd.DataFrame:
    """Refresh a season, fit on all rated titles, and save ranked candidates."""
    training_titles = _read_titles(all_titles_path)
    fetch_season(year, season, data_dir)
    candidates = load_season_candidates(data_dir, season, year)
    candidates = _unrated_candidates(candidates, training_titles)
    if candidates.empty:
        raise ValueError("AniList returned no unrated candidates for this season")

    model = MODEL_REGISTRY[MODEL_NAME]()
    model.fit(_model_input(training_titles, model), _fit_labels(training_titles))
    predicted_scores = np.asarray(
        model.predict_scores(_model_input(candidates, model)),
        dtype=float,
    )
    if len(predicted_scores) != len(candidates) or not np.isfinite(
        predicted_scores
    ).all():
        raise ValueError("Model returned invalid seasonal predictions")

    run_id = new_run_id()
    seed = get_random_seed()
    recommendations = build_recommendation_table(
        candidates,
        training_titles,
        predicted_scores,
        model_name=MODEL_NAME,
        run_id=run_id,
        season=season,
        season_year=year,
        random_seed=seed,
    )
    output_path = recommendations_dir / (
        f"{season.lower()}_{year}_{MODEL_NAME}_{run_id}.parquet"
    )
    save_predictions(recommendations, output_path)
    print(f"Saved {len(recommendations)} ranked candidates to {output_path}")
    return recommendations


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Backtest, evaluate the holdout, or predict an AniList season with logistic rung C."
    )
    parser.add_argument(
        "--mode",
        required=True,
        choices=("backtest", "holdout", "season"),
    )
    parser.add_argument("--year", type=int)
    parser.add_argument(
        "--season",
        choices=("WINTER", "SPRING", "SUMMER", "FALL"),
        default="WINTER",
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument(
        "--development-titles",
        type=Path,
        default=Path("data/processed/rated_titles.parquet"),
    )
    parser.add_argument(
        "--all-titles",
        type=Path,
        default=Path("data/processed/rated_titles_all.parquet"),
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--predictions-dir",
        type=Path,
        default=Path("results/predictions"),
    )
    parser.add_argument(
        "--recommendations-dir",
        type=Path,
        default=Path("results/recommendations"),
    )
    args = parser.parse_args()

    if args.mode == "season" and args.year is None:
        parser.error("--year is required in season mode")
    if args.mode == "backtest":
        run_backtest(
            args.development_titles,
            args.year,
            results_path=args.output or Path("results/model_results.csv"),
            predictions_dir=args.predictions_dir,
        )
    elif args.mode == "holdout":
        run_holdout(
            args.all_titles,
            results_path=args.output or Path("results/holdout_results.csv"),
            predictions_dir=args.predictions_dir,
        )
    else:
        run_season(
            args.all_titles,
            args.season,
            args.year,
            data_dir=args.data_dir,
            recommendations_dir=args.recommendations_dir,
        )


if __name__ == "__main__":
    main()
