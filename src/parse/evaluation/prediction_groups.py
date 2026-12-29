import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .metrics import roc_auc


_REQUIRED_COLUMNS = {
    "run_id",
    "model_name",
    "test_year",
    "random_seed",
    "labels_shuffled",
    "actual_liked",
    "predicted_score",
    "prequel_known",
}
_RUN_COLUMNS = ["run_id", "model_name", "random_seed", "labels_shuffled"]


def summarize_predictions(predictions: pd.DataFrame) -> pd.DataFrame:
    """Summarize AUC and label counts by run, year, model, and prequel availability."""
    missing = _REQUIRED_COLUMNS.difference(predictions.columns)
    if missing:
        raise ValueError(
            "Prediction data is missing columns: " + ", ".join(sorted(missing))
        )
    if predictions.empty:
        raise ValueError("Prediction data must contain at least one title")
    if predictions[list(_REQUIRED_COLUMNS)].isna().any().any():
        raise ValueError("Required prediction fields must not contain missing values")
    if not predictions["prequel_known"].map(
        lambda value: isinstance(value, (bool, np.bool_))
    ).all():
        raise ValueError("'prequel_known' must contain boolean values")

    yearly_rows: list[dict[str, Any]] = []
    group_columns = _RUN_COLUMNS + ["test_year", "prequel_known"]
    for keys, group in predictions.groupby(group_columns, sort=False, dropna=False):
        run_values = dict(zip(group_columns, keys))
        liked_count = int(group["actual_liked"].sum())
        title_count = len(group)
        pair_count = liked_count * (title_count - liked_count)
        yearly_rows.append(
            {
                **{column: run_values[column] for column in _RUN_COLUMNS},
                "test_year": run_values["test_year"],
                "prequel_known": run_values["prequel_known"],
                "prequel_group": (
                    "known_prequel"
                    if run_values["prequel_known"]
                    else "no_known_prequel"
                ),
                "title_count": title_count,
                "liked_count": liked_count,
                "base_rate": liked_count / title_count,
                "roc_auc": roc_auc(
                    group["actual_liked"],
                    group["predicted_score"],
                ),
                "auc_pairs": pair_count,
            }
        )

    yearly = pd.DataFrame(yearly_rows)
    pooled_rows = []
    pool_columns = _RUN_COLUMNS + ["prequel_known"]
    for keys, group in yearly.groupby(pool_columns, sort=False, dropna=False):
        run_values = dict(zip(pool_columns, keys))
        title_count = int(group["title_count"].sum())
        liked_count = int(group["liked_count"].sum())
        pair_count = int(group["auc_pairs"].sum())
        valid_auc = group["roc_auc"].notna()
        pooled_auc = (
            float(
                (
                    group.loc[valid_auc, "roc_auc"]
                    * group.loc[valid_auc, "auc_pairs"]
                ).sum()
                / pair_count
            )
            if pair_count
            else np.nan
        )
        pooled_rows.append(
            {
                **{column: run_values[column] for column in _RUN_COLUMNS},
                "test_year": "pooled",
                "prequel_known": run_values["prequel_known"],
                "prequel_group": (
                    "known_prequel"
                    if run_values["prequel_known"]
                    else "no_known_prequel"
                ),
                "title_count": title_count,
                "liked_count": liked_count,
                "base_rate": liked_count / title_count,
                "roc_auc": pooled_auc,
                "auc_pairs": pair_count,
            }
        )

    summary = pd.concat(
        [yearly, pd.DataFrame(pooled_rows)],
        ignore_index=True,
    )
    return summary.sort_values(
        _RUN_COLUMNS + ["prequel_known", "test_year"],
        kind="stable",
        ignore_index=True,
    )


def load_prediction_files(input_path: Path) -> pd.DataFrame:
    if input_path.is_file():
        paths = [input_path]
    elif input_path.is_dir():
        paths = sorted(input_path.glob("*.parquet"))
    else:
        raise FileNotFoundError(f"Prediction input does not exist: {input_path}")
    if not paths:
        raise FileNotFoundError(f"No Parquet prediction files found in: {input_path}")
    return pd.concat([pd.read_parquet(path) for path in paths], ignore_index=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Summarize predictions by prequel availability."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("results/predictions"),
        help="A prediction Parquet file or directory of prediction files.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/prequel_group_metrics.csv"),
        help="CSV file for yearly and pooled group metrics.",
    )
    args = parser.parse_args()

    summary = summarize_predictions(load_prediction_files(args.input))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = args.output.with_name(f"{args.output.stem}.tmp{args.output.suffix}")
    try:
        summary.to_csv(temporary_path, index=False)
        temporary_path.replace(args.output)
    finally:
        temporary_path.unlink(missing_ok=True)
    print(f"Saved {len(summary)} summary rows to {args.output}")


if __name__ == "__main__":
    main()
