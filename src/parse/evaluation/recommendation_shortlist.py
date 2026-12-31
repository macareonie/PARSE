import argparse
from pathlib import Path

import pandas as pd


def top_five(recommendations: pd.DataFrame) -> pd.DataFrame:
    required = {"rank", "title", "release_date"}
    missing = required.difference(recommendations.columns)
    if missing:
        raise ValueError(
            "Recommendation data is missing columns: " + ", ".join(sorted(missing))
        )
    ranks = pd.to_numeric(recommendations["rank"], errors="raise")
    if ranks.isna().any():
        raise ValueError("Recommendation ranks must not be missing")
    ordered = recommendations.assign(rank=ranks).sort_values(
        "rank",
        kind="stable",
    )
    return ordered.loc[:, ["title", "release_date"]].head(5).reset_index(drop=True)


def export_top_five(input_path: Path, output_path: Path | None = None) -> Path:
    if not input_path.is_file():
        raise FileNotFoundError(f"Recommendation file not found: {input_path}")
    output_path = output_path or input_path.with_name(
        f"{input_path.stem}_top5.csv"
    )
    shortlist = top_five(pd.read_parquet(input_path))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_name(
        f"{output_path.stem}.tmp{output_path.suffix}"
    )
    try:
        shortlist.to_csv(temporary_path, index=False)
        temporary_path.replace(output_path)
    finally:
        temporary_path.unlink(missing_ok=True)
    print(f"Saved top {len(shortlist)} recommendations to {output_path}")
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export the five highest-ranked recommendations as a compact CSV."
    )
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Saved recommendation Parquet file.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Output CSV path (defaults beside the input file).",
    )
    args = parser.parse_args()
    export_top_five(args.input, args.output)


if __name__ == "__main__":
    main()
