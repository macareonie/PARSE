import argparse
from pathlib import Path

import pandas as pd

from .processed_titles import prepare_processed_titles, save_processed_titles
from .relations import build_relations_table, save_relations_table


def prepare_tables(
    data_dir: str | Path = Path("data"),
    suffix: str = "",
    include_holdout: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create the processed title and relation tables from saved interim data."""
    if include_holdout and suffix:
        raise ValueError("Cannot combine --include-holdout with sample preparation")
    data_dir = Path(data_dir)
    interim_dir = data_dir / "interim"
    processed_dir = data_dir / "processed"
    ratings = pd.read_parquet(interim_dir / f"mal_rated_titles{suffix}.parquet")
    metadata = pd.read_parquet(interim_dir / f"anilist_metadata{suffix}.parquet")

    output_suffix = "_all" if include_holdout else suffix
    relations = build_relations_table(
        ratings,
        metadata,
        include_holdout=include_holdout,
    )
    titles = prepare_processed_titles(
        ratings,
        metadata,
        relations,
        processed_dir=processed_dir if not suffix and not include_holdout else None,
        include_holdout=include_holdout,
    )
    save_relations_table(relations, processed_dir, output_suffix)
    save_processed_titles(titles, processed_dir, output_suffix)
    print(
        f"Saved {len(titles)} titles and {len(relations)} anime relations "
        f"to {processed_dir}"
    )
    return titles, relations


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build processed title and relation tables from AniList interim data."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data"),
        help="Directory containing raw, interim, and processed data.",
    )
    parser.add_argument(
        "--sample",
        action="store_true",
        help="Prepare the interim sample files and write *_sample.parquet outputs.",
    )
    parser.add_argument(
        "--include-holdout",
        action="store_true",
        help=(
            "Build separate *_all.parquet tables including holdout titles and "
            "relations; does not alter frozen holdout IDs."
        ),
    )
    args = parser.parse_args()
    try:
        prepare_tables(
            args.data_dir,
            suffix="_sample" if args.sample else "",
            include_holdout=args.include_holdout,
        )
    except ValueError as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
