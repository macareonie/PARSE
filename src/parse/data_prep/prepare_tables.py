import argparse
from pathlib import Path

import pandas as pd

from .processed_titles import prepare_processed_titles, save_processed_titles
from .relations import build_relations_table, save_relations_table


def prepare_tables(
    data_dir: str | Path = Path("data"),
    suffix: str = "",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create the processed title and relation tables from saved interim data."""
    data_dir = Path(data_dir)
    interim_dir = data_dir / "interim"
    processed_dir = data_dir / "processed"
    ratings = pd.read_parquet(interim_dir / f"mal_rated_titles{suffix}.parquet")
    metadata = pd.read_parquet(interim_dir / f"anilist_metadata{suffix}.parquet")

    relations = build_relations_table(ratings, metadata)
    titles = prepare_processed_titles(
        ratings,
        metadata,
        relations,
        processed_dir=processed_dir if not suffix else None,
    )
    save_relations_table(relations, processed_dir, suffix)
    save_processed_titles(titles, processed_dir, suffix)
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
    args = parser.parse_args()
    prepare_tables(args.data_dir, suffix="_sample" if args.sample else "")


if __name__ == "__main__":
    main()
