import argparse
import re
from pathlib import Path

import pandas as pd

from ..project_config import get_evaluation_years
from .tags import frequent_tag_names_by_id


FRANCHISE_RELATION_TYPES = {
    "PREQUEL",
    "SEQUEL",
    "SIDE_STORY",
    "PARENT",
    "SPIN_OFF",
}


def standardize_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Convert table column labels to snake_case."""
    return frame.rename(
        columns={
            column: re.sub(r"[^a-z0-9]+", "_", str(column).lower()).strip("_")
            for column in frame.columns
        }
    )


def filter_holdout_relations(
    relations: pd.DataFrame,
    metadata: pd.DataFrame,
) -> pd.DataFrame:
    """Keep holdout title IDs out of the development relation table."""
    normalized_relations = standardize_columns(relations)
    normalized_metadata = standardize_columns(metadata)
    if not {"mal_id", "anilist_id", "release_date"}.issubset(
        normalized_metadata.columns
    ):
        return normalized_relations
    release_years = pd.to_numeric(
        normalized_metadata["release_date"]
        .astype("string")
        .str.extract(r"^(\d{4})")[0],
        errors="coerce",
    )
    _, holdout_years = get_evaluation_years()
    holdout = normalized_metadata.loc[release_years.isin(holdout_years)]
    holdout_mal_ids = set(pd.to_numeric(holdout["mal_id"], errors="coerce").dropna())
    holdout_anilist_ids = set(
        pd.to_numeric(holdout["anilist_id"], errors="coerce").dropna()
    )
    return normalized_relations.loc[
        ~normalized_relations["mal_id"].isin(holdout_mal_ids)
        & ~normalized_relations["related_mal_id"].isin(holdout_mal_ids)
        & ~normalized_relations["related_anilist_id"].isin(holdout_anilist_ids)
    ].copy()


class _UnionFind:
    def __init__(self) -> None:
        self.parents = {}

    def find(self, item: tuple[str, int]) -> tuple[str, int]:
        parent = self.parents.setdefault(item, item)
        if parent != item:
            self.parents[item] = self.find(parent)
        return self.parents[item]

    def union(self, left: tuple[str, int], right: tuple[str, int]) -> None:
        left_root = self.find(left)
        right_root = self.find(right)
        if left_root != right_root:
            self.parents[right_root] = left_root


def _identifier(value: object, namespace: str) -> tuple[str, int] | None:
    if value is None or pd.isna(value):
        return None
    return namespace, int(value)


def prepare_processed_titles(
    titles: pd.DataFrame,
    relations: pd.DataFrame,
    metadata: pd.DataFrame,
) -> pd.DataFrame:
    """Add evaluation, franchise, and frequency-filtered tag features."""
    prepared = standardize_columns(titles)
    relations = filter_holdout_relations(relations, metadata)
    release_dates = prepared.get(
        "release_date",
        pd.Series(pd.NA, index=prepared.index, dtype="string"),
    )
    formats = prepared.get(
        "anilist_format",
        pd.Series(pd.NA, index=prepared.index, dtype="string"),
    )
    release_year = pd.to_numeric(
        release_dates.astype("string").str.extract(r"^(\d{4})")[0],
        errors="coerce",
    ).astype("Int64")
    prepared["release_year"] = release_year
    prepared["eval_eligible"] = (
        formats.eq("TV") & release_year.notna()
    ).fillna(False).astype(bool)
    _, holdout_years = get_evaluation_years()
    prepared["is_holdout"] = (
        release_year.isin(holdout_years).fillna(False).astype(bool)
    )

    tags_by_mal_id = frequent_tag_names_by_id(metadata.to_dict("records"))
    prepared["tags"] = prepared["mal_id"].map(
        lambda mal_id: tags_by_mal_id.get(int(mal_id), [])
    )

    mal_to_anilist = {
        int(row["mal_id"]): _identifier(row.get("anilist_id"), "anilist")
        for _, row in prepared.iterrows()
    }
    graph = _UnionFind()
    prequel_ids_by_mal_id = {}
    sequel_mal_ids = set()

    for relation in relations.to_dict("records"):
        relation_type = str(relation.get("relation_type", "")).upper()
        source_mal_id = relation.get("mal_id")
        if source_mal_id is None or pd.isna(source_mal_id):
            continue
        source_mal_id = int(source_mal_id)
        source_id = mal_to_anilist.get(source_mal_id) or _identifier(
            source_mal_id, "mal"
        )
        related_id = _identifier(relation.get("related_anilist_id"), "anilist")
        if related_id is None:
            related_id = _identifier(relation.get("related_mal_id"), "mal")

        if relation_type == "PREQUEL":
            sequel_mal_ids.add(source_mal_id)
            if related_id is not None and related_id[0] == "anilist":
                prequel_ids_by_mal_id.setdefault(source_mal_id, []).append(
                    related_id[1]
                )

        if (
            relation_type in FRANCHISE_RELATION_TYPES
            and source_id is not None
            and related_id is not None
        ):
            graph.union(source_id, related_id)

    components = {}
    for _, row in prepared.iterrows():
        mal_id = int(row["mal_id"])
        title_id = mal_to_anilist.get(mal_id) or _identifier(mal_id, "mal")
        root = graph.find(title_id)
        components.setdefault(root, []).append((mal_id, title_id))

    franchise_ids = {}
    for root, members in components.items():
        anilist_ids = [
            title_id[1] for _, title_id in members if title_id[0] == "anilist"
        ]
        franchise_id = min(anilist_ids) if anilist_ids else min(
            mal_id for mal_id, _ in members
        )
        for mal_id, _ in members:
            franchise_ids[mal_id] = franchise_id

    prepared["franchise_id"] = prepared["mal_id"].map(
        lambda mal_id: franchise_ids[int(mal_id)]
    ).astype("Int64")
    prepared["is_sequel"] = prepared["mal_id"].isin(sequel_mal_ids)
    prepared["prequel_anilist_id"] = prepared["mal_id"].map(
        lambda mal_id: next(
            iter(dict.fromkeys(prequel_ids_by_mal_id.get(int(mal_id), []))),
            None,
        )
    ).astype("Int64")
    prepared = prepared.drop(
        columns=["has_prequel", "prequel_mal_ids", "status"],
        errors="ignore",
    )
    return prepared


def remove_holdout_rows(
    titles: pd.DataFrame,
    processed_dir: str | Path,
) -> pd.DataFrame:
    """Freeze holdout IDs once, then return development titles only."""
    holdout = titles.loc[titles["is_holdout"], ["mal_id"]].drop_duplicates()
    processed_dir = Path(processed_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)
    holdout_ids_path = processed_dir / "frozen_holdout_ids.csv"
    if not holdout_ids_path.exists():
        holdout.to_csv(holdout_ids_path, index=False, mode="x")
    return titles.loc[~titles["is_holdout"]].drop(columns="is_holdout").copy()


def update_processed_table(data_dir: str | Path = Path("data")) -> pd.DataFrame:
    data_dir = Path(data_dir)
    processed_dir = data_dir / "processed"
    titles_path = processed_dir / "rated_titles.parquet"
    relations_path = processed_dir / "title_relations.parquet"
    metadata_path = data_dir / "interim" / "anilist_metadata.parquet"
    titles = pd.read_parquet(titles_path)
    relations = pd.read_parquet(relations_path)
    metadata = pd.read_parquet(metadata_path)

    relations = filter_holdout_relations(relations, metadata)
    prepared = prepare_processed_titles(titles, relations, metadata)
    prepared = remove_holdout_rows(prepared, processed_dir)
    temporary_path = titles_path.with_name(f"{titles_path.stem}.tmp.parquet")
    prepared.to_parquet(temporary_path, index=False)
    temporary_path.replace(titles_path)
    temporary_relations_path = relations_path.with_name(
        f"{relations_path.stem}.tmp.parquet"
    )
    relations.to_parquet(temporary_relations_path, index=False)
    temporary_relations_path.replace(relations_path)
    print(f"Updated {len(prepared)} titles in {titles_path}")
    return prepared


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Add franchise and evaluation features to rated titles."
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    args = parser.parse_args()
    update_processed_table(args.data_dir)


if __name__ == "__main__":
    main()
