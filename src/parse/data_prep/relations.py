from pathlib import Path

import pandas as pd

from ..project_config import get_evaluation_years
from .table_schema import standardize_columns


RELATION_COLUMNS = [
    "mal_id",
    "relation_type",
    "related_mal_id",
    "related_anilist_id",
    "related_title",
    "related_format",
    "prequel_rated_score",
]


def _as_list(value: object) -> list:
    if isinstance(value, (list, tuple)):
        return list(value)
    if hasattr(value, "tolist"):
        result = value.tolist()
        return result if isinstance(result, list) else []
    return []


def build_relations_table(
    ratings: pd.DataFrame,
    metadata: pd.DataFrame,
    include_holdout: bool = False,
) -> pd.DataFrame:
    """Build normalized anime-to-anime relations from raw interim records."""
    normalized_ratings = standardize_columns(ratings)
    normalized_metadata = standardize_columns(metadata)
    rated_scores = dict(zip(normalized_ratings["mal_id"], normalized_ratings["score"]))
    holdout_mal_ids: set[int] = set()
    holdout_anilist_ids: set[int] = set()
    if not include_holdout:
        release_years = pd.to_numeric(
            normalized_metadata["release_date"]
            .astype("string")
            .str.extract(r"^(\d{4})")[0],
            errors="coerce",
        )
        _, holdout_years = get_evaluation_years()
        holdout = normalized_metadata.loc[release_years.isin(holdout_years)]
        holdout_mal_ids = set(
            pd.to_numeric(holdout["mal_id"], errors="coerce").dropna().astype(int)
        )
        holdout_anilist_ids = set(
            pd.to_numeric(holdout["anilist_id"], errors="coerce").dropna().astype(int)
        )

    relation_rows = []
    for record in normalized_metadata.to_dict("records"):
        mal_id = record.get("mal_id")
        if mal_id is None or pd.isna(mal_id) or int(mal_id) in holdout_mal_ids:
            continue
        mal_id = int(mal_id)
        for relation in _as_list(record.get("relations")):
            if not isinstance(relation, dict):
                continue
            relation_type = relation.get("relationType")
            if relation.get("type") != "ANIME" or not isinstance(relation_type, str):
                continue

            related_mal_id = relation.get("malId")
            related_anilist_id = relation.get("aniListId")
            if related_mal_id is not None:
                related_mal_id = int(related_mal_id)
            if related_anilist_id is not None:
                related_anilist_id = int(related_anilist_id)
            if (
                (related_mal_id is not None and int(related_mal_id) in holdout_mal_ids)
                or (
                    related_anilist_id is not None
                    and int(related_anilist_id) in holdout_anilist_ids
                )
            ):
                continue

            relation_rows.append(
                {
                    "mal_id": mal_id,
                    "relation_type": relation_type,
                    "related_mal_id": related_mal_id,
                    "related_anilist_id": related_anilist_id,
                    "related_title": relation.get("title"),
                    "related_format": relation.get("format"),
                    "prequel_rated_score": (
                        rated_scores.get(related_mal_id)
                        if relation_type == "PREQUEL"
                        else None
                    ),
                }
            )
    return pd.DataFrame(relation_rows, columns=RELATION_COLUMNS)


def save_relations_table(
    relations: pd.DataFrame,
    processed_dir: str | Path,
    suffix: str = "",
) -> Path:
    processed_dir = Path(processed_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)
    output_path = processed_dir / f"title_relations{suffix}.parquet"
    temporary_path = output_path.with_name(f"{output_path.stem}.tmp.parquet")
    relations.to_parquet(temporary_path, index=False)
    temporary_path.replace(output_path)
    return output_path
