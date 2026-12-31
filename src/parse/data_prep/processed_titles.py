from pathlib import Path

import pandas as pd

from ..project_config import get_evaluation_years, get_reception_columns
from .franchise import add_franchise_features
from .table_schema import rename_reception_columns, standardize_columns
from .tags import frequent_tag_names_by_id


def _main_studio(studios: object) -> str | None:
    if studios is None or (
        pd.api.types.is_scalar(studios) and pd.isna(studios)
    ):
        return None
    if hasattr(studios, "tolist"):
        studios = studios.tolist()
    if not isinstance(studios, (list, tuple)):
        raise ValueError("AniList studios must be a list")

    for studio in studios:
        if not isinstance(studio, dict):
            continue
        name = studio.get("name")
        if studio.get("isMain") is True and isinstance(name, str) and name.strip():
            return name.strip()
    return None


def _holdout_flags(release_year: pd.Series) -> pd.Series:
    _, holdout_years = get_evaluation_years()
    return release_year.isin(holdout_years).fillna(False).astype(bool)


def _freeze_holdout_ids(
    titles: pd.DataFrame,
    processed_dir: str | Path | None,
) -> None:
    if processed_dir is None:
        return
    processed_dir = Path(processed_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)
    output_path = processed_dir / "frozen_holdout_ids.csv"
    if not output_path.exists():
        titles.loc[titles["is_holdout"], ["mal_id"]].drop_duplicates().to_csv(
            output_path,
            index=False,
            mode="x",
        )


def prepare_processed_titles(
    ratings: pd.DataFrame,
    metadata: pd.DataFrame,
    relations: pd.DataFrame,
    processed_dir: str | Path | None = None,
    include_holdout: bool = False,
) -> pd.DataFrame:
    """Build the finalized title table, excluding holdout rows by default."""
    tags_by_mal_id = frequent_tag_names_by_id(metadata.to_dict("records"))
    normalized_ratings = standardize_columns(ratings).drop(
        columns=list(get_reception_columns()),
        errors="ignore",
    )
    normalized_metadata = standardize_columns(metadata)
    compact_metadata = normalized_metadata.drop(columns=["relations"], errors="ignore")
    compact_metadata["tags"] = compact_metadata["mal_id"].map(
        lambda mal_id: tags_by_mal_id.get(int(mal_id), [])
    )
    if "studios" in compact_metadata.columns:
        compact_metadata["main_studio"] = compact_metadata["studios"].map(_main_studio)

    titles = normalized_ratings.merge(
        compact_metadata,
        on="mal_id",
        how="left",
        validate="one_to_one",
    )
    titles = titles.drop(
        columns=["has_prequel", "prequel_mal_ids", "status"],
        errors="ignore",
    )

    release_year = pd.to_numeric(
        titles["release_date"]
        .astype("string")
        .str.extract(r"^(\d{4})")[0],
        errors="coerce",
    ).astype("Int64")
    titles["release_year"] = release_year
    titles["eval_eligible"] = (
        titles["anilist_format"].eq("TV") & release_year.notna()
    ).fillna(False).astype(bool)
    titles["is_holdout"] = _holdout_flags(release_year)
    titles = add_franchise_features(titles, relations)
    titles = rename_reception_columns(titles)

    if include_holdout:
        return titles.copy()
    _freeze_holdout_ids(titles, processed_dir)
    return titles.loc[~titles["is_holdout"]].drop(columns="is_holdout").copy()


def save_processed_titles(
    titles: pd.DataFrame,
    processed_dir: str | Path,
    suffix: str = "",
) -> Path:
    processed_dir = Path(processed_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)
    output_path = processed_dir / f"rated_titles{suffix}.parquet"
    temporary_path = output_path.with_name(f"{output_path.stem}.tmp.parquet")
    titles.to_parquet(temporary_path, index=False)
    temporary_path.replace(output_path)
    return output_path
