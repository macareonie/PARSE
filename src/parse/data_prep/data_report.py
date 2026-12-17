import argparse
import json
from pathlib import Path

import pandas as pd

from .tags import MINIMUM_TAG_RANK, filtered_tag_names


def _release_year(titles: pd.DataFrame) -> pd.Series:
    if "release_year" in titles:
        return titles["release_year"].astype("string")
    return titles["release_date"].astype("string").str.extract(r"^(\d{4})")[0]


def _markdown_table(frame: pd.DataFrame, index: bool = False) -> str:
    if frame.empty:
        return "_No data._"
    headers = list(frame.columns)
    rows = frame.astype(object).where(frame.notna(), "").values.tolist()
    if index:
        headers = [frame.index.name or ""] + headers
        rows = [[label, *row] for label, row in zip(frame.index, rows)]

    def format_cell(value: object) -> str:
        if hasattr(value, "tolist"):
            value = value.tolist()
        return str(value).replace("|", "\\|").replace("\n", "<br>")

    lines = [
        "| " + " | ".join(format_cell(value) for value in headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    lines.extend(
        "| " + " | ".join(format_cell(value) for value in row) + " |"
        for row in rows
    )
    return "\n".join(lines)


def _missing(value: object) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return not value.strip()
    if isinstance(value, (list, tuple)):
        return not value
    if hasattr(value, "tolist"):
        return _missing(value.tolist())
    return bool(pd.isna(value))


def _failed_titles(data_dir: Path, titles: pd.DataFrame) -> pd.DataFrame:
    failure_path = data_dir / "interim" / "anilist_failures.jsonl"
    if not failure_path.exists():
        return pd.DataFrame(columns=["mal_id", "title", "reason"])

    failures = {}
    with failure_path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                mal_id = int(record["mal_id"])
                reason = str(record["reason"])
            except (json.JSONDecodeError, KeyError, TypeError, ValueError) as error:
                raise ValueError(
                    f"Invalid failure log entry on line {line_number}"
                ) from error
            failures.setdefault(mal_id, set()).add(reason)

    unmatched = titles.loc[
        titles["anilist_match_found"].ne(True),
        ["mal_id", "title"],
    ]
    return pd.DataFrame(
        [
            {
                "mal_id": int(row["mal_id"]),
                "title": row["title"],
                "reason": "; ".join(sorted(failures.get(int(row["mal_id"]), set())))
                or "No failure reason recorded",
            }
            for _, row in unmatched.iterrows()
        ],
        columns=["mal_id", "title", "reason"],
    )


def generate_data_report(
    data_dir: str | Path = Path("data"),
    results_dir: str | Path = Path("results"),
    season_year: int = 2027,
    season: str = "winter",
) -> Path:
    data_dir = Path(data_dir)
    titles_path = data_dir / "processed" / "rated_titles.parquet"
    relations_path = data_dir / "processed" / "title_relations.parquet"
    titles = pd.read_parquet(titles_path)
    relations = pd.read_parquet(relations_path)

    years = _release_year(titles).fillna("Unknown")
    year_counts = years.value_counts().sort_index().rename_axis("Release Year")
    score_by_year = titles.assign(**{"Release Year": years}).pivot_table(
        index="Release Year",
        columns="score",
        values="mal_id",
        aggfunc="count",
        fill_value=0,
    )
    score_summary = (
        titles.assign(**{"Release Year": years})
        .groupby("Release Year", observed=True)["score"]
        .agg(**{"Mean Score": "mean", "Median Score": "median"})
        .round(2)
    )
    score_by_year = score_by_year.join(score_summary)
    liked_by_year = (
        titles.assign(
            **{
                "Release Year": years,
                "Liked (Score >= 8)": titles["score"] >= 8,
            }
        )
        .groupby("Release Year", observed=True)["Liked (Score >= 8)"]
        .agg(["sum", "count"])
        .rename(columns={"sum": "Liked Titles", "count": "Total Titles"})
    )
    liked_by_year["Liked Share"] = (
        liked_by_year["Liked Titles"] / liked_by_year["Total Titles"]
    )
    liked_by_year["Liked Share"] = liked_by_year["Liked Share"].map(
        lambda value: f"{value:.1%}"
    )

    tv_titles = titles.loc[titles["anilist_format"].eq("TV")].copy()
    tv_years = _release_year(tv_titles).fillna("Unknown")
    tv_by_year = (
        tv_titles.assign(
            **{
                "Release Year": tv_years,
                "Liked (Score >= 8)": tv_titles["score"] >= 8,
            }
        )
        .groupby("Release Year", observed=True)["Liked (Score >= 8)"]
        .agg(["count", "sum"])
        .rename(columns={"count": "TV Titles", "sum": "Liked TV Titles"})
    )
    tv_by_year["Liked Share"] = tv_by_year["Liked TV Titles"] / tv_by_year["TV Titles"]
    tv_by_year["Liked Share"] = tv_by_year["Liked Share"].map(
        lambda value: f"{value:.1%}"
    )

    interim_path = data_dir / "interim" / "anilist_metadata.parquet"
    interim_metadata = pd.read_parquet(interim_path)
    tags_by_mal_id = dict(zip(interim_metadata["MAL ID"], interim_metadata["Tags"]))
    tv_titles["Eligible Tag Count"] = tv_titles["mal_id"].map(
        lambda mal_id: len(filtered_tag_names(tags_by_mal_id.get(mal_id, [])))
    )
    tags_by_year = (
        tv_titles.assign(**{"Release Year": tv_years})
        .groupby("Release Year", observed=True)["Eligible Tag Count"]
        .agg(
            **{
                "TV Titles": "count",
                "Total Eligible Tags": "sum",
                "Mean Tags per Show": "mean",
                "Median Tags per Show": "median",
            }
        )
        .round(2)
    )

    format_counts = titles["anilist_format"].fillna("Unknown").value_counts().rename_axis(
        "Format"
    ).to_frame("Titles")
    season_counts = titles["season"].fillna("Unknown").value_counts().rename_axis(
        "Season"
    ).to_frame("Titles")

    missing = pd.DataFrame(
        {
            "Missing": titles.apply(lambda column: column.map(_missing).sum()),
            "Total": len(titles),
        }
    )
    missing["Missing Share"] = missing["Missing"] / missing["Total"]
    missing["Missing Share"] = missing["Missing Share"].map(
        lambda value: f"{value:.1%}"
    )
    missing.index.name = "Field"
    missing = missing.reset_index()

    prequel_relations = relations.loc[relations["relation_type"].eq("PREQUEL")]
    prequel_titles = int(titles["is_sequel"].fillna(False).sum())
    rated_prequel_links = prequel_relations.loc[
        prequel_relations["prequel_rated_score"].notna()
    ]
    rated_prequel_titles = rated_prequel_links["related_mal_id"].nunique()
    failed = _failed_titles(data_dir, titles)

    season = season.lower()
    coverage_path = (
        data_dir
        / "processed"
        / f"{season}_{season_year}_feature_coverage.csv"
    )
    coverage_summary_path = (
        data_dir
        / "processed"
        / f"{season}_{season_year}_feature_coverage_summary.csv"
    )
    coverage = (
        pd.read_csv(coverage_path)
        if coverage_path.exists()
        else pd.DataFrame()
    )
    for column in ("AniList ID", "MAL ID"):
        if column in coverage:
            coverage[column] = pd.to_numeric(coverage[column]).astype("Int64")
    if "Eligible Tag Count" not in coverage:
        raise ValueError(
            f"{coverage_path} is missing Eligible Tag Count; rerun fetch_season "
            "to refresh it with the current tag filters."
        )
    winter_tags = pd.DataFrame(
        [
            {
                "Shows": len(coverage),
                "Total Eligible Tags": int(coverage["Eligible Tag Count"].sum()),
                "Mean Tags per Show": round(
                    float(coverage["Eligible Tag Count"].mean()), 2
                )
                if len(coverage)
                else 0.0,
                "Median Tags per Show": float(coverage["Eligible Tag Count"].median())
                if len(coverage)
                else 0.0,
            }
        ]
    )
    rated_tv_tag_mean = float(tv_titles["Eligible Tag Count"].mean())
    winter_tag_mean = float(winter_tags.loc[0, "Mean Tags per Show"])
    coverage_summary = (
        pd.read_csv(coverage_summary_path)
        if coverage_summary_path.exists()
        else pd.DataFrame()
    )

    if not coverage_summary.empty:
        coverage_summary["Share Filled"] = coverage_summary["Share Filled"].map(
            lambda value: f"{value:.1%}"
        )
        episode_coverage = coverage_summary.loc[
            coverage_summary["Feature"] == "Episode Count", "Share Filled"
        ]
        episode_note = (
            f"Episode count is present for {episode_coverage.iloc[0]} of shows; "
            "consider excluding it from this season's live evaluation or handling "
            "its missingness explicitly."
            if not episode_coverage.empty
            else ""
        )
    else:
        episode_note = ""

    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    report_path = results_dir / "data_analysis.md"
    report = f"""# Dataset analysis

Source: `{titles_path.as_posix()}` ({len(titles)} rated titles).

## 1. Title counts

### By AniList format

{_markdown_table(format_counts.reset_index())}

### By release year

{_markdown_table(year_counts.rename("Titles").reset_index())}

### By release season

{_markdown_table(season_counts.reset_index())}

## 2. Score distribution by release year

This is a view by the titles' release year, not the date you rated them; given
that many ratings were assigned later, it is only an indirect view of taste
drift. Interpret years with few titles cautiously.

{_markdown_table(score_by_year.reset_index())}

## 3. Liked titles by year

The project defines `liked = 1` as a score of 8 or higher (`Score >= 8`).

{_markdown_table(liked_by_year.reset_index())}

## 4. TV-only counts and liked titles by release year

{_markdown_table(tv_by_year.reset_index())}

## 5. Eligible tags per TV title by release year

Tag counts exclude general spoilers, media spoilers, and tags with rank below
{MINIMUM_TAG_RANK}. Rated titles are filtered to AniList format TV so they match
the evaluation population.

{_markdown_table(tags_by_year.reset_index())}

### {season.title()} {season_year} tag counts

{_markdown_table(winter_tags)}

Rated TV titles average {rated_tv_tag_mean:.2f} eligible tags per show, compared
with {winter_tag_mean:.2f} for the current {season.title()} {season_year} snapshot.
The lower seasonal count is consistent with tags being added after airing, but
is not proof of that effect because the populations differ in release date and
metadata maturity.

## 6. Prequel coverage

- Titles with a prequel: {prequel_titles}
- Rated prequel relationships: {len(rated_prequel_links)}
- Distinct prequel titles that were rated: {rated_prequel_titles}
- Anime prequel relationships found: {len(prequel_relations)}

## 7. Missing values by field

Empty strings and empty lists count as missing, alongside null values.

{_markdown_table(missing)}

## 8. Titles that failed to match AniList

{_markdown_table(failed)}

## 9. {season.title()} {season_year} feature coverage

The season fetch includes TV anime only. Each feature's filled share is the
fraction of listed shows with a non-empty value.

### Coverage summary

{_markdown_table(coverage_summary)}

{episode_note}

### Per-show coverage

{_markdown_table(coverage)}
"""
    report_path.write_text(report, encoding="utf-8")
    return report_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a Markdown data report.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--year", type=int, default=2027)
    parser.add_argument("--season", default="winter")
    args = parser.parse_args()
    path = generate_data_report(
        args.data_dir,
        args.results_dir,
        args.year,
        args.season,
    )
    print(f"Saved report to {path}")


if __name__ == "__main__":
    main()
