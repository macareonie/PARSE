import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time

import pandas as pd

from .enrich_titles import (
    API_URL,
    REQUEST_DELAY_SECONDS,
    _request_graphql,
)
from .tags import filtered_tag_names


QUERY_SEASON = """
query ($season: MediaSeason, $year: Int, $page: Int) {
  Page(page: $page, perPage: 50) {
    pageInfo { hasNextPage }
    media(
      season: $season,
      seasonYear: $year,
      type: ANIME,
      format: TV
    ) {
      id
      idMal
      type
      title { romaji english }
      format
      episodes
      source
      tags { name rank isGeneralSpoiler isMediaSpoiler }
      season
      seasonYear
      startDate { year month day }
      genres
      description(asHtml: false)
      studios { edges { isMain node { name } } }
      relations {
        edges {
          relationType
          node { id idMal type format title { romaji english } }
        }
      }
      averageScore
      popularity
    }
  }
}
"""

FEATURE_COLUMNS = {
    "Synopsis": "Has Synopsis",
    "Studio": "Has Studio",
    "Episode Count": "Has Episode Count",
    "Source": "Has Source",
    "Genres": "Has Genres",
}


def _has_value(value: object) -> bool:
    if value is None:
        return False
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, (list, tuple)):
        return bool(value)
    return not bool(pd.isna(value))


def _coverage_table(media_items: list[dict]) -> pd.DataFrame:
    rows = []
    for media in media_items:
        title = media.get("title") or {}
        studio_edges = (media.get("studios") or {}).get("edges") or []
        studios = [
            edge["node"]["name"]
            for edge in studio_edges
            if isinstance(edge, dict)
            and isinstance(edge.get("node"), dict)
            and edge["node"].get("name")
        ]
        values = {
            "Synopsis": media.get("description"),
            "Studio": studios,
            "Episode Count": media.get("episodes"),
            "Source": media.get("source"),
            "Genres": media.get("genres"),
        }
        eligible_tags = filtered_tag_names(media.get("tags"))
        row = {
            "AniList ID": media.get("id"),
            "MAL ID": media.get("idMal"),
            "Title": title.get("romaji") or title.get("english"),
            "Format": media.get("format"),
            "Eligible Tags": eligible_tags,
            "Eligible Tag Count": len(eligible_tags),
            **{
                FEATURE_COLUMNS[feature]: _has_value(value)
                for feature, value in values.items()
            },
        }
        rows.append(row)
    coverage = pd.DataFrame(
        rows,
        columns=[
            "AniList ID",
            "MAL ID",
            "Title",
            "Format",
            "Eligible Tags",
            "Eligible Tag Count",
            *FEATURE_COLUMNS.values(),
        ],
    )
    for column in FEATURE_COLUMNS.values():
        coverage[column] = coverage[column].astype(bool)
    for column in ("AniList ID", "MAL ID"):
        coverage[column] = coverage[column].astype("Int64")
    return coverage


def _save_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(f"{path.stem}.tmp{path.suffix}")
    temporary_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    temporary_path.replace(path)


def fetch_season(
    year: int = 2027,
    season: str = "WINTER",
    data_dir: str | Path = Path("data"),
) -> pd.DataFrame:
    """Fetch a TV season, save its raw pages, and write feature coverage tables."""
    season = season.upper()
    if season not in {"WINTER", "SPRING", "SUMMER", "FALL"}:
        raise ValueError(f"Unknown AniList season: {season!r}")

    responses = []
    media_items = []
    page = 1
    while True:
        if page > 1:
            time.sleep(REQUEST_DELAY_SECONDS)
        body, payload = _request_graphql(
            QUERY_SEASON,
            {"season": season, "year": year, "page": page},
        )
        page_data = payload.get("data", {}).get("Page")
        if not isinstance(page_data, dict):
            raise ValueError(f"AniList response is missing data.Page on page {page}")
        page_media = page_data.get("media")
        page_info = page_data.get("pageInfo")
        if not isinstance(page_media, list) or not isinstance(page_info, dict):
            raise ValueError(f"AniList returned invalid season data on page {page}")

        responses.append(json.loads(body))
        media_items.extend(page_media)
        if not page_info.get("hasNextPage"):
            break
        page += 1

    coverage = _coverage_table(media_items)
    summary = pd.DataFrame(
        [
            {
                "Feature": feature,
                "Filled": int(coverage[column].sum()),
                "Total Shows": len(coverage),
                "Share Filled": (
                    float(coverage[column].mean()) if len(coverage) else 0.0
                ),
            }
            for feature, column in FEATURE_COLUMNS.items()
        ]
    )

    data_dir = Path(data_dir)
    season_key = f"{season.lower()}_{year}"
    raw_path = data_dir / "raw" / "anilist" / f"season_{season_key}.json"
    coverage_path = data_dir / "processed" / f"{season_key}_feature_coverage.csv"
    summary_path = (
        data_dir / "processed" / f"{season_key}_feature_coverage_summary.csv"
    )
    _save_json(
        raw_path,
        {
            "endpoint": API_URL,
            "fetched_at": datetime.now(timezone.utc).isoformat(),
            "season": season,
            "year": year,
            "format_filter": "TV",
            "pages": responses,
        },
    )
    coverage_path.parent.mkdir(parents=True, exist_ok=True)
    coverage.to_csv(coverage_path, index=False)
    summary.to_csv(summary_path, index=False)
    print(f"Saved {len(coverage)} shows to {coverage_path}")
    print(f"Saved raw AniList pages to {raw_path}")
    return coverage


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fetch seasonal TV anime from AniList and measure feature coverage."
    )
    parser.add_argument("--year", type=int, default=2027)
    parser.add_argument(
        "--season",
        choices=["WINTER", "SPRING", "SUMMER", "FALL"],
        default="WINTER",
    )
    args = parser.parse_args()
    fetch_season(args.year, args.season)


if __name__ == "__main__":
    main()
