import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time

import pandas as pd
import requests

from .parse_mal_export import parse_mal_export
from .franchise import (
    filter_holdout_relations,
    prepare_processed_titles,
    remove_holdout_rows,
    standardize_columns,
)


API_URL = "https://graphql.anilist.co"
REQUEST_DELAY_SECONDS = 2.5
MAX_ATTEMPTS = 3
TIMEOUT_SECONDS = 30

QUERY_BY_MAL_ID = """
query ($idMal: Int) {
  Media(idMal: $idMal, type: ANIME) {
    id
    idMal
    title { romaji english }
    format
    source
    episodes
    season
    seasonYear
    startDate { year month day }
    genres
    tags { name rank isGeneralSpoiler isMediaSpoiler }
    studios { edges { isMain node { name } } }
    description(asHtml: false)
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
"""

METADATA_COLUMNS = [
    "MAL ID",
    "AniList Match Found",
    "AniList ID",
    "AniList Format",
    "Source",
    "AniList Episode Count",
    "Genres",
    "Tags",
    "Studios",
    "Release Date",
    "Season",
    "Season Year",
    "Synopsis",
    "Relations",
    "Average Score",
    "Popularity",
]

RELATION_COLUMNS = [
    "MAL ID",
    "Relation Type",
    "Related MAL ID",
    "Related AniList ID",
    "Related Title",
    "Related Format",
    "Prequel Rated Score",
]


class AniListResponseError(ValueError):
    """Raised when AniList returns a response that cannot be used."""


def _cache_path(raw_dir: Path, mal_id: int) -> Path:
    return raw_dir / f"mal_{mal_id}.json"


def _request_graphql(query: str, variables: dict) -> tuple[str, dict]:
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            response = requests.post(
                API_URL,
                json={"query": query, "variables": variables},
                timeout=TIMEOUT_SECONDS,
            )
        except requests.RequestException:
            if attempt == MAX_ATTEMPTS:
                raise
            time.sleep(2 ** (attempt - 1))
            continue

        if response.status_code == 429 or response.status_code >= 500:
            if attempt == MAX_ATTEMPTS:
                response.raise_for_status()
            retry_after = response.headers.get("Retry-After")
            try:
                delay = float(retry_after) if retry_after else 2 ** (attempt - 1)
            except ValueError:
                delay = 2 ** (attempt - 1)
            time.sleep(delay)
            continue

        response.raise_for_status()
        try:
            payload = response.json()
        except requests.exceptions.JSONDecodeError as error:
            raise AniListResponseError("AniList returned invalid JSON") from error
        if not isinstance(payload, dict):
            raise AniListResponseError("AniList response must be a JSON object")
        if payload.get("errors"):
            messages = "; ".join(
                str(item.get("message", item)) for item in payload["errors"]
            )
            raise AniListResponseError(f"AniList GraphQL error: {messages}")
        return response.text, payload

    raise RuntimeError("AniList GraphQL request failed after all retries")


def _request_metadata(mal_id: int) -> str:
    body, _ = _request_graphql(QUERY_BY_MAL_ID, {"idMal": mal_id})
    return body


def _read_or_fetch(
    mal_id: int,
    raw_dir: Path,
) -> dict:
    path = _cache_path(raw_dir, mal_id)
    if path.exists():
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as error:
            raise AniListResponseError(f"Invalid cached response at {path}") from error
        if not isinstance(payload, dict):
            raise AniListResponseError(f"Cached response at {path} must be an object")
        return payload

    raw_dir.mkdir(parents=True, exist_ok=True)
    try:
        body = _request_metadata(mal_id)
    finally:
        time.sleep(REQUEST_DELAY_SECONDS)

    temporary_path = path.with_name(f"{path.stem}.tmp{path.suffix}")
    temporary_path.write_text(body, encoding="utf-8")
    temporary_path.replace(path)
    return json.loads(body)


def _date_string(start_date: dict | None) -> str | None:
    if not start_date or not start_date.get("year"):
        return None
    return "-".join(
        f"{start_date[key]:02d}" if key in {"month", "day"} else str(start_date[key])
        for key in ("year", "month", "day")
        if start_date.get(key)
    )


def _edges(media: dict, field: str) -> list:
    collection = media.get(field)
    if not isinstance(collection, dict) or not isinstance(
        collection.get("edges"), list
    ):
        raise AniListResponseError(f"AniList media.{field}.edges must be a list")
    return collection["edges"]


def _metadata_from_response(payload: dict, mal_id: int) -> dict:
    data = payload.get("data")
    if not isinstance(data, dict) or "Media" not in data:
        raise AniListResponseError("AniList response is missing data.Media")

    media = data["Media"]
    if media is None:
        return {"MAL ID": mal_id, "AniList Match Found": False}
    if not isinstance(media, dict):
        raise AniListResponseError("AniList data.Media must be an object or null")
    if media.get("idMal") != mal_id:
        raise AniListResponseError(
            f"AniList returned MAL ID {media.get('idMal')!r} for requested ID {mal_id}"
        )

    genres = media.get("genres")
    tags = media.get("tags")
    if not isinstance(genres, list) or not isinstance(tags, list):
        raise AniListResponseError("AniList media.genres and media.tags must be lists")
    studio_edges = _edges(media, "studios")
    relation_edges = _edges(media, "relations")
    start_date = media.get("startDate")
    if start_date is not None and not isinstance(start_date, dict):
        raise AniListResponseError("AniList media.startDate must be an object or null")

    for tag in tags:
        if not isinstance(tag, dict) or not isinstance(tag.get("name"), str):
            raise AniListResponseError("AniList tag entries must include a name")
    for edge in studio_edges:
        if (
            not isinstance(edge, dict)
            or not isinstance(edge.get("node"), dict)
            or not isinstance(edge["node"].get("name"), str)
        ):
            raise AniListResponseError("AniList studio entries must include a name")
    for edge in relation_edges:
        if (
            not isinstance(edge, dict)
            or not isinstance(edge.get("relationType"), str)
            or not isinstance(edge.get("node"), dict)
        ):
            raise AniListResponseError(
                "AniList relation entries must include relationType and node"
            )

    return {
        "MAL ID": mal_id,
        "AniList Match Found": True,
        "AniList ID": media.get("id"),
        "AniList Format": media.get("format"),
        "Source": media.get("source"),
        "AniList Episode Count": media.get("episodes"),
        "Genres": genres,
        "Tags": [
            {
                "name": tag["name"],
                "rank": tag.get("rank"),
                "isGeneralSpoiler": tag.get("isGeneralSpoiler"),
                "isMediaSpoiler": tag.get("isMediaSpoiler"),
            }
            for tag in tags
        ],
        "Studios": [
            {"name": edge["node"]["name"], "isMain": edge.get("isMain")}
            for edge in studio_edges
        ],
        "Release Date": _date_string(start_date),
        "Season": media.get("season"),
        "Season Year": media.get("seasonYear"),
        "Synopsis": media.get("description"),
        "Relations": [
            {
                "relationType": edge["relationType"],
                "aniListId": edge["node"].get("id"),
                "malId": edge["node"].get("idMal"),
                "type": edge["node"].get("type"),
                "format": edge["node"].get("format"),
                "title": (edge["node"].get("title") or {}).get("romaji")
                or (edge["node"].get("title") or {}).get("english"),
            }
            for edge in relation_edges
        ],
        "Average Score": media.get("averageScore"),
        "Popularity": media.get("popularity"),
    }


def _log_failure(failure_log: Path, mal_id: int, reason: str) -> None:
    failure_log.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "mal_id": mal_id,
        "reason": reason,
    }
    with failure_log.open("a", encoding="utf-8") as file:
        file.write(json.dumps(record, ensure_ascii=False) + "\n")


def _as_list(value: object) -> list:
    if isinstance(value, (list, tuple)):
        return list(value)
    if hasattr(value, "tolist"):
        result = value.tolist()
        return result if isinstance(result, list) else []
    return []


def build_processed_tables(
    ratings: pd.DataFrame,
    metadata: pd.DataFrame,
    processed_dir: str | Path,
    suffix: str = "",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build compact title and anime-relation tables from interim metadata."""
    rated_scores = dict(zip(ratings["MAL ID"], ratings["Score"]))
    prequel_ids_by_title = {}
    has_prequel_by_title = {}
    relation_rows = []

    for record in metadata.to_dict("records"):
        mal_id = int(record["MAL ID"])
        prequel_ids = []
        has_prequel = False
        for relation in _as_list(record.get("Relations")):
            if not isinstance(relation, dict):
                continue
            related_type = relation.get("type")
            relation_type = relation.get("relationType")
            if related_type != "ANIME" or not isinstance(relation_type, str):
                continue

            related_mal_id = relation.get("malId")
            if related_mal_id is not None:
                related_mal_id = int(related_mal_id)
            if relation_type == "PREQUEL":
                has_prequel = True
                if related_mal_id is not None:
                    prequel_ids.append(related_mal_id)

            relation_rows.append(
                {
                    "MAL ID": mal_id,
                    "Relation Type": relation_type,
                    "Related MAL ID": related_mal_id,
                    "Related AniList ID": relation.get("aniListId"),
                    "Related Title": relation.get("title"),
                    "Related Format": relation.get("format"),
                    "Prequel Rated Score": (
                        rated_scores.get(related_mal_id)
                        if relation_type == "PREQUEL"
                        else None
                    ),
                }
            )
        prequel_ids_by_title[mal_id] = list(dict.fromkeys(prequel_ids))
        has_prequel_by_title[mal_id] = has_prequel

    processed_metadata = metadata.drop(columns=["Relations"]).copy()
    processed_metadata["Tags"] = processed_metadata["Tags"].map(
        lambda value: [
            tag["name"]
            for tag in _as_list(value)
            if isinstance(tag, dict) and isinstance(tag.get("name"), str)
        ]
    )
    processed_metadata["Has Prequel"] = processed_metadata["MAL ID"].map(
        lambda mal_id: has_prequel_by_title.get(int(mal_id), False)
    )
    processed_metadata["Prequel MAL IDs"] = processed_metadata["MAL ID"].map(
        lambda mal_id: prequel_ids_by_title.get(int(mal_id), [])
    )
    titles = ratings.merge(
        processed_metadata,
        on="MAL ID",
        how="left",
        validate="one_to_one",
    )
    relations = pd.DataFrame(relation_rows, columns=RELATION_COLUMNS)
    relations = filter_holdout_relations(relations, metadata)
    titles = prepare_processed_titles(titles, relations, metadata)
    relations = standardize_columns(relations)

    processed_dir = Path(processed_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)
    if not suffix:
        titles = remove_holdout_rows(titles, processed_dir)
    output_paths = [
        (titles, processed_dir / f"rated_titles{suffix}.parquet"),
        (relations, processed_dir / f"title_relations{suffix}.parquet"),
    ]
    for frame, output_path in output_paths:
        temporary_path = output_path.with_name(f"{output_path.stem}.tmp.parquet")
        frame.to_parquet(temporary_path, index=False)
        temporary_path.replace(output_path)
    return titles, relations


def enrich_rated_titles(
    xml_path: str | Path = Path("data/raw/raw_data.xml"),
    data_dir: str | Path = Path("data"),
    limit: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fetch and persist AniList metadata for the rated titles in an MAL export."""
    data_dir = Path(data_dir)
    ratings, _ = parse_mal_export(xml_path)
    if limit is not None:
        if limit < 1:
            raise ValueError("limit must be a positive integer")
        ratings = ratings.head(limit).copy()

    suffix = "_sample" if limit is not None else ""
    interim_dir = data_dir / "interim"
    raw_dir = data_dir / "raw" / "anilist"
    processed_dir = data_dir / "processed"
    interim_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)

    ratings.to_parquet(interim_dir / f"mal_rated_titles{suffix}.parquet", index=False)
    metadata_rows = []
    failure_log = interim_dir / "anilist_failures.jsonl"

    for index, mal_id in enumerate(ratings["MAL ID"], start=1):
        mal_id = int(mal_id)
        cached = _cache_path(raw_dir, mal_id).exists()
        try:
            payload = _read_or_fetch(mal_id, raw_dir)
            metadata = _metadata_from_response(payload, mal_id)
            if not metadata["AniList Match Found"] and not cached:
                _log_failure(failure_log, mal_id, "No matching AniList anime")
        except (requests.RequestException, AniListResponseError) as error:
            _log_failure(failure_log, mal_id, str(error))
            metadata = {"MAL ID": mal_id, "AniList Match Found": False}
        metadata_rows.append(metadata)

        if index % 25 == 0:
            print(f"{index}/{len(ratings)} titles processed")

    metadata_frame = pd.DataFrame(metadata_rows, columns=METADATA_COLUMNS)
    metadata_frame.to_parquet(
        interim_dir / f"anilist_metadata{suffix}.parquet",
        index=False,
    )
    titles, relations = build_processed_tables(
        ratings,
        metadata_frame,
        processed_dir,
        suffix,
    )
    print(
        f"Saved {len(titles)} titles and {len(relations)} anime relations "
        f"to {processed_dir}"
    )
    return titles, relations


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Enrich rated MAL titles with cached AniList metadata."
    )
    parser.add_argument(
        "--xml",
        type=Path,
        default=Path("data/raw/raw_data.xml"),
        help="Path to the MyAnimeList XML export.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        help="Process only the first N titles and save to *_sample.parquet files.",
    )
    args = parser.parse_args()
    enrich_rated_titles(args.xml, limit=args.limit)


if __name__ == "__main__":
    main()
