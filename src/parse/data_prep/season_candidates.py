import json
from pathlib import Path

import pandas as pd

from .tags import filtered_tag_names


def _release_date(start_date: object) -> str | None:
    if not isinstance(start_date, dict) or not start_date.get("year"):
        return None
    parts = [start_date["year"]]
    if start_date.get("month"):
        parts.append(start_date["month"])
    if start_date.get("day"):
        parts.append(start_date["day"])
    return "-".join(
        f"{part:02d}" if index else str(part)
        for index, part in enumerate(parts)
    )


def _relation_records(media: dict) -> list[dict]:
    relations = media.get("relations") or {}
    edges = relations.get("edges") if isinstance(relations, dict) else None
    if not isinstance(edges, list):
        raise ValueError("AniList season record relations.edges must be a list")

    records = []
    for edge in edges:
        if not isinstance(edge, dict) or not isinstance(edge.get("node"), dict):
            raise ValueError("AniList relation edges must contain a node object")
        node = edge["node"]
        title = node.get("title") or {}
        records.append(
            {
                "relation_type": edge.get("relationType"),
                "related_anilist_id": node.get("id"),
                "related_mal_id": node.get("idMal"),
                "related_type": node.get("type"),
                "related_format": node.get("format"),
                "related_title": title.get("english") or title.get("romaji"),
            }
        )
    return records


def season_candidates(media_items: list[dict]) -> pd.DataFrame:
    """Convert AniList seasonal media records to logistic-ready title rows."""
    rows = []
    seen_ids = set()
    for media in media_items:
        if not isinstance(media, dict):
            raise ValueError("AniList season media entries must be objects")
        anilist_id = media.get("id")
        if type(anilist_id) is not int or anilist_id < 1:
            raise ValueError(f"Invalid AniList candidate ID: {anilist_id!r}")
        if anilist_id in seen_ids:
            raise ValueError(f"Duplicate AniList candidate ID: {anilist_id}")
        seen_ids.add(anilist_id)

        relations = _relation_records(media)
        prequel_relations = [
            relation
            for relation in relations
            if relation["relation_type"] == "PREQUEL"
            and relation["related_type"] == "ANIME"
            and type(relation["related_anilist_id"]) is int
        ]
        title = media.get("title") or {}
        studios = (media.get("studios") or {}).get("edges") or []
        studio_rows = [
            {"name": edge["node"]["name"], "isMain": edge.get("isMain")}
            for edge in studios
            if isinstance(edge, dict)
            and isinstance(edge.get("node"), dict)
            and isinstance(edge["node"].get("name"), str)
        ]
        main_studio = next(
            (
                studio["name"]
                for studio in studio_rows
                if studio["isMain"] is True
            ),
            None,
        )
        start_date = media.get("startDate")
        release_date = _release_date(start_date)
        release_year = (
            int(release_date[:4]) if release_date and release_date[:4].isdigit() else None
        )
        rows.append(
            {
                "mal_id": media.get("idMal"),
                "title": title.get("english") or title.get("romaji"),
                "type": media.get("type"),
                "episode_count": media.get("episodes"),
                "anilist_match_found": True,
                "anilist_id": anilist_id,
                "anilist_format": media.get("format"),
                "source": media.get("source"),
                "anilist_episode_count": media.get("episodes"),
                "genres": media.get("genres") or [],
                "tags": filtered_tag_names(media.get("tags") or []),
                "studios": studio_rows,
                "main_studio": main_studio,
                "release_date": release_date,
                "release_year": release_year,
                "season": media.get("season"),
                "season_year": media.get("seasonYear"),
                "synopsis": media.get("description"),
                "recv_average_score": media.get("averageScore"),
                "recv_popularity": media.get("popularity"),
                "relations": relations,
                "is_sequel": any(
                    relation["relation_type"] == "PREQUEL"
                    for relation in relations
                ),
                "prequel_anilist_ids": list(
                    dict.fromkeys(
                        relation["related_anilist_id"]
                        for relation in prequel_relations
                    )
                ),
                "eval_eligible": (
                    media.get("format") == "TV" and release_year is not None
                ),
            }
        )
    return pd.DataFrame(rows)


def load_season_candidates(
    data_dir: str | Path,
    season: str,
    year: int,
) -> pd.DataFrame:
    season_key = f"{season.lower()}_{year}"
    raw_path = (
        Path(data_dir) / "raw" / "anilist" / f"season_{season_key}.json"
    )
    try:
        payload = json.loads(raw_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"Invalid AniList season response file: {raw_path}") from error
    pages = payload.get("pages") if isinstance(payload, dict) else None
    if not isinstance(pages, list):
        raise ValueError(f"AniList season response is missing pages: {raw_path}")

    media_items = []
    for page_number, page in enumerate(pages, start=1):
        page_media = page.get("data", {}).get("Page", {}).get("media")
        if not isinstance(page_media, list):
            raise ValueError(
                f"AniList season response page {page_number} has invalid media"
            )
        media_items.extend(page_media)

    candidates = season_candidates(media_items)
    interim_path = (
        Path(data_dir) / "interim" / f"season_{season_key}_candidates.parquet"
    )
    interim_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = interim_path.with_name(f"{interim_path.stem}.tmp.parquet")
    candidates.to_parquet(temporary_path, index=False)
    temporary_path.replace(interim_path)
    print(f"Saved {len(candidates)} seasonal candidate rows to {interim_path}")
    return candidates
