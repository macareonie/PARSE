import json

import pandas as pd
import pytest
import requests

from parse.data_prep.enrich_titles import (
    AniListResponseError,
    _metadata_from_response,
    _request_metadata,
    _read_or_fetch,
    build_processed_tables,
    enrich_rated_titles,
)


def test_extracts_requested_metadata():
    payload = {
        "data": {
            "Media": {
                "id": 10,
                "idMal": 123,
                "title": {"romaji": "Example"},
                "format": "TV",
                "source": "MANGA",
                "episodes": 12,
                "season": "SPRING",
                "seasonYear": 2024,
                "startDate": {"year": 2024, "month": 4, "day": 5},
                "genres": ["Drama"],
                "tags": [
                    {
                        "name": "Time Travel",
                        "rank": 80,
                        "isGeneralSpoiler": False,
                        "isMediaSpoiler": False,
                    }
                ],
                "studios": {
                    "edges": [{"isMain": True, "node": {"name": "Example Studio"}}]
                },
                "description": "A story.",
                "relations": {
                    "edges": [
                        {
                            "relationType": "SEQUEL",
                            "node": {
                                "id": 11,
                                "idMal": 124,
                                "type": "ANIME",
                                "format": "TV",
                                "title": {"romaji": "Example 2"},
                            },
                        }
                    ]
                },
                "averageScore": 82,
                "popularity": 1000,
            }
        }
    }

    metadata = _metadata_from_response(payload, 123)

    assert metadata["Release Date"] == "2024-04-05"
    assert metadata["Source"] == "MANGA"
    assert metadata["Genres"] == ["Drama"]
    assert metadata["Studios"] == [{"name": "Example Studio", "isMain": True}]
    assert metadata["Relations"][0]["malId"] == 124
    assert metadata["Average Score"] == 82
    assert metadata["AniList Match Found"] is True


def test_rejects_mismatched_mal_id():
    with pytest.raises(AniListResponseError, match="requested ID 123"):
        _metadata_from_response({"data": {"Media": {"idMal": 456}}}, 123)


def test_retries_rate_limit_using_retry_after(monkeypatch):
    sleeps = []

    class Response:
        def __init__(self, status_code, headers, text):
            self.status_code = status_code
            self.headers = headers
            self.text = text

        def raise_for_status(self):
            if self.status_code >= 400:
                raise requests.HTTPError("rate limited")

        def json(self):
            return json.loads(self.text)

    responses = iter(
        [
            Response(429, {"Retry-After": "7"}, ""),
            Response(200, {}, '{"data":{"Media":null}}'),
        ]
    )
    monkeypatch.setattr(
        "parse.data_prep.enrich_titles.requests.post", lambda *args, **kwargs: next(responses)
    )
    monkeypatch.setattr("parse.data_prep.enrich_titles.time.sleep", sleeps.append)

    assert _request_metadata(123) == '{"data":{"Media":null}}'
    assert sleeps == [7.0]


def test_fetch_caches_raw_response_and_uses_cache(tmp_path, monkeypatch):
    body = json.dumps({"data": {"Media": None}})
    calls = []

    class Response:
        status_code = 200
        headers = {}
        text = body

        @staticmethod
        def json():
            return json.loads(body)

        @staticmethod
        def raise_for_status():
            return None

    monkeypatch.setattr(
        "parse.data_prep.enrich_titles.requests.post",
        lambda *args, **kwargs: calls.append(kwargs) or Response(),
    )
    monkeypatch.setattr("parse.data_prep.enrich_titles.time.sleep", lambda _: None)

    assert _read_or_fetch(123, tmp_path) == {"data": {"Media": None}}
    assert _read_or_fetch(123, tmp_path) == {"data": {"Media": None}}
    assert len(calls) == 1
    assert json.loads((tmp_path / "mal_123.json").read_text()) == {
        "data": {"Media": None}
    }


def test_pipeline_persists_sample_outputs(tmp_path, monkeypatch):
    xml_path = tmp_path / "export.xml"
    xml_path.write_text(
        """<myanimelist><anime>
        <series_animedb_id>123</series_animedb_id>
        <series_title>Example</series_title><series_type>TV</series_type>
        <series_episodes>12</series_episodes><my_score>8</my_score>
        <my_status>Completed</my_status>
        </anime></myanimelist>""",
        encoding="utf-8",
    )
    payload = {
        "data": {
            "Media": {
                "id": 10,
                "idMal": 123,
                "genres": ["Drama"],
                "tags": [],
                "studios": {"edges": []},
                "relations": {"edges": []},
            }
        }
    }

    class Response:
        status_code = 200
        headers = {}
        text = json.dumps(payload)

        @staticmethod
        def json():
            return payload

        @staticmethod
        def raise_for_status():
            return None

    monkeypatch.setattr(
        "parse.data_prep.enrich_titles.requests.post", lambda *args, **kwargs: Response()
    )
    monkeypatch.setattr("parse.data_prep.enrich_titles.time.sleep", lambda _: None)

    result = enrich_rated_titles(xml_path, tmp_path, limit=1)

    titles, relations = result
    assert titles.loc[0, "genres"] == ["Drama"]
    assert "isGeneralSpoiler" not in repr(titles.loc[0, "tags"])
    assert "relations" not in titles.columns
    assert relations.empty
    assert pd.read_parquet(tmp_path / "processed" / "rated_titles_sample.parquet").loc[
        0, "anilist_id"
    ] == 10
    assert (tmp_path / "interim" / "mal_rated_titles_sample.parquet").exists()
    assert (tmp_path / "raw" / "anilist" / "mal_123.json").exists()


def test_builds_compact_titles_and_anime_relations(tmp_path):
    ratings = pd.DataFrame(
        [
            {"MAL ID": 123, "Title": "Current", "Score": 8},
            {"MAL ID": 456, "Title": "Prequel", "Score": 9},
        ]
    )
    metadata = pd.DataFrame(
        [
            {
                "MAL ID": 123,
                "AniList ID": 10,
                "AniList Match Found": True,
                "Genres": ["Drama"],
                "Tags": [
                    {
                        "name": "Time Travel",
                        "rank": 90,
                        "isGeneralSpoiler": False,
                        "isMediaSpoiler": False,
                    }
                ],
                "Relations": [
                    {
                        "relationType": "PREQUEL",
                        "malId": 456,
                        "aniListId": 20,
                        "type": "ANIME",
                        "format": "TV",
                        "title": "Prequel",
                    },
                    {
                        "relationType": "SIDE_STORY",
                        "malId": 789,
                        "aniListId": 30,
                        "type": "ANIME",
                        "format": "OVA",
                        "title": "Side Story",
                    },
                    {
                        "relationType": "ADAPTATION",
                        "malId": 999,
                        "aniListId": 40,
                        "type": "MANGA",
                        "format": "MANGA",
                        "title": "Manga",
                    },
                ],
            },
            {
                "MAL ID": 456,
                "AniList ID": 20,
                "AniList Match Found": True,
                "Genres": [],
                "Tags": [],
                "Relations": [],
            },
        ]
    )

    titles, relations = build_processed_tables(ratings, metadata, tmp_path)

    current = titles.loc[titles["mal_id"] == 123].iloc[0]
    assert current["tags"] == []
    assert current["prequel_anilist_id"] == 20
    assert current["is_sequel"]
    assert "has_prequel" not in titles.columns
    assert "prequel_mal_ids" not in titles.columns
    assert "status" not in titles.columns
    assert "isGeneralSpoiler" not in repr(current["tags"])
    assert len(relations) == 2
    assert set(relations["relation_type"]) == {"PREQUEL", "SIDE_STORY"}
    assert relations.loc[
        relations["relation_type"] == "PREQUEL", "prequel_rated_score"
    ].iloc[0] == 9
    assert pd.isna(
        relations.loc[
            relations["relation_type"] == "SIDE_STORY", "prequel_rated_score"
        ].iloc[0]
    )
    assert pd.read_parquet(tmp_path / "title_relations.parquet").shape[0] == 2


def test_prequel_flag_does_not_depend_on_related_mal_id(tmp_path):
    ratings = pd.DataFrame([{"MAL ID": 123, "Score": 8}])
    metadata = pd.DataFrame(
        [
            {
                "MAL ID": 123,
                "Tags": [],
                "Relations": [
                    {
                        "relationType": "PREQUEL",
                        "malId": None,
                        "type": "ANIME",
                    }
                ],
            }
        ]
    )

    titles, relations = build_processed_tables(ratings, metadata, tmp_path)

    assert titles.loc[0, "is_sequel"]
    assert pd.isna(titles.loc[0, "prequel_anilist_id"])
    assert pd.isna(relations.loc[0, "related_mal_id"])


def test_pipeline_logs_missing_match_once_when_using_cache(tmp_path, monkeypatch):
    xml_path = tmp_path / "export.xml"
    xml_path.write_text(
        """<myanimelist><anime>
        <series_animedb_id>123</series_animedb_id>
        <series_title>Example</series_title><series_type>TV</series_type>
        <series_episodes>12</series_episodes><my_score>8</my_score>
        <my_status>Completed</my_status>
        </anime></myanimelist>""",
        encoding="utf-8",
    )
    calls = []

    class Response:
        status_code = 200
        headers = {}
        text = '{"data":{"Media":null}}'

        @staticmethod
        def json():
            return {"data": {"Media": None}}

        @staticmethod
        def raise_for_status():
            return None

    monkeypatch.setattr(
        "parse.data_prep.enrich_titles.requests.post",
        lambda *args, **kwargs: calls.append(kwargs) or Response(),
    )
    monkeypatch.setattr("parse.data_prep.enrich_titles.time.sleep", lambda _: None)

    enrich_rated_titles(xml_path, tmp_path, limit=1)
    enrich_rated_titles(xml_path, tmp_path, limit=1)

    failures = (tmp_path / "interim" / "anilist_failures.jsonl").read_text()
    assert len(failures.splitlines()) == 1
    assert "No matching AniList anime" in failures
    assert len(calls) == 1


def test_pipeline_logs_request_failure_and_still_saves_results(tmp_path, monkeypatch):
    xml_path = tmp_path / "export.xml"
    xml_path.write_text(
        """<myanimelist><anime>
        <series_animedb_id>123</series_animedb_id>
        <series_title>Example</series_title><series_type>TV</series_type>
        <series_episodes>12</series_episodes><my_score>8</my_score>
        <my_status>Completed</my_status>
        </anime></myanimelist>""",
        encoding="utf-8",
    )
    calls = []

    def fail_request(*args, **kwargs):
        calls.append(kwargs)
        raise requests.ConnectionError("offline")

    monkeypatch.setattr("parse.data_prep.enrich_titles.requests.post", fail_request)
    monkeypatch.setattr("parse.data_prep.enrich_titles.time.sleep", lambda _: None)

    titles, _ = enrich_rated_titles(xml_path, tmp_path, limit=1)

    assert len(calls) == 3
    assert not titles.loc[0, "anilist_match_found"]
    failures = (tmp_path / "interim" / "anilist_failures.jsonl").read_text()
    assert "offline" in failures
    assert (tmp_path / "processed" / "rated_titles_sample.parquet").exists()
