import json

import pandas as pd
import pytest
import requests

from parse.data_prep.enrich_titles import (
    AniListResponseError,
    _metadata_from_response,
    _request_metadata,
    _read_or_fetch,
    enrich_rated_titles,
)
from parse.data_prep.prepare_tables import prepare_tables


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
                "averageScore": 82,
                "popularity": 1000,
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

    ratings, metadata = enrich_rated_titles(xml_path, tmp_path, limit=1)
    assert ratings.loc[0, "MAL ID"] == 123
    assert metadata.loc[0, "AniList ID"] == 10
    assert metadata.loc[0, "Average Score"] == 82
    assert metadata.loc[0, "Popularity"] == 1000
    assert (tmp_path / "interim" / "mal_rated_titles_sample.parquet").exists()
    assert (tmp_path / "interim" / "anilist_metadata_sample.parquet").exists()
    assert not (tmp_path / "processed" / "rated_titles_sample.parquet").exists()

    titles, relations = prepare_tables(tmp_path, suffix="_sample")
    assert titles.loc[0, "genres"] == ["Drama"]
    assert "isGeneralSpoiler" not in repr(titles.loc[0, "tags"])
    assert "relations" not in titles.columns
    assert relations.empty
    saved_titles = pd.read_parquet(
        tmp_path / "processed" / "rated_titles_sample.parquet"
    )
    assert saved_titles.loc[0, "anilist_id"] == 10
    assert saved_titles.loc[0, "recv_average_score"] == 82
    assert saved_titles.loc[0, "recv_popularity"] == 1000
    assert (tmp_path / "raw" / "anilist" / "mal_123.json").exists()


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

    ratings, metadata = enrich_rated_titles(xml_path, tmp_path, limit=1)

    assert len(calls) == 3
    assert ratings.loc[0, "MAL ID"] == 123
    assert not metadata.loc[0, "AniList Match Found"]
    failures = (tmp_path / "interim" / "anilist_failures.jsonl").read_text()
    assert "offline" in failures
    assert (tmp_path / "interim" / "anilist_metadata_sample.parquet").exists()
    assert not (tmp_path / "processed" / "rated_titles_sample.parquet").exists()
