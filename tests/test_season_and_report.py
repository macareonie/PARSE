import json

import pandas as pd

from parse.data_prep.data_report import generate_data_report
from parse.data_prep.fetch_season import fetch_season
from parse.data_prep.season_candidates import season_candidates
from parse.data_prep.tags import filtered_tag_names


def test_filters_tags_by_spoiler_flags_and_rank():
    tags = [
        {
            "name": "At Cutoff",
            "rank": 60,
            "isGeneralSpoiler": False,
            "isMediaSpoiler": False,
        },
        {
            "name": "General Spoiler",
            "rank": 90,
            "isGeneralSpoiler": True,
            "isMediaSpoiler": False,
        },
        {
            "name": "Media Spoiler",
            "rank": 90,
            "isGeneralSpoiler": False,
            "isMediaSpoiler": True,
        },
        {
            "name": "Low Rank",
            "rank": 59,
            "isGeneralSpoiler": False,
            "isMediaSpoiler": False,
        },
    ]

    assert filtered_tag_names(tags) == ["At Cutoff"]


def test_fetch_season_paginates_and_saves_raw_and_coverage(tmp_path, monkeypatch):
    calls = []
    pages = [
        {
            "data": {
                "Page": {
                    "pageInfo": {"hasNextPage": True},
                    "media": [
                        {
                            "id": 1,
                            "idMal": 11,
                            "title": {"romaji": "Show One"},
                            "format": "TV",
                            "episodes": 12,
                            "source": "MANGA",
                            "tags": [
                                {
                                    "name": "Valid",
                                    "rank": 60,
                                    "isGeneralSpoiler": False,
                                    "isMediaSpoiler": False,
                                },
                                {
                                    "name": "Spoiler",
                                    "rank": 90,
                                    "isGeneralSpoiler": True,
                                    "isMediaSpoiler": False,
                                },
                            ],
                            "genres": ["Drama"],
                            "description": "Synopsis",
                            "studios": {
                                "edges": [{"node": {"name": "Studio One"}}]
                            },
                        }
                    ],
                }
            }
        },
        {
            "data": {
                "Page": {
                    "pageInfo": {"hasNextPage": False},
                    "media": [
                        {
                            "id": 2,
                            "idMal": None,
                            "title": {"english": "Show Two"},
                            "format": "TV",
                            "episodes": None,
                            "source": None,
                            "tags": [],
                            "genres": [],
                            "description": None,
                            "studios": {"edges": []},
                        }
                    ],
                }
            }
        },
    ]

    def request(query, variables):
        calls.append(variables)
        page = variables["page"]
        return json.dumps(pages[page - 1]), pages[page - 1]

    monkeypatch.setattr("parse.data_prep.fetch_season._request_graphql", request)
    monkeypatch.setattr("parse.data_prep.fetch_season.time.sleep", lambda _: None)

    coverage = fetch_season(data_dir=tmp_path)

    assert [call["page"] for call in calls] == [1, 2]
    assert coverage["Title"].tolist() == ["Show One", "Show Two"]
    assert coverage.loc[0, "Has Synopsis"]
    assert not coverage.loc[1, "Has Episode Count"]
    assert coverage["Eligible Tag Count"].tolist() == [1, 0]
    assert pd.read_csv(
        tmp_path / "processed" / "winter_2027_feature_coverage.csv"
    ).shape[0] == 2
    summary = pd.read_csv(
        tmp_path / "processed" / "winter_2027_feature_coverage_summary.csv"
    )
    assert summary.loc[summary["Feature"] == "Studio", "Share Filled"].iloc[0] == 0.5
    raw = json.loads(
        (tmp_path / "raw" / "anilist" / "season_winter_2027.json").read_text()
    )
    assert len(raw["pages"]) == 2
    assert raw["pages"][0]["data"]["Page"]["media"][0]["id"] == 1


def test_season_candidates_keep_rung_c_features_and_relations():
    candidates = season_candidates(
        [
            {
                "id": 101,
                "idMal": 201,
                "type": "ANIME",
                "title": {"english": "New Show"},
                "format": "TV",
                "episodes": 12,
                "source": "MANGA",
                "genres": ["Drama"],
                "tags": [
                    {
                        "name": "Time Travel",
                        "rank": 70,
                        "isGeneralSpoiler": False,
                        "isMediaSpoiler": False,
                    }
                ],
                "season": "WINTER",
                "seasonYear": 2027,
                "startDate": {"year": 2027, "month": 1, "day": 5},
                "description": "A plot.",
                "studios": {
                    "edges": [
                        {
                            "isMain": True,
                            "node": {"name": "Studio"},
                        }
                    ]
                },
                "averageScore": 82,
                "popularity": 1000,
                "relations": {
                    "edges": [
                        {
                            "relationType": "PREQUEL",
                            "node": {
                                "id": 99,
                                "idMal": 199,
                                "type": "ANIME",
                                "format": "TV",
                                "title": {"english": "Earlier Show"},
                            },
                        }
                    ]
                },
            }
        ]
    )

    candidate = candidates.iloc[0]
    assert candidate["mal_id"] == 201
    assert candidate["main_studio"] == "Studio"
    assert candidate["prequel_anilist_ids"] == [99]
    assert candidate["is_sequel"]
    assert candidate["recv_average_score"] == 82
    assert candidate["recv_popularity"] == 1000
    assert candidate["relations"][0]["relation_type"] == "PREQUEL"


def test_data_report_includes_requested_analysis_and_match_failures(tmp_path):
    data_dir = tmp_path / "data"
    processed = data_dir / "processed"
    interim = data_dir / "interim"
    processed.mkdir(parents=True)
    interim.mkdir()
    titles = pd.DataFrame(
        [
            {
                "mal_id": 1,
                "title": "Current",
                "type": "TV",
                "score": 8,
                "anilist_match_found": True,
                "anilist_format": "TV",
                "release_date": "2024-01-01",
                "release_year": 2024,
                "season": "WINTER",
                "is_sequel": True,
                "genres": ["Drama"],
                "tags": ["Time Travel"],
                "studios": [{"name": "Studio"}],
                "synopsis": "A plot.",
                "source": "MANGA",
            },
            {
                "mal_id": 2,
                "title": "Missing Match",
                "type": "TV",
                "score": 6,
                "anilist_match_found": False,
                "anilist_format": None,
                "release_date": "2024-06-01",
                "release_year": 2024,
                "season": "SUMMER",
                "is_sequel": False,
                "genres": [],
                "tags": [],
                "studios": [],
                "synopsis": None,
                "source": None,
            },
        ]
    )
    pd.DataFrame(
        [
            {
                "MAL ID": 1,
                "Tags": [
                    {
                        "name": "At Cutoff",
                        "rank": 60,
                        "isGeneralSpoiler": False,
                        "isMediaSpoiler": False,
                    },
                    {
                        "name": "General Spoiler",
                        "rank": 90,
                        "isGeneralSpoiler": True,
                        "isMediaSpoiler": False,
                    },
                    {
                        "name": "Media Spoiler",
                        "rank": 90,
                        "isGeneralSpoiler": False,
                        "isMediaSpoiler": True,
                    },
                    {
                        "name": "Low Rank",
                        "rank": 59,
                        "isGeneralSpoiler": False,
                        "isMediaSpoiler": False,
                    },
                ],
            },
            {"MAL ID": 2, "Tags": []},
        ]
    ).to_parquet(interim / "anilist_metadata.parquet", index=False)
    pd.DataFrame(
        [
            {
                "mal_id": 1,
                "relation_type": "PREQUEL",
                "related_mal_id": 2,
                "prequel_rated_score": 6,
            }
        ]
    ).to_parquet(processed / "title_relations.parquet", index=False)
    titles.to_parquet(processed / "rated_titles.parquet", index=False)
    (interim / "anilist_failures.jsonl").write_text(
        json.dumps({"mal_id": 2, "reason": "No matching AniList anime"}) + "\n"
    )
    pd.DataFrame(
        [
            {
                "Title": "Upcoming",
                "Has Synopsis": True,
                "Eligible Tags": ["Winter Tag"],
                "Eligible Tag Count": 1,
            }
        ]
    ).to_csv(processed / "winter_2027_feature_coverage.csv", index=False)
    pd.DataFrame(
        [{"Feature": "Synopsis", "Filled": 1, "Total Shows": 1, "Share Filled": 1.0}]
    ).to_csv(
        processed / "winter_2027_feature_coverage_summary.csv",
        index=False,
    )

    report_path = generate_data_report(data_dir, tmp_path / "results")
    report = report_path.read_text(encoding="utf-8")

    assert "Score >= 8" in report
    assert "Mean Score" in report
    assert "| index |" not in report
    assert "Missing Match" in report
    assert "No matching AniList anime" in report
    assert "Titles with a prequel: 1" in report
    assert "Distinct prequel titles that were rated: 1" in report
    assert "Winter 2027 feature coverage" in report
    assert "Upcoming" in report
    assert "Eligible tags per TV title by release year" in report
    assert "TV-only counts and liked titles by release year" in report
    assert "| 2024 | 1 | 1 | 100.0% |" in report
    assert "Mean Tags per Show" in report
    assert "Total Eligible Tags" in report
