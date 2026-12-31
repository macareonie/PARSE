import pandas as pd

from parse.data_prep.processed_titles import prepare_processed_titles
from parse.data_prep.relations import build_relations_table


def _metadata_row(mal_id, anilist_id, release_date, relations=None):
    return {
        "MAL ID": mal_id,
        "AniList Match Found": True,
        "AniList ID": anilist_id,
        "AniList Format": "TV",
        "Source": "MANGA",
        "AniList Episode Count": 12,
        "Genres": ["Drama"],
        "Tags": [],
        "Studios": [
            {"name": "Studio", "isMain": True},
            {"name": "Supporting Studio", "isMain": False},
        ],
        "Release Date": release_date,
        "Season": "SPRING",
        "Season Year": int(release_date[:4]),
        "Synopsis": "A story.",
        "Relations": relations or [],
        "Average Score": 82,
        "Popularity": 1000,
    }


def test_builds_relations_and_compact_processed_title_fields():
    ratings = pd.DataFrame(
        [
            {
                "MAL ID": 123,
                "Title": "Current",
                "Score": 8,
                "Status": "Completed",
                "Average Score": 10,
                "Popularity": 20,
            },
            {
                "MAL ID": 456,
                "Title": "Prequel",
                "Score": 9,
                "Status": "Completed",
                "Average Score": 30,
                "Popularity": 40,
            },
        ]
    )
    metadata = pd.DataFrame(
        [
            _metadata_row(
                123,
                10,
                "2010-01-01",
                [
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
            ),
            _metadata_row(456, 20, "2008-01-01"),
        ]
    )

    relations = build_relations_table(ratings, metadata)
    titles = prepare_processed_titles(ratings, metadata, relations)
    current = titles.loc[titles["mal_id"] == 123].iloc[0]

    assert set(relations["relation_type"]) == {"PREQUEL", "SIDE_STORY"}
    assert relations.loc[
        relations["relation_type"] == "PREQUEL", "prequel_rated_score"
    ].iloc[0] == 9
    assert current["tags"] == []
    assert current["prequel_anilist_id"] == 20
    assert current["is_sequel"]
    assert "has_prequel" not in titles.columns
    assert "prequel_mal_ids" not in titles.columns
    assert "status" not in titles.columns
    assert "average_score" not in titles.columns
    assert current["recv_average_score"] == 82
    assert current["recv_popularity"] == 1000
    assert current["main_studio"] == "Studio"


def test_main_studio_selects_first_main_and_is_missing_without_main():
    ratings = pd.DataFrame(
        [
            {"MAL ID": 1, "Score": 8},
            {"MAL ID": 2, "Score": 8},
        ]
    )
    metadata = pd.DataFrame(
        [
            {
                **_metadata_row(1, 10, "2010-01-01"),
                "Studios": [
                    {"name": "Not Main", "isMain": False},
                    {"name": "Main One", "isMain": True},
                    {"name": "Main Two", "isMain": True},
                ],
            },
            {
                **_metadata_row(2, 20, "2010-01-01"),
                "Studios": [{"name": "Not Main", "isMain": False}],
            },
        ]
    )

    titles = prepare_processed_titles(
        ratings,
        metadata,
        pd.DataFrame(
            columns=[
                "mal_id",
                "relation_type",
                "related_mal_id",
                "related_anilist_id",
            ]
        ),
    ).set_index("mal_id")

    assert titles.loc[1, "main_studio"] == "Main One"
    assert pd.isna(titles.loc[2, "main_studio"])


def test_prequel_flag_does_not_require_related_identifiers():
    ratings = pd.DataFrame([{"MAL ID": 123, "Score": 8}])
    metadata = pd.DataFrame(
        [
            _metadata_row(
                123,
                10,
                "2010-01-01",
                [
                    {
                        "relationType": "PREQUEL",
                        "malId": None,
                        "aniListId": None,
                        "type": "ANIME",
                    }
                ],
            )
        ]
    )

    relations = build_relations_table(ratings, metadata)
    titles = prepare_processed_titles(ratings, metadata, relations)

    assert titles.loc[0, "is_sequel"]
    assert pd.isna(titles.loc[0, "prequel_anilist_id"])
    assert pd.isna(relations.loc[0, "related_mal_id"])


def test_relation_builder_excludes_holdout_title_edges():
    ratings = pd.DataFrame([{"MAL ID": 123, "Score": 8}])
    metadata = pd.DataFrame(
        [
            _metadata_row(
                123,
                10,
                "2023-01-01",
                [
                    {
                        "relationType": "SEQUEL",
                        "malId": 456,
                        "aniListId": 20,
                        "type": "ANIME",
                    }
                ],
            ),
            _metadata_row(456, 20, "2024-01-01"),
        ]
    )

    relations = build_relations_table(ratings, metadata)

    assert relations.empty


def test_all_title_tables_include_holdout_without_changing_frozen_ids(tmp_path):
    ratings = pd.DataFrame(
        [
            {"MAL ID": 123, "Score": 8},
            {"MAL ID": 456, "Score": 9},
        ]
    )
    metadata = pd.DataFrame(
        [
            _metadata_row(
                123,
                10,
                "2023-01-01",
                [
                    {
                        "relationType": "PREQUEL",
                        "malId": 456,
                        "aniListId": 20,
                        "type": "ANIME",
                    }
                ],
            ),
            _metadata_row(456, 20, "2024-01-01"),
        ]
    )
    development_relations = build_relations_table(ratings, metadata)
    prepare_processed_titles(ratings, metadata, development_relations, tmp_path)
    frozen_path = tmp_path / "frozen_holdout_ids.csv"
    frozen_before = frozen_path.read_bytes()

    all_relations = build_relations_table(
        ratings,
        metadata,
        include_holdout=True,
    )
    all_titles = prepare_processed_titles(
        ratings,
        metadata,
        all_relations,
        processed_dir=tmp_path,
        include_holdout=True,
    )

    assert set(all_titles["mal_id"]) == {123, 456}
    assert all_titles["is_holdout"].tolist() == [False, True]
    assert all_relations["relation_type"].tolist() == ["PREQUEL"]
    assert frozen_path.read_bytes() == frozen_before


def test_freezes_holdout_ids_once_and_returns_development_rows(tmp_path):
    ratings = pd.DataFrame(
        [
            {"MAL ID": 123, "Score": 8},
            {"MAL ID": 456, "Score": 9},
        ]
    )
    metadata = pd.DataFrame(
        [
            _metadata_row(123, 10, "2023-01-01"),
            _metadata_row(456, 20, "2024-01-01"),
        ]
    )
    relations = build_relations_table(ratings, metadata)

    development = prepare_processed_titles(ratings, metadata, relations, tmp_path)
    frozen_ids = tmp_path / "frozen_holdout_ids.csv"
    frozen_before = frozen_ids.read_bytes()
    prepare_processed_titles(ratings.iloc[:1], metadata.iloc[:1], relations, tmp_path)

    assert development["mal_id"].tolist() == [123]
    assert pd.read_csv(frozen_ids)["mal_id"].tolist() == [456]
    assert frozen_ids.read_bytes() == frozen_before
