import pandas as pd

from parse.data_prep.franchise import (
    filter_holdout_relations,
    prepare_processed_titles,
    remove_holdout_rows,
)


def test_assigns_franchise_ids_from_supported_anime_relations():
    titles = pd.DataFrame(
        [
            {
                "MAL ID": mal_id,
                "AniList ID": 100 + mal_id,
                "AniList Format": "TV" if mal_id != 2 else "OVA",
                "Release Date": {
                    1: "2024-01-01",
                    2: "2025-01-01",
                }.get(mal_id, "2023-01-01"),
                "Has Prequel": mal_id == 1,
            }
            for mal_id in range(1, 8)
        ]
    )
    relations = pd.DataFrame(
        [
            {"MAL ID": 1, "Relation Type": "PREQUEL", "Related AniList ID": 102},
            {"MAL ID": 2, "Relation Type": "SEQUEL", "Related AniList ID": 103},
            {"MAL ID": 3, "Relation Type": "SIDE_STORY", "Related AniList ID": 104},
            {"MAL ID": 4, "Relation Type": "PARENT", "Related AniList ID": 105},
            {"MAL ID": 5, "Relation Type": "SPIN_OFF", "Related AniList ID": 106},
            {"MAL ID": 6, "Relation Type": "CHARACTER", "Related AniList ID": 107},
        ]
    )
    eligible_tag = {
        "name": "Common",
        "rank": 60,
        "isGeneralSpoiler": False,
        "isMediaSpoiler": False,
    }
    rare_tag = {
        "name": "Rare",
        "rank": 80,
        "isGeneralSpoiler": False,
        "isMediaSpoiler": False,
    }
    metadata = pd.DataFrame(
        [
            {
                "MAL ID": mal_id,
                "Tags": ([eligible_tag] if mal_id <= 5 else [])
                + ([rare_tag] if mal_id <= 4 else []),
            }
            for mal_id in range(1, 8)
        ]
    )

    prepared = prepare_processed_titles(titles, relations, metadata).set_index("mal_id")

    assert prepared.loc[1, "franchise_id"] == 101
    assert prepared.loc[6, "franchise_id"] == 101
    assert prepared.loc[7, "franchise_id"] == 107
    assert prepared.loc[1, "is_sequel"]
    assert prepared.loc[1, "prequel_anilist_id"] == 102
    assert not prepared.loc[2, "eval_eligible"]
    assert prepared.loc[1, "eval_eligible"]
    assert prepared.loc[1, "is_holdout"]
    assert prepared["is_holdout"].sum() == 2
    assert prepared.loc[1, "tags"] == ["Common"]
    assert prepared.loc[5, "tags"] == ["Common"]
    assert prepared.loc[6, "tags"] == []
    assert "has_prequel" not in prepared.columns
    assert "prequel_mal_ids" not in prepared.columns
    assert "status" not in prepared.columns


def test_freezes_holdout_ids_once_and_removes_holdout_rows(tmp_path):
    titles = pd.DataFrame(
        {
            "mal_id": [1, 2, 3],
            "is_holdout": [False, True, True],
        }
    )

    development = remove_holdout_rows(titles, tmp_path)
    frozen_path = tmp_path / "frozen_holdout_ids.csv"
    frozen_snapshot = frozen_path.read_bytes()
    later_run = remove_holdout_rows(
        pd.DataFrame({"mal_id": [4], "is_holdout": [True]}),
        tmp_path,
    )

    assert development["mal_id"].tolist() == [1]
    assert "is_holdout" not in development
    assert later_run.empty
    assert frozen_path.read_bytes() == frozen_snapshot
    assert len(pd.read_csv(frozen_path)) == 2


def test_development_relations_do_not_retain_holdout_ids():
    relations = pd.DataFrame(
        [
            {
                "MAL ID": 2,
                "Related MAL ID": 1,
                "Related AniList ID": 101,
                "Relation Type": "PREQUEL",
            },
            {
                "MAL ID": 2,
                "Related MAL ID": 3,
                "Related AniList ID": 103,
                "Relation Type": "SEQUEL",
            },
            {
                "MAL ID": 1,
                "Related MAL ID": 2,
                "Related AniList ID": 102,
                "Relation Type": "SEQUEL",
            },
        ]
    )
    metadata = pd.DataFrame(
        [
            {"MAL ID": 1, "AniList ID": 101, "Release Date": "2024-01-01"},
            {"MAL ID": 2, "AniList ID": 102, "Release Date": "2023-01-01"},
            {"MAL ID": 3, "AniList ID": 103, "Release Date": "2022-01-01"},
        ]
    )

    development_relations = filter_holdout_relations(relations, metadata)

    assert development_relations["mal_id"].tolist() == [2]
    assert development_relations["related_mal_id"].tolist() == [3]
