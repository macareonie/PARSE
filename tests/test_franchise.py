import pandas as pd

from parse.data_prep.franchise import add_franchise_features


def test_assigns_components_from_supported_anime_relations():
    titles = pd.DataFrame(
        [
            {"mal_id": mal_id, "anilist_id": 100 + mal_id}
            for mal_id in range(1, 8)
        ]
    )
    relations = pd.DataFrame(
        [
            {
                "mal_id": 1,
                "relation_type": "PREQUEL",
                "related_mal_id": 2,
                "related_anilist_id": 102,
            },
            {
                "mal_id": 2,
                "relation_type": "SEQUEL",
                "related_mal_id": 3,
                "related_anilist_id": 103,
            },
            {
                "mal_id": 3,
                "relation_type": "SIDE_STORY",
                "related_mal_id": 4,
                "related_anilist_id": 104,
            },
            {
                "mal_id": 4,
                "relation_type": "PARENT",
                "related_mal_id": 5,
                "related_anilist_id": 105,
            },
            {
                "mal_id": 5,
                "relation_type": "SPIN_OFF",
                "related_mal_id": 6,
                "related_anilist_id": 106,
            },
            {
                "mal_id": 6,
                "relation_type": "CHARACTER",
                "related_mal_id": 7,
                "related_anilist_id": 107,
            },
        ]
    )

    prepared = add_franchise_features(titles, relations).set_index("mal_id")

    assert prepared.loc[1, "franchise_id"] == 101
    assert prepared.loc[6, "franchise_id"] == 101
    assert prepared.loc[7, "franchise_id"] == 107
    assert prepared.loc[1, "is_sequel"]
    assert prepared.loc[1, "prequel_anilist_id"] == 102
    assert pd.isna(prepared.loc[2, "prequel_anilist_id"])


def test_uses_mal_ids_when_anilist_ids_are_missing():
    titles = pd.DataFrame(
        [{"mal_id": 1, "anilist_id": None}, {"mal_id": 2, "anilist_id": None}]
    )
    relations = pd.DataFrame(
        [
            {
                "mal_id": 1,
                "relation_type": "SEQUEL",
                "related_mal_id": 2,
                "related_anilist_id": None,
            }
        ]
    )

    prepared = add_franchise_features(titles, relations)

    assert prepared["franchise_id"].nunique() == 1


def test_preserves_multiple_prequel_ids_for_the_prequel_baseline():
    titles = pd.DataFrame(
        [
            {"mal_id": 1, "anilist_id": 101},
            {"mal_id": 2, "anilist_id": 102},
            {"mal_id": 3, "anilist_id": 103},
        ]
    )
    relations = pd.DataFrame(
        [
            {
                "mal_id": 1,
                "relation_type": "PREQUEL",
                "related_mal_id": 2,
                "related_anilist_id": 102,
            },
            {
                "mal_id": 1,
                "relation_type": "PREQUEL",
                "related_mal_id": 3,
                "related_anilist_id": 103,
            },
        ]
    )

    prepared = add_franchise_features(titles, relations).set_index("mal_id")

    assert prepared.loc[1, "prequel_anilist_ids"] == [102, 103]
    assert prepared.loc[1, "prequel_anilist_id"] == 102
