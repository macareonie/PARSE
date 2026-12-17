import pandas as pd
import pytest

from parse.evaluation.rolling_origin import rolling_origin_splits


def _title(mal_id, release_year, release_date, eval_eligible, title_type="TV"):
    return {
        "mal_id": mal_id,
        "release_year": release_year,
        "release_date": release_date,
        "eval_eligible": eval_eligible,
        "type": title_type,
    }


def test_rolling_origin_uses_all_prior_formats_and_eligible_test_titles():
    titles = pd.DataFrame(
        [
            _title(1, 2015, "2015-12-01", False, "Movie"),
            _title(2, 2016, "2016-01-10", True),
            _title(3, 2016, "2016-02-01", False, "OVA"),
            _title(4, 2017, "2017", True),
            _title(5, 2024, "2024-01-01", True),
        ]
    )

    split_results = list(rolling_origin_splits(titles))
    assert [year for year, _, _ in split_results] == list(range(2016, 2024))
    splits = {year: (train, test) for year, train, test in split_results}

    train_2016, test_2016 = splits[2016]
    train_2017, test_2017 = splits[2017]
    assert train_2016["mal_id"].tolist() == [1]
    assert test_2016["mal_id"].tolist() == [2]
    assert train_2017["mal_id"].tolist() == [1, 2, 3]
    assert test_2017["mal_id"].tolist() == [4]
    assert set(train_2017["mal_id"]).isdisjoint(test_2017["mal_id"])


def test_release_year_is_derived_from_release_date_and_holdout_flags_are_parsed():
    titles = pd.DataFrame(
        [
            {
                **_title(1, 2024, "2015-12-01", False, "Movie"),
                "is_holdout": "False",
            },
            {
                **_title(2, 2015, "2015-11-01", False, "Movie"),
                "is_holdout": "True",
            },
            {
                **_title(3, 2015, "2016-01-10", True),
                "is_holdout": "False",
            },
        ]
    )

    _, train, test = next(rolling_origin_splits(titles, [2016]))

    assert train["mal_id"].tolist() == [1]
    assert train["release_year"].tolist() == [2015]
    assert test["mal_id"].tolist() == [3]
    assert test["release_year"].tolist() == [2016]


def test_rolling_origin_rejects_invalid_dates_in_selected_splits():
    titles = pd.DataFrame(
        [
            _title(1, 2015, "not-a-date", False, "Movie"),
            _title(2, 2016, "2016-01-01", True),
        ]
    )

    with pytest.raises(ValueError, match="valid ISO date"):
        list(rolling_origin_splits(titles, [2016]))


def test_rolling_origin_rejects_configured_holdout_years_without_rows():
    titles = pd.DataFrame([_title(1, 2023, "2023-01-01", True)])

    with pytest.raises(ValueError, match="frozen holdout years"):
        list(rolling_origin_splits(titles, [2024]))


def test_rolling_origin_rejects_duplicate_title_ids():
    titles = pd.DataFrame(
        [
            _title(1, 2015, "2015-01-01", False),
            _title(1, 2016, "2016-01-01", True),
        ]
    )

    with pytest.raises(ValueError, match="IDs must be unique"):
        list(rolling_origin_splits(titles, [2016]))


def test_rolling_origin_rejects_unrecognized_holdout_flags():
    titles = pd.DataFrame(
        [
            {
                **_title(1, 2015, "2015-01-01", False),
                "is_holdout": "unknown",
            }
        ]
    )

    with pytest.raises(ValueError, match="Invalid is_holdout value"):
        list(rolling_origin_splits(titles, [2016]))
