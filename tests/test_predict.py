import pandas as pd
from pandas.testing import assert_frame_equal

from parse.evaluation.predict import run_backtest, run_holdout
from parse.evaluation.runner import evaluate_rolling_origin


def _title(mal_id, release_date, score, anilist_id):
    return {
        "mal_id": mal_id,
        "title": f"Title {mal_id}",
        "score": score,
        "release_date": release_date,
        "release_year": int(release_date[:4]),
        "eval_eligible": True,
        "genres": ["Drama"],
        "source": "MANGA",
        "anilist_format": "TV",
        "season": "SPRING",
        "main_studio": "Studio",
        "is_sequel": False,
        "anilist_id": anilist_id,
        "prequel_anilist_ids": [],
    }


def test_backtest_matches_the_existing_runner_for_one_year(tmp_path):
    titles = pd.DataFrame(
        [
            _title(1, "2018-01-01", 8, 101),
            _title(2, "2018-03-01", 6, 102),
            _title(3, "2019-01-01", 8, 103),
            _title(4, "2019-03-01", 6, 104),
            _title(5, "2020-01-01", 8, 105),
            _title(6, "2020-03-01", 6, 106),
            _title(7, "2021-01-01", 8, 107),
            _title(8, "2021-03-01", 6, 108),
        ]
    )
    titles_path = tmp_path / "rated_titles.parquet"
    titles.to_parquet(titles_path, index=False)

    actual = run_backtest(
        titles_path,
        2021,
        results_path=tmp_path / "history.csv",
        predictions_dir=tmp_path / "predictions",
    )
    expected = evaluate_rolling_origin(
        titles,
        model_name="logistic_c",
        test_years=[2021],
    )

    assert_frame_equal(actual, expected)


def test_backtest_without_year_uses_all_configured_runner_years(tmp_path):
    rows = [
        _title(1, "2014-01-01", 8, 101),
        _title(2, "2014-03-01", 6, 102),
    ]
    for year in range(2016, 2024):
        first_id = len(rows) + 1
        rows.extend(
            [
                _title(first_id, f"{year}-01-01", 8, 100 + first_id),
                _title(first_id + 1, f"{year}-03-01", 6, 101 + first_id),
            ]
        )
    titles = pd.DataFrame(rows)
    titles_path = tmp_path / "rated_titles.parquet"
    titles.to_parquet(titles_path, index=False)

    actual = run_backtest(
        titles_path,
        results_path=tmp_path / "history.csv",
        predictions_dir=tmp_path / "predictions",
    )
    expected = evaluate_rolling_origin(titles, model_name="logistic_c")

    assert_frame_equal(actual, expected)


def test_holdout_fits_pre_2024_then_saves_holdout_predictions(tmp_path):
    titles = pd.DataFrame(
        [
            _title(1, "2020-01-01", 8, 101),
            _title(2, "2020-03-01", 6, 102),
            _title(3, "2021-01-01", 8, 103),
            _title(4, "2021-03-01", 6, 104),
            _title(5, "2024-01-01", 8, 105),
            _title(6, "2024-03-01", 6, 106),
            _title(7, "2025-01-01", 8, 107),
            _title(8, "2025-03-01", 6, 108),
            _title(9, "2026-01-01", 8, 109),
            _title(10, "2026-03-01", 6, 110),
        ]
    )
    titles["is_holdout"] = titles["release_year"].ge(2024)
    titles_path = tmp_path / "rated_titles_all.parquet"
    titles.to_parquet(titles_path, index=False)

    results = run_holdout(
        titles_path,
        results_path=tmp_path / "holdout.csv",
        predictions_dir=tmp_path / "predictions",
    )

    assert results["test_year"].tolist() == [2024, 2025, 2026, "pooled"]
    assert results["train_titles"].iloc[0] == 4
    assert results["test_titles"].iloc[:3].tolist() == [2, 2, 2]
    saved = pd.read_parquet(next((tmp_path / "predictions").glob("holdout_*.parquet")))
    assert saved["test_year"].tolist() == [2024, 2024, 2025, 2025, 2026, 2026]
