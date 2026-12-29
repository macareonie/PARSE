import numpy as np
import pandas as pd
import pytest

from parse.evaluation.prediction_groups import summarize_predictions


def _prediction(year, known, liked, score, mal_id):
    return {
        "run_id": "run-1",
        "model_name": "demo",
        "test_year": year,
        "random_seed": 42,
        "labels_shuffled": False,
        "actual_liked": liked,
        "predicted_score": score,
        "prequel_known": known,
        "mal_id": mal_id,
        "is_sequel": known or year == 2016,
    }


def test_summarizes_yearly_and_pooled_prequel_groups_without_cross_year_auc():
    predictions = pd.DataFrame(
        [
            _prediction(2016, True, 1, 0.8, 1),
            _prediction(2016, True, 0, 0.2, 2),
            _prediction(2017, True, 1, 0.4, 3),
            _prediction(2017, True, 0, 0.8, 4),
            _prediction(2017, True, 0, 0.2, 5),
            _prediction(2016, False, 0, 0.2, 6),
            _prediction(2016, False, 0, 0.1, 7),
            _prediction(2017, False, 0, 0.3, 8),
            _prediction(2017, False, 1, 0.9, 9),
        ]
    )

    summary = summarize_predictions(predictions)
    known_pooled = summary.loc[
        summary["prequel_group"].eq("known_prequel")
        & summary["test_year"].eq("pooled")
    ].iloc[0]
    new_2016 = summary.loc[
        summary["prequel_group"].eq("no_known_prequel")
        & summary["test_year"].eq(2016)
    ].iloc[0]
    new_pooled = summary.loc[
        summary["prequel_group"].eq("no_known_prequel")
        & summary["test_year"].eq("pooled")
    ].iloc[0]

    assert known_pooled["title_count"] == 5
    assert known_pooled["liked_count"] == 2
    assert known_pooled["base_rate"] == pytest.approx(0.4)
    assert known_pooled["roc_auc"] == pytest.approx(2 / 3)
    assert new_2016["title_count"] == 2
    assert np.isnan(new_2016["roc_auc"])
    assert new_pooled["title_count"] == 4
    assert new_pooled["liked_count"] == 1
    assert new_pooled["base_rate"] == pytest.approx(0.25)
    assert new_pooled["roc_auc"] == 1.0


def test_requires_split_aware_prequel_flag():
    predictions = pd.DataFrame(
        [_prediction(2016, True, 1, 0.8, 1)]
    )
    predictions["prequel_known"] = pd.Series([pd.NA], dtype="boolean")

    with pytest.raises(ValueError, match="missing values"):
        summarize_predictions(predictions)
