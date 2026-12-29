import numpy as np
import pandas as pd
import pytest

from parse.evaluation.runner import MODEL_REGISTRY, _model_input, evaluate_rolling_origin
from parse.models.baselines.prequel import PrequelModel


def test_prequel_model_averages_known_prequel_labels_and_uses_base_rate():
    model = PrequelModel()
    training = pd.DataFrame(
        {
            "anilist_id": [10, 11],
            "prequel_anilist_ids": [[], []],
        }
    )
    model.fit(training, pd.Series([1, 0]))

    predictions = model.predict_scores(
        pd.DataFrame(
            {
                "prequel_anilist_ids": [
                    [10],
                    [10, 11],
                    [99],
                    [],
                    [10, 99],
                ]
            }
        )
    )

    np.testing.assert_allclose(predictions, [1.0, 0.5, 0.5, 0.5, 1.0])


def test_prequel_model_does_not_read_prequel_scores():
    model = PrequelModel()
    model.allowed_columns = ("prequel_rated_score",)
    titles = pd.DataFrame(
        {
            "anilist_id": [10],
            "prequel_anilist_ids": [[9]],
            "prequel_rated_score": [10],
        }
    )

    with pytest.raises(ValueError, match="Forbidden"):
        _model_input(titles, model)


def test_prequel_model_is_registered_and_uses_only_training_year_lookup():
    titles = pd.DataFrame(
        [
            {
                "mal_id": 1,
                "anilist_id": 10,
                "score": 8,
                "release_date": "2014-04-01",
                "eval_eligible": False,
                "prequel_anilist_ids": [],
            },
            {
                "mal_id": 2,
                "anilist_id": 11,
                "score": 6,
                "release_date": "2015-04-01",
                "eval_eligible": False,
                "prequel_anilist_ids": [],
            },
            {
                "mal_id": 3,
                "anilist_id": 12,
                "score": 8,
                "release_date": "2016-04-01",
                "eval_eligible": True,
                "prequel_anilist_ids": [10],
            },
            {
                "mal_id": 4,
                "anilist_id": 13,
                "score": 6,
                "release_date": "2016-05-01",
                "eval_eligible": True,
                "prequel_anilist_ids": [12],
            },
        ]
    )

    assert MODEL_REGISTRY["prequel"] is PrequelModel
    results = evaluate_rolling_origin(
        titles,
        model_name="prequel",
        test_years=[2016],
    )

    assert results.loc[0, "test_titles"] == 2
    assert results.loc[0, "roc_auc"] == 1.0
    assert results.loc[1, "test_year"] == "pooled"
