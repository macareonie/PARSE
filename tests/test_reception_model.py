import numpy as np
import pandas as pd
import pytest

from parse.evaluation.runner import MODEL_REGISTRY, _model_input, evaluate_rolling_origin
from parse.models.baselines.reception import ReceptionPopularityModel, ReceptionScoreModel


@pytest.mark.parametrize(
    ("model", "column", "training_values", "test_values", "expected"),
    [
        (
            ReceptionScoreModel(),
            "recv_average_score",
            [40, 80],
            [100, None, 0],
            [1.0, 0.6, 0.0],
        ),
        (
            ReceptionPopularityModel(),
            "recv_popularity",
            [10, 100],
            [1000, None, 10],
            [1000.0, 55.0, 10.0],
        ),
    ],
)
def test_reception_models_score_features_and_fill_missing_from_training_median(
    model,
    column,
    training_values,
    test_values,
    expected,
):
    features = pd.DataFrame({column: training_values})
    model.fit(features, pd.Series([0, 1]))

    predictions = model.predict_scores(pd.DataFrame({column: test_values}))

    np.testing.assert_allclose(predictions, expected)


def test_reception_models_opt_in_and_use_only_their_configured_field():
    titles = pd.DataFrame(
        {
            "recv_average_score": [82],
            "recv_popularity": [1000],
            "score": [8],
        }
    )

    score_model = ReceptionScoreModel()
    popularity_model = ReceptionPopularityModel()

    assert score_model.allow_reception_features is True
    assert popularity_model.allow_reception_features is True
    assert _model_input(titles, score_model).columns.tolist() == [
        "recv_average_score"
    ]
    assert _model_input(titles, popularity_model).columns.tolist() == [
        "recv_popularity"
    ]


def test_reception_models_are_registered_and_work_with_rolling_runner():
    titles = pd.DataFrame(
        [
            {
                "mal_id": 1,
                "score": 6,
                "release_date": "2014-04-01",
                "eval_eligible": False,
                "recv_average_score": 40,
                "recv_popularity": 10,
            },
            {
                "mal_id": 2,
                "score": 8,
                "release_date": "2015-04-01",
                "eval_eligible": False,
                "recv_average_score": 80,
                "recv_popularity": 100,
            },
            {
                "mal_id": 3,
                "score": 8,
                "release_date": "2016-04-01",
                "eval_eligible": True,
                "recv_average_score": 90,
                "recv_popularity": 500,
            },
            {
                "mal_id": 4,
                "score": 6,
                "release_date": "2016-05-01",
                "eval_eligible": True,
                "recv_average_score": 20,
                "recv_popularity": 5,
            },
        ]
    )

    assert MODEL_REGISTRY["reception_score"] is ReceptionScoreModel
    assert MODEL_REGISTRY["reception_popularity"] is ReceptionPopularityModel
    for model_name in ("reception_score", "reception_popularity"):
        results = evaluate_rolling_origin(
            titles,
            model_name=model_name,
            test_years=[2016],
        )
        assert results.loc[0, "roc_auc"] == 1.0
        assert results.loc[1, "test_year"] == "pooled"


def test_reception_score_rejects_out_of_range_values():
    model = ReceptionScoreModel()

    with pytest.raises(ValueError, match="must not exceed 100"):
        model.fit(
            pd.DataFrame({"recv_average_score": [101]}),
            pd.Series([1]),
        )

    with pytest.raises(ValueError, match="non-negative"):
        ReceptionPopularityModel().fit(
            pd.DataFrame({"recv_popularity": [-1]}),
            pd.Series([1]),
        )
