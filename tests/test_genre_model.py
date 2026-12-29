import numpy as np
import pandas as pd
import pytest

from parse.evaluation.runner import MODEL_REGISTRY, evaluate_rolling_origin
from parse.models.baselines.genre import GenreModel


def test_genre_model_learns_genre_rates_and_uses_global_fallback():
    model = GenreModel()
    features = pd.DataFrame(
        {
            "genres": [
                ["Action"],
                ["Action"],
                ["Drama"],
                [],
            ]
        }
    )
    labels = pd.Series([1, 0, 0, 1])

    model.fit(features, labels)
    predictions = model.predict_scores(
        pd.DataFrame({"genres": [["Action"], ["Drama"], ["Unknown"], []]})
    )

    np.testing.assert_allclose(predictions, [0.5, 5 / 11, 0.5, 0.5])


def test_genre_model_rejects_invalid_labels_and_requires_fit():
    model = GenreModel()

    with pytest.raises(RuntimeError, match="must be fitted"):
        model.predict_scores(pd.DataFrame({"genres": [["Drama"]]}))
    with pytest.raises(ValueError, match="0/1"):
        model.fit(
            pd.DataFrame({"genres": [["Drama"]]}),
            pd.Series([2]),
        )


def test_genre_model_is_registered_and_uses_rolling_origin_runner():
    titles = pd.DataFrame(
        [
            {
                "mal_id": 1,
                "score": 8,
                "release_date": "2014-04-01",
                "eval_eligible": False,
                "genres": ["Drama"],
            },
            {
                "mal_id": 2,
                "score": 6,
                "release_date": "2015-04-01",
                "eval_eligible": False,
                "genres": ["Action"],
            },
            {
                "mal_id": 3,
                "score": 8,
                "release_date": "2016-04-01",
                "eval_eligible": True,
                "genres": ["Drama"],
            },
            {
                "mal_id": 4,
                "score": 6,
                "release_date": "2016-05-01",
                "eval_eligible": True,
                "genres": ["Action"],
            },
        ]
    )

    assert MODEL_REGISTRY["genre"] is GenreModel
    results = evaluate_rolling_origin(titles, model_name="genre", test_years=[2016])

    assert results.loc[0, "model_name"] == "genre"
    assert results.loc[0, "test_titles"] == 2
    assert results.loc[0, "roc_auc"] == 1.0
    assert results.loc[1, "test_year"] == "pooled"
