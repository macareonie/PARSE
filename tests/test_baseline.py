import numpy as np
import pandas as pd
import pytest

from parse.evaluation.metrics import (
    precision_at_k,
    pooled_metrics,
    roc_auc,
    top_k_pick_probabilities,
)
from parse.evaluation.runner import _append_metrics, _model_input, evaluate_rolling_origin
from parse.models.constant import ConstantModel


def test_constant_model_scores_every_title_with_training_prevalence():
    model = ConstantModel()
    features = pd.DataFrame({"feature": [1, 2, 3]})

    model.fit(features, pd.Series([1, 0, 1]))

    np.testing.assert_array_equal(
        model.predict_scores(pd.DataFrame(index=range(4))),
        [2 / 3] * 4,
    )


def test_roc_auc_is_half_and_ties_are_uniformly_randomized_in_expectation():
    assert roc_auc([0, 1, 0, 1], [0.5] * 4) == 0.5
    np.testing.assert_array_equal(
        top_k_pick_probabilities([0.5] * 8, 5),
        [5 / 8] * 8,
    )
    assert precision_at_k([0, 1, 0], [0.5] * 3, 1) == 1 / 3
    assert precision_at_k([0, 1], [0.5, 0.5], 5) == 0.5


def test_roc_auc_rejects_a_test_set_with_only_one_class():
    with pytest.raises(ValueError, match="both positive and negative"):
        roc_auc([1, 1], [0.5, 0.5])


def test_rolling_evaluation_returns_one_constant_baseline_row_per_year():
    rows = [
        {
            "mal_id": 1,
            "score": 8,
            "release_date": "2014-01-01",
            "eval_eligible": False,
        },
        {
            "mal_id": 2,
            "score": 6,
            "release_date": "2015-01-01",
            "eval_eligible": False,
        },
    ]
    next_id = 3
    for year in range(2016, 2024):
        for score in [8, 8, 8, 6, 6, 6]:
            rows.append(
                {
                    "mal_id": next_id,
                    "score": score,
                    "release_date": f"{year}-04-01",
                    "eval_eligible": True,
                }
            )
            next_id += 1
    titles = pd.DataFrame(rows)

    evaluation = evaluate_rolling_origin(titles)
    results = evaluation.metrics
    assert len(evaluation.predictions) == 8 * 6

    assert results.loc[:7, "test_year"].tolist() == list(range(2016, 2024))
    assert results.loc[:7, "roc_auc"].tolist() == [0.5] * 8
    assert results.loc[:7, "precision_at_5"].tolist() == [0.5] * 8
    assert results.loc[:7, "test_titles"].tolist() == [6] * 8
    assert results.loc[8, "test_year"] == "pooled"
    assert results.loc[8, "roc_auc"] == 0.5
    assert results.loc[8, "base_rate"] == 0.5
    assert results.loc[8, "precision_at_5"] == 0.5
    assert results.loc[8, "lift"] == 1.0


def test_rolling_evaluation_marks_auc_undefined_for_single_class_year():
    rows = [
        {
            "mal_id": 1,
            "score": 8,
            "release_date": "2015-01-01",
            "eval_eligible": False,
        },
        {
            "mal_id": 2,
            "score": 6,
            "release_date": "2015-02-01",
            "eval_eligible": False,
        },
        {
            "mal_id": 3,
            "score": 6,
            "release_date": "2016-01-01",
            "eval_eligible": True,
        },
    ]

    results = evaluate_rolling_origin(pd.DataFrame(rows), test_years=[2016]).metrics

    assert pd.isna(results.loc[0, "roc_auc"])
    assert results.loc[0, "roc_auc_status"] == "undefined: test set contains one class"
    assert pd.isna(results.loc[0, "lift"])
    assert results.loc[0, "lift_status"] == "undefined: base rate is zero"


def test_pooled_metrics_weight_auc_by_within_year_pairs_and_pool_expected_hits():
    class CandidateScoreModel:
        name = "candidate-score"
        allowed_columns = ("candidate_score",)
        allow_reception_features = False

        def fit(self, titles, labels):
            assert list(titles.columns) == ["candidate_score"]
            assert len(titles) == len(labels)

        def predict_scores(self, titles):
            assert list(titles.columns) == ["candidate_score"]
            return titles["candidate_score"].to_numpy()

    rows = [
        {
            "mal_id": 1,
            "score": 8,
            "release_date": "2014-01-01",
            "eval_eligible": False,
            "candidate_score": 0.0,
        },
        {
            "mal_id": 2,
            "score": 6,
            "release_date": "2015-01-01",
            "eval_eligible": False,
            "candidate_score": 0.0,
        },
    ]
    next_id = 3
    year_2016 = [
        (8, 109),
        (6, 108),
        (6, 107),
        (8, 106),
        (6, 105),
        (6, 104),
        (6, 103),
        (8, 102),
        (6, 101),
        (6, 100),
    ]
    for score, prediction_score in year_2016:
        rows.append(
            {
                "mal_id": next_id,
                "score": score,
                "release_date": "2016-04-01",
                "eval_eligible": True,
                "candidate_score": prediction_score,
            }
        )
        next_id += 1
    for score in [8, *([6] * 9)]:
        rows.append(
            {
                "mal_id": next_id,
                "score": score,
                "release_date": "2017-04-01",
                "eval_eligible": True,
                "candidate_score": -100,
            }
        )
        next_id += 1
    for score in [8, 6, 6]:
        rows.append(
            {
                "mal_id": next_id,
                "score": score,
                "release_date": "2018-04-01",
                "eval_eligible": True,
                "candidate_score": -200,
            }
        )
        next_id += 1

    evaluation = evaluate_rolling_origin(
        pd.DataFrame(rows),
        model_factory=CandidateScoreModel,
        test_years=[2016, 2017, 2018],
    )
    metrics = evaluation.metrics
    pooled = metrics.iloc[-1]
    global_auc = roc_auc(
        evaluation.predictions["actual"],
        evaluation.predictions["prediction_score"],
    )

    assert metrics.loc[0, "roc_auc"] == pytest.approx(14 / 21)
    assert metrics.loc[1, "roc_auc"] == 0.5
    assert pooled["auc_pair_count"] == 32
    assert pooled["roc_auc"] == pytest.approx((14 + 0.5 * 9 + 0.5 * 2) / 32)
    assert global_auc != pytest.approx(pooled["roc_auc"])
    assert pooled["expected_top_k_hits"] == pytest.approx(3.5)
    assert pooled["top_k_picks"] == 13
    assert pooled["precision_at_5"] == pytest.approx(3.5 / 13)


def test_model_input_rejects_target_and_reception_columns_without_opt_in():
    class Model:
        allowed_columns = ("score",)
        allow_reception_features = True

    titles = pd.DataFrame(
        {
            "score": [8],
            "average_score": [80],
            "popularity": [1000],
        }
    )
    with pytest.raises(ValueError, match="target column"):
        _model_input(titles, Model())

    Model.allowed_columns = ("average_score", "popularity")
    Model.allow_reception_features = False
    with pytest.raises(ValueError, match="Reception columns"):
        _model_input(titles, Model())

    Model.allow_reception_features = True
    selected = _model_input(titles, Model())
    assert selected.columns.tolist() == ["average_score", "popularity"]


def test_metrics_append_migrates_constant_results_and_preserves_other_models(
    tmp_path,
):
    legacy = pd.DataFrame(
        [
            {"test_year": 2016, "roc_auc": 0.5},
            {"test_year": "pooled", "roc_auc": 0.5},
        ]
    )
    output_path = tmp_path / "baseline_results.csv"
    legacy.to_csv(output_path, index=False)
    current = pd.DataFrame(
        [
            {"model_name": "constant", "test_year": 2016, "roc_auc": 0.5},
            {"model_name": "constant", "test_year": "pooled", "roc_auc": 0.5},
        ]
    )

    _append_metrics(current, output_path)
    _append_metrics(
        pd.DataFrame(
            [{"model_name": "genre", "test_year": 2016, "roc_auc": 0.6}]
        ),
        output_path,
    )
    _append_metrics(current, output_path)

    saved = pd.read_csv(output_path)
    assert saved["model_name"].tolist() == ["genre", "constant", "constant"]
    assert saved["test_year"].tolist() == ["2016", "2016", "pooled"]


def test_pooled_metrics_validates_prediction_table_and_pairs_per_year():
    predictions = pd.DataFrame(
        {
            "test_year": [2016] * 10 + [2017] * 10,
            "actual": [1, 0, 0, 1, 0, 0, 1, 0, 0, 0] + [1] + [0] * 9,
            "prediction_score": list(range(10, 0, -1)) + [0.5] * 10,
            "top_k_pick_probability": [1.0] * 10 + [0.5] * 10,
        }
    )
    pooled = pooled_metrics(predictions, 5, "test-model")

    assert pooled["auc_pair_count"] == 30
    assert pooled["roc_auc"] == pytest.approx(0.65)
    assert pooled["model_name"] == "test-model"
