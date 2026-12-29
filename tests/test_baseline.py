import numpy as np
import pandas as pd
import pytest

from parse.evaluation.metrics import pooled_metrics, precision_at_k, rank_order, roc_auc
from parse.evaluation.runner import (
    MODEL_REGISTRY,
    _model_input,
    append_results,
    evaluate_rolling_origin,
)
from parse.models.baselines.constant import ConstantModel
from parse.project_config import get_forbidden_columns, get_reception_columns, get_reception_prefix

FORBIDDEN_COLUMNS = get_forbidden_columns()
RECEIVED_PREFIX = get_reception_prefix()


def _title(mal_id, score, year, eligible, **features):
    return {
        "mal_id": mal_id,
        "score": score,
        "release_date": f"{year}-04-01",
        "eval_eligible": eligible,
        **features,
    }


def test_constant_model_scores_training_prevalence():
    model = ConstantModel()
    model.fit(pd.DataFrame(index=range(3)), pd.Series([1, 0, 1]))

    np.testing.assert_array_equal(model.predict_scores(pd.DataFrame(index=range(2))), [2 / 3] * 2)


def test_precision_at_k_uses_reproducible_random_tie_breaks():
    scores = [0.5] * 12
    labels = [1, 0] * 6

    first = precision_at_k(labels, scores, 5, seed=42)
    repeat = precision_at_k(labels, scores, 5, seed=42)
    other_seed = precision_at_k(labels, scores, 5, seed=43)

    assert first == repeat
    assert 0 <= first <= 1
    assert 0 <= other_seed <= 1
    order = rank_order(scores, seed=42)
    assert set(order) == set(range(len(scores)))
    assert first == np.asarray(labels)[order[:5]].mean()


def test_auc_is_half_for_constant_scores_and_nan_for_one_class():
    assert roc_auc([0, 1, 0, 1], [0.5] * 4) == 0.5
    assert np.isnan(roc_auc([0, 0], [0.5, 0.5]))


def test_pooled_metrics_weight_years_consistently_and_auc_by_pairs():
    yearly = pd.DataFrame(
        [
            {
                "test_titles": 10,
                "liked_titles": 3,
                "base_rate": 0.3,
                "precision_at_5": 0.4,
                "roc_auc": 0.7,
                "auc_pairs": 21,
            },
            {
                "test_titles": 10,
                "liked_titles": 1,
                "base_rate": 0.1,
                "precision_at_5": 0.2,
                "roc_auc": 0.5,
                "auc_pairs": 9,
            },
        ]
    )

    pooled = pooled_metrics(yearly, "example", 5)

    assert pooled["base_rate"] == pytest.approx(0.2)
    assert pooled["precision_at_5"] == pytest.approx(0.3)
    assert pooled["lift"] == pytest.approx(1.5)
    assert pooled["roc_auc"] == pytest.approx(0.64)
    assert pooled["auc_pairs"] == 30


def test_rolling_runner_uses_registry_and_emits_yearly_and_pooled_metrics():
    rows = [
        _title(1, 8, 2014, False),
        _title(2, 6, 2015, False),
        *[_title(3 + i, score, 2016, True) for i, score in enumerate([8, 8, 8, 6, 6, 6])],
        *[_title(9 + i, score, 2017, True) for i, score in enumerate([8, 8, 6, 6])],
    ]

    assert MODEL_REGISTRY["constant"] is ConstantModel
    results = evaluate_rolling_origin(pd.DataFrame(rows), test_years=[2016, 2017])

    assert results["test_year"].tolist() == [2016, 2017, "pooled"]
    assert results.loc[0, "train_titles"] == 2
    assert results.loc[0, "test_titles"] == 6
    assert results.loc[0, "liked_titles"] == 3
    assert results.loc[0, "roc_auc"] == 0.5
    assert results.loc[2, "roc_auc"] == 0.5
    assert results.loc[2, "precision_at_5"] == pytest.approx(
        results.loc[:1, "precision_at_5"].mean()
    )


def test_feature_guard_uses_exact_forbidden_names_and_received_prefix():
    class Model:
        allowed_columns = ("genre",)
        allow_reception_features = False

    titles = pd.DataFrame(
        {
            "genre": ["Drama"],
            "recv_popularity": [100],
            "average_score": [80],
        }
    )

    assert RECEIVED_PREFIX == "recv_"
    assert FORBIDDEN_COLUMNS == (
        "score",
        "eval_eligible",
        "prequel_rated_score"
    )
    assert _model_input(titles, Model()).columns.tolist() == ["genre"]

    Model.allowed_columns = ("score",)
    with pytest.raises(ValueError, match="Forbidden"):
        _model_input(titles, Model())

    Model.allowed_columns = ("recv_popularity",)
    with pytest.raises(ValueError, match="Reception features"):
        _model_input(titles, Model())

    Model.allow_reception_features = True
    assert _model_input(titles, Model()).columns.tolist() == ["recv_popularity"]


def test_append_results_preserves_previous_runs(tmp_path):
    path = tmp_path / "results.csv"
    first = pd.DataFrame([{"model_name": "constant", "test_year": 2016}])
    second = pd.DataFrame([{"model_name": "genre", "test_year": 2016}])

    append_results(first, path)
    first_history = pd.read_csv(path)
    append_results(second, path)
    history = pd.read_csv(path)

    assert len(history) == 2
    assert history["model_name"].tolist() == ["constant", "genre"]
    assert history["run_id"].notna().all()
    assert first_history.loc[0, "run_id"] == history.loc[0, "run_id"]
