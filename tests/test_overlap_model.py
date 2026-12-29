import numpy as np
import pandas as pd
import pytest

from parse.evaluation.runner import MODEL_REGISTRY, _model_input, evaluate_rolling_origin
from parse.models.baselines.overlap import OverlapModel
from parse.project_config import get_overlap_model_weights, get_overlap_top_n


def _features(count, *, genre="Drama", studio="Studio A"):
    return pd.DataFrame(
        [
            {
                "genres": [genre],
                "studios": [{"name": studio, "isMain": True}],
                "type": "TV",
                "recv_average_score": 80,
            }
            for _ in range(count)
        ]
    )


def test_overlap_model_averages_top_three_liked_title_similarities():
    liked_items = _features(3)
    unrelated_liked_item = _features(1, genre="Comedy", studio="Other")
    disliked_match = _features(1)
    training = pd.concat(
        [liked_items, unrelated_liked_item, disliked_match],
        ignore_index=True,
    )
    labels = pd.Series([1, 1, 1, 1, 0])
    model = OverlapModel()
    model.fit(training, labels)

    prediction = model.predict_scores(_features(1))

    assert get_overlap_top_n() == 3
    np.testing.assert_allclose(prediction, [1.0])


def test_overlap_model_uses_configured_weights_and_does_not_read_personal_score():
    weights = get_overlap_model_weights()
    assert "score" not in weights
    assert sum(weights.values()) == pytest.approx(1.0)

    model = OverlapModel()
    candidate = _features(1).assign(score=[10])
    allowed = _model_input(candidate, model)

    assert "score" not in allowed.columns
    assert set(allowed.columns) == set(model.allowed_columns)

    model.fit(_features(1), pd.Series([1]))
    with_score = model.predict_scores(candidate)
    candidate["score"] = 1
    without_relevance = model.predict_scores(candidate)
    np.testing.assert_allclose(with_score, without_relevance)


def test_overlap_model_uses_training_liked_rows_and_base_rate_when_none_liked():
    features = _features(2)
    model = OverlapModel()
    model.fit(features, pd.Series([0, 0]))

    np.testing.assert_allclose(model.predict_scores(_features(1)), [0.0])

    with pytest.raises(ValueError, match="0/1"):
        model.fit(features, pd.Series([1, 2]))


def test_genres_and_studios_use_jaccard_similarity(monkeypatch):
    monkeypatch.setattr(
        "parse.models.baselines.overlap.get_overlap_model_weights",
        lambda: {"genres": 1.0, "studio": 1.0},
    )
    model = OverlapModel()
    model.fit(
        pd.DataFrame(
            {
                "genres": [["Drama", "Mystery"]],
                "studios": [[{"name": "Studio A"}, {"name": "Studio B"}]],
            }
        ),
        pd.Series([1]),
    )

    prediction = model.predict_scores(
        pd.DataFrame(
            {
                "genres": [["Drama", "Comedy"]],
                "studios": [[{"name": "Studio A"}, {"name": "Studio C"}]],
            }
        )
    )

    np.testing.assert_allclose(prediction, [1 / 3])


def test_type_similarity_gives_partial_credit_for_different_types(monkeypatch):
    monkeypatch.setattr(
        "parse.models.baselines.overlap.get_overlap_model_weights",
        lambda: {"type": 1.0},
    )
    model = OverlapModel()
    model.fit(pd.DataFrame({"type": ["TV"]}), pd.Series([1]))

    prediction = model.predict_scores(pd.DataFrame({"type": ["TV", "OVA"]}))

    np.testing.assert_allclose(prediction, [1.0, 0.8])


def test_reception_score_similarity_decreases_with_score_difference(monkeypatch):
    monkeypatch.setattr(
        "parse.models.baselines.overlap.get_overlap_model_weights",
        lambda: {"recv_average_score": 1.0},
    )
    model = OverlapModel()
    model.fit(pd.DataFrame({"recv_average_score": [80.0]}), pd.Series([1]))

    prediction = model.predict_scores(
        pd.DataFrame({"recv_average_score": [80.0, 80.25, 81.5]})
    )

    np.testing.assert_allclose(prediction, [1.0, 0.75, 0.0])


def test_configured_overlap_features_exclude_removed_fields():
    model = OverlapModel()

    assert set(model.allowed_columns) == {
        "genres",
        "studios",
        "type",
        "recv_average_score",
    }


def test_removing_a_configured_weight_removes_that_feature(monkeypatch):
    monkeypatch.setattr(
        "parse.models.baselines.overlap.get_overlap_model_weights",
        lambda: {"genres": 1.0},
    )
    model = OverlapModel()
    features = pd.DataFrame({"genres": [["Drama"]]})

    assert model.allowed_columns == ("genres",)
    model.fit(features, pd.Series([1]))
    np.testing.assert_allclose(model.predict_scores(features), [1.0])


def test_overlap_model_is_registered_and_works_with_rolling_runner():
    common = {
        "genres": ["Drama"],
        "studios": [{"name": "Studio A"}],
        "type": "TV",
        "recv_average_score": 80,
    }
    titles = pd.DataFrame(
        [
            {
                "mal_id": 1,
                "score": 8,
                "release_date": "2014-04-01",
                "eval_eligible": False,
                **common,
            },
            {
                "mal_id": 2,
                "score": 6,
                "release_date": "2015-04-01",
                "eval_eligible": False,
                **{**common, "genres": ["Comedy"]},
            },
            {
                "mal_id": 3,
                "score": 8,
                "release_date": "2016-04-01",
                "eval_eligible": True,
                **common,
            },
            {
                "mal_id": 4,
                "score": 6,
                "release_date": "2016-05-01",
                "eval_eligible": True,
                **{**common, "genres": ["Comedy"]},
            },
        ]
    )

    assert MODEL_REGISTRY["overlap"] is OverlapModel
    results = evaluate_rolling_origin(titles, model_name="overlap", test_years=[2016])

    assert results.loc[0, "test_titles"] == 2
    assert results.loc[0, "roc_auc"] == 1.0
    assert results.loc[1, "test_year"] == "pooled"
