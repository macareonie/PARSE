import numpy as np
import pandas as pd
import pytest

from parse.evaluation.runner import MODEL_REGISTRY, _model_input, evaluate_rolling_origin
from parse.models.logistic import LogisticModel


@pytest.fixture(autouse=True)
def _include_small_test_categories(monkeypatch):
    monkeypatch.setattr(
        "parse.models.feature_transformers.get_multilabel_encoder_min_freq",
        lambda: 1,
    )
    monkeypatch.setattr(
        "parse.models.logistic.get_onehot_encoder_min_freq",
        lambda: 1,
    )


def test_logistic_model_rung_a_fits_multihot_genres():
    model = LogisticModel()
    training = pd.DataFrame(
        {
            "genres": [
                ["Drama", "Mystery"],
                ["Drama"],
                ["Action"],
                ["Action", "Adventure"],
            ]
        }
    )
    labels = pd.Series([1, 1, 0, 0])
    model.fit(training, labels)

    predictions = model.predict_scores(
        pd.DataFrame(
            {
                "genres": [
                    ["Drama"],
                    ["Action"],
                    ["Unseen genre"],
                ]
            }
        )
    )

    assert predictions[0] > predictions[1]
    assert np.isclose(
        predictions[0],
        model.predict_scores(pd.DataFrame({"genres": [[" drama "]]}))[0],
    )
    assert np.all((0 <= predictions) & (predictions <= 1))
    assert model.allowed_columns == ("genres",)


def test_logistic_model_returns_constant_for_one_class_and_missing_genres():
    model = LogisticModel()
    model.fit(
        pd.DataFrame({"genres": [None, []]}),
        pd.Series([1, 1]),
    )

    np.testing.assert_array_equal(
        model.predict_scores(pd.DataFrame({"genres": [["Drama"], None]})),
        [1.0, 1.0],
    )


def test_same_pipeline_supports_additional_categorical_and_numeric_groups():
    model = LogisticModel(
        feature_groups={
            "multi_label": ("genres",),
            "categorical": ("source", "season"),
            "numeric": ("season_year",),
        }
    )
    training = pd.DataFrame(
        {
            "genres": [["Drama"], ["Drama"], ["Action"], ["Action"]],
            "source": ["MANGA", "MANGA", "ORIGINAL", "ORIGINAL"],
            "season": ["SPRING", "SUMMER", "FALL", "WINTER"],
            "season_year": [2018, 2019, 2018, 2019],
        }
    )

    model.fit(training, pd.Series([1, 1, 0, 0]))
    predictions = model.predict_scores(
        pd.DataFrame(
            {
                "genres": [["Drama"], ["Action"]],
                "source": ["MANGA", "UNSEEN"],
                "season": ["SPRING", "UNKNOWN"],
                "season_year": [2020, 2020],
            }
        )
    )

    assert model.allowed_columns == (
        "genres",
        "source",
        "season",
        "season_year",
    )
    assert predictions[0] > predictions[1]


def test_multilabel_fields_use_separate_encoders_and_coefficient_names():
    model = LogisticModel(
        feature_groups={"multi_label": ("genres", "tags")},
    )
    training = pd.DataFrame(
        {
            "genres": [["Drama"], ["Drama"], ["Action"], ["Action"]],
            "tags": [["Drama"], ["Mystery"], ["Drama"], ["Mystery"]],
        }
    )
    model.fit(training, pd.Series([1, 1, 0, 0]))

    coefficients = model.get_coefficients()
    feature_names = set(coefficients["feature"])

    genre_features = {name for name in feature_names if "__genres__" in name}
    tag_features = {name for name in feature_names if "__tags__" in name}
    assert any(name.endswith("genres__drama") for name in genre_features)
    assert any(name.endswith("tags__drama") for name in tag_features)
    assert genre_features.isdisjoint(tag_features)
    assert coefficients["absolute_coefficient"].is_monotonic_decreasing
    assert coefficients["coefficient"].notna().all()


def test_logistic_model_b_adds_categorical_production_metadata():
    model = LogisticModel("B")
    training = pd.DataFrame(
        {
            "genres": [["Drama"], ["Drama"], ["Action"], ["Action"]],
            "source": ["MANGA", "MANGA", "ORIGINAL", "ORIGINAL"],
            "anilist_format": ["TV", "TV", "MOVIE", "MOVIE"],
            "season": ["SPRING", "SUMMER", "FALL", "WINTER"],
            "main_studio": ["Studio A", "Studio A", "Studio B", "Studio B"],
        }
    )
    model.fit(training, pd.Series([1, 1, 0, 0]))

    predictions = model.predict_scores(
        pd.DataFrame(
            {
                "genres": [["Drama"], ["Action"]],
                "source": ["MANGA", "ORIGINAL"],
                "anilist_format": ["TV", "MOVIE"],
                "season": ["SPRING", "FALL"],
                "main_studio": ["Studio A", "Studio B"],
            }
        )
    )

    assert model.name == "logistic_b"
    assert model.allowed_columns == (
        "genres",
        "source",
        "anilist_format",
        "season",
        "main_studio",
    )
    assert predictions[0] > predictions[1]


def test_logistic_model_c_uses_training_prequel_labels_and_zero_fallback():
    model = LogisticModel("C")
    training = pd.DataFrame(
        {
            "genres": [["Drama"], ["Drama"], ["Action"], ["Action"]],
            "source": ["MANGA", "MANGA", "ORIGINAL", "ORIGINAL"],
            "anilist_format": ["TV"] * 4,
            "season": ["SPRING"] * 4,
            "main_studio": ["Studio A"] * 4,
            "is_sequel": [False, True, True, False],
            "anilist_id": [10, 11, 12, 13],
            "prequel_anilist_ids": [[10], [10], [10, 11], [99]],
        }
    )
    model.fit(training, pd.Series([1, 0, 1, 0]))

    prepared_training = model._prepare_features(training)
    future_titles = pd.DataFrame(
        {
            "genres": [["Drama"], ["Action"]],
            "source": ["MANGA", "ORIGINAL"],
            "anilist_format": ["TV", "TV"],
            "season": ["SPRING", "FALL"],
            "main_studio": ["Studio A", "Studio B"],
            "is_sequel": [True, False],
            "anilist_id": [20, 21],
            "prequel_anilist_ids": [[10, 11, 99], [99]],
        }
    )
    prepared_future = model._prepare_features(future_titles)

    assert model.name == "logistic_c"
    assert model.allowed_columns == (
        "genres",
        "source",
        "anilist_format",
        "season",
        "main_studio",
        "is_sequel",
        "anilist_id",
        "prequel_anilist_ids",
    )
    assert prepared_training["prequel_known"].tolist() == [0, 1, 1, 0]
    assert prepared_training["prequel_liked"].tolist() == [0.0, 1.0, 0.5, 0.0]
    assert prepared_future["prequel_known"].tolist() == [1, 0]
    assert prepared_future["prequel_liked"].tolist() == [0.5, 0.0]
    assert "franchise_id" not in model.allowed_columns
    assert "score" not in model.allowed_columns
    preprocessor = model._pipeline.named_steps["preprocessor"]
    feature_names = preprocessor.get_feature_names_out()
    transformed = preprocessor.transform(prepared_training)
    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()
    binary_indexes = [
        list(feature_names).index("binary__is_sequel"),
        list(feature_names).index("binary__prequel_known"),
    ]
    np.testing.assert_array_equal(
        transformed[:, binary_indexes],
        prepared_training[["is_sequel", "prequel_known"]].to_numpy(dtype=float),
    )
    transformers = preprocessor.named_transformers_
    assert "scaler" in transformers["numeric"].named_steps


def test_prequel_features_are_derived_from_configured_columns_not_rung():
    model = LogisticModel(
        "D",
        feature_groups={
            "binary": ("prequel_known",),
            "numeric": ("prequel_liked",),
        },
    )
    training = pd.DataFrame(
        {
            "anilist_id": [10, 11],
            "prequel_anilist_ids": [[], []],
        }
    )
    model.fit(training, pd.Series([1, 0]))

    prepared = model._prepare_features(
        pd.DataFrame(
            {
                "anilist_id": [12],
                "prequel_anilist_ids": [[10, 11]],
            }
        )
    )

    assert prepared.loc[0, "prequel_known"] == 1
    assert prepared.loc[0, "prequel_liked"] == 0.5


def test_logistic_models_are_registered_and_runner_passes_rung_features():
    titles = pd.DataFrame(
        [
            {
                "mal_id": 1,
                "score": 8,
                "release_date": "2014-04-01",
                "eval_eligible": False,
                "genres": ["Drama"],
                "source": "MANGA",
                "anilist_format": "TV",
                "season": "SPRING",
                "main_studio": "Studio A",
                "is_sequel": False,
                "anilist_id": 1,
                "prequel_anilist_ids": [],
            },
            {
                "mal_id": 2,
                "score": 6,
                "release_date": "2015-04-01",
                "eval_eligible": False,
                "genres": ["Action"],
                "source": "ORIGINAL",
                "anilist_format": "TV",
                "season": "FALL",
                "main_studio": "Studio B",
                "is_sequel": True,
                "anilist_id": 2,
                "prequel_anilist_ids": [1],
            },
            {
                "mal_id": 3,
                "score": 8,
                "release_date": "2016-04-01",
                "eval_eligible": True,
                "genres": ["Drama"],
                "source": "MANGA",
                "anilist_format": "TV",
                "season": "SPRING",
                "main_studio": "Studio A",
                "is_sequel": False,
                "anilist_id": 3,
                "prequel_anilist_ids": [],
            },
            {
                "mal_id": 4,
                "score": 6,
                "release_date": "2016-05-01",
                "eval_eligible": True,
                "genres": ["Action"],
                "source": "ORIGINAL",
                "anilist_format": "TV",
                "season": "FALL",
                "main_studio": "Studio B",
                "is_sequel": True,
                "anilist_id": 4,
                "prequel_anilist_ids": [2],
            },
        ]
    )

    model_a = MODEL_REGISTRY["logistic_a"]()
    model_b = MODEL_REGISTRY["logistic_b"]()
    model_c = MODEL_REGISTRY["logistic_c"]()
    assert isinstance(model_a, LogisticModel)
    assert isinstance(model_b, LogisticModel)
    assert isinstance(model_c, LogisticModel)
    assert model_a.name == "logistic_a"
    assert model_b.name == "logistic_b"
    assert model_c.name == "logistic_c"
    assert _model_input(titles, model_a).columns.tolist() == ["genres"]
    assert _model_input(titles, model_b).columns.tolist() == list(
        model_b.allowed_columns
    )
    assert _model_input(titles, model_c).columns.tolist() == list(
        model_c.allowed_columns
    )
    results_a = evaluate_rolling_origin(
        titles,
        model_name="logistic_a",
        test_years=[2016],
    )
    results_b = evaluate_rolling_origin(
        titles,
        model_name="logistic_b",
        test_years=[2016],
    )
    results_c = evaluate_rolling_origin(
        titles,
        model_name="logistic_c",
        test_years=[2016],
    )

    assert results_a.loc[0, "model_name"] == "logistic_a"
    assert results_a.loc[0, "roc_auc"] == 1.0
    assert results_a.loc[1, "test_year"] == "pooled"
    assert results_b.loc[0, "model_name"] == "logistic_b"
    assert results_b.loc[0, "roc_auc"] == 1.0
    assert results_b.loc[1, "test_year"] == "pooled"
    assert results_c.loc[0, "model_name"] == "logistic_c"
    assert results_c.loc[0, "roc_auc"] == 1.0
    assert results_c.loc[1, "test_year"] == "pooled"
