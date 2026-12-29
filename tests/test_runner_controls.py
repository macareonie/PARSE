import numpy as np
import pandas as pd

from parse.evaluation import runner


class _CaptureModel:
    allowed_columns = ("genres",)
    allow_reception_features = False
    fitted_labels = []
    fitted_features = []

    def fit(self, features, labels):
        type(self).fitted_labels.append(labels.to_numpy().copy())
        type(self).fitted_features.append(features["genres"].tolist())
        return self

    def predict_scores(self, features):
        return np.zeros(len(features))


def _titles():
    return pd.DataFrame(
        [
            {
                "mal_id": 1,
                "score": 8,
                "release_date": "2014-01-01",
                "eval_eligible": False,
                "genres": ["Drama"],
                "anilist_id": 10,
                "prequel_anilist_ids": [],
            },
            {
                "mal_id": 2,
                "score": 6,
                "release_date": "2014-02-01",
                "eval_eligible": False,
                "genres": ["Action"],
                "anilist_id": 11,
                "prequel_anilist_ids": [],
            },
            {
                "mal_id": 3,
                "score": 8,
                "release_date": "2015-01-01",
                "eval_eligible": False,
                "genres": ["Comedy"],
                "anilist_id": 12,
                "prequel_anilist_ids": [],
            },
            {
                "mal_id": 4,
                "score": 8,
                "release_date": "2016-01-01",
                "eval_eligible": True,
                "genres": ["Drama"],
                "anilist_id": 13,
                "prequel_anilist_ids": [10],
            },
            {
                "mal_id": 5,
                "score": 6,
                "release_date": "2016-02-01",
                "eval_eligible": True,
                "genres": ["Action"],
                "anilist_id": 14,
                "prequel_anilist_ids": [99],
            },
        ]
    )


def test_shuffle_control_permutates_training_labels_only(monkeypatch):
    _CaptureModel.fitted_labels = []
    _CaptureModel.fitted_features = []
    monkeypatch.setitem(runner.MODEL_REGISTRY, "capture", _CaptureModel)
    titles = _titles()
    seed = 42

    results = runner.evaluate_rolling_origin(
        titles,
        model_name="capture",
        test_years=[2016],
        shuffle_labels=True,
        random_seed=seed,
    )

    expected_labels = np.random.default_rng(seed + 2016).permutation([1, 0, 1])
    np.testing.assert_array_equal(_CaptureModel.fitted_labels[0], expected_labels)
    assert sorted(_CaptureModel.fitted_labels[0].tolist()) == [0, 1, 1]
    assert _CaptureModel.fitted_features[0] == [
        ["Drama"],
        ["Action"],
        ["Comedy"],
    ]
    assert titles["score"].tolist() == [8, 6, 8, 8, 6]
    assert results.loc[0, "liked_titles"] == 1
    assert results["random_seed"].eq(seed).all()
    assert results["labels_shuffled"].all()


def test_unshuffled_evaluation_keeps_training_labels_aligned(monkeypatch):
    _CaptureModel.fitted_labels = []
    _CaptureModel.fitted_features = []
    monkeypatch.setitem(runner.MODEL_REGISTRY, "capture", _CaptureModel)

    results = runner.evaluate_rolling_origin(
        _titles(),
        model_name="capture",
        test_years=[2016],
        random_seed=42,
    )

    np.testing.assert_array_equal(_CaptureModel.fitted_labels[0], [1, 0, 1])
    assert not results["labels_shuffled"].any()


def test_append_results_records_run_number(tmp_path):
    path = tmp_path / "control_results.csv"
    results = pd.DataFrame([{"model_name": "capture", "test_year": 2016}])

    runner.append_results(results, path, run_sn=3)

    saved = pd.read_csv(path)
    assert saved.loc[0, "run_sn"] == 3


def test_saves_one_prediction_table_with_split_metadata_and_prequel_group(
    tmp_path,
    monkeypatch,
):
    _CaptureModel.fitted_labels = []
    _CaptureModel.fitted_features = []
    monkeypatch.setitem(runner.MODEL_REGISTRY, "capture", _CaptureModel)
    predictions_path = tmp_path / "predictions.parquet"
    run_id = "run-123"

    runner.evaluate_rolling_origin(
        _titles(),
        model_name="capture",
        test_years=[2016],
        random_seed=42,
        predictions_path=predictions_path,
        run_id=run_id,
    )

    predictions = pd.read_parquet(predictions_path).set_index("mal_id")
    assert predictions.index.tolist() == [4, 5]
    assert predictions["run_id"].eq(run_id).all()
    assert predictions["model_name"].eq("capture").all()
    assert predictions["test_year"].eq(2016).all()
    assert predictions["prequel_known"].tolist() == [True, False]
    assert predictions["actual_score"].tolist() == [8, 6]
    assert predictions["actual_liked"].tolist() == [1, 0]
    assert predictions["predicted_score"].tolist() == [0, 0]
    assert predictions["rank"].nunique() == 2
    assert "score" not in predictions.columns


def test_append_results_can_link_history_to_prediction_run(tmp_path):
    path = tmp_path / "results.csv"
    results = pd.DataFrame([{"model_name": "capture", "test_year": 2016}])

    run_id = runner.append_results(
        results,
        path,
        run_sn=1,
        run_id="run-123",
    )

    assert run_id == "run-123"
    assert pd.read_csv(path).loc[0, "run_id"] == run_id
