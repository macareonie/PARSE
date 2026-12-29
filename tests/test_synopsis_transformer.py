import hashlib

import numpy as np
import pandas as pd
import pytest

from parse.models import synopsis
from parse.models.logistic import LogisticModel
from parse.models.synopsis import (
    SynopsisEmbeddingTransformer,
    clean_synopsis,
)


class _FakeSentenceModel:
    def encode(self, texts, **kwargs):
        del kwargs
        vectors = []
        for text in texts:
            seed = int.from_bytes(
                hashlib.sha256(text.encode("utf-8")).digest()[:4],
                byteorder="big",
            )
            vectors.append(np.random.default_rng(seed).normal(size=384))
        return np.asarray(vectors, dtype=np.float32)


@pytest.fixture(autouse=True)
def _use_fake_sentence_model(monkeypatch):
    monkeypatch.setattr(
        synopsis,
        "_load_sentence_model",
        lambda model_name: _FakeSentenceModel(),
    )
    monkeypatch.setattr(
        "parse.models.feature_transformers.get_multilabel_encoder_min_freq",
        lambda: 1,
    )
    monkeypatch.setattr(
        "parse.models.logistic.get_onehot_encoder_min_freq",
        lambda: 1,
    )


def test_clean_synopsis_removes_markup_and_collapses_whitespace():
    assert clean_synopsis(
        "<p>A <b>story</b><br>with&nbsp;line breaks.</p>\n"
    ) == "A story with line breaks."
    assert clean_synopsis(None) == ""
    with pytest.raises(ValueError, match="strings or missing"):
        clean_synopsis(42)


def test_synopsis_transformer_embeds_text_and_uses_zeros_for_missing():
    transformer = SynopsisEmbeddingTransformer().fit(pd.Series(["unused"]))
    embeddings = transformer.transform(
        pd.Series(["<p>First synopsis</p>", None, "  "])
    )

    assert embeddings.shape == (3, 384)
    assert np.isfinite(embeddings).all()
    np.testing.assert_array_equal(embeddings[1:], np.zeros((2, 384)))


def test_logistic_rung_e_fits_pca_only_on_training_synopses():
    model = LogisticModel("E")
    training = pd.DataFrame(
        {
            "genres": [["Drama"] if index % 2 else ["Action"] for index in range(24)],
            "tags": [["Mystery"] if index % 3 else ["Comedy"] for index in range(24)],
            "source": ["MANGA"] * 24,
            "anilist_format": ["TV"] * 24,
            "season": ["SPRING"] * 24,
            "main_studio": ["Studio"] * 24,
            "is_sequel": [index % 2 == 1 for index in range(24)],
            "prequel_known": [index % 2 for index in range(24)],
            "prequel_liked": [index % 2 for index in range(24)],
            "anilist_id": [100 + index for index in range(24)],
            "prequel_anilist_ids": [[] for _ in range(24)],
            "synopsis": [f"<p>Story number {index}</p>" for index in range(24)],
        }
    )
    model.fit(training, pd.Series([index % 2 for index in range(24)]))

    preprocessor = model._pipeline.named_steps["preprocessor"]
    synopsis_pipeline = preprocessor.named_transformers_["synopsis"]
    pca = synopsis_pipeline.named_steps["pca"]
    predictions = model.predict_scores(
        pd.DataFrame(
            {
                "genres": [["Drama"], ["Action"]],
                "tags": [["Mystery"], ["Comedy"]],
                "source": ["MANGA", "MANGA"],
                "anilist_format": ["TV", "TV"],
                "season": ["SPRING", "SPRING"],
                "main_studio": ["Studio", "Studio"],
                "is_sequel": [False, True],
                "prequel_known": [0, 1],
                "prequel_liked": [0.0, 1.0],
                "anilist_id": [200, 201],
                "prequel_anilist_ids": [[], []],
                "synopsis": ["<p>Candidate synopsis</p>", None],
            }
        )
    )

    assert model.name == "logistic_e"
    assert "synopsis" in model.allowed_columns
    assert pca.n_components_ == 20
    assert pca.n_samples_ == len(training)
    assert predictions.shape == (2,)
    assert np.isfinite(predictions).all()
