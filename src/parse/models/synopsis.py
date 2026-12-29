from functools import lru_cache
from html.parser import HTMLParser
from collections.abc import Sequence

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
_EMBEDDING_DIMENSION = 384
_BATCH_SIZE = 32


class _SynopsisHTMLParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        del tag, attrs
        self.parts.append(" ")

    def handle_endtag(self, tag: str) -> None:
        del tag
        self.parts.append(" ")

    def handle_data(self, data: str) -> None:
        self.parts.append(data)


def clean_synopsis(value: object) -> str:
    if value is None or (pd.api.types.is_scalar(value) and pd.isna(value)):
        return ""
    if not isinstance(value, str):
        raise ValueError("Synopsis values must be strings or missing")

    parser = _SynopsisHTMLParser()
    parser.feed(value)
    parser.close()
    return " ".join("".join(parser.parts).split())


@lru_cache(maxsize=1)
def _load_sentence_model(model_name: str):
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as error:
        raise RuntimeError(
            "Synopsis embeddings require the sentence-transformers dependency"
        ) from error
    return SentenceTransformer(model_name)


class SynopsisEmbeddingTransformer(BaseEstimator, TransformerMixin):
    """Encode cleaned synopsis text with a cached pretrained sentence model."""

    def __init__(self, model_name: str = _MODEL_NAME) -> None:
        self.model_name = model_name

    def fit(
        self,
        values: object,
        y: object = None,
    ) -> "SynopsisEmbeddingTransformer":
        del values, y
        self._embedding_cache: dict[str, np.ndarray] = {}
        return self

    def transform(self, values: object) -> np.ndarray:
        texts = self._flatten(values)
        cleaned = [clean_synopsis(value) for value in texts]
        vectors = np.zeros(
            (len(cleaned), _EMBEDDING_DIMENSION),
            dtype=np.float32,
        )
        unseen_texts = list(
            dict.fromkeys(
                text
                for text in cleaned
                if text and text not in self._embedding_cache
            )
        )
        if unseen_texts:
            model = _load_sentence_model(self.model_name)
            embeddings = np.asarray(
                model.encode(
                    unseen_texts,
                    batch_size=_BATCH_SIZE,
                    convert_to_numpy=True,
                    show_progress_bar=False,
                ),
                dtype=np.float32,
            )
            if embeddings.shape != (len(unseen_texts), _EMBEDDING_DIMENSION):
                raise ValueError(
                    "Synopsis embedding model returned unexpected dimensions: "
                    f"{embeddings.shape}"
                )
            self._embedding_cache.update(zip(unseen_texts, embeddings))

        for index, text in enumerate(cleaned):
            if text:
                vectors[index] = self._embedding_cache[text]
        return vectors

    @staticmethod
    def _flatten(values: object) -> list[object]:
        if isinstance(values, pd.DataFrame):
            if values.shape[1] != 1:
                raise ValueError("Synopsis transformer expects one column")
            return values.iloc[:, 0].tolist()
        array = np.asarray(values, dtype=object)
        if array.ndim == 2:
            if array.shape[1] != 1:
                raise ValueError("Synopsis transformer expects one column")
            return array[:, 0].tolist()
        if array.ndim != 1:
            raise ValueError("Synopsis input must be one-dimensional")
        return array.tolist()

    def get_feature_names_out(
        self,
        input_features: Sequence[str] | None = None,
    ) -> np.ndarray:
        del input_features
        return np.asarray(
            [f"embedding_{index}" for index in range(_EMBEDDING_DIMENSION)],
            dtype=object,
        )
