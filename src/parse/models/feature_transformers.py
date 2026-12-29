from collections.abc import Sequence

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import MultiLabelBinarizer

from ..project_config import get_multilabel_encoder_min_freq
from .feature_utils import multi_label_values


_NO_VALUE = "__no_value__"


class MultiLabelEncoder(BaseEstimator, TransformerMixin):
    """Encode one multi-label column, retaining source-qualified names."""

    def __init__(self, feature_name: str) -> None:
        self.feature_name = feature_name
        self.min_frequency = get_multilabel_encoder_min_freq()

    def fit(self, values: object, y: object = None) -> "MultiLabelEncoder":
        del y
        rows = [self._values(value) for value in self._flatten(values)]
        counts = pd.Series([value for row in rows for value in row]).value_counts()
        kept = counts[counts >= self.min_frequency].index.tolist()
        self.encoder_ = MultiLabelBinarizer(classes=kept, sparse_output=True)
        self.encoder_.fit(rows)
        return self

    def transform(self, values: object) -> object:
        rows = [self._values(value) for value in self._flatten(values)]
        known_values = set(self.encoder_.classes_)
        rows = [
            tuple(value for value in row if value in known_values)
            for row in rows
        ]
        return self.encoder_.transform(rows)

    def _values(self, value: object) -> tuple[str, ...]:
        return multi_label_values(
            value,
            missing_value=_NO_VALUE,
            casefold=True,
            feature_name=self.feature_name,
        )

    @staticmethod
    def _flatten(values: object) -> list[object]:
        if isinstance(values, pd.DataFrame):
            if values.shape[1] != 1:
                raise ValueError("Each multi-label transformer expects one column")
            return values.iloc[:, 0].tolist()
        array = np.asarray(values, dtype=object)
        if array.ndim == 2:
            if array.shape[1] != 1:
                raise ValueError("Each multi-label transformer expects one column")
            return array[:, 0].tolist()
        if array.ndim != 1:
            raise ValueError("Multi-label input must be one-dimensional")
        return array.tolist()

    def get_feature_names_out(
        self,
        input_features: Sequence[str] | None = None,
    ) -> np.ndarray:
        del input_features
        return np.asarray(
            [f"{self.feature_name}__{value}" for value in self.encoder_.classes_],
            dtype=object,
        )
