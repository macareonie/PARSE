import numbers

import numpy as np
import pandas as pd

from ...project_config import get_overlap_model_weights, get_overlap_top_n


_COLUMN_BY_WEIGHT = {
    "genres": "genres",
    "studio": "studios",
    "type": "type",
    "recv_average_score": "recv_average_score",
}


def _is_missing(value: object) -> bool:
    return value is None or (
        pd.api.types.is_scalar(value) and bool(pd.isna(value))
    )


def _canonical(value: object) -> object:
    if isinstance(value, str):
        return value.strip().casefold()
    if isinstance(value, numbers.Real) and not isinstance(value, bool):
        numeric = float(value)
        if not np.isfinite(numeric):
            raise ValueError("Numeric overlap feature values must be finite")
        return numeric
    if isinstance(value, bool):
        return value
    raise ValueError(f"Unsupported overlap feature value: {value!r}")


def _tokens(weight_name: str, value: object) -> frozenset[object]:
    if _is_missing(value):
        return frozenset()

    if weight_name in {"genres", "studio"}:
        if isinstance(value, np.ndarray):
            values = value.tolist()
        elif isinstance(value, (list, tuple, set)):
            values = list(value)
        else:
            values = [value]

        tokens = set()
        for item in values:
            if _is_missing(item):
                continue
            if weight_name == "studio" and isinstance(item, dict):
                item = item.get("name")
                if _is_missing(item):
                    continue
            token = _canonical(item)
            if token != "":
                tokens.add(token)
        return frozenset(tokens)

    token = _canonical(value)
    return frozenset() if token == "" else frozenset({token})


class OverlapModel:
    """Rank candidates by their mean similarity to the closest liked titles."""

    name = "overlap"
    allow_reception_features = True

    @property
    def allowed_columns(self) -> tuple[str, ...]:
        weights = get_overlap_model_weights()
        unknown = set(weights).difference(_COLUMN_BY_WEIGHT)
        if unknown:
            raise ValueError(
                "Unsupported overlap model weights: " + ", ".join(sorted(unknown))
            )
        return tuple(
            _COLUMN_BY_WEIGHT[name]
            for name, weight in weights.items()
            if weight > 0
        )

    def __init__(self) -> None:
        self.weights = get_overlap_model_weights()
        self.top_n = get_overlap_top_n()
        unknown = set(self.weights).difference(_COLUMN_BY_WEIGHT)
        if unknown:
            raise ValueError(
                "Unsupported overlap model weights: " + ", ".join(sorted(unknown))
            )
        self._liked_items: list[dict[str, frozenset[object]]] = []
        self._base_rate: float | None = None

    def fit(
        self,
        features: pd.DataFrame,
        labels: pd.Series,
    ) -> "OverlapModel":
        if len(features) != len(labels):
            raise ValueError("Training features and labels must have equal lengths")
        if labels.empty:
            raise ValueError("Cannot fit the overlap model on empty training labels")
        if labels.isna().any() or not labels.isin([0, 1]).all():
            raise ValueError("Training labels must contain only non-null 0/1 values")

        missing = set(self.allowed_columns).difference(features.columns)
        if missing:
            raise ValueError(
                "Overlap model is missing columns: " + ", ".join(sorted(missing))
            )

        self._base_rate = float(labels.mean())
        self._liked_items = []
        frame = features.reset_index(drop=True)
        labels_array = labels.reset_index(drop=True).to_numpy(dtype=int)
        for index, liked in enumerate(labels_array):
            if not liked:
                continue
            item = {
                name: _tokens(name, frame.iloc[index][column])
                for name, column in _COLUMN_BY_WEIGHT.items()
                if self.weights.get(name, 0) > 0
            }
            self._liked_items.append(item)
        return self

    def _similarity(
        self,
        candidate: dict[str, frozenset[object]],
        liked_item: dict[str, frozenset[object]],
    ) -> float:
        weighted_similarity = 0.0
        compared_weight = 0.0
        for name, weight in self.weights.items():
            if weight == 0:
                continue
            candidate_values = candidate.get(name, frozenset())
            liked_values = liked_item.get(name, frozenset())
            similarity = self._field_similarity(name, candidate_values, liked_values)
            if similarity is None:
                continue
            weighted_similarity += weight * similarity
            compared_weight += weight
        return weighted_similarity / compared_weight if compared_weight else 0.0

    @staticmethod
    def _field_similarity(
        name: str,
        candidate_values: frozenset[object],
        liked_values: frozenset[object],
    ) -> float | None:
        if name in {"genres", "studio"}:
            union = candidate_values.union(liked_values)
            if not union:
                return None
            return len(candidate_values.intersection(liked_values)) / len(union)

        if not candidate_values or not liked_values:
            return None
        candidate_value = next(iter(candidate_values))
        liked_value = next(iter(liked_values))

        if name == "type":
            return 1.0 if candidate_value == liked_value else 0.8

        if name == "recv_average_score":
            return max(0.0, 1.0 - abs(float(candidate_value) - float(liked_value)))

        return 1.0 if candidate_value == liked_value else 0.0

    def predict_scores(self, features: pd.DataFrame) -> np.ndarray:
        if self._base_rate is None:
            raise RuntimeError("The overlap model must be fitted before prediction")
        missing = set(self.allowed_columns).difference(features.columns)
        if missing:
            raise ValueError(
                "Overlap model is missing columns: " + ", ".join(sorted(missing))
            )
        if not self._liked_items:
            return np.full(len(features), self._base_rate, dtype=float)

        predictions = []
        for _, row in features.iterrows():
            candidate = {
                name: _tokens(name, row[column])
                for name, column in _COLUMN_BY_WEIGHT.items()
                if self.weights.get(name, 0) > 0
            }
            similarities = sorted(
                (
                    self._similarity(candidate, liked_item)
                    for liked_item in self._liked_items
                ),
                reverse=True,
            )
            predictions.append(float(np.mean(similarities[: self.top_n])))
        return np.asarray(predictions, dtype=float)
