from collections.abc import Iterable
import numbers

import numpy as np
import pandas as pd


def _anilist_ids(value: object) -> tuple[int, ...]:
    if value is None or (pd.api.types.is_scalar(value) and pd.isna(value)):
        return ()
    if isinstance(value, (list, tuple, set, np.ndarray)):
        values: Iterable[object] = value
    else:
        values = (value,)

    identifiers = []
    for item in values:
        if item is None or (pd.api.types.is_scalar(item) and pd.isna(item)):
            continue
        if isinstance(item, bool):
            raise ValueError("AniList IDs must be integers")
        try:
            numeric_id = int(item)
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError(f"Invalid AniList ID: {item!r}") from error
        if isinstance(item, numbers.Real) and item != numeric_id:
            raise ValueError(f"Invalid AniList ID: {item!r}")
        identifiers.append(numeric_id)
    return tuple(dict.fromkeys(identifiers))


class PrequelModel:
    """Rank titles by the mean liked label of their rated prequels."""

    name = "prequel"
    allowed_columns = ("anilist_id","prequel_anilist_ids",)
    allow_reception_features = False

    def __init__(self) -> None:
        self._global_rate: float | None = None
        self._liked_by_anilist_id: dict[int, int] = {}

    def fit(self, features: pd.DataFrame, labels: pd.Series) -> "PrequelModel":
        required = {"anilist_id", "prequel_anilist_ids"}
        missing = required.difference(features.columns)
        if missing:
            raise ValueError(
                "Prequel model is missing columns: " + ", ".join(sorted(missing))
            )
        if len(features) != len(labels):
            raise ValueError("Training features and labels must have equal lengths")
        if labels.empty:
            raise ValueError("Cannot fit the prequel model on empty training labels")
        if labels.isna().any() or not labels.isin([0, 1]).all():
            raise ValueError("Training labels must contain only non-null 0/1 values")

        self._global_rate = float(labels.mean())
        self._liked_by_anilist_id = {}
        for anilist_id, label in zip(features["anilist_id"], labels):
            identifiers = _anilist_ids(anilist_id)
            if not identifiers:
                continue
            identifier = identifiers[0]
            liked = int(label)
            existing = self._liked_by_anilist_id.get(identifier)
            if existing is not None and existing != liked:
                raise ValueError(
                    f"Conflicting training labels for AniList ID {identifier}"
                )
            self._liked_by_anilist_id[identifier] = liked
        return self

    def predict_scores(self, features: pd.DataFrame) -> np.ndarray:
        if self._global_rate is None:
            raise RuntimeError("The prequel model must be fitted before prediction")
        if "prequel_anilist_ids" not in features.columns:
            raise ValueError("Prequel model requires 'prequel_anilist_ids'")

        predictions = []
        for value in features["prequel_anilist_ids"]:
            known_prequel_labels = [
                self._liked_by_anilist_id[identifier]
                for identifier in _anilist_ids(value)
                if identifier in self._liked_by_anilist_id
            ]
            predictions.append(
                float(np.mean(known_prequel_labels))
                if known_prequel_labels
                else self._global_rate
            )
        return np.asarray(predictions, dtype=float)
