from collections import defaultdict
from collections.abc import Iterable

import numpy as np
import pandas as pd


def _genre_names(value: object) -> tuple[str, ...]:
    if isinstance(value, str):
        genres: Iterable[object] = (value,)
    elif isinstance(value, (list, tuple, set, np.ndarray)):
        genres = value
    elif value is None or pd.isna(value):
        return ()
    else:
        raise ValueError("Each genres value must be a string or a collection of strings")

    names = []
    for genre in genres:
        if not isinstance(genre, str):
            raise ValueError("Genre names must be strings")
        name = genre.strip()
        if name:
            names.append(name)
    return tuple(dict.fromkeys(names))


class GenreModel:
    """Rank titles by the average training liked rate of their genres."""

    name = "genre"
    allowed_columns = ("genres",)
    allow_reception_features = False

    def __init__(self, alpha: float = 10.0) -> None:

        if alpha < 0:
            raise ValueError("Smoothing constant, alpha must be non-negative")
        self.alpha = alpha
        self._global_rate: float | None = None
        self._genre_rates: dict[str, float] = {}

    def fit(self, features: pd.DataFrame, labels: pd.Series) -> "GenreModel":
        if "genres" not in features.columns:
            raise ValueError("Genre model requires a 'genres' feature column")
        if len(features) != len(labels):
            raise ValueError("Training features and labels must have equal lengths")
        if labels.empty:
            raise ValueError("Cannot fit the genre model on empty training labels")
        if labels.isna().any() or not labels.isin([0, 1]).all():
            raise ValueError("Training labels must contain only non-null 0/1 values")

        genre_counts: dict[str, int] = defaultdict(int)
        genre_likes: dict[str, int] = defaultdict(int)
        self._global_rate = float(labels.mean())

        for genres, label in zip(features["genres"], labels):
            for genre in _genre_names(genres):
                genre_counts[genre] += 1
                genre_likes[genre] += int(label)

        self._genre_rates = {
            genre: (genre_likes[genre] + self.alpha * self._global_rate) / (count + self.alpha)
            for genre, count in genre_counts.items()
        }
        return self

    def predict_scores(self, features: pd.DataFrame) -> np.ndarray:
        if self._global_rate is None:
            raise RuntimeError("The genre model must be fitted before prediction")
        if "genres" not in features.columns:
            raise ValueError("Genre model requires a 'genres' feature column")

        predictions = []
        for value in features["genres"]:
            genres = _genre_names(value)
            rates = [
                self._genre_rates.get(genre, self._global_rate)
                for genre in genres
            ]
            predictions.append(float(np.mean(rates)) if rates else self._global_rate)
        return np.asarray(predictions, dtype=float)
