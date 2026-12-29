import numpy as np
import pandas as pd


class _ReceptionModel:
    column: str
    scale: float = 1.0
    allow_reception_features = True

    def __init__(self) -> None:
        self._training_median: float | None = None

    def _values(self, features: pd.DataFrame) -> pd.Series:
        if self.column not in features.columns:
            raise ValueError(f"{self.name} model requires '{self.column}'")
        values = pd.to_numeric(features[self.column], errors="raise")
        observed = values.dropna().to_numpy(dtype=float)
        if not np.isfinite(observed).all():
            raise ValueError(f"{self.column} values must be finite")
        if (observed < 0).any():
            raise ValueError(f"{self.column} values must be non-negative")
        if self.scale > 1 and (observed > self.scale).any():
            raise ValueError(f"{self.column} values must not exceed {self.scale:g}")
        return values

    def fit(
        self,
        features: pd.DataFrame,
        labels: pd.Series,
    ) -> "_ReceptionModel":
        if len(features) != len(labels):
            raise ValueError("Training features and labels must have equal lengths")
        if labels.empty:
            raise ValueError("Cannot fit a reception model on empty training labels")
        if labels.isna().any() or not labels.isin([0, 1]).all():
            raise ValueError("Training labels must contain only non-null 0/1 values")

        observed = self._values(features).dropna()
        if observed.empty:
            raise ValueError(
                f"Cannot fit {self.name} model without any observed {self.column} values"
            )
        self._training_median = float(observed.median())
        return self

    def predict_scores(self, features: pd.DataFrame) -> np.ndarray:
        if self._training_median is None:
            raise RuntimeError(f"The {self.name} model must be fitted before prediction")
        values = self._values(features).fillna(self._training_median)
        return (values / self.scale).to_numpy(dtype=float)


class ReceptionScoreModel(_ReceptionModel):
    """Rank titles by AniList's public average score."""

    name = "reception_score"
    column = "recv_average_score"
    allowed_columns = (column,)
    scale = 100.0


class ReceptionPopularityModel(_ReceptionModel):
    """Rank titles by AniList's public popularity count."""

    name = "reception_popularity"
    column = "recv_popularity"
    allowed_columns = (column,)
