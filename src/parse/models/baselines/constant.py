import numpy as np
import pandas as pd


class ConstantModel:
    """Score every candidate with the positive-class rate in the training data."""

    name = "constant"
    allowed_columns: tuple[str, ...] = ()
    allow_reception_features = False

    def __init__(self) -> None:
        self._constant_score: float | None = None

    def fit(self, features: pd.DataFrame, labels: pd.Series) -> "ConstantModel":
        if len(features) != len(labels):
            raise ValueError("Training features and labels must have equal lengths")
        if labels.empty:
            raise ValueError("Cannot fit the constant model on empty training labels")
        if labels.isna().any() or not labels.isin([0, 1]).all():
            raise ValueError("Training labels must contain only non-null 0/1 values")
        self._constant_score = float(labels.mean())
        return self

    def predict_scores(self, features: pd.DataFrame) -> np.ndarray:
        if self._constant_score is None:
            raise RuntimeError("The constant model must be fitted before prediction")
        return np.full(len(features), self._constant_score, dtype=float)
