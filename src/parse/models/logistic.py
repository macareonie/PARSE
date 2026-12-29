from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MultiLabelBinarizer, OneHotEncoder, StandardScaler

from ..project_config import get_onehot_encoder_min_freq, get_multilabel_encoder_min_freq, get_random_seed, get_regularization_C
from .feature_utils import anilist_ids, multi_label_values
from .synopsis import SynopsisEmbeddingTransformer


_NO_VALUE = "__no_value__"
_FEATURE_GROUPS_BY_RUNG: dict[str, dict[str, tuple[str, ...]]] = {
    "A": {"multi_label": ("genres",)},
    "B": {
        "multi_label": ("genres",),
        "categorical": ("source", "anilist_format", "season", "main_studio"),
    },
    "C": {
        "multi_label": ("genres",),
        "categorical": ("source", "anilist_format", "season", "main_studio"),
        "binary": ("is_sequel", "prequel_known"),
        "numeric": ("prequel_liked",),
    },
    "D": {
            "multi_label": ("genres","tags"),
            "categorical": ("source", "anilist_format", "season", "main_studio"),
            "binary": ("is_sequel", "prequel_known"),
            "numeric": ("prequel_liked",),
        },
    "E": {
        "multi_label": ("genres", "tags"),
        "categorical": ("source", "anilist_format", "season", "main_studio"),
        "binary": ("is_sequel", "prequel_known"),
        "numeric": ("prequel_liked",),
        "synopsis": ("synopsis",),
    },
    "P": {
        "binary": ("is_sequel", "prequel_known"),
        "numeric": ("prequel_liked",),  
    },
    "NP": {
        "multi_label": ("genres","tags"),
        "categorical": ("source", "anilist_format", "season", "main_studio"),
    }
}
_RELATIONSHIP_FEATURES = {"prequel_known", "prequel_liked"}


class _MultiLabelEncoder(BaseEstimator, TransformerMixin):
    def __init__(self, feature_name: str) -> None:
        self.feature_name = feature_name
        self.min_frequency = get_multilabel_encoder_min_freq()

    def fit(self, values: object, y: object = None) -> "_MultiLabelEncoder":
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


class LogisticModel:
    """Logistic regression with a shared, rung-configurable preprocessing pipeline."""

    allow_reception_features = False

    def __init__(
        self,
        rung: str = "A",
        *,
        feature_groups: Mapping[str, Sequence[str]] | None = None,
    ) -> None:
        rung = rung.upper()
        if feature_groups is None:
            if rung not in _FEATURE_GROUPS_BY_RUNG:
                raise ValueError(f"Unsupported logistic rung {rung!r}")
            feature_groups = _FEATURE_GROUPS_BY_RUNG[rung]

        supported_groups = {
            "multi_label",
            "categorical",
            "binary",
            "numeric",
            "synopsis",
        }
        unknown_groups = set(feature_groups).difference(supported_groups)
        if unknown_groups:
            raise ValueError(
                "Unsupported logistic feature groups: "
                + ", ".join(sorted(unknown_groups))
            )

        groups = {
            name: tuple(columns)
            for name, columns in feature_groups.items()
            if columns
        }
        columns = [column for group in groups.values() for column in group]
        if not columns or len(columns) != len(set(columns)):
            raise ValueError("Logistic feature groups must contain unique columns")

        self.rung = rung
        self.name = f"logistic_{rung.lower()}"
        self.feature_groups = groups
        self.feature_columns = tuple(columns)
        self._derived_relationship_features = set(columns).intersection(
            _RELATIONSHIP_FEATURES
        )
        self.allowed_columns = tuple(
            column
            for column in self.feature_columns
            if column not in self._derived_relationship_features
        )
        if self._derived_relationship_features:
            self.allowed_columns += tuple(
                column
                for column in ("anilist_id", "prequel_anilist_ids")
                if column not in self.allowed_columns
            )
        self._pipeline: Pipeline | None = None
        self._constant_score: float | None = None
        self._prequel_liked_by_anilist_id: dict[int, int] = {}

    def _make_pipeline(self) -> Pipeline:
        transformers = []
        if columns := self.feature_groups.get("multi_label"):
            transformers.extend(
                (
                    f"multi_label_{column}",
                    _MultiLabelEncoder(column),
                    [column],
                )
                for column in columns
            )
        if columns := self.feature_groups.get("categorical"):
            categorical_pipeline = Pipeline(
                [
                    (
                        "imputer",
                        SimpleImputer(
                            strategy="constant",
                            fill_value=_NO_VALUE,
                        ),
                    ),
                    ("one_hot", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=get_onehot_encoder_min_freq())),
                ]
            )
            transformers.append(
                ("categorical", categorical_pipeline, list(columns))
            )
        if columns := self.feature_groups.get("binary"):
            transformers.append(("binary", "passthrough", list(columns)))
        if columns := self.feature_groups.get("numeric"):
            numeric_pipeline = Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                ]
            )
            transformers.append(("numeric", numeric_pipeline, list(columns)))
        if columns := self.feature_groups.get("synopsis"):
            synopsis_pipeline = Pipeline(
                [
                    ("embedding", SynopsisEmbeddingTransformer()),
                    (
                        "pca",
                        PCA(n_components=20, random_state=get_random_seed()),
                    ),
                    ("scaler", StandardScaler()),
                ]
            )
            transformers.append(
                ("synopsis", synopsis_pipeline, list(columns))
            )

        preprocessor = ColumnTransformer(
            transformers,
            remainder="drop",
            sparse_threshold=1.0,
        )
        return Pipeline(
            [
                ("preprocessor", preprocessor),
                (
                    "classifier",
                    LogisticRegression(max_iter=1000, random_state=get_random_seed(), C=get_regularization_C()),
                ),
            ]
        )

    def fit(
        self,
        features: pd.DataFrame,
        labels: pd.Series,
    ) -> "LogisticModel":
        if len(features) != len(labels):
            raise ValueError("Training features and labels must have equal lengths")
        if labels.empty:
            raise ValueError("Cannot fit logistic model on empty labels")
        if labels.isna().any() or not labels.isin([0, 1]).all():
            raise ValueError("Training labels must contain only non-null 0/1 values")

        missing = set(self.allowed_columns).difference(features.columns)
        if missing:
            raise ValueError(
                "Logistic model is missing columns: " + ", ".join(sorted(missing))
            )

        self._prequel_liked_by_anilist_id = {}
        if self._derived_relationship_features:
            for value, label in zip(features["anilist_id"], labels):
                identifiers = anilist_ids(value)
                if not identifiers:
                    continue
                identifier = identifiers[0]
                liked = int(label)
                existing = self._prequel_liked_by_anilist_id.get(identifier)
                if existing is not None and existing != liked:
                    raise ValueError(
                        f"Conflicting training labels for AniList ID {identifier}"
                    )
                self._prequel_liked_by_anilist_id[identifier] = liked

        training_features = self._prepare_features(features)
        classes = np.unique(labels)
        self._pipeline = None
        if len(classes) == 1:
            self._constant_score = float(classes[0])
            return self

        self._constant_score = None
        self._pipeline = self._make_pipeline()
        self._pipeline.fit(training_features, labels.to_numpy(dtype=int))
        return self

    def _prepare_features(self, features: pd.DataFrame) -> pd.DataFrame:
        if not self._derived_relationship_features:
            return features.loc[:, self.feature_columns]

        prepared = features.loc[
            :,
            [
                column
                for column in self.feature_columns
                if column not in self._derived_relationship_features
            ],
        ].copy()
        known_flags = []
        liked_rates = []
        for anilist_id, prequel_ids in zip(
            features["anilist_id"],
            features["prequel_anilist_ids"],
        ):
            own_ids = set(anilist_ids(anilist_id))
            known_labels = [
                self._prequel_liked_by_anilist_id[identifier]
                for identifier in anilist_ids(prequel_ids)
                if identifier in self._prequel_liked_by_anilist_id
                and identifier not in own_ids
            ]
            known_flags.append(int(bool(known_labels)))
            liked_rates.append(float(np.mean(known_labels)) if known_labels else 0.0)

        if "prequel_known" in self._derived_relationship_features:
            prepared["prequel_known"] = known_flags
        if "prequel_liked" in self._derived_relationship_features:
            prepared["prequel_liked"] = liked_rates
        return prepared.loc[:, self.feature_columns]

    def get_coefficients(self) -> pd.DataFrame:
        """Return fitted coefficients alongside transformed feature names."""
        if self._pipeline is None:
            raise RuntimeError("Coefficients are available only for a fitted logistic model")

        preprocessor = self._pipeline.named_steps["preprocessor"]
        classifier = self._pipeline.named_steps["classifier"]
        coefficients = pd.DataFrame(
            {
                "feature": preprocessor.get_feature_names_out(),
                "coefficient": classifier.coef_[0],
            }
        )
        coefficients["absolute_coefficient"] = coefficients["coefficient"].abs()
        return coefficients.sort_values(
            "absolute_coefficient",
            ascending=False,
            ignore_index=True,
        )

    def predict_scores(self, features: pd.DataFrame) -> np.ndarray:
        if self._pipeline is None and self._constant_score is None:
            raise RuntimeError("The logistic model must be fitted before prediction")
        missing = set(self.allowed_columns).difference(features.columns)
        if missing:
            raise ValueError(
                "Logistic model is missing columns: " + ", ".join(sorted(missing))
            )
        if self._constant_score is not None:
            return np.full(len(features), self._constant_score, dtype=float)

        if self._pipeline is None:
            raise RuntimeError("The logistic model has no fitted classifier")
        probabilities = self._pipeline.predict_proba(
            self._prepare_features(features)
        )
        classifier = self._pipeline.named_steps["classifier"]
        positive_class_index = int(np.flatnonzero(classifier.classes_ == 1)[0])
        return probabilities[:, positive_class_index]
