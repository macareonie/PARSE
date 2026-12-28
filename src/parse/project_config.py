import json
from functools import lru_cache
import math
from pathlib import Path


_PROJECT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "project.json"


@lru_cache(maxsize=1)
def _load_project_config() -> dict:
    try:
        config = json.loads(_PROJECT_CONFIG_PATH.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"Invalid JSON in {_PROJECT_CONFIG_PATH}") from error
    if not isinstance(config, dict):
        raise ValueError(f"Expected a JSON object in {_PROJECT_CONFIG_PATH}")
    return config


def _configured_years(section: dict, key: str) -> tuple[int, ...]:
    years = section.get(key)
    if (
        not isinstance(years, list)
        or not years
        or any(type(year) is not int for year in years)
        or len(set(years)) != len(years)
    ):
        raise ValueError(
            f"configs/project.json evaluation.rolling_origin.{key} "
            "must be a non-empty list of unique integer years"
        )
    return tuple(years)

def get_random_seed() -> int:
    return get_positive_integer_setting("random_seed")

def get_regularization_C() -> float:
    return get_positive_float_setting("regularization_C")

def get_onehot_encoder_min_freq() -> int:
    return get_positive_integer_setting("onehot_encoder_min_freq")

def get_multilabel_encoder_min_freq() -> int:
    return get_positive_integer_setting("multilabel_encoder_min_freq")


def get_evaluation_years() -> tuple[tuple[int, ...], tuple[int, ...]]:
    config = _load_project_config()
    evaluation = config.get("evaluation")
    rolling_origin = (
        evaluation.get("rolling_origin")
        if isinstance(evaluation, dict)
        else None
    )
    if not isinstance(rolling_origin, dict):
        raise ValueError(
            "configs/project.json must define evaluation.rolling_origin"
        )

    test_years = _configured_years(rolling_origin, "test_years")
    holdout_years = _configured_years(rolling_origin, "holdout_years")
    if set(test_years).intersection(holdout_years):
        raise ValueError(
            "Rolling-origin test years must not overlap configured holdout years"
        )
    return test_years, holdout_years


def get_positive_integer_setting(key: str) -> int:
    value = _load_project_config().get(key)
    if type(value) is not int or value < 1:
        raise ValueError(f"configs/project.json {key} must be a positive integer")
    return value

def get_positive_float_setting(key: str) -> float:
    value = _load_project_config().get(key)
    if type(value) not in {int, float} or not math.isfinite(value) or value <= 0:
        raise ValueError(f"configs/project.json {key} must be a positive number")
    return float(value)


def get_overlap_model_weights() -> dict[str, float]:
    weights = _load_project_config().get("overlap_model_weights")
    if (
        not isinstance(weights, dict)
        or not weights
        or any(
            not isinstance(name, str)
            or not name
            or type(weight) not in {int, float}
            or not math.isfinite(weight)
            or weight < 0
            for name, weight in weights.items()
        )
        or not any(weight > 0 for weight in weights.values())
    ):
        raise ValueError(
            "configs/project.json overlap_model_weights must be a non-empty "
            "object of non-negative numeric weights with a positive total"
        )
    return {name: float(weight) for name, weight in weights.items()}


def get_overlap_top_n() -> int:
    return get_positive_integer_setting("overlap_top_n")

def get_reception_prefix() -> str:
    prefix = _load_project_config().get("reception_prefix")
    if type(prefix) is not str or not prefix:
        raise ValueError("configs/project.json reception_prefix must be a non-empty string")
    return prefix

def get_reception_columns() -> tuple[str, ...]:
    columns = _load_project_config().get("reception_columns")
    if (
        not isinstance(columns, list)
        or not columns
        or any(type(column) is not str or not column for column in columns)
        or len(set(columns)) != len(columns)
    ):
        raise ValueError(
            "configs/project.json reception_columns must be a non-empty list of unique non-empty strings"
        )
    return tuple(columns)

def get_forbidden_columns() -> tuple[str, ...]:
    columns = _load_project_config().get("forbidden_columns")
    if (
        not isinstance(columns, list)
        or not columns
        or any(type(column) is not str or not column for column in columns)
        or len(set(columns)) != len(columns)
    ):
        raise ValueError(
            "configs/project.json forbidden_columns must be a non-empty list of unique non-empty strings"
        )
    return tuple(columns)
