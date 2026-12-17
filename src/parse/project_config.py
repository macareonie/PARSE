import json
from functools import lru_cache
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
