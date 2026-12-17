from collections.abc import Iterator, Sequence
from numbers import Integral, Real

import numpy as np
import pandas as pd

from ..project_config import get_evaluation_years


def _release_dates(release_dates: pd.Series) -> pd.Series:
    dates = release_dates.astype("string").str.strip()
    dates = dates.str.replace(r"^(\d{4})$", r"\1-01-01", regex=True)
    dates = dates.str.replace(r"^(\d{4}-\d{2})$", r"\1-01", regex=True)
    parsed = pd.to_datetime(dates, format="%Y-%m-%d", errors="coerce")
    invalid = dates.notna() & dates.ne("") & parsed.isna()
    if invalid.any():
        raise ValueError("Every non-empty release_date must be a valid ISO date")
    return parsed


def _holdout_flags(values: pd.Series) -> pd.Series:
    def as_bool(value: object) -> bool:
        if pd.isna(value):
            return False
        if isinstance(value, (bool, np.bool_)):
            return value
        if isinstance(value, Real) and value in (0, 1):
            return bool(value)
        if isinstance(value, str):
            normalized = value.strip().lower()
            if normalized in {"true", "1"}:
                return True
            if normalized in {"false", "0", ""}:
                return False
        raise ValueError(f"Invalid is_holdout value: {value!r}")

    return values.map(as_bool)


def rolling_origin_splits(
    titles: pd.DataFrame,
    test_years: Sequence[int] | None = None,
) -> Iterator[tuple[int, pd.DataFrame, pd.DataFrame]]:
    """Yield splits using release_date as the source for each title's year."""
    configured_test_years, holdout_years = get_evaluation_years()
    requested = tuple(configured_test_years if test_years is None else test_years)
    if any(
        isinstance(year, bool) or not isinstance(year, Integral)
        for year in requested
    ):
        raise ValueError("Rolling-origin test years must be integers")
    requested_years = tuple(int(year) for year in requested)
    if not requested_years:
        raise ValueError("At least one rolling-origin test year is required")
    if len(set(requested_years)) != len(requested_years):
        raise ValueError("Rolling-origin test years must be unique")
    blocked_years = set(requested_years).intersection(holdout_years)
    if blocked_years:
        raise ValueError(
            "Rolling-origin test years cannot include frozen holdout years: "
            + ", ".join(map(str, sorted(blocked_years)))
        )

    required = {"mal_id", "release_date", "eval_eligible"}
    missing = required.difference(titles.columns)
    if missing:
        raise ValueError(
            "Rolling-origin input is missing required columns: "
            + ", ".join(sorted(missing))
        )
    if titles["mal_id"].isna().any():
        raise ValueError("Rolling-origin title IDs must not be missing")
    if not titles["mal_id"].is_unique:
        raise ValueError("Rolling-origin title IDs must be unique")

    development = titles.copy()
    if "is_holdout" in development:
        holdout_flags = _holdout_flags(development["is_holdout"])
        development = development.loc[~holdout_flags].copy()

    release_dates = _release_dates(development["release_date"])
    development["release_year"] = release_dates.dt.year.astype("Int64")
    for year in requested_years:
        train_mask = development["release_year"].lt(year)
        test_mask = development["release_year"].eq(year) & development[
            "eval_eligible"
        ].fillna(False)
        train = development.loc[train_mask].copy()
        test = development.loc[test_mask].copy()

        if not train.empty and not test.empty:
            train_dates = release_dates.loc[train.index]
            test_dates = release_dates.loc[test.index]
            if train_dates.isna().any() or test_dates.isna().any():
                raise ValueError(
                    f"Rolling-origin split for {year} contains an invalid release_date"
                )
            latest_train = train_dates.max()
            earliest_test = test_dates.min()
            if latest_train >= earliest_test:
                raise ValueError(
                    f"Rolling-origin boundary for {year} is invalid: latest "
                    "training release date must be earlier than earliest test date"
                )

        yield year, train, test
