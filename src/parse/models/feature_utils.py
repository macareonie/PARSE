from collections.abc import Iterable
import numbers

import numpy as np
import pandas as pd


def anilist_ids(value: object) -> tuple[int, ...]:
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
            identifier = int(item)
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError(f"Invalid AniList ID: {item!r}") from error
        if isinstance(item, numbers.Real) and item != identifier:
            raise ValueError(f"Invalid AniList ID: {item!r}")
        identifiers.append(identifier)
    return tuple(dict.fromkeys(identifiers))


def multi_label_values(
    value: object,
    *,
    missing_value: str | None = None,
    casefold: bool = False,
    feature_name: str = "Multi-label",
) -> tuple[str, ...]:
    if isinstance(value, str):
        values: Iterable[object] = (value,)
    elif isinstance(value, (list, tuple, set, np.ndarray)):
        values = value
    elif value is None or (pd.api.types.is_scalar(value) and pd.isna(value)):
        return (missing_value,) if missing_value is not None else ()
    else:
        raise ValueError(
            f"{feature_name} values must be strings or collections of strings"
        )

    normalized = []
    for item in values:
        if not isinstance(item, str):
            raise ValueError(f"{feature_name} values must be strings")
        item = item.strip()
        if casefold:
            item = item.casefold()
        if item:
            normalized.append(item)
    unique_values = tuple(dict.fromkeys(normalized))
    if unique_values:
        return unique_values
    return (missing_value,) if missing_value is not None else ()
