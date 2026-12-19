import re

import pandas as pd

from ..project_config import get_reception_columns, get_reception_prefix


def standardize_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Normalize DataFrame labels to snake_case."""
    normalized = frame.rename(
        columns={
            column: re.sub(r"[^a-z0-9]+", "_", str(column).lower()).strip("_")
            for column in frame.columns
        }
    )
    if normalized.columns.has_duplicates:
        raise ValueError("Column standardization produced duplicate column names")
    return normalized


def rename_reception_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Add the configured reception prefix to configured reception fields."""
    prefix = get_reception_prefix()
    reception_columns = get_reception_columns()
    renames = {
        column: f"{prefix}{column}"
        for column in reception_columns
        if column in frame.columns and not column.startswith(prefix)
    }
    renamed = frame.rename(columns=renames)
    if renamed.columns.has_duplicates:
        raise ValueError("Reception column renaming produced duplicate column names")
    return renamed
