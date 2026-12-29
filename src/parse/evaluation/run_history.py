from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import pandas as pd


def new_run_id() -> str:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    return f"{timestamp}-{uuid4().hex[:8]}"


def append_results(
    results: pd.DataFrame,
    output_path: Path,
    run_sn: int = 0,
    run_id: str | None = None,
) -> str:
    """Append one run to the results history without replacing earlier runs."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    run_id = run_id or new_run_id()
    current = results.copy()
    current.insert(0, "run_id", run_id)
    current.insert(1, "run_sn", run_sn)
    if output_path.exists():
        history = pd.read_csv(output_path)
        combined = pd.concat([history, current], ignore_index=True, sort=False)
    else:
        combined = current

    temporary_path = output_path.with_name(
        f"{output_path.stem}.tmp{output_path.suffix}"
    )
    combined.to_csv(temporary_path, index=False)
    temporary_path.replace(output_path)
    return run_id
