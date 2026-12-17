from pathlib import Path
import xml.etree.ElementTree as ET

import pandas as pd


COLUMNS = ["MAL ID", "Title", "Type", "Episode Count", "Score", "Status"]
VALID_STATUSES = {"Watching", "Completed", "On-Hold", "Dropped", "Plan to Watch"}


def _required_text(entry: ET.Element, tag: str, entry_number: int) -> str:
    element = entry.find(tag)
    if element is None or element.text is None or not element.text.strip():
        raise ValueError(f"Entry {entry_number}: missing or empty <{tag}>")
    return element.text.strip()


def _integer_field(entry: ET.Element, tag: str, entry_number: int) -> int:
    value = _required_text(entry, tag, entry_number)
    try:
        return int(value)
    except ValueError as error:
        raise ValueError(
            f"Entry {entry_number}: <{tag}> must be an integer, got {value!r}"
        ) from error



def parse_mal_export(xml_path: str | Path) -> tuple[pd.DataFrame, list[int]]:
    """Parse an MAL XML export into completed ratings and plan-to-watch IDs."""
    root = ET.parse(xml_path).getroot()
    if root.tag != "myanimelist":
        raise ValueError(f"Expected <myanimelist> root, got <{root.tag}>")

    rated_titles = []
    plan_to_watch_ids = []

    for entry_number, entry in enumerate(root.findall("anime"), start=1):
        status = _required_text(entry, "my_status", entry_number)
        if status not in VALID_STATUSES:
            raise ValueError(
                f"Entry {entry_number}: unexpected status {status!r}"
            )

        score = _integer_field(entry, "my_score", entry_number)
        if not 0 <= score <= 10:
            raise ValueError(
                f"Entry {entry_number}: <my_score> must be between 0 and 10, "
                f"got {score}"
            )

        if status == "Plan to Watch":
            mal_id = _integer_field(entry, "series_animedb_id", entry_number)
            if mal_id <= 0:
                raise ValueError(
                    f"Entry {entry_number}: <series_animedb_id> must be positive, "
                    f"got {mal_id}"
                )
            plan_to_watch_ids.append(mal_id)
        elif status == "Completed" and score > 0:
            mal_id = _integer_field(entry, "series_animedb_id", entry_number)
            episode_count = _integer_field(entry, "series_episodes", entry_number)
            if mal_id <= 0:
                raise ValueError(
                    f"Entry {entry_number}: <series_animedb_id> must be positive, "
                    f"got {mal_id}"
                )
            if episode_count < 0:
                raise ValueError(
                    f"Entry {entry_number}: <series_episodes> cannot be negative, "
                    f"got {episode_count}"
                )
            rated_titles.append(
                {
                    "MAL ID": mal_id,
                    "Title": _required_text(entry, "series_title", entry_number),
                    "Type": _required_text(entry, "series_type", entry_number),
                    "Episode Count": episode_count,
                    "Score": score,
                    "Status": status,
                }
            )

    return pd.DataFrame(rated_titles, columns=COLUMNS), plan_to_watch_ids