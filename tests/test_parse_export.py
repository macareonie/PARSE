import pandas as pd
import pytest

from parse.data_prep.parse_mal_export import parse_mal_export


def write_export(tmp_path, entries):
    xml_path = tmp_path / "export.xml"
    xml_path.write_text(
        f"<myanimelist>{''.join(entries)}</myanimelist>",
        encoding="utf-8",
    )
    return xml_path


def entry(status, score, mal_id="123", title="Example", episodes="12"):
    return f"""
    <anime>
        <series_animedb_id>{mal_id}</series_animedb_id>
        <series_title>{title}</series_title>
        <series_type>TV</series_type>
        <series_episodes>{episodes}</series_episodes>
        <my_score>{score}</my_score>
        <my_status>{status}</my_status>
    </anime>
    """


def test_parses_rated_titles_and_plan_to_watch_ids(tmp_path):
    xml_path = write_export(
        tmp_path,
        [
            entry("Completed", "8"),
            entry("Plan to Watch", "0", mal_id="456"),
            entry("Dropped", "0", mal_id="789"),
            entry("Watching", "7", mal_id="987"),
        ],
    )

    rated, plan_to_watch_ids = parse_mal_export(xml_path)

    assert rated.to_dict("records") == [
        {
            "MAL ID": 123,
            "Title": "Example",
            "Type": "TV",
            "Episode Count": 12,
            "Score": 8,
            "Status": "Completed",
        }
    ]
    assert plan_to_watch_ids == [456]
    assert all(pd.api.types.is_integer_dtype(rated[column]) for column in (
        "MAL ID", "Episode Count", "Score"
    ))


@pytest.mark.parametrize(
    ("status", "score", "message"),
    [
        ("Unknown", "8", "unexpected status"),
        ("Completed", "not-a-score", "<my_score> must be an integer"),
        ("Completed", "11", "between 0 and 10"),
    ],
)
def test_rejects_unexpected_status_or_score(tmp_path, status, score, message):
    xml_path = write_export(tmp_path, [entry(status, score)])

    with pytest.raises(ValueError, match=message):
        parse_mal_export(xml_path)
