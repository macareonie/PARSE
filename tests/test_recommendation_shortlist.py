import pandas as pd

from parse.evaluation.recommendation_shortlist import export_top_five


def test_exports_five_highest_ranked_rows_with_only_title_and_release_date(tmp_path):
    input_path = tmp_path / "recommendations.parquet"
    pd.DataFrame(
        [
            {
                "rank": rank,
                "title": f"Title {rank}",
                "release_date": f"2027-01-{rank:02d}",
                "predicted_score": 1 / rank,
                "relations": [],
            }
            for rank in range(7, 0, -1)
        ]
    ).to_parquet(input_path, index=False)

    output_path = export_top_five(input_path)
    shortlist = pd.read_csv(output_path)

    assert output_path == tmp_path / "recommendations_top5.csv"
    assert shortlist.columns.tolist() == ["title", "release_date"]
    assert shortlist["title"].tolist() == [
        "Title 1",
        "Title 2",
        "Title 3",
        "Title 4",
        "Title 5",
    ]
