# Seasonal predictions and outcomes

This is my prospective record: save the ranked picks first, then update the
status and actual personal rating after watching. A successful recommendation
means a title I chose to try and rated 8 or higher; the ranking is not a claim
that I will watch every title.

## Winter 2027

Rung C (`C=0.1`) ranked 61 unrated titles from the refreshed AniList TV-season
listing. The full recommendation file keeps the metadata and relations used to
make the ranking; a compact top-five CSV was also exported for review. Both
files are snapshots, so rerunning a later fetch should create a new record
rather than silently replace this list.

Saved artifacts: [full ranked list](../results/recommendations/winter_2027_logistic_c_20261230T095719.871626Z-8b32b513.parquet)
and [top-five CSV](../results/recommendations/winter_2027_logistic_c_20261230T095719.871626Z-8b32b513_top5.csv).

| Rank | Title | Status | My rating |
| ---: | --- | --- | --- |
| 1 | MARRIAGETOXIN Season 2 | Not yet rated | — |
| 2 | Historié | Not yet rated | — |
| 3 | Dengeki Daisy | Not yet rated | — |
| 4 | Bride of the Barrier Master | Not yet rated | — |
| 5 | BanG Dream! MyGO!!!!! // Ave Mujica | Not yet rated | — |

The list is a small real-world check, not a controlled evaluation: I may not
watch all five, and the model only learns from titles I previously completed.
