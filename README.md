# PARSE

Personal Anime Recommender System Experiment

## Motivation

Embarked on learning recommender systems some time back but did not achieve much other than an algortihm rule based system utilizing Jaccard similarity which had middling performance

Recently had some personal refresher on AI/ML concepts and during some project ideation, I decided to reopen the project and start again, committing to leveraging ML models given that the small quantity of personal rated data should pose no issue with regards to local training (Original reason for stopping with algorithm rule based previously amongst other reasons)

## Caveats

Personal rated data is inherently skewed in the sense that they only include titles I chose to watch AND complete in entirety; Personal preference inferred and in turn the suggested reccomendations will be based of such titles and may not fully capture my true taste as the model can only compare against items I "like" and not against items I "dislike"

Majority of titles were rated in post, some even a few years after completing them and may not capture my enjoyment AT the time as accurately. Taste drift is most definitely as inssue to consider. With the exclusion of exact start and end date of each title's completion, the release date of each is used across all titles during training via rolling origin

## Data processing

### Parsing a MyAnimeList export

Begins with a manually downloaded xml file containing personal rated data from my own account. Simply navigate to your own anime list and export it as an xml file (requires unzipping after download)

`parse_mal_export` returns a pandas DataFrame of rated completed titles and a
separate list of MAL IDs for titles marked Plan to Watch:

```python
from parse.data_prep.parse_mal_export import parse_mal_export

ratings, plan_to_watch_ids = parse_mal_export("data/raw/raw_data.xml")
```

Other recognized statuses are ignored. Unexpected statuses or scores outside
the MAL 0-10 range raise a `ValueError`.

This separates the titles, isolating all valid rated titles for further processing and the plan-to-watch titles for other uses (if applicable)

### Enhancing rated titles data

Run the AniList enrichment pipeline after parsing. The full run caches each raw
AniList response so it can be reused without repeating requests:

```powershell
uv run python -m parse.data_prep.enrich_titles
```

To try the first five rated titles before processing the full list:

```powershell
uv run python -m parse.data_prep.enrich_titles --limit 5
```

Sample outputs use `_sample` filenames and do not replace the full processed
dataset. Use `--xml PATH` to select a different MAL export.

The pipeline writes the source ratings and normalized AniList metadata to
`data/interim/`, full API response caches to `data/raw/anilist/`, and the merged
title and anime-relation tables to `data/processed/rated_titles.parquet` and
`data/processed/title_relations.parquet`. With `--limit`, both processed tables
use `_sample` filenames. Failed requests and missing matches are recorded in
`data/interim/anilist_failures.jsonl`; failed requests are retried on a later
run, while successful responses (including no-match responses) are loaded from
cache.

The interim metadata keeps full tags and relations. Processed tables use
snake_case column names. Processed title tags contain only eligible tag names;
prequel status is represented once by `is_sequel`, with `prequel_anilist_id`
identifying a prequel when available. The separate relation table retains
anime-to-anime relations (including side stories) and adds
`prequel_rated_score` where the related title is one of your rated titles.
Non-anime relations, such as manga adaptations, are excluded from that table.

Refresh the processed title table from the saved interim metadata and relation
table with:

```powershell
uv run python -m parse.data_prep.franchise
```

This adds `release_year`, `eval_eligible` (TV with a known release year),
`franchise_id`, `is_sequel`, and `prequel_anilist_id`. Holdout titles from
2024–2026 are removed from the development table, and their MAL IDs are frozen
once in `data/processed/frozen_holdout_ids.csv`; do not open or use that file
until final testing. Processed `tags` exclude spoilers, require AniList rank
60 or higher, and are retained only when found in at least five rated titles
across all formats. Raw and interim tag records remain unchanged.

Rolling-origin splits are generated in memory from the development table:
training includes all formats released before each test year, while test
includes only `eval_eligible` titles from that year. The year is derived from
`release_date`, not an existing `release_year` value. Default test years and
frozen holdout years are configured in `configs/project.json`; requesting a
holdout year as a test year raises an error.

```python
import pandas as pd

from parse.evaluation.rolling_origin import rolling_origin_splits

titles = pd.read_parquet("data/processed/rated_titles.parquet")
for year, train, test in rolling_origin_splits(titles):
    print(year, len(train), len(test))
```

Input MAL IDs must be unique. Each split also checks that its latest training
release date precedes the earliest test release date.

### Constant baseline

Run the constant baseline across the configured rolling-origin years:

```powershell
uv run python -m parse.evaluation.runner
```

For each split, the model predicts the training-set liked-title rate for every
test title. ROC AUC is therefore `0.5` whenever that year's test set contains
both liked and not-liked titles. AUC is undefined when a test year contains
only one class and is reported as missing with an explicit status. Precision@5
uses uniform random tie-breaking in expectation: tied titles receive equal
selection probability, independent of their IDs. The pooled AUC weights each
year by its within-year positive-negative pair count, and pooled Precision@5
divides total expected hits by total picks. Base rate and lift are reported
yearly and pooled.

The evaluator saves per-title predictions, including actual labels and
top-k selection probabilities, to
`results/constant_baseline_predictions.csv`. Yearly and pooled metrics are
written to the shared `results/constant_baseline.csv` with a `model_name`
column; rerunning a model refreshes its rows while preserving other baselines.
Models declare their allowed input columns, and the shared evaluator passes
only those columns to fit and predict. Target `score` is always forbidden;
reception fields such as `average_score` and `popularity` require the model to
explicitly set `allow_reception_features = True`.

| Field                      | Why is this added                                                 | Known before airing    |
| -------------------------- | ----------------------------------------------------------------- | ---------------------- |
| Genres                     | Overarching themes of each anime title                            | Yes                    |
| Tags                       | Specific labels for each anime title                              | Yes but not all        |
| Studio                     | Production studio affects animation/overall quality               | Yes                    |
| Format, Episode Count      | Story pacing and One-off shows have relevance to a rating         | Yes                    |
| Release date and season    | Nostalgia, Quality, Art style, Competition all are big factors    | Yes                    |
| Synopsis                   | Brief (or not) summary and description of the title               | Usually but not always |
| Relations (prequel/sequel) | Similar titles be it continuations or flashbacks can skew ratings | Yes                    |
| Public score, popularity   | Wider average fan opinion vs contrarian                           | No                     |
| Source material            | Adaptation medium may affect structure and pacing                 | Usually                |

AniList score and popularity are current snapshots, not historical values, so
they can leak future audience reception into a time-based evaluation. Consider
excluding them from model features (or explicitly treating them as
non-time-aware baselines). Metadata such as tags, synopsis, studios, and
relations can also be edited over time; the cached responses preserve the
snapshot used for each run. AniList tags include spoiler flags, which are kept
so they can be filtered for a specific modeling task.

The MAL export already provides type and episode count. The AniList format and
episode count are retained separately for comparison, but use the MAL values as
the primary source unless a discrepancy is intentional. Studio is a possible
signal, not a direct measure of quality; it can be confounded by source
material, staff, budget, and production committee.

### Fetching a seasonal show list

Fetch the upcoming Winter 2027 TV anime and calculate which live-evaluation
features are available:

```powershell
uv run python -m parse.data_prep.fetch_season
```

The command saves paginated raw AniList responses to
`data/raw/anilist/season_winter_2027.json`, per-show availability flags to
`data/processed/winter_2027_feature_coverage.csv`, and feature fill rates to
`data/processed/winter_2027_feature_coverage_summary.csv`. Override the season
with `--year 2027 --season SPRING`. Only AniList's TV format is included,
matching the seasonal-series evaluation scope.

### Dataset analysis

Generate the Markdown report after building the processed titles table and
fetching the season list:

```powershell
uv run python -m parse.data_prep.data_report
```

The report is saved to `results/data_analysis.md` and includes format, year,
and season counts; score and liked-title distributions by release year;
TV-only and liked-title counts by year; filtered tags per TV title by release
year alongside Winter 2027; prequel-rating coverage; missing fields; AniList
match failures and their logged reasons; and the Winter 2027 per-feature
coverage tables. Tag counts exclude general/media spoilers and tags ranked
below 60. The report uses the project's defined `liked = 1` threshold of score
8 or higher.
