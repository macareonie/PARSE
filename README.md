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

The interim metadata keeps full tags and relations. Processed title tags contain
only tag names, and the title table summarizes prequels with `Has Prequel` and
`Prequel MAL IDs`. The separate relation table retains anime-to-anime relations
(including side stories) and adds `Prequel Rated Score` where the related title
is one of your rated titles. Non-anime relations, such as manga adaptations,
are excluded from that table. Keeping side stories there allows future
franchise analysis without treating them as core features now.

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
