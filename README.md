# PARSE

Personal Anime Recommender System Experiment - Currently uses a logistic regression model to rank new season's anime listings according to my existing ratings and preferences

## Motivation

Embarked on learning recommender systems some time back but did not achieve much other than an algorithm rule based system utilizing Jaccard similarity which had middling performance

Recently had some personal refresher on AI/ML concepts and during some project ideation, I decided to reopen the project and start again, committing to leveraging ML models given that the small quantity of personal rated data should pose no issue with regards to local training (Original reason for stopping with algorithm rule based previously amongst other reasons)

p.s. Big misconception on how much compute an ML model required prior. Probably should have looked more into it before closing the previous project so early. The current logistic regression model only involves a single layer and runs quickly locally with no issue

## Caveats

Personal rated data is inherently skewed in the sense that they only include titles I chose to watch AND complete in entirety; Personal preference inferred and in turn the suggested recomendations will be based of such titles and may not fully capture my true taste as the model can only compare against items I "like" and not against items I "dislike"

Majority of titles were rated in post, some even a few years after completing them and may not capture my enjoyment AT the time as accurately. Taste drift is most definitely an issue to consider.

## Possible extensions

- Rather than ranking based on probability of a title being liked (predicted score of 8 and above), predict the actual score of new titles
- Collaborative filtering using public user rating data or a hybrid with current content based one (Data quality, availability, how often it is updated + cold start problem)
- Use a language model as the predictor (Data contamination + Small context of LLM insufficient for all personal rating data)
- An agent with tools such as access to personal ratings and an anime database

## Project notes

- [Data preparation](docs/data.md) — source data, enrichment, and cleaning
  choices.
- [Evaluation](docs/evaluation.md) — time splits, metrics, and controls.
- [Models](docs/models.md) — baselines, feature rungs, and experiment notes.
- [Seasonal predictions](docs/seasons.md) — saved picks and eventual outcomes.

Archived notes are kept under [`docs/archive/`](docs/archive/).

## Current workflow

Raw MyAnimeList XML file is manually exported and downloaded from their official site under my own profile.

Additional metadata is queried from Anilist and stored under `data/interim/` to enrich raw MAL data using:

```powershell
uv run python -m parse.data_prep.enrich_titles
```

After parsing MAL input and data enrichment, the processed tables that exclude holdout rows to be used for training can be built using:

```powershell
uv run python -m parse.data_prep.prepare_tables
```

Final training that includes the holdout titles uses a separate table:

```powershell
uv run python -m parse.data_prep.prepare_tables --include-holdout
```

Run a rolling-origin evaluation, evaluate the holdout, or refresh a season's
ranked recommendations with prediction model based on logistic regression model with rung C:

```powershell
uv run python -m parse.evaluation.predict --mode backtest
uv run python -m parse.evaluation.predict --mode holdout
uv run python -m parse.evaluation.predict --mode season --season WINTER --year 2027
```

Generated tables and prediction files live under `data/` and `results/`; they are experiment
artifacts. To get a readable csv file with the top 5 recommendations for a season, run:

```powershell
uv run python -m parse.evaluation.predict --mode season --season WINTER --year 2027
uv run python -m parse.evaluation.recommendation_shortlist.py --input /path/to/parquetfile/of/full/ranking/
```
