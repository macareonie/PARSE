# Project decisions

Frozen on: 2026-12-07 (before any modelling or data inspection beyond the score counts)

Any later change goes in the change log at the bottom, with a date and a reason. Do not edit the decisions above it.

## 1. Question

Among anime series I am likely to consider watching, which upcoming ones will I rate 8 or higher, using only information available before the show airs?

## 2. Scope and its limits

- Training data: my own MyAnimeList ratings (Rated titles, scores 5 to 10). Plan-to-watch entries are excluded from training and kept as a list to rank later. There are no dropped titles.
- Every training title is one I chose to watch and finish. The model therefore learns "among shows I choose to watch, which stand out". It says little about shows unlike anything I would watch.
- Taste drift between release and rating time is a known limitation.
- Movies are included in training (format is a feature) but excluded from evaluation. Evaluation covers seasonal series.
- Out of scope for now: collaborative filtering on public data, the personal website, language-model explanations.

## 3. Label

- Primary: rated 8 or higher (100 of 379 titles, 26.4 percent).
- Secondary view: rated 7 or higher (86 percent, too skewed to be the primary label).
- Score distribution at freezing time: 10 -> 3, 9 -> 13, 8 -> 84, 7 -> 227, 6 -> 51, 5 -> 1.

## 4. Recommendation rule

The primary model outputs a probability that a show will be rated 8 or higher. For each season, rank the shows by that probability and recommend the top K (default K = 5, adjusted if a season has few shows). A fixed "predicted score of 8" rule is not used, because a score regression shrinks toward the mean (about 7) and would rarely reach 8.

## 5. Features

Two groups, always kept separate:

- Known before airing: genres, tags (only those appearing in enough titles), studio, source material, format, episode count, release date and season, synopsis, relations, and my own rating of the prequel (when one exists).
- Reception (leaks the future in a backtest): current public score, number of raters, member counts, popularity rank. Used only in a clearly labelled "recommend now" variant, never in the "judge a new show" evaluation.

## 6. Metrics (chosen before any results)

| Metric                                                                      | Role                                                       |
| --------------------------------------------------------------------------- | ---------------------------------------------------------- |
| Area under the ROC curve for "8 or higher"                                  | Headline                                                   |
| Precision in the top 5 per test block, compared with that block's base rate | Practical                                                  |
| Rank correlation with my actual scores (tie-aware)                          | Secondary                                                  |
| Average absolute error of predicted score                                   | Secondary, compared with the constant-7 guess (about 0.45) |

Accuracy is not reported as a headline, because "predict no for everything" scores 74 percent. Uncertainty is shown with bootstrap intervals.

## 7. Baselines

1. Constant guess (the training average, or the training base rate).
2. Genre average: the average of my scores for a show's genres.
3. Hand-weighted overlap rule: overlap (Jaccard) between a show's genres and tags and those of shows I rated highly.
4. Reception only: rank by current public score (labelled as using information from the future).

The learned model is a regularized logistic regression for the 8-or-higher label, with a ridge regression for score used mainly for error analysis.

## 8. Evaluation design

- Development: rolling origin. Train on everything released before year Y, test on year Y, move forward, repeat. Pool the out-of-sample predictions before computing metrics. All tuning happens here.
- Final holdout: the most recent full year or two, untouched until the end and scored once.
- Prospective test: Winter 2027 and Spring 2027 seasons. Predictions are written to a dated file before the first episodes air and never changed.
- Boundaries (first test year, holdout start) are chosen after looking at counts per release year, but before any model results.
- Sequels (shows with a prequel relation) are reported separately from new series. Any cross-validation groups titles from one franchise together.
- A test checks that no training title is released after a test title.

## 9. Habits

- One change per experiment, with a one-line prediction written first.
- Fixed random seeds stored in `configs/project.json`.
- Every result is appended to one results table.
- The final holdout is never examined while tuning.
- I must be able to explain every function, even when an assistant helped write it.

## Change log

| Date     | Change                                                            | Reason                                                                                                                       |
| -------- | ----------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------- |
| 17/12/26 | Added a few more rated titles                                     | Recently completed more anime                                                                                                |
| 17/12/26 | First test year set as 2016, development rounds from 2016 to 2023 | Earlier years leave about 120 titles, allows enough data for iterative training                                              |
| 17/12/26 | Final test/holdout set using 2024 to 2026                         | Too little titles from 20256 and 2026 (14 titles)                                                                            |
| 17/12/26 | Evaluation to cover TV format only                                | The winter season fetch covers only TV entries                                                                               |
| 17/12/26 | Add new 5th baseline of taking prequel label                      | 45% of titles are sequels                                                                                                    |
| 17/12/26 | Remove episode count from main feature set                        | Upcoming titles do not all have episode counts revealed prior to airing                                                      |
| 17/12/26 | Prequel scores used only from training set of each round          | Prevent leakage, especially since significant amount of titles have a direct prequel rating that could influence predictions |
| 17/12/26 | Tag rank filter set to 60 (0-100) for now                         | Chose a middling amount as the initial level. Can use as a hyperparameter in future training                                 |
| 17/12/26 | Tag frequency filter set to 5 for now                             | Chose a middling amount as the initial level. Can use as a hyperparameter in future training                                 |
| 19/12/26 | Reduce metrics to 3: Precision@5, Lift and ROC AUC                | Simplify things to keep scope manageable                                                                                     |
