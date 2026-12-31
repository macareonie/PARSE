# All models used in PARSE

This documents the various models used throughout PARSE and feature columns that make up their training/fit loops and the final model chosen as the prediction model. The target condition is whether m rating is 8 and above with the predicted score being used to rank titles rather than be reflective of my actual rating of it

## Baselines

These 5 models were the first to be implemented, meant as simple benchmarks for the final eventual model to be compared to. One variant introduced more complexity; the overlap model is designed to simulate a custom ruleset/algorithm with handpicked weights using a combined similarity score from a previous recommender side project. The rest were simple and focused on specific features in the data

- **Constant**: The simplest of all baselines predicting `1` for every title, indicating every title is liked; essentially a fixed output that serves to verify and measure how much a model improves by actually using input data

- **Genre**: This baseline focused only on the genre list associated with each title and averages the smoothed training liked rates for each title's genre

- **Prequel**: Uses derived prequel data from training rows and averages them falling back to the base rate if no prequel is found

- **Reception**: Simple ranking using current public values from Anilist. Two variants: one using `Average Score`, the other using `Popularity`

- **Overlap**: Compares a canddate with each liked training title and averages its three closest similarities. Current configured weights are genres 0.5, studios 0.2, type 0.1 and public average score 0.2. Genre and studio similiarity uses Jaccard; Matching types score 1.0 and others 0.8. Public score similarity is `max(0, 1 - abs(score difference))`. These are adapted from an old project and not learned weights

## Logistic Regression Model

Uses a rung model which is essentially iteratively adding more features on top of previous models. All rungs use the same logistic regression pipeline with preprocessing fitted on each training split

| Rung | Features added                                                                            |
| ---- | ----------------------------------------------------------------------------------------- |
| A    | Genres                                                                                    |
| B    | Source, AniList format, season, and main studio                                           |
| C    | Sequel flag; whether a prequel is known from training; mean liked label of known prequels |
| D    | Tags                                                                                      |
| P    | Prequel-derived features only                                                             |
| NP   | Genres, tags, and production metadata without prequel features                            |
| E    | Synopsis embedding features                                                               |

Genres and tags are encoded using a `MultiLabelEncoder` built on scikit-learn's `MultiLabelBinarizer`. Categorical production metadata features are one-hot encoded. Prequel features are derived from training IDs and are binary labels with the exception of `prequel_liked` which is numeric and passes through a `StandardScaler`. Synopsis tag is cleaned, embedded locally using `sentence-transformers/all-MiniLM-L6-v2` before being reduced to 20 PCA components and fitted within the training data.

Current working model is **rung C** with regularization constant `C` set to `0.1`. It gave the best balance of results and simplicity. Additional clarification that regularization constant `C` is a hyperparameter used for the logistic regression model and is separate from the `C` in **Rung C**

Note that the choice is a personal decision since given the limited dataset, small differences in evaluation metrics are regarded as noise, in turn leading to difficulty comparing different model/rungs. **Rung C** is valued highly because it gave top results while not requiring much complexity as compared to **Rung E** which relied on an entire local model for synopsis embeddings.
