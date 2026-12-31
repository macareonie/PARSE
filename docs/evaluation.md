# Evaluation

Covers the evaluation metrics used and the reason for their choosing, as well as the design of the rolling origin training, shuffled-label control and tie handling

## Evaluation Metrics

Started with the 3 main questions I had regarding the eventual prediction model which tie to each evaluation metric chosen

| Question                                                                          | Metric             |
| --------------------------------------------------------------------------------- | ------------------ |
| Of the top ranked recommendations by the model, how many are actually liked       | Precision at K = 5 |
| How much better is the model than choosing at random                              | Lift               |
| How much better is the model at differntiating between titles liked and not liked | AUC-ROC            |

## Train test split and holdout

Of the 380+ rated titles, the titles from 2024 to 2026 are set aside as the holdout/final test set to be kept isolated from all the training and modelling and to be used only once at the end. Titles before 2024 form the development set and used for model fitting and training

Since most titles are rated in post, with no exact watch dates, I opted to standardize by using release dates throughout, taking into account that limitations exist such as taste drift, ratings from memory etc.

During training, otherwise specified (in reception baselines), features containing public reception and prone to leakage are excluded. these columns include public score and popularity

## Rolling origin

The main idea here is to iteratively train and predict on a year by year basis. Train and fit on all eligible titles released before year Y, then predict and test on eligible titles on year Y, then move forward and repeat.

The first year chosen is 2016 as it is the first test year with sufficient training titles released before. Specifically 2021 has no liked titles hence all tests in that round yield undefined AUC and carries zero weight

Results contain the evaluation metrics and predictions for each round as well as a final row for pooled results. Pooled results contain the averaged base rate, lift and precision while AUC is average across years weighted by number of liked-VS-not-liked pairs in each year to account for year 2021. Raw scores are expected to fluctuate and not comparable across the years

Additionally, prediction results an be split by "known prequel" vs "no known prequel" to identify how models react to varying distribution of title types

Small differences in precision and AUC-ROC, below 0.15 and 0.08 repectively are treated as noise. Confidence intervals were considered for added reliability but the increasing complexity resulted in the idea being shelved to maintain a simple metric that couold progress the project faster

## Shuffle control

Simple evaluation mode that scrambles the training labels to ensure that the predictions done are a result of learning and not by coincidence; Models with nothing to learn should converge towards AUC value of 0.5, otherwise information is leaking. Pair with `--repeat`` argument to run multiple runs at different seeds more efficiently
