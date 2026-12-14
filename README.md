# PARSE

Personal Anime Recommender System Experiment

## Motivation

Embarked on learning recommender systems some time back but did not achieve much other than an algortihm rule based system utilizing Jaccard similarity which had middling performance

Recently had some personal refresher on AI/ML concepts and during some project ideation, I decided to reopen the project and start again, committing to leveraging ML models given that the small quantity of personal rated data should pose no issue with regards to local training (Original reason for stopping with algorithm rule based previously amongst other reasons)

## Caveats

Personal rated data is inherently skewed in the sense that they only include titles I chose to watch AND complete in entirety; Personal preference inferred and in turn the suggested reccomendations will be based of such titles and may not fully capture my true taste as the model can only compare against items I "like" and not against items I "dislike"

Majority of titles were rated in post, some even a few years after completing them and may not capture my enjoyment AT the time as accurately. Taste drift is most definitely as inssue to consider. With the exclusion of exact start and end date of each title's completion, the release date of each is used across all titles during training via rolling origin
