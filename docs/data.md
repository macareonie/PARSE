# Data Preparation

The whole data preparation pipeline from source of rated titles to the final processed tables

## MAL Export

Manual downloading the file from the official MyAnimeList website and exporting as an `xml` file

## Data Parsing

Initial parsing involved filtering for titles with the `completed` status. Invalid statuses, scores and required fields trigger errors and are explicitly handled

## Augmenting Data

Additional metadata is queried from Anilist via GraphQL and cached so that future table rebuilds need not query the same data again. Tags marked as spoilers or with rank 60 and below are removed and remaining tags are kept if they appear more than 5 times elsewhere. This is to reduce the sheer number of labels that tags contribute with the one caveat being that a new season with entirely new tags may risk them being excluded from model featrues. Relationship and franchise columns are derived from existing columns such as `has_prequel` with relation data being saved separately. The processed tables contain a smaller snapshot of the title data containing selected fields and derived columns to be used in the model training
