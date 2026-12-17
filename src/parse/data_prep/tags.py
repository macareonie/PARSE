from collections import Counter


MINIMUM_TAG_RANK = 60
MINIMUM_TAG_FREQUENCY = 5


def _as_list(value: object) -> list:
    if isinstance(value, (list, tuple)):
        return list(value)
    if hasattr(value, "tolist"):
        result = value.tolist()
        return result if isinstance(result, list) else []
    return []


def filtered_tag_names(tags: object) -> list[str]:
    """Keep non-spoiler tags at or above the project rank threshold."""
    names = []
    for tag in _as_list(tags):
        if not isinstance(tag, dict):
            continue
        rank = tag.get("rank")
        if (
            isinstance(rank, (int, float))
            and not isinstance(rank, bool)
            and rank >= MINIMUM_TAG_RANK
            and tag.get("isGeneralSpoiler") is False
            and tag.get("isMediaSpoiler") is False
            and isinstance(tag.get("name"), str)
        ):
            names.append(tag["name"])
    return names


def frequent_tag_names_by_id(metadata: list[dict]) -> dict[int, list[str]]:
    """Keep filtered tags present in enough distinct rated titles."""
    tags_by_id = {
        int(record["MAL ID"]): list(dict.fromkeys(filtered_tag_names(record["Tags"])))
        for record in metadata
    }
    frequencies = Counter(
        tag
        for tags in tags_by_id.values()
        for tag in set(tags)
    )
    common_tags = {
        tag
        for tag, count in frequencies.items()
        if count >= MINIMUM_TAG_FREQUENCY
    }
    return {
        mal_id: [tag for tag in tags if tag in common_tags]
        for mal_id, tags in tags_by_id.items()
    }
