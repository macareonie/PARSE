MINIMUM_TAG_RANK = 60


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
