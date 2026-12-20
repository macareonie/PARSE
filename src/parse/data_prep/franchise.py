import pandas as pd


FRANCHISE_RELATION_TYPES = {
    "PREQUEL",
    "SEQUEL",
    "SIDE_STORY",
    "PARENT",
    "SPIN_OFF",
}


class _UnionFind:
    def __init__(self) -> None:
        self.parents: dict[tuple[str, int], tuple[str, int]] = {}

    def find(self, item: tuple[str, int]) -> tuple[str, int]:
        parent = self.parents.setdefault(item, item)
        if parent != item:
            self.parents[item] = self.find(parent)
        return self.parents[item]

    def union(self, left: tuple[str, int], right: tuple[str, int]) -> None:
        left_root = self.find(left)
        right_root = self.find(right)
        if left_root != right_root:
            self.parents[right_root] = left_root


def _identifier(value: object, namespace: str) -> tuple[str, int] | None:
    if value is None or pd.isna(value):
        return None
    return namespace, int(value)


def add_franchise_features(
    titles: pd.DataFrame,
    relations: pd.DataFrame,
) -> pd.DataFrame:
    """Add franchise and prequel-derived features to normalized title rows."""
    required_title_columns = {"mal_id", "anilist_id"}
    required_relation_columns = {
        "mal_id",
        "relation_type",
        "related_mal_id",
        "related_anilist_id",
    }
    missing_titles = required_title_columns.difference(titles.columns)
    if missing_titles:
        raise ValueError(
            "Title table is missing franchise identifiers: "
            + ", ".join(sorted(missing_titles))
        )
    missing_relations = required_relation_columns.difference(relations.columns)
    if missing_relations:
        raise ValueError(
            "Relations table is missing required columns: "
            + ", ".join(sorted(missing_relations))
        )

    mal_to_anilist = {
        int(row["mal_id"]): _identifier(row["anilist_id"], "anilist")
        for _, row in titles.iterrows()
    }
    graph = _UnionFind()
    prequel_ids_by_mal_id: dict[int, list[int]] = {}
    sequel_mal_ids: set[int] = set()

    for relation in relations.to_dict("records"):
        source_mal_id = relation.get("mal_id")
        if source_mal_id is None or pd.isna(source_mal_id):
            continue
        source_mal_id = int(source_mal_id)
        source_id = mal_to_anilist.get(source_mal_id) or _identifier(
            source_mal_id,
            "mal",
        )
        related_id = _identifier(relation.get("related_anilist_id"), "anilist")
        if related_id is None:
            related_id = _identifier(relation.get("related_mal_id"), "mal")

        relation_type = str(relation.get("relation_type", "")).upper()
        if relation_type == "PREQUEL":
            sequel_mal_ids.add(source_mal_id)
            prequel_anilist_id = (
                related_id[1] if related_id and related_id[0] == "anilist" else None
            )
            if prequel_anilist_id is None:
                related_mal_id = relation.get("related_mal_id")
                if related_mal_id is not None and not pd.isna(related_mal_id):
                    related_anilist = mal_to_anilist.get(int(related_mal_id))
                    if related_anilist is not None:
                        prequel_anilist_id = related_anilist[1]
            if prequel_anilist_id is not None:
                prequel_ids_by_mal_id.setdefault(source_mal_id, []).append(
                    prequel_anilist_id
                )

        if (
            relation_type in FRANCHISE_RELATION_TYPES
            and source_id is not None
            and related_id is not None
        ):
            graph.union(source_id, related_id)

    components: dict[tuple[str, int], list[tuple[int, tuple[str, int]]]] = {}
    for _, row in titles.iterrows():
        mal_id = int(row["mal_id"])
        title_id = mal_to_anilist.get(mal_id) or _identifier(mal_id, "mal")
        root = graph.find(title_id)
        components.setdefault(root, []).append((mal_id, title_id))

    franchise_ids = {}
    for members in components.values():
        anilist_ids = [
            title_id[1] for _, title_id in members if title_id[0] == "anilist"
        ]
        franchise_id = min(anilist_ids) if anilist_ids else min(
            mal_id for mal_id, _ in members
        )
        for mal_id, _ in members:
            franchise_ids[mal_id] = franchise_id

    prepared = titles.copy()
    prepared["franchise_id"] = prepared["mal_id"].map(franchise_ids).astype("Int64")
    prepared["is_sequel"] = prepared["mal_id"].isin(sequel_mal_ids)

    def prequel_ids_for(mal_id: object) -> list[int]:
        return list(dict.fromkeys(prequel_ids_by_mal_id.get(int(mal_id), [])))

    prepared["prequel_anilist_ids"] = prepared["mal_id"].map(prequel_ids_for)
    prepared["prequel_anilist_id"] = prepared["mal_id"].map(
        lambda mal_id: next(iter(prequel_ids_for(mal_id)), None)
    ).astype("Int64")
    return prepared
