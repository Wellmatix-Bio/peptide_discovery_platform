"""parent_summary: the counts a results page needs instead of listing every parent."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from food.shared.protein_facts import parent_summary  # noqa: E402

CLUSTERS = {"P1": {"cluster": "family:Wheat: Glutenins", "source": "family"}, "P2": {"cluster": "family:Wheat: Glutenins", "source": "family"},
            "P3": {"cluster": "family:Wheat: Gliadins", "source": "family"}}


def parent(protein_id: str, pathway: str, food_source: str = "Wheat") -> dict:
    return {"protein_id": protein_id, "pathway": pathway, "food_source": food_source}


def test_origins_proteins_and_clusters_are_counted_apart():
    parents = [parent("P1", "pepsin_only"), parent("P1", "trypsin_only"), parent("P2", "pepsin_only"), parent("P3", "pepsin_only")]
    s = parent_summary(parents, CLUSTERS)
    assert (s["n_origins"], s["n_proteins"], s["n_clusters"], s["n_proteins_without_cluster"]) == (4, 3, 2, 0)
    assert s["clusters"] == [{"cluster": "family:Wheat: Glutenins", "source": "family", "n_proteins": 2}, {"cluster": "family:Wheat: Gliadins", "source": "family", "n_proteins": 1}]
    assert s["pathways"] == ["pepsin_only", "trypsin_only"] and s["food_sources"] == ["Wheat"]


def test_clusters_with_the_same_count_are_ordered_by_name():
    s = parent_summary([parent("P3", "a"), parent("P4", "a")], {**CLUSTERS, "P4": {"cluster": "family:Wheat: Albumins", "source": "family"}})
    assert [c["cluster"] for c in s["clusters"]] == ["family:Wheat: Albumins", "family:Wheat: Gliadins"]


def test_a_protein_missing_from_the_cluster_file_is_counted_apart_and_never_given_a_cluster():
    s = parent_summary([parent("P1", "a"), parent("PX", "a", food_source="")], CLUSTERS)
    assert (s["n_proteins"], s["n_clusters"], s["n_proteins_without_cluster"]) == (2, 1, 1) and s["food_sources"] == ["Wheat"]
    assert parent_summary([parent("P1", "a")], {}) == {"n_origins": 1, "n_proteins": 1, "n_clusters": 0, "clusters": [], "n_proteins_without_cluster": 1,
                                                       "pathways": ["a"], "food_sources": ["Wheat"]}


def test_no_parents_gives_zero_counts():
    assert parent_summary([], CLUSTERS)["n_origins"] == 0 and parent_summary([], CLUSTERS)["clusters"] == []
