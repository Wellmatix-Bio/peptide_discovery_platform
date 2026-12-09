"""The protein facts that saved candidates leave out.

A parent origin names its protein by id; the protein's own facts (version, checksum, food source, allergen flag, chain ends) are saved once per run in the run's `Protein` entities
(`proteins.jsonl`) and put back on load. A run saved without them still carries the facts inside each parent, and is left as it is. Needs no pipeline code, so the API can use it.
"""

from __future__ import annotations

from food.shared.run_store import read_proteins

#: ParentOrigin field -> the attribute of the run's Protein entity it copies.
PROTEIN_FACTS = {"protein_version": "sequence_version", "protein_checksum": "sequence_checksum", "food_source": "food_source", "allergen_source": "allergen_flag",
                 "protein_n_terminus": "n_terminus", "protein_c_terminus": "c_terminus"}


def load_protein_facts(run_dir: str) -> dict[str, dict]:
    """{protein id: the facts a parent origin carries}, from the run's saved proteins; empty when it has none."""
    return {p.protein_id: {field: getattr(p, attr) for field, attr in PROTEIN_FACTS.items()} for p in read_proteins(run_dir)}


def load_protein_clusters(run_dir: str) -> dict[str, dict]:
    """{protein id: {cluster, source, protein_family}} once the worker has clustered the run's proteins; a protein it has not reached is absent."""
    return {p.protein_id: {"cluster": p.cluster, "source": p.cluster_source, "protein_family": p.protein_family} for p in read_proteins(run_dir) if p.cluster}


def restore_parent_facts(candidates: list[dict], facts: dict[str, dict]) -> list[dict]:
    """Puts the protein facts back on the parents of saved candidate dicts; a parent that already carries a fact keeps it."""
    for candidate in candidates:
        for parent in candidate.get("parents") or []:
            for field, value in (facts.get(parent.get("protein_id")) or {}).items():
                parent.setdefault(field, value)
    return candidates


def parent_summary(parents: list[dict], clusters: dict[str, dict]) -> dict:
    """Counts for a peptide's parent list: origins, distinct proteins, the clusters of those proteins and the pathways and food sources; `clusters` is `load_protein_clusters`' map."""
    proteins = list(dict.fromkeys(p["protein_id"] for p in parents))
    counts: dict[tuple, int] = {}
    for protein in proteins:
        if protein in clusters:  # a protein missing from the map is counted apart, never given a cluster
            key = (clusters[protein]["cluster"], clusters[protein]["source"])
            counts[key] = counts.get(key, 0) + 1
    ordered = sorted(counts.items(), key=lambda item: (-item[1], str(item[0][0])))
    return {"n_origins": len(parents), "n_proteins": len(proteins), "n_clusters": len(counts),
            "clusters": [{"cluster": cluster, "source": source, "n_proteins": n} for (cluster, source), n in ordered],
            "n_proteins_without_cluster": sum(1 for protein in proteins if protein not in clusters),
            "pathways": sorted({p["pathway"] for p in parents if p.get("pathway")}), "food_sources": sorted({p["food_source"] for p in parents if p.get("food_source")})}
