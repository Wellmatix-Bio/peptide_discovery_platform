"""The protein facts that saved candidates leave out.

A parent origin names its protein by id; the protein's own facts (version, checksum, food source, allergen flag, chain ends) are saved once per run in `proteins.json`
and put back on load. A run saved before `proteins.json` existed still carries them inside each parent, and is left as it is. Needs no pipeline code, so the API can use it.
"""

from __future__ import annotations

import json

from common import storage

PROTEINS_FILE = "proteins.json"
#: ParentOrigin field -> the attribute of the run's protein record it copies.
PROTEIN_FACTS = {"protein_version": "version", "protein_checksum": "checksum", "food_source": "food_source", "allergen_source": "allergen_source",
                 "protein_n_terminus": "n_terminus", "protein_c_terminus": "c_terminus"}


def protein_facts(proteins) -> dict[str, dict]:
    """{protein id: the facts a parent origin would carry}; a chain end that is empty is None, as on the parent."""
    return {p.substrate_id: {field: (getattr(p, attr) or None) if attr.endswith("terminus") else getattr(p, attr) for field, attr in PROTEIN_FACTS.items()} for p in proteins}


def write_protein_facts(run_dir: str, proteins) -> None:
    storage.write_text(storage.join(run_dir, PROTEINS_FILE), json.dumps(protein_facts(proteins)))


def load_protein_facts(run_dir: str) -> dict[str, dict]:
    """The run's saved protein facts; empty for a run saved before they were kept separately."""
    path = storage.join(run_dir, PROTEINS_FILE)
    return json.loads(storage.read_text(path)) if storage.exists(path) else {}


def restore_parent_facts(candidates: list[dict], facts: dict[str, dict]) -> list[dict]:
    """Puts the protein facts back on the parents of saved candidate dicts; a parent that already carries a fact keeps it."""
    for candidate in candidates:
        for parent in candidate.get("parents") or []:
            for field, value in (facts.get(parent.get("protein_id")) or {}).items():
                parent.setdefault(field, value)
    return candidates


def parent_summary(parents: list[dict], clusters: dict[str, dict]) -> dict:
    """Counts for a peptide's parent list: origins, distinct proteins, the clusters of those proteins and the pathways and food sources; `clusters` is protein_clusters.json's `clusters` map."""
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
