"""What a hydrolysate run keeps, each fact in exactly one file:

  proteins.jsonl                      the sequence and facts of each protein
  config.json                         the hydrolysis conditions (their ids are worked out from them)
  hydrolysates.jsonl                  per final candidate: id, cheap-filter scores, endpoint reports, ranking position; nothing the other files hold
  hydrolysate_compositions.jsonl.gz   per final candidate: the DH after each stage, every bond's cleavage probability and the copies of every fragment

A candidate's id is `<protein id>@<condition id>`, so the row carries neither. The objectives are worked out from the endpoint reports when read.
"""

from __future__ import annotations

import gzip
import json

from common import storage
from food.shared.run_store import read_proteins

HYDROLYSATES_FILE = "hydrolysates.jsonl"
COMPOSITIONS_FILE = "hydrolysate_compositions.jsonl.gz"
CONFIG_FILE = "config.json"
ID_SEPARATOR = "@"


def write_results(run_dir: str, candidates: list) -> None:
    rows = []
    for c in candidates:
        ranking = {k: v for k, v in c.predictions["ranking"].items() if k != "objectives"}
        rows.append({"id": c.id, "cheap_filters": c.predictions["cheap_filters"], "endpoints": c.predictions["endpoints"], "ranking": ranking})
    storage.write_text(storage.join(run_dir, HYDROLYSATES_FILE), "".join(json.dumps(r) + "\n" for r in rows))
    compositions = "".join(
        json.dumps({"id": c.id, "stage_dh": c.hydrolysate.stage_dh, "bond_probabilities": [round(float(p), 8) for p in c.hydrolysate.bond_probabilities], "copies": c.hydrolysate.copies}) + "\n"
        for c in candidates
    )
    storage.write_bytes(storage.join(run_dir, COMPOSITIONS_FILE), gzip.compress(compositions.encode("utf-8")))


def is_hydrolysate_run(run_dir: str) -> bool:
    return storage.exists(storage.join(run_dir, HYDROLYSATES_FILE))


def read_conditions(run_dir: str) -> dict[str, dict]:
    """The conditions of the run by id."""
    from food.b_digestion.hydrolysate.condition import HydrolysisCondition

    config = json.loads(storage.read_text(storage.join(run_dir, CONFIG_FILE)))
    return {c.id: c.model_dump() for c in (HydrolysisCondition(**raw) for raw in config.get("conditions", []))}


def read_results(run_dir: str) -> list[dict]:
    """The final candidates in rank order, each joined with its protein and its condition."""
    from food.c_discovery.hydrolysate.ranking import OBJECTIVES, endpoint_objectives  # here: the scoring libraries are not needed to serve the other routes

    proteins = {p.protein_id: p for p in read_proteins(run_dir)}
    conditions = read_conditions(run_dir)
    out = []
    for line in storage.read_text(storage.join(run_dir, HYDROLYSATES_FILE)).splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        protein_id, condition_id = row["id"].rsplit(ID_SEPARATOR, 1)
        protein = proteins[protein_id]
        values = endpoint_objectives(row["endpoints"])
        out.append({
            **row,
            "ranking": {**row["ranking"], "objectives": dict(zip(OBJECTIVES, values))},
            "protein": {"protein_id": protein_id, "accession": protein.accession, "name": protein.name, "food_source": protein.food_source, "allergen_source": protein.allergen_flag, "length": len(protein.sequence)},
            "condition_id": condition_id,
            "condition": conditions[condition_id],
        })
    return sorted(out, key=lambda r: r["ranking"]["rank"])


def read_composition(run_dir: str, hydrolysate_id: str) -> dict | None:
    """The saved composition of one hydrolysate, or None when the run has no such candidate."""
    path = storage.join(run_dir, COMPOSITIONS_FILE)
    if not storage.exists(path):
        return None
    for line in gzip.decompress(storage.read_bytes(path)).decode("utf-8").splitlines():
        if line.startswith('{"id": ' + json.dumps(hydrolysate_id) + ","):
            return json.loads(line)
    return None


def top_fragments(composition: dict, limit: int) -> list[dict]:
    """The `limit` fragments with the most mass: sequence, copies per parent molecule and share of the hydrolysate's mass."""
    from food.b_digestion.hydrolysate.masses import molecular_weight

    mass = {s: n * molecular_weight(s) for s, n in composition["copies"].items()}
    total = sum(mass.values()) or 1.0
    best = sorted(mass, key=mass.get, reverse=True)[:limit]
    return [{"sequence": s, "length": len(s), "molecular_weight": molecular_weight(s), "copies": composition["copies"][s], "mass_fraction": mass[s] / total} for s in best]
