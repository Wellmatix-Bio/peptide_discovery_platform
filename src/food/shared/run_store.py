"""Where a food run keeps its entities (food/shared/entities.py), and how a candidate's stage results go there and come back.

One file per kind in the run folder. A saved candidate keeps its lineage and the stage blocks no entity holds; its model predictions, evidence match and ranking
result are saved once, as entities, and put back on load. A run saved before the entities existed still carries those blocks inside each candidate and is left as it is.
Needs no pipeline code, so the API can use it.
"""

from __future__ import annotations

import json
from typing import Any

from common import storage
from food.shared.entities import EvidenceMatch, FoodRun, ModelPrediction, Protease, ProteinFamily, RankingResult

RUN_FILE = "run.json"
PROTEASES_FILE = "proteases.json"
PROTEIN_FAMILIES_FILE = "protein_clusters.json"  # the name the API and the dashboard already read
MODEL_PREDICTIONS_FILE = "model_predictions.jsonl"
EVIDENCE_MATCHES_FILE = "evidence_matches.jsonl"
RANKING_RESULTS_FILE = "ranking_results.jsonl"

_EVIDENCE_PREFIXES = ("evidence", "template_evidence", "nearest_")


def _is_evidence(key: str) -> bool:
    return key.startswith(_EVIDENCE_PREFIXES)


def _read_jsonl(run_dir: str, name: str) -> list[dict]:
    path = storage.join(run_dir, name)
    return [json.loads(line) for line in storage.read_text(path).splitlines() if line.strip()] if storage.exists(path) else []


def _write_jsonl(run_dir: str, name: str, records: list[dict]) -> None:
    storage.write_text(storage.join(run_dir, name), "".join(json.dumps(r) + "\n" for r in records))


def _dump(entity) -> dict:
    return entity.model_dump(mode="json", exclude_unset=True)  # a key a stage did not produce stays absent


def _upsert(run_dir: str, name: str, records: list[dict], key: tuple[str, ...]) -> None:
    """The file's records with `records` added, a record replacing the one with the same key."""
    merged = {tuple(r[k] for k in key): r for r in _read_jsonl(run_dir, name)}
    merged.update({tuple(r[k] for k in key): r for r in records})
    _write_jsonl(run_dir, name, list(merged.values()))


def entities_of(peptide_id: str, predictions: dict) -> tuple[list[ModelPrediction], EvidenceMatch | None, RankingResult | None]:
    """The model predictions, evidence match and ranking result a candidate's stage blocks hold."""
    models = [ModelPrediction(peptide_id=peptide_id, model=name, **result) for name, result in (predictions.get("models") or {}).items()]
    evidence = {k: v for k, v in (predictions.get("screening") or {}).items() if _is_evidence(k)}
    ranking = {k: v for k, v in (predictions.get("ranking") or {}).items() if k != "peptide_id"}
    return models, EvidenceMatch(peptide_id=peptide_id, **evidence) if evidence else None, RankingResult(peptide_id=peptide_id, **ranking) if ranking else None


def stripped(predictions: dict) -> dict:
    """The stage blocks without what the entities hold."""
    out = {k: v for k, v in predictions.items() if k not in ("models", "ranking")}
    if "screening" in out:
        out["screening"] = {k: v for k, v in out["screening"].items() if not _is_evidence(k)}
    return out


def save_candidate_entities(run_dir: str, candidates) -> None:
    """Saves the entities of candidates (anything with `id` and `predictions`), adding to those of earlier stages."""
    models, evidence, ranking = [], [], []
    for c in candidates:
        m, e, r = entities_of(c.id, c.predictions)
        models += [_dump(x) for x in m]
        evidence += [_dump(e)] if e else []
        ranking += [_dump(r)] if r else []
    if models:
        _upsert(run_dir, MODEL_PREDICTIONS_FILE, models, ("peptide_id", "model"))
    if evidence:
        _upsert(run_dir, EVIDENCE_MATCHES_FILE, evidence, ("peptide_id",))
    if ranking:
        _upsert(run_dir, RANKING_RESULTS_FILE, ranking, ("peptide_id",))


def restore_entities(run_dir: str, predictions_by_id: dict[str, dict]) -> None:
    """Puts the saved entities back into the stage blocks of the given candidates, in place; a block a candidate already carries is kept."""
    for r in _read_jsonl(run_dir, MODEL_PREDICTIONS_FILE):
        if r["peptide_id"] in predictions_by_id:
            predictions_by_id[r["peptide_id"]].setdefault("models", {}).setdefault(r["model"], {k: v for k, v in r.items() if k not in ("peptide_id", "model")})
    for r in _read_jsonl(run_dir, EVIDENCE_MATCHES_FILE):
        if r["peptide_id"] in predictions_by_id:
            screening = predictions_by_id[r["peptide_id"]].setdefault("screening", {})
            for k, v in r.items():
                if k != "peptide_id":
                    screening.setdefault(k, v)
    for r in _read_jsonl(run_dir, RANKING_RESULTS_FILE):
        if r["peptide_id"] in predictions_by_id:
            predictions_by_id[r["peptide_id"]].setdefault("ranking", dict(r))


def restore_candidate_entities(candidates: list[dict], run_dir: str) -> list[dict]:
    """`restore_entities` for saved candidate dicts."""
    restore_entities(run_dir, {c["id"]: c.setdefault("predictions", {}) for c in candidates})
    return candidates


def write_run(run_dir: str, run: FoodRun) -> None:
    storage.write_text(storage.join(run_dir, RUN_FILE), run.model_dump_json())


def write_proteases(run_dir: str, rows: list[dict]) -> None:
    """`rows` as `food.b_digestion.proteases.list_proteases` gives them."""
    proteases = [Protease(name=r["protease"], default_pathway=r["default_pathway"], default_rule=r["default_rule"], settings_version=r["settings_version"], rules=r["rules"],
                          warning=r.get("warning", "")) for r in rows]
    storage.write_text(storage.join(run_dir, PROTEASES_FILE), json.dumps([p.model_dump(mode="json") for p in proteases]))


def write_protein_families(run_dir: str, families: list[ProteinFamily], notes: list[Any]) -> None:
    storage.write_text(storage.join(run_dir, PROTEIN_FAMILIES_FILE), json.dumps({
        "notes": notes, "clusters": {f.protein_id: {"cluster": f.cluster, "source": f.source, "protein_family": f.protein_family} for f in families}}))
