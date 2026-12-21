"""Where a food run keeps its entities (food/shared/entities.py), and how a candidate's stage results go there and come back.

One file per kind in the run folder. A saved candidate keeps its lineage and the stage blocks no entity holds; its model predictions and ranking
result are saved once, as entities, and put back on load. A run saved before the entities existed still carries those blocks inside each candidate and is left as it is.
Needs no pipeline code, so the API can use it.
"""

from __future__ import annotations

import json

from common import storage
from food.shared.module_entities import (
    FoodRun,
    ModelPrediction,
    Protease,
    Protein,
    ProteinQCIssue,
)

RUN_FILE = "run.json"
PROTEASES_FILE = "proteases.json"
DIGESTION_SETTINGS_FILE = (
    "digestion_settings.json"  # the settings the run digested with
)
PROTEINS_FILE = "proteins.jsonl"
PROTEIN_QC_ISSUES_FILE = "protein_qc_issues.jsonl"
MODEL_PREDICTIONS_FILE = "model_predictions.jsonl"
PEPTIDES_FILE = "peptides.jsonl"  # the ranked peptides, without their parents
PEPTIDE_ORIGINS_FILE = (
    "peptide_origins.jsonl"  # one line per parent origin of a ranked peptide
)


def _read_jsonl(run_dir: str, name: str) -> list[dict]:
    path = storage.join(run_dir, name)
    return (
        [
            json.loads(line)
            for line in storage.read_text(path).splitlines()
            if line.strip()
        ]
        if storage.exists(path)
        else []
    )


def _write_jsonl(run_dir: str, name: str, records: list[dict]) -> None:
    storage.write_text(
        storage.join(run_dir, name), "".join(json.dumps(r) + "\n" for r in records)
    )


def _dump(entity) -> dict:
    return entity.model_dump(
        mode="json", exclude_unset=True
    )  # a key a stage did not produce stays absent


def _upsert(run_dir: str, name: str, records: list[dict], key: tuple[str, ...]) -> None:
    """The file's records with `records` added, a record replacing the one with the same key."""
    merged = {tuple(r[k] for k in key): r for r in _read_jsonl(run_dir, name)}
    merged.update({tuple(r[k] for k in key): r for r in records})
    _write_jsonl(run_dir, name, list(merged.values()))


def entities_of(peptide_id: str, predictions: dict) -> list[ModelPrediction]:
    """The model predictions a candidate's stage blocks hold."""
    return [
        ModelPrediction(peptide_id=peptide_id, model=name, **result)
        for name, result in (predictions.get("models") or {}).items()
    ]


def stripped(predictions: dict) -> dict:
    """The stage blocks without what the entities hold."""
    return {k: v for k, v in predictions.items() if k != "models"}


def save_candidate_entities(run_dir: str, candidates) -> None:
    """Saves the entities of candidates (anything with `id` and `predictions`), adding to those of earlier stages."""
    models = [_dump(x) for c in candidates for x in entities_of(c.id, c.predictions)]
    if models:
        _upsert(run_dir, MODEL_PREDICTIONS_FILE, models, ("peptide_id", "model"))


def restore_entities(run_dir: str, predictions_by_id: dict[str, dict]) -> None:
    """Puts the saved entities back into the stage blocks of the given candidates, in place; a block a candidate already carries is kept."""
    for r in _read_jsonl(run_dir, MODEL_PREDICTIONS_FILE):
        if r["peptide_id"] in predictions_by_id:
            predictions_by_id[r["peptide_id"]].setdefault("models", {}).setdefault(
                r["model"],
                {k: v for k, v in r.items() if k not in ("peptide_id", "model")},
            )


def write_ranked_peptides(run_dir: str, candidates: list[dict]) -> None:
    """The ranked peptides as candidate dicts: one line each in `peptides.jsonl`, without their parents, and one line per parent origin in `peptide_origins.jsonl`."""
    _write_jsonl(
        run_dir,
        PEPTIDES_FILE,
        [{k: v for k, v in c.items() if k != "parents"} for c in candidates],
    )
    _write_jsonl(
        run_dir,
        PEPTIDE_ORIGINS_FILE,
        [
            {"peptide_id": c["id"], **origin}
            for c in candidates
            for origin in c.get("parents") or []
        ],
    )


def read_ranked_peptides(run_dir: str) -> list[dict]:
    """The ranked peptides as candidate dicts, each with its parent origins put back in order; empty when the run has none."""
    origins: dict[str, list[dict]] = {}
    for row in _read_jsonl(run_dir, PEPTIDE_ORIGINS_FILE):
        origins.setdefault(row["peptide_id"], []).append(
            {k: v for k, v in row.items() if k != "peptide_id"}
        )
    return [
        {**c, "parents": origins.get(c["id"], [])}
        for c in _read_jsonl(run_dir, PEPTIDES_FILE)
    ]


def restore_candidate_entities(candidates: list[dict], run_dir: str) -> list[dict]:
    """`restore_entities` for saved candidate dicts."""
    restore_entities(
        run_dir, {c["id"]: c.setdefault("predictions", {}) for c in candidates}
    )
    return candidates


_ARCHIVED_RANKED = "candidates/s07_food_ranking_decision.jsonl"


def uses_legacy_candidates(run_dir: str) -> bool:
    """Select the archive reader only when this run has no current ranked store."""
    if storage.exists(storage.join(run_dir, PEPTIDES_FILE)):
        return False
    if storage.exists(storage.join(run_dir, _ARCHIVED_RANKED)):
        return True
    # A missing part of a current store must not be hidden by a generic final snapshot.
    if any(storage.exists(storage.join(run_dir, f)) for f in (PEPTIDE_ORIGINS_FILE, PROTEINS_FILE)):
        return False
    path = storage.join(run_dir, "candidates_final.json")
    if not storage.exists(path):
        return False
    rows = json.loads(storage.read_text(path))
    # Other pipelines use this filename too. An empty snapshot alone has no format identity.
    return isinstance(rows, list) and bool(rows) and all(
        isinstance(row, dict) and "origin_type" in row and "evidence_class" in row
        and "ranking" in (row.get("predictions") or {}) for row in rows
    )


def read_archived_candidates(run_dir: str) -> list[dict]:
    """Rejoin the archived ranking, observations and model rows in their saved order."""
    if storage.exists(storage.join(run_dir, _ARCHIVED_RANKED)):
        rows = _read_jsonl(run_dir, _ARCHIVED_RANKED)
    else:
        rows = json.loads(storage.read_text(storage.join(run_dir, "candidates_final.json")))
    by_id = {row["id"]: row.setdefault("predictions", {}) for row in rows}
    restore_entities(run_dir, by_id)
    for evidence in _read_jsonl(run_dir, "evidence_matches.jsonl"):
        if evidence["peptide_id"] in by_id:
            screening = by_id[evidence["peptide_id"]].setdefault("screening", {})
            for key, value in evidence.items():
                if key != "peptide_id":
                    screening.setdefault(key, value)
    for ranking in _read_jsonl(run_dir, "ranking_results.jsonl"):
        if ranking["peptide_id"] in by_id:
            by_id[ranking["peptide_id"]].setdefault("ranking", ranking)
    return rows


def write_run(run_dir: str, run: FoodRun) -> None:
    storage.write_text(storage.join(run_dir, RUN_FILE), run.model_dump_json())


def write_digestion_settings(run_dir: str, settings: dict) -> None:
    """`settings` as `food.b_digestion.purified_peptide.settings.Settings.to_dict` gives them: the pathways with their stages, enzymes and pH, and the missed-cleavage and length limits."""
    storage.write_text(
        storage.join(run_dir, DIGESTION_SETTINGS_FILE), json.dumps(settings)
    )


def read_digestion_settings(run_dir: str) -> dict | None:
    """The settings the run digested with; None for a run that did not save them."""
    path = storage.join(run_dir, DIGESTION_SETTINGS_FILE)
    return json.loads(storage.read_text(path)) if storage.exists(path) else None


def write_proteases(run_dir: str, rows: list[dict]) -> None:
    """`rows` as `food.b_digestion.purified_peptide.proteases.list_proteases` gives them."""
    proteases = [
        Protease(
            name=r["protease"],
            default_pathway=r["default_pathway"],
            default_rule=r["default_rule"],
            settings_version=r["settings_version"],
            rules=r["rules"],
            warning=r.get("warning", ""),
        )
        for r in rows
    ]
    storage.write_text(
        storage.join(run_dir, PROTEASES_FILE),
        json.dumps([p.model_dump(mode="json") for p in proteases]),
    )


def write_proteins(run_dir: str, proteins: list[Protein]) -> None:
    _write_jsonl(run_dir, PROTEINS_FILE, [p.model_dump(mode="json") for p in proteins])


def read_proteins(run_dir: str) -> list[Protein]:
    """The run's proteins in the order they entered it; empty when the run has none saved."""
    return [Protein(**r) for r in _read_jsonl(run_dir, PROTEINS_FILE)]


def write_protein_qc_issues(run_dir: str, issues: list[ProteinQCIssue]) -> None:
    _write_jsonl(
        run_dir, PROTEIN_QC_ISSUES_FILE, [i.model_dump(mode="json") for i in issues]
    )


def read_protein_qc_issues(run_dir: str) -> list[ProteinQCIssue]:
    return [ProteinQCIssue(**r) for r in _read_jsonl(run_dir, PROTEIN_QC_ISSUES_FILE)]
