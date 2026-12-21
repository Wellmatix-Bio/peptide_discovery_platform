"""Entry point of a food run: reads its config, loads the submitted proteins, runs the food stages with `FoodPipelineRunner`.

Keeps the run-directory contract of the other workers: `results.json` carries the worker's own status, and a finished run is never overwritten.
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import time
from dataclasses import replace

from google.api_core.exceptions import NotFound
from pydantic import ValidationError

from backend.worker.worker import CompletedRunExists, completed_run_reason
from common import storage
from food.pipeline.run_config import FoodRunConfig
from food.b_digestion.purified_peptide.proteases import list_proteases
from food.b_digestion.purified_peptide.settings import DEFAULT_SETTINGS
from food.shared.io import RANKING_STAGE
from food.shared.module_entities import FoodRun
from food.shared.run_store import read_protein_qc_issues, read_proteins, write_digestion_settings, write_protein_qc_issues, write_proteases, write_proteins, write_run

log = logging.getLogger("worker_food")


def load_job_config(path: str, wait_seconds: float = 0) -> FoodRunConfig:
    """Read the JSON run config, waiting up to `wait_seconds` for the API to publish it."""
    deadline = time.monotonic() + wait_seconds
    while True:
        try:
            return FoodRunConfig.model_validate_json(storage.read_text(path))
        except (FileNotFoundError, NotFound, ValidationError):  # a marker is not the config: the API replaces it once the job exists
            if time.monotonic() >= deadline:
                raise
            time.sleep(min(1.0, max(0, deadline - time.monotonic())))


def load_run_proteins(config: FoodRunConfig) -> list:
    """The run's proteins as the pipeline works on them, each with the cluster it was assigned; the clustered proteins are saved back to the run's `proteins.jsonl`.
    A run started from its config alone (the command line) has none saved yet: they come from its FASTA, with the run's food source and allergen status."""
    from food.a_proteins.families import assign_clusters
    from food.a_proteins.ingest import ingest_upload
    from food.a_proteins.library import library
    from food.a_proteins.protein import with_clusters, working

    run_dir = storage.join(config.artifacts_dir, "runs", config.run_id)
    entities = read_proteins(run_dir)
    if not entities:
        entities, issues = ingest_upload(storage.read_text(config.fasta_path), library(), food_source=config.food_source or None, allergen_source=config.allergen_source)
        write_protein_qc_issues(run_dir, issues)
    proteins, _ = assign_clusters([working(e) for e in entities])
    write_proteins(run_dir, with_clusters(entities, proteins))
    return proteins


def ranking_rules() -> dict:
    """The settings the ranking ran under, saved with the report so the reports can state them."""
    from food.c_discovery import settings

    return {"min_length": settings.MIN_LENGTH, "max_length": settings.MAX_LENGTH, "model_stage_pool": settings.MODEL_TOP, "model_stage_pool_by_origin": dict(settings.MODEL_POOL), "final_count": settings.FINAL_COUNT,
            "max_per_cluster": settings.MAX_PER_CLUSTER, "max_per_parent_family": settings.MAX_PER_PARENT_CLUSTER, "min_glp1_active": settings.MIN_GLP1_ACTIVE,
            "tie_break": list(settings.TIEBREAK), "shortlist_size": settings.SHORTLIST_SIZE}


def write_ranking_report(runner, run_dir: str) -> None:
    """What the ranking stage knows beyond the ranked candidates (gate, run facts), saved for the results route."""
    stage = next((s for s in runner.candidate_stages if s.name == RANKING_STAGE), None)
    if stage is not None:
        storage.write_text(storage.join(run_dir, "ranking_report.json"), json.dumps(
            {"gate": stage.gate, "facts": stage.facts, "digestion_warnings": getattr(stage, "digestion_warnings", []), "rules": ranking_rules()}, default=str))


def write_provenance_check(candidates, proteins, run_dir: str) -> list[dict]:
    """Checks every final candidate against the run's proteins and saves the outcome next to the results."""
    from food.shared.provenance import check_provenance

    issues = check_provenance(candidates, proteins)
    storage.write_text(storage.join(run_dir, "provenance_check.json"), json.dumps({"checked": len(candidates), "issues": issues}))
    return issues


def run_record(config: FoodRunConfig, status: str, *, n_final: int | None = None, error: str | None = None) -> FoodRun:
    return FoodRun(run_id=config.run_id, seed=config.seed, fasta_path=config.fasta_path, source_records_path=config.source_records_path, model_store=config.model_store,
                   food_source=config.food_source, allergen_source=config.allergen_source, workspace=config.workspace, status=status, n_final=n_final, error=error)


def run_job(config_path: str, wait_seconds: float = 0, overwrite: bool = False) -> list:
    config = load_job_config(config_path, wait_seconds)
    run_dir = storage.join(config.artifacts_dir, "runs", config.run_id)
    existing = completed_run_reason(run_dir)  # before the first write: the failure handler below writes to the same results.json
    if existing and not overwrite:
        raise CompletedRunExists(f"Refusing to run: {existing}. Use a different run_id, or pass --overwrite to replace it.")

    storage.ensure_dir(run_dir)
    write_run(run_dir, run_record(config, "running"))
    status_path = storage.join(run_dir, "results.json")
    storage.write_text(status_path, json.dumps({"run_id": config.run_id, "status": "running", "progress": 0.0, "stage": "initializing"}))
    try:
        import numpy as np
        import torch
        from food.pipeline.registry import require_configured_workspace
        from food.pipeline.runner import FoodPipelineRunner

        require_configured_workspace(config.workspace)
        hydrolysate = config.workspace == "hydrolysate"
        proteins = load_run_proteins(config)
        if not hydrolysate:
            write_proteases(run_dir, list_proteases())
            write_digestion_settings(run_dir, DEFAULT_SETTINGS.to_dict())
        if not proteins:
            raise ValueError("no usable protein records in the submitted FASTA: " + "; ".join(f"record {i.record}: {i.message}" for i in read_protein_qc_issues(run_dir)))
        random.seed(config.seed)
        np.random.seed(config.seed)
        torch.manual_seed(config.seed)
        runner = FoodPipelineRunner(config, status_path=status_path)
        runner.ctx = replace(runner.ctx, proteins=proteins, **({"conditions": config.conditions} if hydrolysate else {}))
        candidates = runner.run()
        issues = []
        if not hydrolysate:  # the ranking report and the lineage check are those of the purified peptides
            write_ranking_report(runner, run_dir)
            issues = write_provenance_check(candidates, proteins, run_dir)
        if issues:  # a peptide whose lineage cannot be reproduced must not reach a report
            raise RuntimeError(f"provenance check failed for {len({i['peptide_id'] for i in issues})} peptide(s); first: {issues[0]['check']}: {issues[0]['detail']}")
        storage.write_text(status_path, json.dumps({"run_id": config.run_id, "status": "success", "n_final": len(candidates), "progress": 1.0, "stage": "finished"}))
        write_run(run_dir, run_record(config, "success", n_final=len(candidates)))
        return candidates
    except Exception as exc:
        try:
            storage.write_text(status_path, json.dumps({"run_id": config.run_id, "status": "failed", "error": str(exc)}))
            write_run(run_dir, run_record(config, "failed", error=str(exc)))
        except Exception:  # keep the original error if reporting the failure also fails
            logging.exception("Could not persist job failure status")
        raise


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Self-contained local or gs:// JSON run config")
    parser.add_argument("--wait-for-config", type=int, default=0, help="Seconds to wait for the API to publish the config")
    parser.add_argument("--overwrite", action="store_true", help="Run even if the run directory already holds a finished run")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    run_job(args.config, args.wait_for_config, overwrite=args.overwrite)


if __name__ == "__main__":
    main()
