"""Read-side counterpart to `BoundaryWriter` for food candidates; the shared loader builds the base `Candidate` and would drop the food fields.

What a saved candidate leaves out is put back from the run's files: the protein facts from `proteins.jsonl` (food/shared/protein_facts.py), what can be worked out from the run's proteins and
digestion settings (food/shared/derived.py), and the model predictions and evidence match from the entity files (food/shared/run_store.py).
"""

from __future__ import annotations

import json

from common import storage
from common.io import BoundaryWriter
from food.shared.candidate import FoodPeptideCandidate
from food.shared.derived import restore_derived, without_derived
from food.shared.protein_facts import load_protein_facts, restore_parent_facts
from food.shared.run_store import read_ranked_peptides, restore_entities, save_candidate_entities, stripped, write_ranked_peptides


RANKING_STAGE = "s07_food_ranking_decision"
SNAPSHOT_FILES = {"s05_food_screening": "food_screening_stage"}  # the file a stage's snapshot is named after, until the stages lose their sNN names


class FoodBoundaryWriter(BoundaryWriter):
    """Saves each stage's candidates, with their model predictions and evidence match in the run's entity files instead of repeated inside every candidate, and without what can be worked out.
    The ranking stage's candidates are the run's final peptides: `peptides.jsonl` (with their ranking inline) and `peptide_origins.jsonl`; every other stage writes its snapshot under `candidates/`."""

    def write(
        self, stage_name: str, candidates: list[FoodPeptideCandidate], *, run_id: str
    ) -> None:
        save_candidate_entities(self.run_dir, candidates)
        rows = [
            without_derived(json.loads(c.model_copy(update={"predictions": stripped(c.predictions)}).model_dump_json()))
            for c in candidates
        ]
        if stage_name == RANKING_STAGE:
            write_ranked_peptides(self.run_dir, rows)
            return
        storage.ensure_dir(self.candidates_dir)
        storage.write_text(
            storage.join(self.candidates_dir, f"{SNAPSHOT_FILES.get(stage_name, stage_name)}.jsonl"),
            "".join(json.dumps(row) + "\n" for row in rows),
        )


def _run_dir(candidates_file: str) -> str:
    return (
        str(candidates_file).replace("\\", "/").rsplit("/", 2)[0]
    )  # <run>/candidates/<stage>.jsonl


def load_food_candidates_jsonl(path: str) -> list[FoodPeptideCandidate]:
    if not storage.exists(path):
        raise FileNotFoundError(f"Candidates JSONL not found: {path}")
    rows = [json.loads(line) for line in storage.read_text(path).splitlines() if line.strip()]
    return _restored(_run_dir(path), rows)


def load_ranked_candidates(run_dir: str) -> list[FoodPeptideCandidate]:
    """The run's final peptides as the ranking stage returned them: parent origins, what was worked out, entities and protein facts put back."""
    return _restored(run_dir, read_ranked_peptides(run_dir))


def _restored(run_dir: str, rows: list[dict]) -> list[FoodPeptideCandidate]:
    restore_derived(restore_parent_facts(rows, load_protein_facts(run_dir)), run_dir)
    candidates = [FoodPeptideCandidate.model_validate(row) for row in rows]
    restore_entities(run_dir, {c.id: c.predictions for c in candidates})
    return candidates
