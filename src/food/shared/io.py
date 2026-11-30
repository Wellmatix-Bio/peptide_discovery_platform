"""Read-side counterpart to `BoundaryWriter` for food candidates; the shared loader builds the base `Candidate` and would drop the food fields.

What a saved candidate leaves out is put back from the run's files: the protein facts from `proteins.json` (food/shared/protein_facts.py), the model predictions, evidence match and ranking
result from the entity files (food/shared/run_store.py).
"""

from __future__ import annotations

from common import storage
from common.io import BoundaryWriter
from food.shared.candidate import FoodCandidate
from food.shared.protein_facts import load_protein_facts
from food.shared.run_store import restore_entities, save_candidate_entities, stripped


class FoodBoundaryWriter(BoundaryWriter):
    """Saves each stage's candidates, with their model predictions, evidence match and ranking result in the run's entity files instead of repeated inside every candidate."""

    def write(self, stage_name: str, candidates: list[FoodCandidate], *, run_id: str) -> None:
        save_candidate_entities(self.run_dir, candidates)
        storage.ensure_dir(self.candidates_dir)
        body = "".join(c.model_copy(update={"predictions": stripped(c.predictions)}).model_dump_json() + "\n" for c in candidates)
        storage.write_text(storage.join(self.candidates_dir, f"{stage_name}.jsonl"), body)


def _run_dir(candidates_file: str) -> str:
    return str(candidates_file).replace("\\", "/").rsplit("/", 2)[0]  # <run>/candidates/<stage>.jsonl


def load_food_candidates_jsonl(path: str) -> list[FoodCandidate]:
    if not storage.exists(path):
        raise FileNotFoundError(f"Candidates JSONL not found: {path}")
    candidates = [FoodCandidate.model_validate_json(line) for line in storage.read_text(path).splitlines() if line.strip()]
    run_dir = _run_dir(path)
    restore_entities(run_dir, {c.id: c.predictions for c in candidates})
    facts = load_protein_facts(run_dir)
    for candidate in candidates:
        for parent in candidate.parents:
            for field, value in (facts.get(parent.protein_id) or {}).items():
                setattr(parent, field, value)
    return candidates
