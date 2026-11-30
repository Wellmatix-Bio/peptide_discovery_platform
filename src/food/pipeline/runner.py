"""Runs the food pipeline's stages with the platform's runner."""

from __future__ import annotations

from dataclasses import fields, replace

from common import storage
from pipeline.base import RunContext
from food.pipeline.context import FoodRunContext
from food.shared.io import FoodBoundaryWriter, load_food_candidates_jsonl
from food.shared.protein_facts import write_protein_facts
from food.pipeline.registry import build_food_stages
from runner import PipelineRunner
from schemas.candidate import Candidate
from schemas.run_config import RunConfig


class FoodPipelineRunner(PipelineRunner):
    def __init__(self, config: RunConfig, status_path: str | None = None) -> None:
        super().__init__(config, status_path, stage_builder=build_food_stages)

    def _build_context(self, config: RunConfig) -> RunContext:
        ctx = super()._build_context(config)
        ctx = replace(ctx, boundary=FoodBoundaryWriter(ctx.boundary.run_dir))
        return FoodRunContext(**{f.name: getattr(ctx, f.name) for f in fields(ctx)})

    def run(self) -> list[Candidate]:
        proteins = getattr(self.ctx, "proteins", None)
        if proteins:  # the protein facts that the saved candidates leave out
            write_protein_facts(storage.join(self.config.artifacts_dir, "runs", self.config.run_id), proteins)
        return super().run()

    def _load_entry_candidates(self) -> list[Candidate]:
        """Empty unless `seed_candidates_path` names a food candidates JSONL (a stage's file under `candidates/`), to enter mid-pipeline."""
        if not self.config.seed_candidates_path:
            return []
        return load_food_candidates_jsonl(self.config.seed_candidates_path)
