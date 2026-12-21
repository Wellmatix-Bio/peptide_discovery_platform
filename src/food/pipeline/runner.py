"""Runs the food pipeline's stages with the platform's runner."""

from __future__ import annotations

from dataclasses import fields, replace

from pipeline.base import RunContext
from food.pipeline.context import FoodRunContext
from food.shared.io import FoodBoundaryWriter, HydrolysateBoundaryWriter, load_food_candidates_jsonl
from food.pipeline.registry import build_food_stages
from runner import PipelineRunner
from schemas.candidate import Candidate
from schemas.run_config import RunConfig


class FoodPipelineRunner(PipelineRunner):
    progress_in_dev_mode = True  # the dashboard shows where a local food run is

    def __init__(self, config: RunConfig, status_path: str | None = None) -> None:
        super().__init__(config, status_path, stage_builder=build_food_stages)

    def _build_context(self, config: RunConfig) -> RunContext:
        ctx = super()._build_context(config)
        writer = HydrolysateBoundaryWriter if getattr(config, "workspace", "purified_peptide") == "hydrolysate" else FoodBoundaryWriter
        ctx = replace(ctx, boundary=writer(ctx.boundary.run_dir))
        return FoodRunContext(**{f.name: getattr(ctx, f.name) for f in fields(ctx)})

    def _write_final_candidates(self, run_dir: str, candidates: list[Candidate]):
        if getattr(self.config, "workspace", "purified_peptide") == "hydrolysate":
            return None  # hydrolysates.jsonl is the result; a second copy would repeat every sequence and condition
        return super()._write_final_candidates(run_dir, candidates)

    def _load_entry_candidates(self) -> list[Candidate]:
        """Empty unless `seed_candidates_path` names a food candidates JSONL (a stage's file under `candidates/`), to enter mid-pipeline."""
        if not self.config.seed_candidates_path:
            return []
        return load_food_candidates_jsonl(self.config.seed_candidates_path)
