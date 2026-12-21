"""The food pipeline's stages. Same return shape as `registry.build_stages`: (setup stages, candidate stages)."""

from __future__ import annotations

from pipeline.base import CandidateStage, SetupStage
from food.pipeline.stages.digestion import FoodDigestion
# MARK: DESIGNED PEPTIDES
# from food.pipeline.stages.generation import FoodGeneration
from food.pipeline.stages.gut_stability import FoodGutStability
from food.pipeline.stages.hydrolysate import HydrolysateEndpoints, HydrolysateFilters, HydrolysateRanking, HydrolysateRecipes, HydrolysateSimulation
from food.pipeline.stages.ranking import FoodRankingDecision
from food.pipeline.stages.screening import FoodScreening
from schemas.run_config import RunConfig

#: Workspaces whose pipeline is configured; `FOOD_CANDIDATE_STAGE_CLASSES` is the purified-peptide pipeline, `HYDROLYSATE_CANDIDATE_STAGE_CLASSES` the hydrolysate one.
CONFIGURED_WORKSPACES: tuple[str, ...] = ("purified_peptide", "hydrolysate")

#: Filled as each food stage is written, in run order.
FOOD_SETUP_STAGE_CLASSES: list[type[SetupStage]] = []
# MARK: DESIGNED PEPTIDES
# FOOD_CANDIDATE_STAGE_CLASSES: list[type[CandidateStage]] = [FoodDigestion, FoodGeneration, FoodScreening, FoodGutStability, FoodRankingDecision]
FOOD_CANDIDATE_STAGE_CLASSES: list[type[CandidateStage]] = [FoodDigestion, FoodScreening, FoodGutStability, FoodRankingDecision]


def require_configured_workspace(workspace: str) -> None:
    if workspace not in CONFIGURED_WORKSPACES:
        raise ValueError(f"no food pipeline is configured for workspace {workspace!r}; configured: {', '.join(CONFIGURED_WORKSPACES)}")


HYDROLYSATE_CANDIDATE_STAGE_CLASSES: list[type[CandidateStage]] = [HydrolysateRecipes, HydrolysateFilters, HydrolysateSimulation, HydrolysateEndpoints, HydrolysateRanking]


def build_food_stages(config: RunConfig) -> tuple[list[SetupStage], list[CandidateStage]]:
    """Enabled food stages of the run's workspace, in declared order; a stage absent from the run config is enabled, as in `build_stages`."""
    candidate_classes = HYDROLYSATE_CANDIDATE_STAGE_CLASSES if getattr(config, "workspace", "purified_peptide") == "hydrolysate" else FOOD_CANDIDATE_STAGE_CLASSES
    setup = [cls() for cls in FOOD_SETUP_STAGE_CLASSES if config.for_stage(cls.name).enabled]
    candidate = [cls() for cls in candidate_classes if config.for_stage(cls.name).enabled]
    return setup, candidate
