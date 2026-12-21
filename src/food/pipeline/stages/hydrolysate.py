"""The stages of the hydrolysate pipeline, in run order:

  hydrolysate_recipes         every protein under every condition of the run: one candidate each
  hydrolysate_cheap_filters   the cheap filters drop recipes, then the best POOL_SIZE are kept (Pareto on the filter scores, near-duplicates skipped)
  hydrolysate_simulation      the pool is simulated: its composition
  hydrolysate_endpoints       the models score the fragments and every endpoint is aggregated
  hydrolysate_ranking         Pareto ordering on the endpoints, near-duplicates skipped, the best FINAL_SIZE are the result

The filters read only the protein and the enzyme rules, so they run before the simulation and the simulation only runs for the pool.
"""

from __future__ import annotations

import numpy as np

from common.logging import get_logger
from food.b_digestion.hydrolysate.masses import molecular_weight
from food.b_digestion.hydrolysate.simulation.engine import simulate_pathway
from food.c_discovery.hydrolysate import settings
from food.c_discovery.hydrolysate.endpoints import EndpointPredictors
from food.c_discovery.hydrolysate.filters import RULE_NAMES, rules_of, screen_recipe
from food.c_discovery.hydrolysate.ranking import OBJECTIVES, endpoint_objectives, order_and_select
from food.shared.candidate import FoodHydrolysateCandidate
from pipeline.base import CandidateStage, RunContext
from schemas.candidate import Candidate
from schemas.run_config import StageConfig

logger = get_logger(__name__)


class HydrolysateRecipes(CandidateStage):
    name = "hydrolysate_recipes"
    snapshot = False  # recomputed from the proteins and the conditions
    produces = {"condition"}

    def run(self, candidates: list[Candidate], config: StageConfig, ctx: RunContext) -> list[Candidate]:
        proteins, conditions = getattr(ctx, "proteins", None), getattr(ctx, "conditions", None)
        if not proteins:
            raise ValueError("no proteins in the run context")
        if not conditions:
            raise ValueError("no hydrolysis conditions in the run context")
        out = [
            FoodHydrolysateCandidate(
                id=f"{p.substrate_id}@{c.id}", sequence=p.sequence, substrate_id=p.substrate_id, accession=p.accession, food_source=p.food_source, allergen_source=p.allergen_source, condition=c
            )
            for p in proteins
            for c in conditions
        ]
        logger.info("hydrolysate_recipes.done", extra={"n_proteins": len(proteins), "n_conditions": len(conditions), "n_candidates": len(out)})
        return out


class HydrolysateFilters(CandidateStage):
    name = "hydrolysate_cheap_filters"
    requires = {"condition"}
    produces = {"cheap_filters"}

    def run(self, candidates: list[Candidate], config: StageConfig, ctx: RunContext) -> list[Candidate]:
        screens: dict[tuple[str, str], object] = {}  # the filters depend on the protein and the pathway's enzymes, not on the process conditions
        kept: list[FoodHydrolysateCandidate] = []
        for c in candidates:
            key = (c.sequence, c.condition.pathway)
            if key not in screens:
                try:
                    screens[key] = screen_recipe(c.sequence, rules_of(c.condition.pathway))
                except ValueError:  # e.g. a protein of one residue
                    screens[key] = None
            screen = screens[key]
            if screen is None:
                self.note_rejection("invalid_recipe")
                continue
            c.predictions["cheap_filters"] = {name: {"score": r.score, "share": r.share, "dropped": r.dropped} for name, r in vars(screen).items()}
            if screen.dropped_by:
                self.note_rejection(*screen.dropped_by)
                continue
            kept.append(c)
        if not kept:
            return []
        scores = np.array([[c.predictions["cheap_filters"][name]["score"] for name in RULE_NAMES] for c in kept])
        chosen, dominators, fronts = order_and_select([c.sequence for c in kept], [c.condition.id for c in kept], scores, settings.POOL_SIZE)
        for i, c in enumerate(kept):
            c.predictions["cheap_filters"].update(dominators=int(dominators[i]), front=int(fronts[i]))
        for _ in range(len(kept) - len(chosen)):
            self.note_rejection("not_in_model_shortlist")
        return [kept[i] for i in chosen]


class HydrolysateSimulation(CandidateStage):
    name = "hydrolysate_simulation"
    requires = {"condition", "cheap_filters"}
    produces = {"simulation"}

    def run(self, candidates: list[Candidate], config: StageConfig, ctx: RunContext) -> list[Candidate]:
        for c in candidates:
            c.hydrolysate = simulate_pathway(c.condition.pathway, c.sequence, **c.condition.engine_arguments())
            c.predictions["simulation"] = {"stage_dh": c.hydrolysate.stage_dh, "degree_of_hydrolysis": c.hydrolysate.degree_of_hydrolysis, "n_peptides": len(c.hydrolysate.copies)}
        return candidates


class HydrolysateEndpoints(CandidateStage):
    name = "hydrolysate_endpoints"
    requires = {"simulation"}
    produces = {"endpoints"}

    def run(self, candidates: list[Candidate], config: StageConfig, ctx: RunContext) -> list[Candidate]:
        predictors = EndpointPredictors(ctx.feature_extractor)  # a model that cannot load fails the run: a hydrolysate cannot be ranked on endpoints that were not scored
        for c in candidates:
            report = predictors.assess(c.hydrolysate.copies, molecular_weight(c.sequence), c.allergen_source, settings.ENDPOINT_PEPTIDES)
            c.predictions["endpoints"] = report.model_dump()
        return candidates


class HydrolysateRanking(CandidateStage):
    name = "hydrolysate_ranking"
    requires = {"endpoints"}
    produces = {"ranking"}

    def run(self, candidates: list[Candidate], config: StageConfig, ctx: RunContext) -> list[Candidate]:
        if not candidates:
            return []
        objectives = np.array([endpoint_objectives(c.predictions["endpoints"]) for c in candidates], dtype=float)
        chosen, dominators, fronts = order_and_select([c.sequence for c in candidates], [c.condition.id for c in candidates], objectives, settings.FINAL_SIZE)
        for i, c in enumerate(candidates):
            c.predictions["ranking"] = {"dominators": int(dominators[i]), "front": int(fronts[i]), "objectives": dict(zip(OBJECTIVES, objectives[i].tolist()))}
        for rank, i in enumerate(chosen, 1):
            candidates[i].predictions["ranking"]["rank"] = rank
        for _ in range(len(candidates) - len(chosen)):
            self.note_rejection("not_in_final_selection")
        return [candidates[i] for i in chosen]
