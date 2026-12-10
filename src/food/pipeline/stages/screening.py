"""s05_food_screening: exclusion rules, physicochemical properties and liabilities, digestion support and the allergen check, then the safety and developability models.

Ported from Phase 1 `7. AI Screening and Ranking/run.py` (stage A and the plug-in models). Peptides that break a hard rule are removed with the rule as the reason; the rest
are cut to the best of each origin on the two cheap objectives, digestion support and the developability rule (`MODEL_POOL`: 400 digested; near-duplicates dropped) before the slow models run.
"""

from __future__ import annotations

import numpy as np

from common.logging import get_logger
from pipeline.base import CandidateStage, RunContext
from food.c_discovery import settings
from food.c_discovery.ranking.ranking import split_pool
from food.c_discovery.screening import checks, screening
from food.c_discovery.screening.adapters import build_model_slots
from food.c_discovery.screening.model_registry import (
    ScreeningModel,
    run_models,
    status_table,
)
from schemas.candidate import Candidate
from food.shared.candidate import FoodPeptideCandidate
from schemas.run_config import StageConfig

logger = get_logger(__name__)


def screen_candidate(c: FoodPeptideCandidate) -> dict:
    """The stage A fields of one candidate, with the Phase 1 column names."""
    seq = c.sequence
    row = {"length": len(seq), "origin_type": c.origin_type, **screening.physchem(seq)}
    row["developability_rule"] = row.pop("developability")
    row["digestion_support"] = screening.digestion_support(
        {
            "is_limit_product_any": str(any(o.is_limit_product for o in c.parents)),
            "n_parent_clusters": len(c.parent_clusters),
        }
    )
    row["parent_allergen_flag"] = checks.parent_allergen_flag(
        c.any_parent_allergen_source
    )
    return row


class FoodScreening(CandidateStage):
    name = "s05_food_screening"
    requires = {"origin_type", "parents"}
    produces = {"screening", "models"}

    def build_models(self, ctx: RunContext) -> list[ScreeningModel]:
        """The safety and developability model slots; a test replaces this with fakes."""
        return build_model_slots(ctx.feature_extractor)

    def run(
        self, candidates: list[Candidate], config: StageConfig, ctx: RunContext
    ) -> list[Candidate]:
        ok: list[FoodPeptideCandidate] = []
        for c in candidates:
            reason = screening.exclusion_reason(c.sequence)
            if reason:
                self.note_rejection(reason)
                continue
            c.predictions["screening"] = screen_candidate(c)
            ok.append(c)

        pool = ok
        if ok:
            X = np.array(
                [
                    [
                        c.predictions["screening"][k]
                        for k in (
                            "digestion_support",
                            "developability_rule",
                        )
                    ]
                    for c in ok
                ]
            )
            keep = split_pool(
                [c.sequence for c in ok],
                np.array([c.origin_type == "SYNTHETIC_DESIGN" for c in ok]),
                X,
                settings.MODEL_POOL,
            )
            pool = [ok[i] for i in keep]
            for _ in range(len(ok) - len(pool)):
                self.note_rejection("not_in_model_shortlist")

        models = self.build_models(ctx)
        results = run_models(models, [c.sequence for c in pool], logger.info)
        self.model_status = status_table(models)
        for c in pool:
            c.predictions["models"] = {
                name: res[c.sequence]
                for name, res in results.items()
                if c.sequence in res
            }
        logger.info(
            "food_screening.done",
            extra={
                "n_in": len(candidates),
                "n_excluded": len(candidates) - len(ok),
                "n_model_stage": len(pool),
                "models": {k: v["status"] for k, v in self.model_status.items()},
            },
        )
        return pool
