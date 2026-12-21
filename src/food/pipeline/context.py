"""The run context of a food run: the platform's `RunContext` plus the run's proteins and, for a hydrolysate run, its hydrolysis conditions."""
from __future__ import annotations

from dataclasses import dataclass

from food.b_digestion.hydrolysate.condition import HydrolysisCondition
from pipeline.base import RunContext
from food.a_proteins.protein import Protein


@dataclass(frozen=True)
class FoodRunContext(RunContext):
    proteins: list[Protein] | None = None
    conditions: list[HydrolysisCondition] | None = None
