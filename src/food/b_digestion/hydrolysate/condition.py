"""One hydrolysis condition: the pathway and, for each of its stages, the process conditions, as the dashboard saves them (°C, min, g/L, % w/w)."""

from __future__ import annotations

import hashlib
import json
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

PathwayId = Literal["pepsin_only", "trypsin_only", "chymotrypsin_only", "intestinal", "gastric_to_intestinal"]  # the pathways of the simulation engine


class StageConditions(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ph: float = Field(ge=0, le=14)
    temperature_c: float = Field(gt=-273.15, description="deg C")
    time_min: float = Field(ge=0, description="minutes")


class HydrolysisCondition(BaseModel):
    model_config = ConfigDict(extra="forbid")

    pathway: PathwayId
    stages: list[StageConditions] = Field(min_length=1, description="One entry per stage of the pathway, in order.")
    enzyme_ratio_pct: float = Field(ge=0, description="Enzyme to protein mass ratio (% w/w), given to each enzyme of every stage.")
    protein_concentration_g_per_l: float = Field(gt=0)
    termination: str = Field(default="", description="How the reaction is stopped. Recorded with the condition; the simulation does not use it.")

    @model_validator(mode="after")
    def _one_entry_per_stage(self):
        from .simulation.engine import PATHWAYS

        if len(self.stages) != len(PATHWAYS[self.pathway]):
            raise ValueError(f"pathway {self.pathway} has {len(PATHWAYS[self.pathway])} stage(s), got {len(self.stages)} stage condition(s)")
        return self

    @property
    def id(self) -> str:
        """Names the physical conditions, so the same conditions always have the same id; the termination method is not part of it."""
        physical = self.model_dump(mode="json", exclude={"termination"})
        return "C-" + hashlib.sha1(json.dumps(physical, sort_keys=True).encode()).hexdigest()[:8]

    def engine_arguments(self) -> dict:
        """The arguments of `simulate_pathway` (doses and substrate in mg/L; only their ratio matters)."""
        from .simulation.engine import PATHWAYS

        substrate = self.protein_concentration_g_per_l * 1000.0
        dose = self.enzyme_ratio_pct / 100.0 * substrate
        return {
            "temperature": [s.temperature_c for s in self.stages],
            "ph": [s.ph for s in self.stages],
            "time": [s.time_min for s in self.stages],
            "dose": [[dose] * len(enzymes) for enzymes in PATHWAYS[self.pathway]],
            "substrate_concentration": substrate,
        }
