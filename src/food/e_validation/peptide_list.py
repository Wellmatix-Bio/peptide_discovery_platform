"""Peptide lists of hydrolysate lots: the peptides an LC-MS/MS run observed in a lot, kept in the run's `assay_data.json` next to the experiments of the same hydrolysate.

A measurement holds one number, a peptide list holds many, so it is its own record. It is an observation (label OBSERVED), kept apart from the simulated composition.
"""

from __future__ import annotations

import math
from datetime import datetime
from typing import Literal

from pydantic import Field, model_validator

from food.e_validation import settings
from food.shared.module_entities import RESIDUES, _Strict, _new_id, _now

Observed = Literal["none", "before", "after"]


class PeptideEntry(_Strict):
    sequence: str
    raw_intensity: float = Field(ge=0, allow_inf_nan=False)
    relative_abundance_percent: float = Field(gt=0, le=100, description="Share of the run's total signal, percent.")
    charge: int = Field(ge=1)
    mz: float | None = Field(default=None, gt=0)

    @model_validator(mode="after")
    def _standard_residues(self):
        if not RESIDUES.match(self.sequence):
            raise ValueError("a peptide sequence uses the 20 standard residues, upper case")
        return self


class PeptideList(_Strict):
    """The peptides one LC-MS/MS run observed in one lot of a hydrolysate."""

    candidate_id: str = Field(min_length=1, description="The hydrolysate, `<protein id>@<condition id>`.")
    lot_id: str = Field(min_length=1, description="One independent production run.")
    method: str = Field(min_length=1, description="The LC-MS/MS method.")
    entries: list[PeptideEntry] = Field(min_length=1)
    id: str = Field(default_factory=lambda: _new_id("PL"))
    digestion_state: Observed = Field(default="none", description="none: the lot as made. before / after: the lot before and after the simulated digestion.")
    performed_at: datetime = Field(default_factory=_now)
    qc_status: Literal["pending", "passed", "failed"] = "pending"
    is_test_data: bool = False
    version_hash: str | None = Field(default=None, description="Filled in by the system on save.")
    notes: str | None = None
    label: Literal["OBSERVED"] = "OBSERVED"

    @model_validator(mode="after")
    def _one_run(self):
        if len({(p.sequence, p.charge) for p in self.entries}) != len(self.entries):
            raise ValueError("a peptide is listed once per charge state")
        if abs(sum(p.relative_abundance_percent for p in self.entries) - 100) > settings.ABUNDANCE_SUM_TOLERANCE_PCT:
            raise ValueError(f"the relative abundances add up to {sum(p.relative_abundance_percent for p in self.entries):.2f} %, not 100 % within {settings.ABUNDANCE_SUM_TOLERANCE_PCT} points")
        return self


def usable(lists: list[PeptideList], test_data: bool = False) -> list[PeptideList]:
    """The lists of one data set (real, or TEST DATA) whose QC has not failed. The two sets are never mixed."""
    return [p for p in lists if p.qc_status != "failed" and p.is_test_data == test_data]


def lot_profile(lists: list[PeptideList]) -> dict[str, float]:
    """The lot's abundance (percent) of each peptide, all charge states added, averaged over its runs; a run that did not see a peptide counts 0."""
    total: dict[str, float] = {}
    for run in lists:
        for p in run.entries:
            total[p.sequence] = total.get(p.sequence, 0.0) + p.relative_abundance_percent
    return {s: v / len(lists) for s, v in total.items()}


def cosine_similarity(a: dict[str, float], b: dict[str, float]) -> float:
    """cos = sum(a_i b_i) / (|a| |b|) over exact sequence matches: 1 for identical profiles, 0 when none is shared."""
    dot = sum(v * b.get(s, 0.0) for s, v in a.items())
    return dot / (math.sqrt(sum(v * v for v in a.values())) * math.sqrt(sum(v * v for v in b.values())))
