"""Measured against predicted for a hydrolysate. Precedence: measured, then assumed, then predicted, then UNKNOWN. A lower-ranked value is shown beside the measured one, never deleted, and the comparison changes
no rank, prediction or evidence class: a large gap flags the prediction method only. Only real data, QC not failed, the hydrolysate's own conditions (not a digestion) and the same basis are compared.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from food.e_validation import settings
from food.e_validation.peptide_list import PeptideList, usable
from food.e_validation.stage import BatchSummary
from food.shared.hydrolysate_store import read_composition, top_fragments
from food.shared.module_entities import AssayDataEntry, MeasurementType as T


class Valued(BaseModel):
    label: Literal["MEASURED", "ASSUMED", "PREDICTED"]
    value: float


class ScalarComparison(BaseModel):
    quantity: str
    unit: str
    values: list[Valued] = Field(description="Every value there is, highest precedence first.")
    used: Literal["MEASURED", "ASSUMED", "PREDICTED", "UNKNOWN"] = Field(description="The label of the value that counts.")
    error: float | None = Field(description="measured - predicted.")
    relative_error: float | None = Field(description="|measured - predicted| / measured; None when the measured value is 0 or either value is missing.")
    gap_flag: bool | None = Field(description="True when the relative error is above the limit: the prediction method is flagged, the measurement is not.")
    measured_lots: int
    measured_confidence: Literal["UNKNOWN", "LOW", "MEDIUM", "HIGH"]
    measurement_ids: list[str]


class PeptideCall(BaseModel):
    sequence: str
    status: Literal["confirmed", "not_observed", "unexpected"] = Field(description="confirmed: predicted and observed. not_observed: predicted only. unexpected: observed only.")
    observed_percent: float | None
    predicted_mass_percent: float | None


class PeptideComparison(BaseModel):
    lot_id: str
    digestion_state: str
    label: Literal["OBSERVED"] = "OBSERVED"
    explained_share: float | None = Field(description="Abundance of the observed peptides that were predicted / abundance of all observed, 0 to 1.")
    peptides: list[PeptideCall]
    note: str | None = None


class Reconciliation(BaseModel):
    candidate_id: str
    relative_error_limit: float
    scalars: list[ScalarComparison]
    peptides: list[PeptideComparison]


def compare(measured: float | None, predicted: float | None) -> tuple[float | None, float | None, bool | None]:
    """(error, relative error, gap flag): measured minus predicted, its size over the measured value, and whether that is above the limit. Missing when either value is, and no relative error for a measured 0."""
    error = None if measured is None or predicted is None else measured - predicted
    relative = None if error is None or not measured else abs(error) / abs(measured)
    return error, relative, None if relative is None else relative > settings.RELATIVE_ERROR_LIMIT


def _scalars(run_dir: str, candidate_id: str, batches: list[BatchSummary]) -> list[ScalarComparison]:
    """The degree of hydrolysis: the one quantity the simulation predicts as a number the experiment measures."""
    composition = read_composition(run_dir, candidate_id)
    predicted = None if composition is None else 100 * composition["stage_dh"][-1]
    rows = [b for b in batches if b.type == T.degree_of_hydrolysis and not b.test_data and b.conditions.digestion_state in (None, "none")]
    out = []
    for b in rows or [None]:
        values = ([Valued(label="MEASURED", value=b.mean)] if b else []) + ([Valued(label="PREDICTED", value=predicted)] if predicted is not None else [])
        measured = b.mean if b else None
        error, relative, flag = compare(measured, predicted)
        out.append(
            ScalarComparison(
                quantity="degree_of_hydrolysis", unit="percent", values=values, used=values[0].label if values else "UNKNOWN", error=error, relative_error=relative,
                gap_flag=flag, measured_lots=b.lot_count if b else 0, measured_confidence=b.confidence if b else "UNKNOWN",
                measurement_ids=b.measurement_ids if b else [],
            )
        )
    return out


def _peptides(run_dir: str, candidate_id: str, lists: list[PeptideList]) -> list[PeptideComparison]:
    composition = read_composition(run_dir, candidate_id)
    if composition is None:
        return []
    predicted = {f["sequence"]: 100 * f["mass_fraction"] for f in top_fragments(composition, len(composition["copies"]))}
    out = []
    mine = [p for p in usable(lists) if p.candidate_id == candidate_id]
    for lot, state in sorted({(p.lot_id, p.digestion_state) for p in mine}):
        observed: dict[str, float] = {}
        runs = [p for p in mine if p.lot_id == lot and p.digestion_state == state]
        for run in runs:
            for e in run.entries:
                observed[e.sequence] = observed.get(e.sequence, 0.0) + e.relative_abundance_percent / len(runs)
        total = sum(observed.values())
        calls = [PeptideCall(sequence=s, status="confirmed" if s in predicted else "unexpected", observed_percent=v, predicted_mass_percent=predicted.get(s)) for s, v in sorted(observed.items(), key=lambda kv: -kv[1])]
        calls += [PeptideCall(sequence=s, status="not_observed", observed_percent=None, predicted_mass_percent=v) for s, v in sorted(predicted.items(), key=lambda kv: -kv[1]) if s not in observed]
        explained = sum(v for s, v in observed.items() if s in predicted)
        out.append(PeptideComparison(lot_id=lot, digestion_state=state, explained_share=explained / total if total else None, peptides=calls))
    return out


def reconcile(run_dir: str, candidate_id: str, batches: list[BatchSummary], lists: list[PeptideList]) -> Reconciliation:
    return Reconciliation(candidate_id=candidate_id, relative_error_limit=settings.RELATIVE_ERROR_LIMIT, scalars=_scalars(run_dir, candidate_id, batches), peptides=_peptides(run_dir, candidate_id, lists))
