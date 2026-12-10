"""Module F: the formulation matrix of one candidate lot, filled from the measurements of Module E. Nothing is combined across attributes or forms, and there is no overall score."""

from __future__ import annotations

import statistics

from food.e_validation.stage import MeasurementSummary, UnknownPeptide, assay_entries, summarize
from food.f_formulation.schema import FORMS, ITEMS, FormulationRequest, FormulationResult, MatrixRow
from food.shared.run_store import read_ranked_peptides

SPREAD_LIMIT = 0.25  # SD / mean: at or under it the measurements are reproducible, over it the row is flagged
REPEAT = "repeat the measurement"


def _spread(mean: float, sd: float | None) -> float | None:
    return None if sd is None or not mean else sd / abs(mean)


def _agree(means: list[float]) -> bool:
    """Two or more lots agree when the spread of their means is within the limit."""
    spread = _spread(statistics.fmean(means), statistics.stdev(means)) if len(means) > 1 else None
    return spread is not None and spread <= SPREAD_LIMIT


def _same_group(a: MeasurementSummary, b: MeasurementSummary) -> bool:
    return (a.type, a.unit, a.conditions, a.product_form, a.is_test_data) == (b.type, b.unit, b.conditions, b.product_form, b.is_test_data)


def formulation_matrix(run_dir: str, request: FormulationRequest) -> FormulationResult:
    """One row per group of measurements of the lot for each attribute and form it fills (a group with no product form fills every form its item has, one with a product form fills that form only),
    or one UNKNOWN row where a form has none. Failed QC is left out and pending QC is counted and shown. Test data is included and marked. Raises UnknownPeptide for a candidate that is not ranked in the run."""
    candidate = next((c for c in read_ranked_peptides(run_dir) if c["id"] == request.candidate_id), None)
    if candidate is None:
        raise UnknownPeptide(request.candidate_id)
    entries = assay_entries(run_dir, request.candidate_id)
    summaries = summarize(entries, request.candidate_id, request.lot_id)
    other_lots = {m.lot_id for e in entries for m in e.experiment.measurements} - {request.lot_id}
    elsewhere = [s for lot in sorted(other_lots) for s in summarize(entries, request.candidate_id, lot)]
    asked = request.tests_needed or {}

    def known(attribute, item, type_, form, s: MeasurementSummary) -> MatrixRow:
        means = [s.mean] + [o.mean for o in elsewhere if _same_group(o, s)]
        spread = _spread(s.mean, s.sd)
        flagged = spread is not None and spread > SPREAD_LIMIT
        confidence = "LOW" if flagged else "HIGH" if _agree(means) else "LOW" if s.n == 1 else "MEDIUM"
        status = "flagged" if flagged else "pending_qc" if s.n_pending == s.n else "measured"
        return MatrixRow(
            attribute=attribute, item=item, measurement_type=type_, form=form, value=s.mean, sd=s.sd, unit=s.unit, n=s.n, n_pending=s.n_pending, spread=spread, source="MEASURED",
            confidence=confidence, n_lots=len(means), conditions=s.conditions, product_form=s.product_form, is_test_data=s.is_test_data, source_ids=s.measurement_ids,
            test_needed=REPEAT if flagged else None, status=status,
        )

    rows: list[MatrixRow] = []
    placed: set[int] = set()
    for attribute, item, type_, forms in ITEMS:
        groups = [s for s in summaries if type_ is not None and s.type == type_]
        for form in forms:
            fits = [s for s in groups if s.product_form in (None, form)]
            placed.update(id(s) for s in fits)
            rows += [known(attribute, item, type_, form, s) for s in fits] or [
                MatrixRow(
                    attribute=attribute, item=item, measurement_type=type_, form=form, source="UNKNOWN", confidence="NONE", test_needed=item if type_ else asked.get(item),
                    status="not_started",
                )
            ]
    notes = []
    if any(r.is_test_data for r in rows):
        notes.append("Some values are TEST DATA, not real experimental evidence.")
    mapped = {t for _, _, t, _ in ITEMS if t is not None}
    lost = [s for s in summaries if s.type in mapped and id(s) not in placed]
    if lost:
        notes.append("Not shown, because the matrix has no row for that form: " + "; ".join(f"{s.type.value} for {s.product_form} ({', '.join(s.measurement_ids)})" for s in lost) + ".")
    return FormulationResult(candidate_id=request.candidate_id, sequence=candidate["sequence"], lot_id=request.lot_id, forms=list(FORMS), rows=rows, notes=notes)
