"""Module F for hydrolysates: the formulation matrix of one hydrolysate lot. The dose is the main constraint: a hydrolysate is usually less potent per gram than a purified peptide, so a serving may be grams, and the matrix
shows how many tablets or capsules that is. Nothing is combined across attributes or forms, and there is no overall score.

Measured rows come from Module E, serving, potency, composition estimates and the degree of hydrolysis from Module D. A lot is a batch of Module D's hydrolysate id. A matrix reads one data set, real or TEST DATA, never both.
A value worked out from others takes the weakest label of its inputs (food.shared.labels).
"""

from __future__ import annotations

import statistics

from food.d_production.hydrolysate import settings
from food.d_production.hydrolysate.schema import INDICATIVE, HydrolysateProductionRequest
from food.d_production.hydrolysate.stage import produce_hydrolysate
from food.e_validation.derived import derived_values
from food.e_validation.peptide_list import cosine_similarity, lot_profile, usable
from food.e_validation.stage import MeasurementSummary, UnknownPeptide, _ranked_ids, assay_entries, read_peptide_lists, summarize_set
from food.f_formulation.hydrolysate.schema import ANALYTE_OF, DERIVED, EMPHASIS_HIGH, FORMS, ITEMS, TEST_NEEDED, HydrolysateFormulationRequest, HydrolysateFormulationResult, HydrolysateMatrixRow
from food.shared.labels import weakest
from food.shared.module_entities import MeasurementType as T

REPEAT = "repeat the measurement"
READY_TO_DRINK_NOTE = "Ready-to-drink needs extra stability and microbiological work beyond this matrix."
DH_CONTEXT = "Context: a higher degree of hydrolysis tends to increase bitterness."


def _spread(mean: float, sd: float | None) -> float | None:
    return None if sd is None or not mean else sd / abs(mean)


def _within_limit(means: list[float]) -> bool:
    """Lots agree when the spread of their means is within the limit shared with Module D."""
    if len(means) < 2:
        return False
    spread = _spread(statistics.fmean(means), statistics.stdev(means))
    return spread is not None and spread <= settings.CV_LIMIT


def _confidence(n_lots: int, agree: bool, flagged: bool = False) -> str:
    """HIGH: the minimum of independent batches of Module D, within the spread limit. MEDIUM: two lots, or more that do not agree. LOW: one lot, or a row whose own replicates scatter."""
    if flagged or n_lots < settings.PRELIMINARY_BATCHES:
        return "LOW"
    return "HIGH" if n_lots >= settings.MIN_BATCHES and agree else "MEDIUM"


def _same_group(a: MeasurementSummary, b: MeasurementSummary) -> bool:
    return (a.type, a.unit, a.conditions, a.product_form, a.is_test_data, a.basis, a.analyte, a.process_step) == (b.type, b.unit, b.conditions, b.product_form, b.is_test_data, b.basis, b.analyte, b.process_step)


def _is_item(item: str, s: MeasurementSummary) -> bool:
    """Whether a group of measurements is what the item shows: the item's analyte, or for contaminant_level any analyte that has no item of its own."""
    if item in ANALYTE_OF:
        return s.analyte == ANALYTE_OF[item]
    return s.type != T.contaminant_level or s.analyte not in ANALYTE_OF.values()


def _unknown(attribute, item, type_, form, test_needed=None, reason=None) -> HydrolysateMatrixRow:
    return HydrolysateMatrixRow(
        attribute=attribute, item=item, measurement_type=type_, form=form, source="UNKNOWN", confidence="NONE", test_needed=test_needed or TEST_NEEDED.get(item), reason=reason, status="not_started",
        emphasis="high" if item in EMPHASIS_HIGH else None,
    )


def _assumed(attribute, item, form, value, unit, flag=None, basis=None, label="ASSUMED", derived=False, note=None, test_data=False) -> HydrolysateMatrixRow:
    return HydrolysateMatrixRow(
        attribute=attribute, item=item, measurement_type=None, form=form, value=value, unit=unit, source=label, derived=derived, confidence="NONE", flag=flag, note=note, basis=basis, is_test_data=test_data,
        status="flagged" if flag else "assumed",
    )


def _lot_measured(attribute, item, form, value, sd, n, unit, n_lots, agree, conditions=None, test_data=False) -> HydrolysateMatrixRow:
    """A row from a figure worked out from the lot's measurements."""
    return HydrolysateMatrixRow(
        attribute=attribute, item=item, measurement_type=None, form=form, value=value, sd=sd, unit=unit, n=n, spread=_spread(value, sd), source="MEASURED", derived=True, confidence=_confidence(n_lots, agree),
        n_lots=n_lots, conditions=conditions, status="measured", is_test_data=test_data,
    )


def _g(x: float) -> str:
    return f"{x:g}"


def formulation_matrix(run_dir: str, request: HydrolysateFormulationRequest) -> HydrolysateFormulationResult:
    """One row per group of measurements of the lot for each attribute and form it fills, or one UNKNOWN row (with the test still to run) where a form has none; derived and assumed rows where the dose needs them. Failed QC is left out
    and pending QC is counted and shown. One data set is read: real, or TEST DATA. Raises UnknownPeptide for a hydrolysate that is not a final one of the run."""
    if request.candidate_id not in _ranked_ids(run_dir):
        raise UnknownPeptide(request.candidate_id)
    test = request.test_data
    d = produce_hydrolysate(
        run_dir,
        HydrolysateProductionRequest(
            candidate_id=request.candidate_id, lot_id=request.lot_id, potency_spec=request.potency_spec, marker_peptide=request.marker_peptide, serving_mass_g=request.serving_mass_g,
            dissolving_volume_ml=request.dissolving_volume_ml, added_salt_estimate=request.added_salt_estimate, residual_enzyme_estimate=request.residual_enzyme_estimate, test_data=test,
        ),
    )
    entries = assay_entries(run_dir, request.candidate_id)
    lists = read_peptide_lists(run_dir, request.candidate_id)
    derived_rows = [r for r in derived_values(entries, lists, request.candidate_id, include_test_data=True) if r.test_data == test]
    summaries = summarize_set(entries, request.candidate_id, request.lot_id, test)
    other_lots = {m.lot_id for e in entries if e.experiment.is_test_data == test for m in e.experiment.measurements} - {request.lot_id}
    elsewhere = [s for lot in sorted(other_lots) for s in summarize_set(entries, request.candidate_id, lot, test)]
    asked = request.tests_needed or {}
    notes: list[str] = []
    serving_g, volume_ml = request.serving_mass_g, request.dissolving_volume_ml
    ec = d.potency.effective_concentration
    marker = d.potency.marker_content_mg_per_g

    def known(attribute, item, type_, form, s: MeasurementSummary) -> HydrolysateMatrixRow:
        means = [s.mean] + [o.mean for o in elsewhere if _same_group(o, s)]
        spread = _spread(s.mean, s.sd)
        flagged = spread is not None and spread > settings.CV_LIMIT
        status = "flagged" if flagged else "pending_qc" if s.n_pending == s.n else "measured"
        return HydrolysateMatrixRow(
            attribute=attribute, item=item, measurement_type=type_, form=form, value=s.mean, sd=s.sd, unit=s.unit, n=s.n, n_pending=s.n_pending, spread=spread, source="MEASURED", basis=s.basis,
            confidence=_confidence(len(means), _within_limit(means), flagged), n_lots=len(means), conditions=s.conditions, product_form=s.product_form, is_test_data=s.is_test_data,
            source_ids=s.measurement_ids, test_needed=REPEAT if flagged else None, status=status, variant=s.analyte or s.process_step, emphasis="high" if item in EMPHASIS_HIGH else None,
        )

    def ec_row(attribute, item, form) -> HydrolysateMatrixRow:
        row = next((r for r in derived_rows if r.name == "effective_concentration" and r.variant == ec.derivation), None)
        if ec.measured.mean is None or row is None:
            return _unknown(attribute, item, None, form, reason=ec.why_not or "no GLP-1 measurements")
        made = _lot_measured(attribute, item, form, ec.measured.mean, None, ec.measured.n, "mg/mL", row.lot_count, row.confidence == "HIGH", test_data=test)
        return made.model_copy(update={"variant": ec.derivation, "confidence": row.confidence if row.confidence != "UNKNOWN" else "NONE", "source_ids": ec.source_ids})

    def derived(attribute, item, form) -> list[HydrolysateMatrixRow]:
        """The rows of an item that is worked out, or assumed, instead of measured in one group."""
        mg = None if serving_g is None else serving_g * 1000
        if item == "serving_mass":
            return [_assumed(attribute, item, form, serving_g, "g")] if mg else [_unknown(attribute, item, None, form, reason="serving_mass_g not given")]
        if item == "fill_mass":
            return [_assumed(attribute, item, form, request.fill_mass_mg, "mg")] if request.fill_mass_mg else [_unknown(attribute, item, None, form, reason="fill_mass_mg not given")]
        if item == "units_per_serving":
            missing = " and ".join(n for n, v in (("serving_mass_g", mg), ("fill_mass_mg", request.fill_mass_mg)) if not v)
            if missing:
                return [_unknown(attribute, item, None, form, reason=f"{missing} not given")]
            units = mg / request.fill_mass_mg
            flag = None
            if request.max_units_per_serving is not None and units > request.max_units_per_serving:
                flag = f"impractical: {_g(units)} units per serving, above the limit of {request.max_units_per_serving}"
                notes.append(f"The dose needs {_g(units)} tablets or capsules per serving, above the limit of {request.max_units_per_serving}: powder/sachet or ready-to-drink carries it as a mass dissolved in a volume.")
            return [_assumed(attribute, item, form, units, "units", flag, derived=True)]  # serving and fill mass are the user's: ASSUMED
        if item == "resulting_mg_per_ml":
            missing = " and ".join(n for n, v in (("serving_mass_g", mg), ("dissolving_volume_ml", volume_ml)) if not v)
            if missing:
                return [_unknown(attribute, item, None, form, reason=f"{missing} not given")]
            return [_assumed(attribute, item, form, d.serving.resulting_mg_per_ml, "mg/mL", derived=True)]
        if item == "effective_concentration":
            return [ec_row(attribute, item, form)]
        if item == "dose_margin":
            if not mg or not volume_ml or ec.measured.mean is None:
                why = [m for m, v in (("serving_mass_g not given", mg), ("dissolving_volume_ml not given", volume_ml), (f"no effective concentration ({ec.why_not or 'no GLP-1 measurements'})", ec.measured.mean)) if not v]
                return [_unknown(attribute, item, None, form, reason="; ".join(why))]
            label = weakest("ASSUMED", "MEASURED")  # the resulting concentration is built on the user's serving and volume
            return [_assumed(attribute, item, form, d.serving.resulting_mg_per_ml / ec.measured.mean, "x the effective concentration", label=label, derived=True, note=INDICATIVE, test_data=test)]
        if item == "marker_per_serving":
            if request.marker_peptide is None:
                return [_unknown(attribute, item, None, form, reason="no marker peptide chosen (the potency specification is GLP-1 activity)")]
            if marker is None or marker.mean is None or not mg:
                why = [m for m, v in (("marker content not measured, or the marker was not observed in the lot's peptide lists", marker is not None and marker.mean is not None), ("serving_mass_g not given", mg)) if not v]
                return [_unknown(attribute, item, None, form, reason="; ".join(why))]
            return [_assumed(attribute, item, form, marker.mean * serving_g, "mg", basis="dry", label=weakest("MEASURED", "ASSUMED"), derived=True, test_data=test)]
        if item == "marker_survival":
            row = next((r for r in derived_rows if r.name == "marker_retention" and r.variant == request.marker_peptide and r.per_lot.get(request.lot_id) is not None), None)
            if row is None:
                return [_unknown(attribute, item, None, form)]
            made = _lot_measured(attribute, item, form, row.per_lot[request.lot_id], None, 1, "fraction", row.lot_count, row.confidence == "HIGH", test_data=test)
            return [made.model_copy(update={"variant": request.marker_peptide})]
        if item == "potency":
            p, m = d.potency, d.potency.marker_content_mg_per_g or d.potency.effective_concentration.measured
            if p.value.value is None:
                return [_unknown(attribute, item, None, form, reason="marker content not measured, or the marker was not observed in the lot's peptide lists" if p.specification == "marker_peptide" else f"no effective concentration ({ec.why_not or 'no GLP-1 measurements'})")]
            b = d.batches.potency
            row = _lot_measured(attribute, item, form, p.value.value, None, m.n, p.unit, b.n_batches, b.cv_within_limit is True, m.conditions, test_data=test)
            return [row.model_copy(update={"variant": p.specification})]
        if item == "digestion_fingerprint_shift":
            mine = usable(read_peptide_lists(run_dir, request.candidate_id, request.lot_id), test)
            before, after = ([p for p in mine if p.digestion_state in states] for states in (("before",), ("after",)))
            if not before or not after:
                return [_unknown(attribute, item, None, form)]
            cosine = cosine_similarity(lot_profile(before), lot_profile(after))
            return [HydrolysateMatrixRow(
                attribute=attribute, item=item, measurement_type=None, form=form, value=cosine, unit="cosine", n=len(before) + len(after), source="MEASURED", derived=True, confidence="NONE", status="measured", is_test_data=test,
            )]
        raise KeyError(item)

    rows: list[HydrolysateMatrixRow] = []
    placed: set[int] = set()
    for attribute, item, type_, forms in ITEMS:
        groups = [s for s in summaries if type_ is not None and s.type == type_ and _is_item(item, s)]
        for form in forms:
            if item in DERIVED:
                rows += derived(attribute, item, form)
                continue
            fits = [s for s in groups if s.product_form in (None, form)]
            placed.update(id(s) for s in fits)
            if fits:
                rows += [known(attribute, item, type_, form, s) for s in fits]
                continue
            estimate = {"salt": d.composition.added_salt, "residual_enzyme": d.composition.residual_enzyme}.get(item)
            if estimate is not None and estimate.basis == "ASSUMED":
                rows.append(_assumed(attribute, item, form, estimate.mean, "mass_fraction", basis="dry"))
            else:
                rows.append(_unknown(attribute, item, type_, form, asked.get(item)))
    mapped = {t for _, _, t, _ in ITEMS if t is not None}
    lost = [s for s in summaries if s.type in mapped and id(s) not in placed]
    if lost:
        notes.append("Not shown, because the matrix has no row for that form: " + "; ".join(f"{s.type.value} for {s.product_form} ({', '.join(s.measurement_ids)})" for s in lost) + ".")
    dh = d.degree_of_hydrolysis
    shown = [f"measured {_g(dh.measured_percent.mean)} %" if dh.measured_percent.mean is not None else "not measured", f"predicted {_g(round(dh.predicted_percent, 1))} % (simulation)" if dh.predicted_percent is not None else "no prediction"]
    context = {"bitterness": f"{DH_CONTEXT} Degree of hydrolysis of this lot: {'; '.join(shown)}."}
    notes.append("A hydrolysate's digestion fingerprint is expected to shift: what matters is whether the markers and the activity persist.")
    notes.append(READY_TO_DRINK_NOTE)
    return HydrolysateFormulationResult(
        candidate_id=request.candidate_id, protein_id=request.candidate_id.rsplit("@", 1)[0], lot_id=request.lot_id, forms=list(FORMS), test_data=test, rows=rows, context=context, notes=notes,
    )
