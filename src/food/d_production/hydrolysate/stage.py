"""Module D for hydrolysates: what it takes to make one hydrolysate and what the lot's measurements say about it.

The yield chain, the mass balance, the composition, the potency, the materials cost and the variability across batches, all on dry solids. A figure is unknown (value and basis None) when an input it needs is.
"""

from __future__ import annotations

import statistics
from itertools import combinations
from math import prod

from food.b_digestion.hydrolysate.condition import HydrolysisCondition
from food.b_digestion.hydrolysate.simulation.engine import PATHWAYS
from food.d_production.hydrolysate import settings
from food.d_production.hydrolysate.schema import (
    COST_SCOPE,
    INDICATIVE,
    BatchMetric,
    BatchVariability,
    Composition,
    DegreeOfHydrolysis,
    EffectiveConcentration,
    EnzymeCost,
    EstimableInput,
    FingerprintSummary,
    HydrolysateCost,
    HydrolysateProductionRequest,
    HydrolysateProductionResult,
    LotFingerprint,
    MassBalance,
    PairSimilarity,
    Potency,
    Serving,
    YieldChain,
)
from food.d_production.schema import Figure, MeasuredInput
from food.e_validation.derived import EC_METHOD, _effective_concentration as lot_effective_concentration
from food.e_validation.peptide_list import cosine_similarity, lot_profile, usable
from food.e_validation.reconcile import compare
from food.e_validation.stage import MeasurementSummary, UnknownPeptide, assay_entries, read_peptide_lists, summarize_set, _ranked_ids
from food.shared.hydrolysate_store import read_composition, read_conditions
from food.shared.labels import weakest
from food.shared.module_entities import AssayDataEntry, MeasurementType as T

DOSES_UNIT = "mL brought to the effective concentration per g"


class HydrolysateProductionError(ValueError):
    """The hydrolysate, condition or experiment of the request cannot be assessed."""


def _figure(value: float | None, *labels: str) -> Figure:
    """A figure with the weakest label of the inputs it was worked out from; no label for a figure from prices alone (no labels given), and none while the value is unknown."""
    return Figure(value=value, basis=(weakest(*labels) if labels else None) if value is not None else None)


def _times(*factors: float | None) -> float | None:
    return None if any(f is None for f in factors) else float(prod(factors))


def _over(numerator: float | None, denominator: float | None) -> float | None:
    return None if numerator is None or not denominator else numerator / denominator


def _plus(*terms: float | None) -> float | None:
    return None if any(t is None for t in terms) else float(sum(terms))


UNKNOWN = MeasuredInput(mean=None, sd=None, n=0, conditions=None, basis=None)


def _experiment_conditions(entries: list[AssayDataEntry], candidate_id: str, lot_id: str, experiment_id: str) -> list:
    found = [m.conditions for e in entries if e.experiment.id == experiment_id for m in e.experiment.measurements if m.candidate_id == candidate_id and m.lot_id == lot_id]
    if not found:
        raise HydrolysateProductionError(f"experiment {experiment_id} has no measurements of lot {lot_id} for {candidate_id}")
    return found


def _measured(name: str, groups: list[MeasurementSummary], conditions: list | None, notes: list[str]) -> MeasuredInput:
    """The one group of measurements to average: the group under the experiment's conditions, or the only group there is. Unknown, with a note, when there is none or no way to choose."""
    groups = [s for s in groups if conditions is None or s.conditions in conditions]
    if not groups:
        notes.append(f"{name}: no usable measurement" + (" under the conditions of the experiment" if conditions else ""))
        return UNKNOWN
    if len(groups) > 1:
        notes.append(f"{name}: measurements under {len(groups)} sets of test conditions; give experiment_id to choose one")
        return UNKNOWN
    g = groups[0]
    return MeasuredInput(mean=g.mean, sd=g.sd, n=g.n, conditions=g.conditions, basis="MEASURED")


def _of(summaries: list[MeasurementSummary], type_: T, **match) -> list[MeasurementSummary]:
    """The groups of one type with the given process_step, analyte or basis."""
    return [s for s in summaries if s.type == type_ and all(getattr(s, k) == v for k, v in match.items())]


def _estimable(measured: MeasuredInput, estimate: float | None) -> EstimableInput:
    if measured.basis is not None or estimate is None:
        return EstimableInput(**measured.model_dump())
    return EstimableInput(mean=estimate, sd=None, n=0, conditions=None, basis="ASSUMED")


def _effective_concentration(entries: list[AssayDataEntry], candidate_id: str, lot_id: str, test_data: bool, notes: list[str]) -> EffectiveConcentration:
    """Module E's effective concentration of the lot: the EC50 of its GLP-1 series, else the minimum effective concentration; unknown, with the specific reason, when there is none."""
    value, ids, fit, why = lot_effective_concentration(entries, candidate_id, lot_id, test_data)
    if why:
        notes.append(f"effective_concentration: {why}")
    if value is None:
        return EffectiveConcentration(measured=UNKNOWN, derivation=None, why_not=why)
    return EffectiveConcentration(measured=MeasuredInput(mean=value, sd=None, n=len(ids), conditions=None, basis="MEASURED"), derivation=fit.derivation, fit=fit, method=EC_METHOD[fit.derivation], source_ids=ids)


def _doses_per_g(ec_mg_per_ml: float | None) -> float | None:
    return None if not ec_mg_per_ml else 1000.0 / ec_mg_per_ml


def _step(applied: bool, groups: list[MeasurementSummary], conditions, notes, name: str, skipped: float) -> MeasuredInput:
    """A step that was not applied counts as `skipped` (no label); one that was applied needs its own measurement, and is unknown until it has one."""
    return _measured(name, groups, conditions, notes) if applied else MeasuredInput(mean=skipped, sd=None, n=0, conditions=None, basis=None)


def _label(step: MeasuredInput, applied: bool = True) -> str:
    """The label a step gives the figures built on it: its measurement; ASSUMED for a step counted as skipped; UNKNOWN while an applied step has no value."""
    return "MEASURED" if step.mean is not None and step.basis else "ASSUMED" if not applied else "UNKNOWN"


def _lot_yield(summaries: list[MeasurementSummary], request: HydrolysateProductionRequest, conditions, notes: list[str]) -> tuple[YieldChain, float | None]:
    applied = request.fractionation_applied
    soluble = _measured("process_recovery (solubilization)", _of(summaries, T.process_recovery, process_step="solubilization"), conditions, notes)
    fractionation = _step(applied, _of(summaries, T.process_recovery, process_step="fractionation"), conditions, notes, "process_recovery (fractionation)", 1.0)
    drying = _measured("process_recovery (drying)", _of(summaries, T.process_recovery, process_step="drying"), conditions, notes)
    if not applied and _of(summaries, T.process_recovery, process_step="fractionation"):
        notes.append("Fractionation values were entered but 'fractionation applied' is no: they are not used.")
    overall = _times(soluble.mean, fractionation.mean, drying.mean)
    mass = request.available_mass_mg
    soluble_mg = _times(mass, soluble.mean)
    kept_mg = _times(soluble_mg, fractionation.mean)
    dry_mg = _times(kept_mg, drying.mean)
    sol, fra, dry = _label(soluble), _label(fractionation, applied), _label(drying)
    status = "not applied (counted as 1)" if not applied else "measured" if fractionation.mean is not None else "not measured"
    chain = YieldChain(
        soluble_fraction=soluble, fractionation="applied" if applied else "not_applied", fractionation_status=status, fractionation_recovery=fractionation, drying_recovery=drying,
        soluble_hydrolysate_mg=_figure(soluble_mg, "MEASURED", sol), fraction_kept_mg=_figure(kept_mg, "MEASURED", sol, fra), dry_ingredient_mg=_figure(dry_mg, "MEASURED", sol, fra, dry),
        overall_yield_g_per_g=_figure(overall, sol, fra, dry),
    )
    return chain, overall


def _mass_balance(summaries: list[MeasurementSummary], request: HydrolysateProductionRequest, conditions, notes: list[str]) -> MassBalance:
    """Dry-basis process_mass: closure = (ingredient + pellet + retentate + drying loss) / input, unknown while any stream is."""
    stream = lambda step: _of(summaries, T.process_mass, process_step=step, basis="dry")  # noqa: E731
    input_g = _measured("process_mass (input)", stream("input"), conditions, notes)
    ingredient = _measured("process_mass (ingredient)", stream("ingredient"), conditions, notes)
    pellet = _measured("process_mass (solubilization)", stream("solubilization"), conditions, notes)
    retentate = _step(request.fractionation_applied, stream("fractionation"), conditions, notes, "process_mass (fractionation)", 0.0)
    drying = _measured("process_mass (drying)", stream("drying"), conditions, notes)
    accounted = _plus(ingredient.mean, pellet.mean, retentate.mean, drying.mean)
    closure = None if accounted is None or not input_g.mean else 100 * accounted / input_g.mean
    return MassBalance(
        input_g=input_g, ingredient_g=ingredient, pellet_g=pellet, retentate_g=retentate, drying_loss_g=drying, closure_percent=_figure(closure, "MEASURED"), unaccounted_percent=_figure(None if closure is None else 100 - closure, "MEASURED")
    )


def _potency_value(request: HydrolysateProductionRequest, marker: MeasuredInput | None, ec: EffectiveConcentration) -> float | None:
    return marker.mean if request.potency_spec == "marker_peptide" and marker else _doses_per_g(ec.measured.mean) if request.potency_spec == "glp1_activity" else None


def _marker(request: HydrolysateProductionRequest, summaries, conditions, notes: list[str], observed: bool | None) -> MeasuredInput | None:
    if request.potency_spec != "marker_peptide":
        return None
    if not observed:
        notes.append(f"marker peptide {request.marker_peptide} was not observed by LC-MS/MS in lot {request.lot_id}; its content is not used")
        return UNKNOWN
    groups = _of(summaries, T.marker_content, analyte=request.marker_peptide)
    before = [s for s in groups if s.conditions.digestion_state == "before"]  # the ingredient as made, not as digested
    return _measured("marker_content", before or groups, conditions, notes)


def _residual_enzyme(summaries: list[MeasurementSummary], conditions, notes: list[str]) -> MeasuredInput:
    """Residual enzyme is a contaminant_level of the analyte `residual_enzyme` in ppm; as a fraction of the dry solids it is ppm / 1e6."""
    found = _measured("contaminant_level (residual_enzyme)", _of(summaries, T.contaminant_level, analyte="residual_enzyme"), conditions, notes)
    if found.mean is None:
        return found
    return found.model_copy(update={"mean": found.mean / 1e6, "sd": None if found.sd is None else found.sd / 1e6})


def _batch_metric(values: dict[str, float]) -> BatchMetric:
    n = len(values)
    mean = statistics.fmean(values.values()) if n else None
    sd = statistics.stdev(values.values()) if n > 1 else None
    cv = None if sd is None or not mean else sd / abs(mean)
    within = None if cv is None else cv <= settings.CV_LIMIT
    status = (
        "not_reproducible_repeat_batches_needed" if n < settings.PRELIMINARY_BATCHES else "preliminary" if n < settings.MIN_BATCHES else "reproducible" if within else "not_reproducible_cv_above_limit"
    )
    return BatchMetric(values=values, n_batches=n, mean=mean, sd=sd, cv=cv, cv_within_limit=within, status=status)


def _batches(entries: list[AssayDataEntry], run_dir: str, request: HydrolysateProductionRequest) -> BatchVariability:
    lots = sorted({m.lot_id for e in entries if e.candidate_id == request.candidate_id and e.experiment.is_test_data == request.test_data for m in e.experiment.measurements})
    yields: dict[str, float] = {}
    dhs: dict[str, float] = {}
    potencies: dict[str, float] = {}
    for lot in lots:
        summaries = [s for s in summarize_set(entries, request.candidate_id, lot, request.test_data) if s.product_form is None]
        scratch: list[str] = []  # the lot's own notes are not the request lot's
        _, overall = _lot_yield(summaries, request, None, scratch)
        dh = _measured("degree_of_hydrolysis", _of(summaries, T.degree_of_hydrolysis), None, scratch)
        observed = _observed(run_dir, request.candidate_id, lot, request.marker_peptide, request.test_data)
        marker = _marker(request, summaries, None, scratch, observed)
        potency = _potency_value(request, marker, _effective_concentration(entries, request.candidate_id, lot, request.test_data, scratch))
        for store, value in ((yields, overall), (dhs, dh.mean), (potencies, potency)):
            if value is not None:
                store[lot] = value
    return BatchVariability(
        cv_limit=settings.CV_LIMIT, min_batches=settings.MIN_BATCHES, overall_yield_g_per_g=_batch_metric(yields), degree_of_hydrolysis_percent=_batch_metric(dhs), potency=_batch_metric(potencies)
    )


def _observed(run_dir: str, candidate_id: str, lot_id: str, peptide: str | None, test_data: bool) -> bool | None:
    if peptide is None:
        return None
    return any(e.sequence == peptide for p in _as_made(run_dir, candidate_id, test_data, lot_id) for e in p.entries)


def _as_made(run_dir: str, candidate_id: str, test_data: bool, lot_id: str | None = None):
    """The peptide lists of the lot as made (before any simulated digestion) in the data set read, QC not failed."""
    return [p for p in usable(read_peptide_lists(run_dir, candidate_id, lot_id), test_data) if p.digestion_state in ("none", "before")]


def _fingerprints(run_dir: str, candidate_id: str, test_data: bool) -> FingerprintSummary:
    lists = _as_made(run_dir, candidate_id, test_data)
    by_lot = {lot: [p for p in lists if p.lot_id == lot] for lot in sorted({p.lot_id for p in lists})}
    profiles = {lot: lot_profile(ps) for lot, ps in by_lot.items()}
    pairs = [PairSimilarity(lot_a=a, lot_b=b, cosine=cosine_similarity(profiles[a], profiles[b])) for a, b in combinations(profiles, 2)]
    return FingerprintSummary(
        lots=[LotFingerprint(lot_id=lot, n_runs=len(ps), n_peptides=len(profiles[lot])) for lot, ps in by_lot.items()], similarity=pairs,
        min_cosine=min((p.cosine for p in pairs), default=None), mean_cosine=statistics.fmean(p.cosine for p in pairs) if pairs else None,
    )


def _ratio_text(ratio_pct: float) -> str:
    return "0" if not ratio_pct else f"1:{100 / ratio_pct:.3g}"


def _cost(request: HydrolysateProductionRequest, condition: HydrolysisCondition, ingredient_mg: float | None, ingredient_label: str, ec_mg_per_ml: float | None) -> HydrolysateCost:
    enzymes = list(dict.fromkeys(e for stage in PATHWAYS[condition.pathway] for e in stage))
    unknown = sorted(set(request.enzyme_prices_per_g) - set(enzymes))
    if unknown:
        raise HydrolysateProductionError(f"{unknown} are not enzymes of the pathway {condition.pathway}; they are {enzymes}")
    protein_g = None if request.available_mass_mg is None else request.available_mass_mg / 1000
    protein_cost = _times(protein_g, request.protein_price_per_g)
    each = []
    for enzyme in enzymes:
        mass_g = _times(protein_g, condition.enzyme_ratio_pct / 100)  # the ratio is given to each enzyme
        how = (f"{mass_g:g} g = enzyme-to-substrate ratio {_ratio_text(condition.enzyme_ratio_pct)} x {protein_g:g} g protein (from condition)" if mass_g is not None
               else f"needs the substrate protein mass; ratio {_ratio_text(condition.enzyme_ratio_pct)} (from condition)")
        each.append(EnzymeCost(enzyme=enzyme, derivation=how, mass_g=_figure(mass_g), cost=_figure(_times(mass_g, request.enzyme_prices_per_g.get(enzyme)))))
    enzyme_mass = _plus(*(e.mass_g.value for e in each))
    enzyme_cost = _plus(*(e.cost.value for e in each))
    total = _plus(protein_cost, enzyme_cost)
    per_g = _over(total, None if ingredient_mg is None else ingredient_mg / 1000)
    dose = _times(per_g, request.serving_mass_g) if ec_mg_per_ml else None  # a dose is effective only once the effective concentration is known
    return HydrolysateCost(
        scope=COST_SCOPE, protein=_figure(protein_cost), enzymes=each, enzyme_mass_g=_figure(enzyme_mass), enzyme=_figure(enzyme_cost), total=_figure(total),
        per_g_dry_ingredient=_figure(per_g, ingredient_label), per_effective_dose=_figure(dose, ingredient_label, "ASSUMED"),  # the serving mass is the user's
    )


def produce_hydrolysate(run_dir: str, request: HydrolysateProductionRequest) -> HydrolysateProductionResult:
    """The assessment of one lot of one final hydrolysate, in one data set (real, or TEST DATA; never both). A measurement made for a product form is not used. Raises UnknownPeptide for a hydrolysate that is not a final hydrolysate of the run
    and HydrolysateProductionError for an experiment without measurements for the lot or enzyme prices for enzymes the pathway does not use."""
    if request.candidate_id not in _ranked_ids(run_dir):
        raise UnknownPeptide(request.candidate_id)
    condition = HydrolysisCondition(**read_conditions(run_dir)[request.candidate_id.rsplit("@", 1)[1]])
    notes: list[str] = []
    entries = assay_entries(run_dir, request.candidate_id)
    conditions = _experiment_conditions(entries, request.candidate_id, request.lot_id, request.experiment_id) if request.experiment_id else None
    every = summarize_set(entries, request.candidate_id, request.lot_id, request.test_data)
    summaries = [s for s in every if s.product_form is None]
    left_out = [i for s in every if s.product_form is not None for i in s.measurement_ids]
    if left_out:
        notes.append(f"Measurements made for a product form are not used: {', '.join(left_out)}")

    composition = read_composition(run_dir, request.candidate_id)
    dh = DegreeOfHydrolysis(
        measured_percent=_measured("degree_of_hydrolysis", _of(summaries, T.degree_of_hydrolysis), conditions, notes),
        predicted_percent=None if composition is None else 100 * composition["stage_dh"][-1],
        predicted_basis=None if composition is None else "PREDICTED", gap_threshold=settings.GAP_THRESHOLD,
    )
    dh.error_points, dh.relative_error, gap = compare(dh.measured_percent.mean, dh.predicted_percent)
    dh.prediction_flag = "prediction differs from measurement" if gap else None
    chain, overall = _lot_yield(summaries, request, conditions, notes)
    balance = _mass_balance(summaries, request, conditions, notes)
    part = lambda analyte, basis: _measured(f"composition ({analyte})", _of(summaries, T.composition, analyte=analyte, basis=basis), conditions, notes)  # noqa: E731
    comp = Composition(
        protein_content=part("protein", "dry"),
        moisture=part("moisture", "as_is"),
        ash=part("ash", "dry"),
        added_salt=_estimable(part("salt", "dry"), request.added_salt_estimate),
        residual_enzyme=_estimable(_residual_enzyme(summaries, conditions, notes), request.residual_enzyme_estimate),
    )
    ec = _effective_concentration([e for e in entries if request.experiment_id in (None, e.experiment.id)], request.candidate_id, request.lot_id, request.test_data, notes)
    if ec.measured.mean is None:
        notes.append("cost per effective dose: no effective concentration")
    observed = _observed(run_dir, request.candidate_id, request.lot_id, request.marker_peptide, request.test_data)
    marker = _marker(request, summaries, conditions, notes, observed)
    value = _potency_value(request, marker, ec)
    potency = Potency(
        specification=request.potency_spec, unit="mg/g" if request.potency_spec == "marker_peptide" else DOSES_UNIT, value=_figure(value, "MEASURED"), marker_peptide=request.marker_peptide, marker_observed=observed,
        marker_content_mg_per_g=marker, effective_concentration=ec,
    )
    serving_mg = None if request.serving_mass_g is None else request.serving_mass_g * 1000
    serving = Serving(
        serving_mass_g=request.serving_mass_g, dissolving_volume_ml=request.dissolving_volume_ml, resulting_mg_per_ml=_over(serving_mg, request.dissolving_volume_ml),
        effective_concentration_mg_per_ml=ec.measured.mean, note=INDICATIVE,
    )
    return HydrolysateProductionResult(
        request=request, degree_of_hydrolysis=dh, yield_chain=chain, mass_balance=balance, composition=comp, potency=potency, serving=serving,
        cost=_cost(request, condition, chain.dry_ingredient_mg.value, chain.dry_ingredient_mg.basis or "MEASURED", ec.measured.mean), batches=_batches(entries, run_dir, request),
        fingerprint=_fingerprints(run_dir, request.candidate_id, request.test_data), notes=notes,
    )
