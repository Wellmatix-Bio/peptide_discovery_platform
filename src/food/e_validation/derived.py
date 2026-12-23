"""Values worked out from the measurements of a hydrolysate, per lot, then aggregated across lots like any measurement (lot value, mean of lots M, SD between lots, CV, confidence).

Each carries the measurements it came from and the method. A value is None for a lot that lacks an input; nothing is defaulted.
"""

from __future__ import annotations

import math
import statistics
from itertools import combinations
from typing import Literal

from pydantic import BaseModel, Field

from food.e_validation import settings
from food.e_validation.peptide_list import PeptideList, cosine_similarity, lot_profile, usable
from food.e_validation.stage import MeasurementSummary, lot_confidence, summarize
from food.shared.module_entities import AssayDataEntry, Measurement, MeasurementType as T

CONCENTRATION_TO_MG_PER_ML = {"mg/mL": 1.0, "ug/mL": 0.001}  # molar units cannot be turned into mg/mL without a molar mass


class EcFit(BaseModel):
    """How one lot's effective concentration was found."""

    derivation: Literal["EC50", "minimum_effective_concentration"]
    n_concentrations: int
    r_squared: float | None = Field(default=None, description="EC50 only: fit quality.")
    ec50_in_tested_range: bool | None = None
    alpha: float | None = Field(default=None, description="Minimum effective concentration only.")


class DerivedValue(BaseModel):
    candidate_id: str
    name: Literal["yield_chain", "mass_balance_closure", "marker_retention", "effective_concentration", "fingerprint_similarity"]
    variant: str | None = Field(description="marker_retention: the marker. effective_concentration: EC50 or minimum_effective_concentration (never averaged together). fingerprint_similarity: the digestion state.")
    unit: str
    test_data: bool
    label: Literal["MEASURED", "OBSERVED"] = Field(description="The weakest label of its inputs.")
    method: str
    per_lot: dict[str, float | None]
    lot_count: int
    mean: float | None = Field(description="M: the mean of the lot values (fingerprint_similarity: the mean of the pairs).")
    sd_between: float | None
    cv: float | None
    minimum: float | None = Field(default=None, description="fingerprint_similarity: the lowest pair.")
    confidence: Literal["UNKNOWN", "LOW", "MEDIUM", "HIGH"]
    source_ids: dict[str, list[str]] = Field(default_factory=dict, description="By lot: the measurements the value came from.")
    fits: dict[str, EcFit] = Field(default_factory=dict, description="effective_concentration, by lot.")
    notes: list[str] = Field(default_factory=list)


def _one(summaries: list[MeasurementSummary], type_: T, **match) -> MeasurementSummary | None:
    found = [s for s in summaries if s.type == type_ and all(getattr(s, k) == v for k, v in match.items())]
    return found[0] if len(found) == 1 else None


def _batch(rows: dict[str, tuple[float | None, list[str]]]) -> dict:
    values = [v for v, _ in rows.values() if v is not None]
    mean = statistics.fmean(values) if values else None
    sd = statistics.stdev(values) if len(values) > 1 else None
    cv = None if sd is None or not mean else sd / abs(mean)
    confidence, note = lot_confidence(len(values), cv)
    return dict(per_lot={lot: v for lot, (v, _) in rows.items()}, lot_count=len(values), mean=mean, sd_between=sd, cv=cv, confidence=confidence, source_ids={lot: ids for lot, (_, ids) in rows.items() if ids}, notes=[note] if note else [])


def _lots(entries: list[AssayDataEntry], candidate_id: str) -> list[str]:
    return sorted({m.lot_id for e in entries if e.candidate_id == candidate_id for m in e.experiment.measurements})


def _yield_and_closure(summaries: list[MeasurementSummary], applied: bool | None = None) -> tuple[tuple[float | None, list[str]], tuple[float | None, list[str]], bool]:
    fractionated = applied if applied is not None else any(s.process_step == "fractionation" for s in summaries)  # not told: a value entered for it means it was done
    rec = {k: _one(summaries, T.process_recovery, process_step=k) for k in ("solubilization", "fractionation", "drying")}
    need = ["solubilization", "drying"] + (["fractionation"] if fractionated else [])
    ids = [i for k in need if rec[k] for i in rec[k].measurement_ids]
    chain = None if any(rec[k] is None for k in need) else math.prod(rec[k].mean for k in need)
    mass = {k: _one(summaries, T.process_mass, process_step=k, basis="dry") for k in ("input", "ingredient", "solubilization", "fractionation", "drying")}
    need_m = ["input", "ingredient", "solubilization", "drying"] + (["fractionation"] if fractionated else [])
    ids_m = [i for k in need_m if mass[k] for i in mass[k].measurement_ids]
    closure = None
    if all(mass[k] is not None for k in need_m) and mass["input"].mean > 0:
        closure = sum(mass[k].mean for k in need_m if k != "input") / mass["input"].mean
    return (chain, ids), (closure, ids_m), fractionated


def _retention(summaries: list[MeasurementSummary]) -> dict[str, tuple[float | None, list[str]]]:
    out: dict[str, tuple[float | None, list[str]]] = {}
    for analyte in sorted({s.analyte for s in summaries if s.type == T.marker_content}):
        states: dict[str, dict[tuple, MeasurementSummary]] = {"before": {}, "after": {}}
        for s in summaries:
            if s.type == T.marker_content and s.analyte == analyte and s.conditions.digestion_state in states:
                states[s.conditions.digestion_state][(s.basis, s.product_form, s.conditions.model_copy(update={"digestion_state": None}).model_dump_json())] = s
        for key in sorted(set(states["before"]) & set(states["after"]), key=str):
            before, after = states["before"][key], states["after"][key]
            out[analyte] = (after.mean / before.mean if before.mean > 0 else None, before.measurement_ids + after.measurement_ids)
    return out


EC_METHOD = {
    "EC50": "4-parameter logistic fit of the GLP-1 series (EC50)",
    "minimum_effective_concentration": f"lowest concentration significantly above the vehicle (Dunnett's test, alpha {settings.ALPHA}) and at least {settings.MEC_FOLD_OVER_VEHICLE:g} x the vehicle mean",
}


def _where(test: bool) -> str:
    return "TEST DATA" if test else "real data"


def _effective_concentration(entries: list[AssayDataEntry], candidate_id: str, lot: str, test: bool) -> tuple[float | None, list[str], EcFit | None, str | None]:
    """The 4-parameter logistic EC50 of the lot's GLP-1 series (mg/mL), else the minimum effective concentration; None, with the specific reason, when neither can be had. The reason is also given when the lot has no series at all."""
    every = [(m, e.experiment) for e in entries if e.candidate_id == candidate_id for m in e.experiment.measurements if m.type == T.glp1_secretion]
    replaced = {m.replaces for m, _ in every if m.replaces}
    rows = [(m, x) for m, x in every if m.lot_id == lot and x.is_test_data == test and m.qc_status != "failed" and m.measurement_id not in replaced]
    if not rows:
        same = [m for m, x in every if m.lot_id == lot and x.is_test_data == test]
        elsewhere = sorted({f"lot {m.lot_id} ({_where(x.is_test_data)})" for m, x in every if m.measurement_id not in replaced} - {f"lot {lot} ({_where(test)})"})
        why = "all GLP-1 measurements of this lot have QC failed" if same else "no GLP-1 measurements"
        if not same and elsewhere:
            why += f" for lot {lot} in {_where(test)}; GLP-1 measurements exist for: {', '.join(elsewhere)}"
        return None, [], None, why
    units = {m.unit for m, _ in rows}
    if len(units) > 1:
        return None, [], None, f"GLP-1 readings of the lot are in {sorted(units)}; one series needs one unit"
    ids = [m.measurement_id for m, _ in rows]
    by_conc: dict[float, list[Measurement]] = {}
    for m, _ in rows:
        factor = CONCENTRATION_TO_MG_PER_ML.get(m.conditions.concentration_unit or "")
        if factor is None or m.conditions.concentration is None:
            return None, ids, None, "concentrations must be in mg/mL or ug/mL to give an effective concentration in mg/mL"
        by_conc.setdefault(m.conditions.concentration * factor, []).append(m)
    experiments = {id(x): x for _, x in rows}.values()
    vehicle = [c.value for x in experiments for c in x.controls if c.role == "vehicle"]
    positive = [c.value for x in experiments for c in x.controls if c.role == "positive"]
    if not vehicle or not positive or statistics.fmean(positive) <= statistics.fmean(vehicle):
        return None, ids, None, "controls missing or QC failed (a vehicle and a positive control above it are needed)"
    low = sorted(c for c, ms in by_conc.items() if any(m.assay and m.assay.viability_pct is not None and m.assay.viability_pct < settings.VIABILITY_THRESHOLD_PCT for m in ms))
    unrecorded = sorted(c for c, ms in by_conc.items() if any(not m.assay or m.assay.viability_pct is None for m in ms) and c not in low)
    viable = {c: ms for c, ms in by_conc.items() if c not in low and c not in unrecorded}
    reasons = []
    if low:
        reasons.append(f"viability below threshold ({settings.VIABILITY_THRESHOLD_PCT:g} %) at: {', '.join(f'{c:g}' for c in low)} mg/mL")
    if unrecorded:
        reasons.append(f"viability not recorded at: {', '.join(f'{c:g}' for c in unrecorded)} mg/mL")
    if not viable:
        return None, ids, None, "; ".join(reasons)
    floor = settings.MEC_FOLD_OVER_VEHICLE * statistics.fmean(vehicle)
    if len(viable) >= settings.MIN_EC_CONCENTRATIONS:
        fit = _logistic(viable)
        if fit is None:
            reasons.append("the 4-parameter fit for an EC50 did not converge")
        elif not min(viable) <= fit[0] <= max(viable):
            reasons.append(f"the EC50 ({fit[0]:g} mg/mL) lies outside the tested range ({min(viable):g} to {max(viable):g} mg/mL)")
        elif not any(statistics.fmean(m.value for m in ms) >= floor for ms in viable.values()):
            reasons.append(f"no concentration reaches {settings.MEC_FOLD_OVER_VEHICLE:g} x the vehicle mean: the series shows no response")
        else:
            return fit[0], ids, EcFit(derivation="EC50", n_concentrations=len(viable), r_squared=fit[1], ec50_in_tested_range=True), None
    else:
        reasons.append(f"needs >= {settings.MIN_EC_CONCENTRATIONS} concentrations for an EC50 (have {len(viable)})")
    fewest = min(len(ms) for ms in viable.values())
    if fewest < 2:
        reasons.append(f"needs replicate readings per concentration for the minimum effective concentration (have {fewest})")
        return None, ids, None, "; ".join(reasons)
    if len(vehicle) < 2:
        reasons.append("the minimum effective concentration needs at least two vehicle readings")
        return None, ids, None, "; ".join(reasons)
    from scipy import stats  # lazy: scipy is not needed to read the models

    concentrations = sorted(viable)
    try:  # one family: every concentration against the vehicle, the p-values corrected for comparing several
        p_values = stats.dunnett(*([m.value for m in viable[c]] for c in concentrations), control=vehicle, alternative="greater").pvalue
    except ValueError as exc:
        reasons.append(f"Dunnett's test could not be run: {exc}")
        return None, ids, None, "; ".join(reasons)
    for c, p in zip(concentrations, p_values):
        if p < settings.ALPHA and statistics.fmean(m.value for m in viable[c]) >= floor:
            return c, ids, EcFit(derivation="minimum_effective_concentration", n_concentrations=len(viable), alpha=settings.ALPHA), None
    reasons.append(f"no concentration significantly above vehicle (Dunnett's test, alpha {settings.ALPHA}) and at least {settings.MEC_FOLD_OVER_VEHICLE:g} x the vehicle mean")
    return None, ids, None, "; ".join(reasons)


def _logistic(viable: dict[float, list[Measurement]]) -> tuple[float, float] | None:
    import numpy as np
    from scipy.optimize import curve_fit  # lazy

    x = np.array([c for c, ms in viable.items() for _ in ms])
    y = np.array([m.value for ms in viable.values() for m in ms])

    def f(c, bottom, top, ec50, hill):
        return bottom + (top - bottom) / (1 + (ec50 / c) ** hill)

    try:
        p, _ = curve_fit(f, x, y, p0=[y.min(), y.max(), float(np.median(x)), 1.0], bounds=([-np.inf, -np.inf, 1e-12, 0.1], [np.inf, np.inf, np.inf, 10.0]), maxfev=20000)
    except (RuntimeError, ValueError):
        return None
    total = float(((y - y.mean()) ** 2).sum())
    r2 = 1 - float(((y - f(x, *p)) ** 2).sum()) / total if total else None
    return float(p[2]), r2


def _similarity(lists: list[PeptideList], candidate_id: str, test: bool) -> list[DerivedValue]:
    out = []
    for state in ("none", "before", "after"):
        mine = [p for p in usable(lists, test_data=test) if p.candidate_id == candidate_id and p.is_test_data == test and p.digestion_state == state]
        profiles = {lot: lot_profile([p for p in mine if p.lot_id == lot]) for lot in sorted({p.lot_id for p in mine})}
        if len(profiles) < 2:
            continue
        pairs = [cosine_similarity(profiles[a], profiles[b]) for a, b in combinations(profiles, 2)]
        confidence, note = lot_confidence(len(profiles), 0.0)  # no CV rule for a similarity: the number of lots decides
        out.append(
            DerivedValue(
                candidate_id=candidate_id, name="fingerprint_similarity", variant=state, unit="cosine", test_data=test, label="OBSERVED", method="cosine similarity of the lots' mean abundance profiles over exact sequence matches",
                per_lot={}, lot_count=len(profiles), mean=statistics.fmean(pairs), sd_between=None, cv=None, minimum=min(pairs), confidence=confidence, source_ids={lot: [p.id for p in mine if p.lot_id == lot] for lot in profiles},
            )
        )
    return out


def derived_values(entries: list[AssayDataEntry], lists: list[PeptideList], candidate_id: str, include_test_data: bool = True, fractionation_applied: bool | None = None) -> list[DerivedValue]:
    """The derived values of a hydrolysate across its lots. `fractionation_applied` says whether fractionation was done; unset, it counts as done when the lot has a value for it. A skipped step counts as 1 (recovery) and 0 (loss). Real and test data are separate rows."""
    rows: list[DerivedValue] = []
    for test in (False, True):
        if test and not include_test_data:
            continue
        lots = _lots([e for e in entries if e.experiment.is_test_data == test], candidate_id)
        chain: dict[str, tuple] = {}
        closure: dict[str, tuple] = {}
        retention: dict[str, dict[str, tuple]] = {}
        ec: dict[str, dict[str, tuple]] = {}
        notes: dict[str, list[str]] = {}
        for lot in lots:
            summaries = [s for s in summarize(entries, candidate_id, lot, include_test_data=True) if s.is_test_data == test]
            chain[lot], closure[lot], fractionated = _yield_and_closure(summaries, fractionation_applied)
            if not fractionated and chain[lot][0] is not None:
                notes.setdefault("yield_chain", []).append(f"lot {lot}: fractionation not applied (counted as 1)")
            for analyte, v in _retention(summaries).items():
                retention.setdefault(analyte, {})[lot] = v
            value, ids, fit, why = _effective_concentration(entries, candidate_id, lot, test)
            if fit is not None or why is not None:
                variant = fit.derivation if fit else "unavailable"
                ec.setdefault(variant, {})[lot] = (value, ids, fit, why)
        common = dict(candidate_id=candidate_id, test_data=test, label="MEASURED")
        for name, unit, method, by_lot in (
            ("yield_chain", "g ingredient per g substrate", "soluble recovery x fractionation recovery x drying recovery (skipped fractionation = 1)", chain),
            ("mass_balance_closure", "fraction", "(ingredient + pellet + retentate + drying loss) / input, dry basis; None when a stream is missing", closure),
        ):
            if any(v[0] is not None or v[1] for v in by_lot.values()):
                batch = _batch(by_lot)
                rows.append(DerivedValue(name=name, variant=None, unit=unit, method=method, **common, **{**batch, "notes": batch["notes"] + notes.get(name, [])}))
        for analyte, by_lot in sorted(retention.items()):
            rows.append(DerivedValue(name="marker_retention", variant=analyte, unit="fraction", method="marker_content after digestion / before digestion, same conditions otherwise", **common, **_batch(by_lot)))
        for variant, by_lot in sorted(ec.items()):
            batch = _batch({lot: (v[0], v[1]) for lot, v in by_lot.items()})
            method = EC_METHOD.get(variant, "not derived")
            rows.append(DerivedValue(name="effective_concentration", variant=None if variant == "unavailable" else variant, unit="mg/mL", method=method, **common, **{**batch, "notes": batch["notes"] + [f"lot {lot}: {v[3]}" for lot, v in by_lot.items() if v[3]]}, fits={lot: v[2] for lot, v in by_lot.items() if v[2]}))
        rows += _similarity(lists, candidate_id, test)
    return rows
