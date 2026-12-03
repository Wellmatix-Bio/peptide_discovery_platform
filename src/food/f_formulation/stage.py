"""Formulation arithmetic (loading, tablets, capsules, beverage, powder), solubility feasibility, charge, isoelectric point and sequence liabilities.

Units: masses in mg, volumes in mL, concentrations in mg/mL, loadings and fractions in percent, temperatures in deg C.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, is_dataclass

from Bio.SeqUtils.IsoelectricPoint import negative_pKs, pKcterminal, pKnterminal, positive_pKs

UNKNOWN = "UNKNOWN"
UNDEFINED = "UNDEFINED"
UNSUPPORTED_MODIFICATION = "UNSUPPORTED_MODIFICATION"

# MARK: HYDROLYSATE
# PURIFIED_PEPTIDE, HYDROLYSATE = "purified_peptide", "hydrolysate"
# INGREDIENT_TYPES = (PURIFIED_PEPTIDE, HYDROLYSATE)
PURIFIED_PEPTIDE = "purified_peptide"
INGREDIENT_TYPES = (PURIFIED_PEPTIDE,)

FEASIBLE, EXCEEDS_MAXIMUM = "FEASIBLE", "EXCEEDS_MAXIMUM"  # ingredient loading against the maximum
CALCULATED, MEASURED_PLUS_CALCULATED, PREDICTED, SEQUENCE_SCREEN = "CALCULATED", "MEASURED_PLUS_CALCULATED", "PREDICTED", "SEQUENCE_SCREEN"

WITHIN_MEASURED_LIMIT, EXCEEDS_MEASURED_LIMIT = "Within measured limit", "Exceeds measured limit"
QUALITATIVELY_FAVORABLE, POTENTIAL_LIMITATION = "Qualitatively favorable", "Potential solubility limitation"
SOLUBILITY_VERIFICATION = "Formulation-specific solubility verification"  # always required: a solubility is only valid for the pH and temperature it was measured at

N_TERMINAL_MODIFICATIONS = ("FREE", "ACETYLATED", "FORMYLATED", "PYROGLUTAMATE")
C_TERMINAL_MODIFICATIONS = ("FREE", "AMIDATED", "METHYL_ESTER")
PROFILE_PHS = tuple(range(0, 15))  # pH-charge profile, one point per pH unit
REPORT_PHS = (4, 7, 10)
PI_TOLERANCE = 0.001
OXIDATION_RESIDUES = "MCWYH"
PRIORITY_DEAMIDATION_NEXT = "GSTH"  # N followed by G, S, T or H
STANDARD_RESIDUES = set("ACDEFGHIKLMNPQRSTVWY")


def _positive(value: float, name: str) -> float:
    if not value > 0:
        raise ValueError(f"{name} must be > 0")
    return value


def _loading_percent(value: float, name: str) -> float:
    if not 0 < value <= 100:
        raise ValueError(f"{name} must be in (0, 100]")
    return value


def _count(dose: float, capacity: float) -> int:
    return max(1, math.ceil(round(dose / capacity, 9)))  # rounding keeps 400/200 at 2, not 3, when the division is a hair above 2


# 1. Ingredient loading

@dataclass(frozen=True)
class IngredientLoading:
    ingredient_type: str
    loading_pct: float
    remaining_mass: float
    feasibility: str
    evidence_type: str


def ingredient_loading(ingredient_type: str, dose: float, total_mass: float, max_loading_pct: float) -> IngredientLoading:
    """Loading (%) = ingredient mass / total tablet mass x 100; feasible when it does not exceed the maximum loading."""
    if ingredient_type not in INGREDIENT_TYPES:
        raise ValueError(f"ingredient_type must be one of {INGREDIENT_TYPES}")
    _positive(dose, "dose"), _positive(total_mass, "total_mass"), _loading_percent(max_loading_pct, "max_loading_pct")
    loading = dose / total_mass * 100
    return IngredientLoading(ingredient_type, loading, total_mass - dose, FEASIBLE if loading <= max_loading_pct else EXCEEDS_MAXIMUM, CALCULATED)


# 2. Tablet count

@dataclass(frozen=True)
class TabletCount:
    max_ingredient_per_tablet: float
    tablet_count: int
    ingredient_per_tablet: float
    actual_loading_pct: float
    remaining_mass_per_tablet: float
    total_serving_mass: float
    evidence_type: str


def tablet_count(dose: float, tablet_mass: float, max_loading_pct: float) -> TabletCount:
    """The fewest tablets whose combined capacity (tablet mass x maximum loading) holds the dose; the dose is split equally between them."""
    _positive(dose, "dose"), _positive(tablet_mass, "tablet_mass"), _loading_percent(max_loading_pct, "max_loading_pct")
    capacity = tablet_mass * max_loading_pct / 100
    n = _count(dose, capacity)
    per_tablet = dose / n
    return TabletCount(capacity, n, per_tablet, per_tablet / tablet_mass * 100, tablet_mass - per_tablet, n * tablet_mass, CALCULATED)


# 3. Capsule count

@dataclass(frozen=True)
class CapsuleCount:
    max_powder_capacity: float
    max_ingredient_capacity: float
    capsule_count: int
    ingredient_per_capsule: float
    excipient_per_capsule: float
    powder_fill_per_capsule: float
    evidence_type: str


def capsule_count(dose: float, capsule_volume: float, bulk_density: float, loading_pct: float) -> CapsuleCount:
    """Powder capacity = internal volume (mL) x bulk density (mg/mL); ingredient capacity = powder capacity x the ingredient's share of the blend (`loading_pct`)."""
    _positive(dose, "dose"), _positive(capsule_volume, "capsule_volume"), _positive(bulk_density, "bulk_density"), _loading_percent(loading_pct, "loading_pct")
    powder = capsule_volume * bulk_density
    capacity = powder * loading_pct / 100
    n = _count(dose, capacity)
    per_capsule = dose / n
    fill = per_capsule / (loading_pct / 100)  # the blend that carries that much ingredient
    return CapsuleCount(powder, capacity, n, per_capsule, fill - per_capsule, fill, CALCULATED)


# 4 and 6. Solubility feasibility, beverage concentration

@dataclass(frozen=True)
class MeasuredSolubility:
    mg_per_ml: float
    ph: float
    temperature_c: float


@dataclass(frozen=True)
class SolubilityFeasibility:
    required_concentration: float  # mg/mL
    solubility_limit: float | str  # mg/mL, UNKNOWN without a measurement at the formulation's pH and temperature
    margin: float | str  # limit - required
    capacity_utilization: float | str  # required / limit
    min_liquid_volume: float | str  # mL
    max_soluble_mass: float | str  # mg
    feasibility: str
    evidence_type: str
    further_testing: str


def solubility_feasibility(dose: float, volume: float, ph: float, temperature_c: float, measured: MeasuredSolubility | None = None,
                           predicted_soluble: bool | None = None) -> SolubilityFeasibility:
    """A measurement counts only when it was made at exactly the formulation's pH and temperature; otherwise the prediction (soluble or not) gives a qualitative answer, else UNKNOWN."""
    _positive(dose, "dose"), _positive(volume, "volume")
    required = dose / volume
    if measured is not None and (measured.ph, measured.temperature_c) == (ph, temperature_c):
        limit = _positive(measured.mg_per_ml, "measured solubility")
        status = WITHIN_MEASURED_LIMIT if required <= limit else EXCEEDS_MEASURED_LIMIT
        return SolubilityFeasibility(required, limit, limit - required, required / limit, dose / limit, limit * volume, status, MEASURED_PLUS_CALCULATED, SOLUBILITY_VERIFICATION)
    if predicted_soluble is None:
        return SolubilityFeasibility(required, UNKNOWN, UNKNOWN, UNKNOWN, UNKNOWN, UNKNOWN, UNKNOWN, UNKNOWN, SOLUBILITY_VERIFICATION)
    status = QUALITATIVELY_FAVORABLE if predicted_soluble else POTENTIAL_LIMITATION
    return SolubilityFeasibility(required, UNKNOWN, UNKNOWN, UNKNOWN, UNKNOWN, UNKNOWN, status, PREDICTED, SOLUBILITY_VERIFICATION)


@dataclass(frozen=True)
class BeverageConcentration:
    required_concentration: float  # mg/mL
    concentration_pct_wv: float  # g per 100 mL
    solubility: SolubilityFeasibility


def beverage_concentration(dose: float, volume: float, ph: float, temperature_c: float, measured: MeasuredSolubility | None = None,
                           predicted_soluble: bool | None = None) -> BeverageConcentration:
    """Concentration and % w/v are always calculable; the solubility fields are UNKNOWN without a measurement at the formulation's pH and temperature (or a prediction)."""
    result = solubility_feasibility(dose, volume, ph, temperature_c, measured, predicted_soluble)
    return BeverageConcentration(result.required_concentration, dose / volume / 10, result)  # mg/mL / 10 = g/100 mL


# 5. Powder composition

@dataclass(frozen=True)
class PowderComposition:
    total_mass: float
    ingredient_loading_pct: float
    filler_pct: float
    flavoring_pct: float
    sweetener_pct: float
    total_excipient_mass: float
    reconstituted_concentration: float  # mg/mL
    evidence_type: str


def powder_composition(ingredient_mass: float, filler: float, flavoring: float, sweetener: float, reconstitution_volume: float) -> PowderComposition:
    """M_total = sum of the component masses; each component's percentage is its mass / M_total x 100. Excipients may be 0."""
    _positive(ingredient_mass, "ingredient_mass"), _positive(reconstitution_volume, "reconstitution_volume")
    if min(filler, flavoring, sweetener) < 0:
        raise ValueError("filler, flavoring and sweetener must be >= 0")
    excipients = filler + flavoring + sweetener
    total = ingredient_mass + excipients
    return PowderComposition(total, ingredient_mass / total * 100, filler / total * 100, flavoring / total * 100, sweetener / total * 100, excipients,
                             ingredient_mass / reconstitution_volume, CALCULATED)


# 7. Predicted solubility (the Module C model)

def predict_solubility(sequences: list[str], feature_extractor) -> dict[str, dict]:
    """The Module C solubility model (P(soluble in ultrapure water), label at 0.5): {sequence: {score, label, applicability, detail}}; a sequence it cannot score is left out."""
    from food.c_discovery.screening.adapters import Solubility

    return Solubility(feature_extractor).predict(sequences)


# 8 and 9. Net charge, charge profile, isoelectric point

def net_charge_at_ph(sequence: str, ph: float, n_terminus: str = "FREE", c_terminus: str = "FREE") -> float:
    """Henderson-Hasselbalch charge: sum of the fractional charges of the ionizable groups (K, R, H and a free N-terminus; D, E, C, Y and a free C-terminus).

    A modified terminus carries no charge. PYROGLUTAMATE needs a first residue Q or E and also removes that residue's side chain. Raises ValueError for an unsupported modification or residue.
    """
    if n_terminus not in N_TERMINAL_MODIFICATIONS or c_terminus not in C_TERMINAL_MODIFICATIONS:
        raise ValueError(UNSUPPORTED_MODIFICATION)
    if not sequence or not set(sequence) <= STANDARD_RESIDUES:
        raise ValueError("sequence must be non-empty and use the 20 standard amino acids")
    if n_terminus == "PYROGLUTAMATE" and sequence[0] not in "QE":
        raise ValueError(UNSUPPORTED_MODIFICATION)
    pyro = n_terminus == "PYROGLUTAMATE"
    positive = [positive_pKs[a] for a in sequence if a in "KRH"]
    negative = [negative_pKs[a] for i, a in enumerate(sequence) if a in "DECY" and not (pyro and i == 0)]
    if n_terminus == "FREE":
        positive.append(pKnterminal.get(sequence[0], positive_pKs["Nterm"]))
    if c_terminus == "FREE":
        negative.append(pKcterminal.get(sequence[-1], negative_pKs["Cterm"]))
    return sum(1 / (1 + 10 ** (ph - pk)) for pk in positive) - sum(1 / (1 + 10 ** (pk - ph)) for pk in negative)


@dataclass(frozen=True)
class ChargeProfile:
    modification_check: str  # OK or UNSUPPORTED_MODIFICATION
    charge_at_report_phs: dict[int, float]  # pH 4, 7, 10
    formulation_ph: float
    charge_at_formulation_ph: float | None
    charge_state: str | None  # POSITIVE, NEGATIVE or NEUTRAL
    profile: dict[int, float]  # pH 0..14
    evidence_type: str


def charge_profile(sequence: str, formulation_ph: float, n_terminus: str = "FREE", c_terminus: str = "FREE") -> ChargeProfile:
    try:
        at = lambda ph: net_charge_at_ph(sequence, ph, n_terminus, c_terminus)  # noqa: E731
        at_formulation = at(formulation_ph)
    except ValueError as exc:
        if str(exc) != UNSUPPORTED_MODIFICATION:
            raise
        return ChargeProfile(UNSUPPORTED_MODIFICATION, {}, formulation_ph, None, None, {}, CALCULATED)
    state = "POSITIVE" if round(at_formulation, 3) > 0 else "NEGATIVE" if round(at_formulation, 3) < 0 else "NEUTRAL"
    return ChargeProfile("OK", {ph: at(ph) for ph in REPORT_PHS}, formulation_ph, at_formulation, state, {ph: at(ph) for ph in PROFILE_PHS}, CALCULATED)


def isoelectric_point(sequence: str, n_terminus: str = "FREE", c_terminus: str = "FREE") -> float | str:
    """pH of zero net charge by bisection on pH 0-14 until the interval is under 0.001. UNDEFINED when the charge does not change sign on 0-14; UNSUPPORTED_MODIFICATION for a bad terminus."""
    try:
        low, high = 0.0, 14.0
        if not (net_charge_at_ph(sequence, low, n_terminus, c_terminus) > 0 > net_charge_at_ph(sequence, high, n_terminus, c_terminus)):
            return UNDEFINED
        while high - low >= PI_TOLERANCE:
            mid = (low + high) / 2
            if net_charge_at_ph(sequence, mid, n_terminus, c_terminus) > 0:
                low = mid
            else:
                high = mid
    except ValueError as exc:
        if str(exc) != UNSUPPORTED_MODIFICATION:
            raise
        return UNSUPPORTED_MODIFICATION
    return (low + high) / 2


# 10 and 11. Sequence liabilities (preliminary screens, not calibrated risks)

@dataclass(frozen=True)
class OxidationLiabilities:
    detected: bool
    positions: tuple[str, ...]  # residue and 1-based position, e.g. M4
    flagged_count: int
    flagged_fraction: float
    methionine_count: int
    cysteine_count: int
    actual_oxidation_rate: str  # UNKNOWN: a sequence scan has no kinetics
    evidence_type: str


def oxidation_liabilities(sequence: str) -> OxidationLiabilities:
    """Flags every M, C, W, Y and H; the formulation pH and the processing, oxygen and light exposure do not change the scan."""
    if not sequence:
        raise ValueError("empty sequence")
    positions = tuple(f"{a}{i}" for i, a in enumerate(sequence, 1) if a in OXIDATION_RESIDUES)
    return OxidationLiabilities(bool(positions), positions, len(positions), len(positions) / len(sequence), sequence.count("M"), sequence.count("C"), UNKNOWN, SEQUENCE_SCREEN)


@dataclass(frozen=True)
class DeamidationLiabilities:
    detected: bool
    positions: tuple[str, ...]  # N and Q residues, e.g. N3
    priority_motifs: tuple[str, ...]  # NG, NS, NT, NH with the position of the N, e.g. NG3
    susceptible_count: int
    priority_alert_count: int
    susceptible_fraction: float
    actual_degradation_rate: str
    evidence_type: str


def deamidation_liabilities(sequence: str) -> DeamidationLiabilities:
    """Every N and Q is a general alert; an N followed by G, S, T or H is a priority alert."""
    if not sequence:
        raise ValueError("empty sequence")
    positions = tuple(f"{a}{i}" for i, a in enumerate(sequence, 1) if a in "NQ")
    priority = tuple(f"{sequence[i:i + 2]}{i + 1}" for i in range(len(sequence) - 1) if sequence[i] == "N" and sequence[i + 1] in PRIORITY_DEAMIDATION_NEXT)
    return DeamidationLiabilities(bool(positions), positions, priority, len(positions), len(priority), len(positions) / len(sequence), UNKNOWN, SEQUENCE_SCREEN)


# 12. Assessment of a whole formulation

def _section(required: dict, compute) -> dict:
    """One calculation on its own: MISSING_INPUT when a required input is None, INVALID_INPUT when a function refuses a value, else OK with the result."""
    missing = [name for name, value in required.items() if value is None]
    if missing:
        return {"status": "MISSING_INPUT", "missing": missing}
    try:
        result = compute()
    except ValueError as exc:
        return {"status": "INVALID_INPUT", "error": str(exc)}
    return {**(asdict(result) if is_dataclass(result) else {"value": result}), "status": "OK"}


def _solubility_prediction(screening: dict) -> bool | None:
    label = (screening.get("solubility") or {}).get("label")
    return True if label == "predicted_soluble" else False if label == "predicted_insoluble" else None


@dataclass(frozen=True)
class PeptideDelivery:
    ingredient_dose_mg: float  # the mass of the ingredient per serving
    peptide_content_pct: float  # of the ingredient's mass: the purified peptide's purity
    target_peptide_dose_mg: float  # the mass of the target peptide in that dose
    ingredient_mg_per_mg_peptide: float | None  # None when the content is 0
    basis: str  # MEASURED; ENTERED (a purity as entered, not verified); or the basis of the content Module D calculated (THEORETICAL, ASSUMED, MEASURED_INPUTS)


def peptide_delivery(dose_mg: float, peptide_content_pct: float, basis: str) -> PeptideDelivery:
    """The target peptide per serving: ingredient dose x content / 100 (200 mg of an ingredient with 80% peptide delivers 160 mg). Raises ValueError for a negative dose or a content outside 0 to 100."""
    if dose_mg < 0 or not 0 <= peptide_content_pct <= 100:
        raise ValueError("dose_mg must be >= 0 and peptide_content_pct between 0 and 100")
    return PeptideDelivery(dose_mg, peptide_content_pct, dose_mg * peptide_content_pct / 100, 100 / peptide_content_pct if peptide_content_pct else None, basis)


def purity_content_pct(purity: float) -> float:
    """A purified peptide's content in percent of the ingredient: its purity, a fraction above 0 and up to 1, x 100."""
    if not 0 < purity <= 1:
        raise ValueError("purity must be a fraction above 0 and up to 1")
    return purity * 100


def _measured_solubility(measurements: dict) -> MeasuredSolubility | None:
    value, ph, temperature = (measurements.get(k) for k in ("solubility_mg_per_ml", "ph", "temperature_c"))
    return None if None in (value, ph, temperature) else MeasuredSolubility(value, ph, temperature)


# MARK: HYDROLYSATE
# SCOPE_INGREDIENT, SCOPE_TARGET_PEPTIDE = "ingredient", "target_peptide_only"  # what a sequence-based result describes: a purified peptide ingredient is the peptide; a hydrolysate is a mixture
SCOPE_INGREDIENT = "ingredient"  # what a sequence-based result describes: the purified peptide ingredient
MATRIX_COLUMNS = ("Tablet", "Capsule", "Powder", "Drink")
TEST_REQUIRED, INPUT_REQUIRED = "Test required", "Input required"
EVIDENCE_WORDS = {MEASURED_PLUS_CALCULATED: "Measured", PREDICTED: "Predicted"}


def _ok(section: dict | None) -> dict | None:
    return section if section and section.get("status") == "OK" else None


EXPERIMENTAL_ATTRIBUTES = {"thermal_stability": "Thermal stability", "excipient_compatibility": "Excipient compatibility", "shelf_life": "Shelf life", "moisture_stability": "Moisture stability",
                           "ph_stability": "pH stability", "processing_compatibility": "Processing compatibility"}  # attributes only an experiment can answer


def _experimental_cells(assessments: list[dict], attribute: str) -> list[str | None]:
    """The outcome per format, as the user entered it: the last result for the attribute with QC Pass that is not test data, for that format or for all formats (format absent). None where there is none."""
    usable = [a for a in assessments if a.get("attribute") == attribute and a.get("qc") == "Pass" and not a.get("is_test_data")]
    return [next((a["outcome"] for a in reversed(usable) if a.get("format") in (None, column)), None) for column in MATRIX_COLUMNS]


def comparison_matrix(sections: dict, material: str | None, screening: dict, experimental_assessments: list[dict] | None = None) -> dict:
    """The attribute-by-attribute comparison of the four formats, from the assessment's own sections, Module C's predictions and the experimental assessments given: no new calculation and no score.
    What none of them supports is Unknown with the test or input it needs. An experimental result describes the
    ingredient tested. An experimental assessment is {attribute, outcome (the user's own words), qc (Pending, Pass or Fail), is_test_data, format (optional: all formats when absent)}, as in Module E;
    only real data with QC Pass is used."""
    # MARK: HYDROLYSATE
    # target = " (target peptide only)" if material != PURIFIED_PEPTIDE else ""
    # prefix = "Target peptide: " if material != PURIFIED_PEPTIDE else ""
    target, prefix = "", ""
    row = lambda attribute, cells, evidence: {"attribute": attribute, "cells": dict(zip(MATRIX_COLUMNS, cells)),  # noqa: E731
                                              "evidence": dict(zip(MATRIX_COLUMNS, evidence if isinstance(evidence, list) else [evidence] * 4))}  # one per cell, or one for the whole row
    cap, powder, bev = (_ok(sections.get(k)) for k in ("capsule", "powder", "beverage"))
    tab_, n = _ok(sections.get("tablet")), cap["capsule_count"] if cap else 0
    cells = [f"{tab_['tablet_count']} tablet{'s' if tab_['tablet_count'] != 1 else ''} per serving" if tab_ else "Unknown", f"{n} capsule{'s' if n != 1 else ''} per serving" if cap else "Unknown",
             f"{powder['ingredient_loading_pct']:.1f}% of the powder" if powder else "Unknown", f"{bev['concentration_pct_wv']:.2f}% w/v" if bev else "Unknown"]
    rows = [row("Ingredient loading", cells, ["Calculated" if c != "Unknown" else INPUT_REQUIRED for c in cells])]
    sol = [(_ok(sections.get(k)) or {}) for k in ("powder_solubility",)] + [((_ok(sections.get("beverage")) or {}).get("solubility") or {})]
    sol_cells = [s_.get("feasibility", "Unknown") if s_.get("feasibility") not in (None, UNKNOWN) else "Unknown" for s_ in sol]
    sol_evidence = [EVIDENCE_WORDS.get(s_.get("evidence_type"), TEST_REQUIRED) if c != "Unknown" else TEST_REQUIRED for s_, c in zip(sol, sol_cells)]
    rows.append(row("Solubility", ["Dissolution test required", "Dissolution test required", *sol_cells], [TEST_REQUIRED, TEST_REQUIRED, *sol_evidence]))
    label = (screening.get("bitterness") or {}).get("label")
    bitter = "Potential limitation" if label == "predicted_bitter" else "No limitation predicted" if label == "predicted_not_bitter" else "Unknown"
    rows.append(row("Bitterness", [(prefix + bitter) if bitter != "Unknown" else bitter] * 4, f"Predicted{target}" if bitter != "Unknown" else TEST_REQUIRED))
    agg = (screening.get("aggregation") or {}).get("label")
    aggregation = "Potential limitation" if agg == "predicted_aggregation_prone" else "No limitation predicted" if agg == "predicted_not_aggregation_prone" else "Unknown"
    rows.append(row("Aggregation", [(prefix + aggregation) if aggregation != "Unknown" else aggregation] * 4, f"Predicted{target}" if aggregation != "Unknown" else TEST_REQUIRED))
    ox, deam = _ok(sections.get("oxidation")), _ok(sections.get("deamidation"))
    oxidation = "Unknown" if not ox else prefix + ("Residue alerts" if ox["detected"] else "No residue alerts")
    rows.append(row("Oxidation", [oxidation] * 4, f"Sequence screen{target}" if ox else INPUT_REQUIRED))
    deamidation = "Unknown" if not deam else prefix + ("Priority alerts" if deam["priority_alert_count"] else "Residue alerts" if deam["detected"] else "No residue alerts")
    rows.append(row("Deamidation", [deamidation] * 4, f"Sequence screen{target}" if deam else INPUT_REQUIRED))
    for key, name in EXPERIMENTAL_ATTRIBUTES.items():
        found = _experimental_cells(experimental_assessments or [], key)
        rows.append(row(name, [c or "Unknown" for c in found], ["Measured" if c else TEST_REQUIRED for c in found]))
    return {"columns": list(MATRIX_COLUMNS), "rows": rows}


def assess_formulation(ingredient_data: dict, dose_mg: float | None, formulation_parameters: dict, screening_predictions: dict | None = None,
                       experimental_measurements: dict | None = None, experimental_assessments: list[dict] | None = None) -> dict:
    """Runs every Module F calculation that its inputs allow and returns them in one structure; `status` says which ran. Nothing is read from outside the arguments.

    ingredient_data: id, material_type (purified_peptide), sequence, n_terminus and c_terminus (FREE when absent), purity, composition.
    formulation_parameters: ph and temperature_c of the formulation, and the sections
        tablet {total_mass_mg, max_loading_pct}, capsule {capsule_volume_ml, bulk_density_mg_ml, loading_pct},
        powder {filler_mg, flavoring_mg, sweetener_mg, reconstitution_volume_ml}, beverage {volume_ml}.
    screening_predictions: the Module C outputs by model name (solubility, bitterness, aggregation, protease_susceptibility); the solubility label stands in for a missing measurement.
    experimental_measurements: solubility_mg_per_ml with the ph and temperature_c it was measured at (used only at the formulation's own pH and temperature); other entries are reported as given.
    experimental_assessments: [{attribute, outcome, qc, is_test_data, format?}]: reported as given; the usable ones (real data with QC Pass) fill the matrix's experimental rows.
    A calculation whose required input is missing is MISSING_INPUT and the others still run; what no input supports is UNKNOWN.
    """
    screening, measurements, assessments = screening_predictions or {}, experimental_measurements or {}, experimental_assessments or []
    fp, dose = formulation_parameters or {}, dose_mg
    tablet, capsule, powder, beverage = (fp.get(k) or {} for k in ("tablet", "capsule", "powder", "beverage"))
    ph, temperature = fp.get("ph"), fp.get("temperature_c")
    material, sequence = ingredient_data.get("material_type"), ingredient_data.get("sequence")
    n_term, c_term = ingredient_data.get("n_terminus") or "FREE", ingredient_data.get("c_terminus") or "FREE"
    # MARK: HYDROLYSATE
    # hydrolysate = material == HYDROLYSATE
    # scope = SCOPE_INGREDIENT if material == PURIFIED_PEPTIDE else SCOPE_TARGET_PEPTIDE
    scope = SCOPE_INGREDIENT
    measured = _measured_solubility(measurements)
    # MARK: HYDROLYSATE
    # predicted = None if hydrolysate else _solubility_prediction(screening)  # the model scores one peptide, not the mixture a hydrolysate is
    predicted = _solubility_prediction(screening)
    # MARK: HYDROLYSATE
    # calculated = ingredient_data.get("calculated_peptide_content") or {}
    purity = ingredient_data.get("purity")
    # MARK: HYDROLYSATE
    # if measurements.get("peptide_content_pct") is not None:
    #     delivery_inputs, content, content_basis = {"dose_mg": dose}, measurements["peptide_content_pct"], "MEASURED"
    # elif hydrolysate:
    #     delivery_inputs, content, content_basis = {"dose_mg": dose, "peptide_content_pct": calculated.get("pct")}, calculated.get("pct"), calculated.get("basis")
    # else:
    #     delivery_inputs, content, content_basis = {"dose_mg": dose, "purity": purity}, purity, "ENTERED"
    delivery_inputs, content, content_basis = {"dose_mg": dose, "purity": purity}, purity, "ENTERED"

    sections = {
        "loading": _section({"material_type": material, "dose_mg": dose, "tablet.total_mass_mg": tablet.get("total_mass_mg"), "tablet.max_loading_pct": tablet.get("max_loading_pct")},
                            lambda: ingredient_loading(material, dose, tablet["total_mass_mg"], tablet["max_loading_pct"])),
        **({"peptide_delivery": _section(delivery_inputs, lambda: peptide_delivery(dose, purity_content_pct(content), content_basis))}
           if material in INGREDIENT_TYPES else {}),
        "tablet": _section({"dose_mg": dose, "tablet.total_mass_mg": tablet.get("total_mass_mg"), "tablet.max_loading_pct": tablet.get("max_loading_pct")},
                           lambda: tablet_count(dose, tablet["total_mass_mg"], tablet["max_loading_pct"])),
        "capsule": _section({"dose_mg": dose, **{f"capsule.{k}": capsule.get(k) for k in ("capsule_volume_ml", "bulk_density_mg_ml", "loading_pct")}},
                            lambda: capsule_count(dose, capsule["capsule_volume_ml"], capsule["bulk_density_mg_ml"], capsule["loading_pct"])),
        "powder": _section({"dose_mg": dose, **{f"powder.{k}": powder.get(k) for k in ("filler_mg", "flavoring_mg", "sweetener_mg", "reconstitution_volume_ml")}},
                           lambda: powder_composition(dose, powder["filler_mg"], powder["flavoring_mg"], powder["sweetener_mg"], powder["reconstitution_volume_ml"])),
        "beverage": _section({"dose_mg": dose, "beverage.volume_ml": beverage.get("volume_ml"), "ph": ph, "temperature_c": temperature},
                             lambda: beverage_concentration(dose, beverage["volume_ml"], ph, temperature, measured, predicted)),
        "powder_solubility": _section({"dose_mg": dose, "powder.reconstitution_volume_ml": powder.get("reconstitution_volume_ml"), "ph": ph, "temperature_c": temperature},
                                      lambda: solubility_feasibility(dose, powder["reconstitution_volume_ml"], ph, temperature, measured, predicted)),
        "charge": _section({"sequence": sequence, "ph": ph}, lambda: charge_profile(sequence, ph, n_term, c_term)),
        "isoelectric_point": _section({"sequence": sequence}, lambda: isoelectric_point(sequence, n_term, c_term)),
        "oxidation": _section({"sequence": sequence}, lambda: oxidation_liabilities(sequence)),
        "deamidation": _section({"sequence": sequence}, lambda: deamidation_liabilities(sequence)),
    }
    for name in ("charge", "isoelectric_point", "oxidation", "deamidation"):
        sections[name] = {**sections[name], "applies_to": scope}  # these describe the ingredient, the purified peptide
    return {
        "ingredient": {**{k: ingredient_data.get(k) for k in ("id", "material_type", "sequence", "purity", "composition")}, "n_terminus": n_term, "c_terminus": c_term,
                       "termini_assumed_free": [k for k in ("n_terminus", "c_terminus") if not ingredient_data.get(k)]},
        "dose_mg": dose,
        **sections,
        "screening": {name: screening.get(name, UNKNOWN) for name in ("solubility", "bitterness", "aggregation", "protease_susceptibility")},
        "screening_applies_to": scope,
        "comparison_matrix": comparison_matrix(sections, material, screening, assessments),
        "experimental_measurements": measurements or UNKNOWN,
        "experimental_assessments": assessments or UNKNOWN,
        "status": {name: section["status"] for name, section in sections.items()},
    }

