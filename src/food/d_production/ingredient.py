"""Mass balance, production cost and ingredient type comparison of one peptide made from one protein, built on `stage.assess_ingredient`.

Every figure carries its basis: THEORETICAL (computed from the sequences and the digestion settings alone), ASSUMED or MEASURED (a user input, as the user labelled it). A figure worked out from user inputs is
ASSUMED when any of them is assumed and MEASURED_INPUTS when all are measured (the theoretical yield under it is still theoretical, so it is never MEASURED). A figure whose input is missing is unknown: value None.
Masses are in mg, prices per g, costs in the currency the user gives them in.
"""
from __future__ import annotations

from dataclasses import dataclass

from food.d_production.stage import IngredientAssessment, theoretical_yield

THEORETICAL, ASSUMED, MEASURED, MEASURED_INPUTS = "THEORETICAL", "ASSUMED", "MEASURED", "MEASURED_INPUTS"
# MARK: HYDROLYSATE
# INTACT_PROTEIN, HYDROLYSATE, PURIFIED_PEPTIDE = "intact_protein", "hydrolysate", "purified_peptide"
INTACT_PROTEIN, PURIFIED_PEPTIDE = "intact_protein", "purified_peptide"
# ASSAY_MATERIAL = {INTACT_PROTEIN: "Intact protein", HYDROLYSATE: "Hydrolysate", PURIFIED_PEPTIDE: "Purified peptide"}  # the `material` of an assay result
ASSAY_MATERIAL = {PURIFIED_PEPTIDE: "Purified peptide"}  # the `material` of an assay result


@dataclass(frozen=True)
class Quantity:
    """A number the user supplies, labelled ASSUMED or MEASURED."""
    value: float
    basis: str


@dataclass(frozen=True)
class ProductionInputs:
    """Everything is optional: what is missing makes the figures that need it unknown."""
    release_efficiency: Quantity | None = None  # fraction of the theoretical yield that is released, 0 to 1
    purification_recovery: Quantity | None = None  # fraction of the released peptide that survives purification, 0 to 1
    purity: Quantity | None = None  # mass fraction of peptide in the final purified ingredient, above 0 to 1
    # MARK: HYDROLYSATE
#     processing_drying_recovery: Quantity | None = None  # fraction of the protein mass that ends up as dried hydrolysate; what is lost takes its peptide with it in proportion
    protein_price_per_g: Quantity | None = None
    enzyme_price_per_g: Quantity | None = None
    enzyme_to_substrate_ratio: Quantity | None = None  # g enzyme per g protein
    processing_cost: Quantity | None = None  # per batch
    purification_cost: Quantity | None = None  # per batch
    drying_cost: Quantity | None = None  # per batch

    def __post_init__(self):
        # MARK: HYDROLYSATE
        # for name in ("release_efficiency", "purification_recovery", "purity", "processing_drying_recovery"):
        for name in ("release_efficiency", "purification_recovery", "purity"):
            q = getattr(self, name)
            if q is not None and not 0 <= q.value <= 1:
                raise ValueError(f"{name} must be a fraction between 0 and 1")
        if self.purity is not None and self.purity.value == 0:
            raise ValueError("purity must be above 0")
        for name, q in vars(self).items():
            if q is not None and (q.basis not in (ASSUMED, MEASURED) or q.value < 0):
                raise ValueError(f"{name} must be >= 0 and ASSUMED or MEASURED")


@dataclass(frozen=True)
class Value:
    value: float | None  # None: unknown
    basis: str | None  # None when unknown


UNKNOWN = Value(None, None)


def _derive(result: float | None, theoretical: bool, *inputs: Quantity | None) -> Value:
    """`result` with the basis of the weakest input; unknown when it is None. `theoretical` marks a result that also rests on the theoretical yield."""
    if result is None:
        return UNKNOWN
    bases = {q.basis for q in inputs if q is not None}
    if ASSUMED in bases:
        return Value(result, ASSUMED)
    if bases:
        return Value(result, MEASURED_INPUTS if theoretical else MEASURED)
    return Value(result, THEORETICAL)


def _mul(*factors: float | None) -> float | None:
    return None if any(f is None for f in factors) else _product(factors)


def _product(factors) -> float:
    out = 1.0
    for f in factors:
        out *= f
    return out


def _div(numerator: float | None, denominator: float | None) -> float | None:
    return None if numerator is None or not denominator else numerator / denominator


def _sum(parts: list[Value]) -> Value:
    if any(p.value is None for p in parts):
        return UNKNOWN
    return Value(sum(p.value for p in parts), _combine(*(p.basis for p in parts)))


# MARK: HYDROLYSATE
# def hydrolysate_peptide_fraction(a: IngredientAssessment, release_efficiency: Quantity | None) -> Value:
#     """The mass fraction of the peptide in the hydrolysate: the selected pathway's yield fraction x the release efficiency. Losses in processing and drying take peptide and the rest of the material alike, so they do not change it."""
#     return _derive(_mul(a.yield_fraction, _value(release_efficiency)), True, release_efficiency)
#
#
@dataclass(frozen=True)
class MassBalance:
    pathway: str  # the pathway whose theoretical yield is used (the selected one)
    theoretical_yield: Value  # peptide mass, from the sequences and the pathway
    released_peptide: Value  # x release efficiency
    recovered_peptide: Value  # x purification recovery
    ingredient: Value  # recovered peptide / purity: the mass of the purified ingredient


def mass_balance(a: IngredientAssessment, inputs: ProductionInputs) -> MassBalance:
    yield_mass = UNKNOWN if a.max_yield is None else Value(a.max_yield, THEORETICAL)
    released = _derive(_mul(a.max_yield, _value(inputs.release_efficiency)), True, inputs.release_efficiency)
    recovered = _derive(_mul(released.value, _value(inputs.purification_recovery)), True, inputs.release_efficiency, inputs.purification_recovery)
    ingredient = _derive(_div(recovered.value, _value(inputs.purity)), True, inputs.release_efficiency, inputs.purification_recovery, inputs.purity)
    return MassBalance(a.production_route.pathway, yield_mass, released, recovered, ingredient)


def _value(q: Quantity | None) -> float | None:
    return None if q is None else q.value


@dataclass(frozen=True)
class Cost:
    protein: Value
    enzyme: Value
    processing: Value
    purification: Value
    drying: Value
    total: Value  # unknown while any component is
    per_g_ingredient: Value  # total / mass of the purified ingredient
    per_g_peptide: Value  # total / recovered peptide mass


def _components(a: IngredientAssessment, inputs: ProductionInputs) -> tuple[Value, Value]:
    batch_g = None if a.available_mass is None else a.available_mass / 1000
    protein = _derive(_mul(_value(inputs.protein_price_per_g), batch_g), False, inputs.protein_price_per_g)
    enzyme = _derive(_mul(_value(inputs.enzyme_price_per_g), _value(inputs.enzyme_to_substrate_ratio), batch_g), False, inputs.enzyme_price_per_g, inputs.enzyme_to_substrate_ratio)
    return protein, enzyme


def _batch(q: Quantity | None) -> Value:
    return UNKNOWN if q is None else Value(q.value, q.basis)


def production_cost(a: IngredientAssessment, inputs: ProductionInputs, balance: MassBalance) -> Cost:
    protein, enzyme = _components(a, inputs)
    processing, purification, drying = _batch(inputs.processing_cost), _batch(inputs.purification_cost), _batch(inputs.drying_cost)
    total = _sum([protein, enzyme, processing, purification, drying])
    return Cost(protein, enzyme, processing, purification, drying, total,
                _per_g(total, balance.ingredient), _per_g(total, balance.recovered_peptide))


# MARK: HYDROLYSATE
# @dataclass(frozen=True)
# class HydrolysateBalance:
#     """The standardized hydrolysate: the protein digested and dried, not purified. Lost material takes peptide with it in proportion, so the peptide content does not depend on the recovery."""
#     pathway: str  # the pathway whose theoretical yield is used (the selected one)
#     theoretical_yield: Value  # peptide mass, from the sequences and the pathway
#     released_peptide: Value  # x release efficiency (the purified chain's figure)
#     hydrolysate: Value  # dried hydrolysate: the protein mass x the processing and drying recovery
#     peptide_in_hydrolysate: Value  # released peptide x that recovery
#     peptide_content: Value  # mass fraction of the peptide in the hydrolysate: the yield fraction x the release efficiency
#
#
# def hydrolysate_balance(a: IngredientAssessment, inputs: ProductionInputs, balance: MassBalance) -> HydrolysateBalance:
#     recovery = inputs.processing_drying_recovery
#     return HydrolysateBalance(
#         balance.pathway, balance.theoretical_yield, balance.released_peptide, _derive(_mul(a.available_mass, _value(recovery)), False, recovery),
#         _derive(_mul(balance.released_peptide.value, _value(recovery)), True, inputs.release_efficiency, recovery), hydrolysate_peptide_fraction(a, inputs.release_efficiency))
#
#
# @dataclass(frozen=True)
# class HydrolysateCost:
#     protein: Value
#     enzyme: Value
#     processing: Value
#     drying: Value
#     total: Value  # unknown while any component is; the purification cost is not part of it
#     per_g_ingredient: Value  # total / dried hydrolysate
#     per_g_peptide: Value  # total / the peptide in the hydrolysate
#
#
# def hydrolysate_cost(cost: Cost, balance: HydrolysateBalance) -> HydrolysateCost:
#     total = _sum([cost.protein, cost.enzyme, cost.processing, cost.drying])
#     return HydrolysateCost(cost.protein, cost.enzyme, cost.processing, cost.drying, total, _per_g(total, balance.hydrolysate), _per_g(total, balance.peptide_in_hydrolysate))
#
#
def _per_g(cost: Value, mass_mg: Value) -> Value:
    per_g = _div(cost.value, None if mass_mg.value is None else mass_mg.value / 1000)
    return UNKNOWN if per_g is None else Value(per_g, _combine(cost.basis, mass_mg.basis))


def _combine(*bases: str | None) -> str:
    """The basis of a figure worked out from figures with these bases (None: a plain given mass, no basis of its own)."""
    if ASSUMED in bases:
        return ASSUMED
    if MEASURED_INPUTS in bases or (MEASURED in bases and THEORETICAL in bases):
        return MEASURED_INPUTS
    return MEASURED if MEASURED in bases else THEORETICAL


@dataclass(frozen=True)
class AssayEvidence:
    """Measured: the run's assay results for this peptide and one material. Only real data with QC Pass is evidence; test data and results with QC pending or failed are counted apart."""
    results: int  # real data with confirmed QC (Pass)
    positive: int
    negative: int
    inconclusive: int
    test_data: int
    qc_pending: int  # real data not yet QC-approved: not counted as evidence
    qc_failed: int


def assay_evidence(assays: list, peptide_id: str, material: str) -> AssayEvidence:
    mine = [r for r in assays if r.peptide_id == peptide_id and r.material == material]
    real = [r for r in mine if not r.is_test_data]
    used = [r for r in real if r.qc == "Pass"]
    count = lambda outcome: sum(r.outcome == outcome for r in used)  # noqa: E731
    return AssayEvidence(len(used), count("Positive"), count("Negative"), count("Inconclusive"), len(mine) - len(real),
                         sum(r.qc == "Pending" for r in real), sum(r.qc == "Fail" for r in real))


@dataclass(frozen=True)
class IngredientTypeProfile:
    ingredient_type: str
    production_route: str | None  # None: no production step
    peptide_fraction: Value  # mass fraction of RELEASED peptide in the ingredient
    encoded_peptide_fraction: Value  # intact protein only: the share of its mass that the peptide's copies make up in the sequence; nothing is released
    yield_fraction: Value  # share of the protein mass that can become the peptide; unknown where nothing is released
    cost_per_g_ingredient: Value
    cost_per_g_peptide: Value  # per g of released peptide
    cost_per_g_encoded_peptide_equivalent: Value  # intact protein only: protein price / encoded peptide fraction
    evidence: AssayEvidence


def ingredient_types(a: IngredientAssessment, protein_sequence: str, peptide_sequence: str, peptide_id: str, inputs: ProductionInputs, balance: MassBalance, cost: Cost,
                     assays: list) -> list[IngredientTypeProfile]:
    """The forms side by side; nothing is scored or ranked.

    Intact protein: the peptide is only encoded in it and nothing is released, so its released fraction is 0 and its encoded fraction is the share of all its copies; the cost per g of
    encoded peptide equivalent is the protein price over that share.
    # MARK: HYDROLYSATE
#     Hydrolysate: the protein digested and dried, not purified. Its mass is the protein mass x the processing and drying recovery (unknown without it); lost material takes peptide
#     with it in proportion, so the peptide fraction is the yield fraction x release efficiency and the peptide it holds is the released peptide x recovery. Purification cost is left out.
    Purified peptide: the full mass balance and cost."""
    route = f"{a.production_route.pathway}: {a.release_verdict}"
    evidence = lambda material: assay_evidence(assays, peptide_id, ASSAY_MATERIAL[material])  # noqa: E731
    # MARK: HYDROLYSATE
    # only the purified peptide is considered for now: the intact protein profile is switched off
    # encoded = Value(theoretical_yield(protein_sequence, peptide_sequence, 1.0), THEORETICAL)
    # price = inputs.protein_price_per_g
    # intact = IngredientTypeProfile(
    # INTACT_PROTEIN, None, Value(0.0, THEORETICAL), encoded, UNKNOWN, _derive(_value(price), False, price), UNKNOWN,
    # _derive(_div(_value(price), encoded.value), False, price), evidence(INTACT_PROTEIN))
    # MARK: HYDROLYSATE
#     h_balance = hydrolysate_balance(a, inputs, balance)
#     h_cost = hydrolysate_cost(cost, h_balance)
#     hydrolysate = IngredientTypeProfile(
#         HYDROLYSATE, route, h_balance.peptide_content, UNKNOWN, Value(a.yield_fraction, THEORETICAL), h_cost.per_g_ingredient, h_cost.per_g_peptide, UNKNOWN, evidence(HYDROLYSATE))
    purified = IngredientTypeProfile(
        PURIFIED_PEPTIDE, route, UNKNOWN if inputs.purity is None else Value(inputs.purity.value, inputs.purity.basis), UNKNOWN, Value(a.yield_fraction, THEORETICAL),
        cost.per_g_ingredient, cost.per_g_peptide, UNKNOWN, evidence(PURIFIED_PEPTIDE))
    # MARK: HYDROLYSATE
    # return [intact, hydrolysate, purified]
    return [purified]
