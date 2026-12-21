"""Data classes of Module D: what the production stage and the ingredient assessment return and take."""

from __future__ import annotations

from dataclasses import dataclass

from pydantic import ConfigDict, Field

from typing import Literal

from food.shared.module_entities import Conditions, _Strict


class ProductionRequest(_Strict):
    """Input of Module D's main function."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "description": "One peptide candidate made from one protein by one digestion pathway, with the lot whose experimental values are used."
        },
    )

    candidate_id: str = Field(min_length=1, description="ID of the peptide candidate.")
    protein_id: str = Field(
        min_length=1, description="ID of the protein the peptide is made from."
    )
    pathway: str = Field(
        min_length=1,
        description="ID of the digestion pathway that released the peptide; one of the pathways of Module B's settings.",
    )
    max_missed_cleavages: int = Field(
        ge=0,
        description="Missed cleavages allowed in the digestion; Module B's setting of the same name.",
    )
    lot_id: str = Field(
        min_length=1,
        description="The lot whose experimental measurements are averaged.",
    )
    experiment_id: str | None = Field(
        default=None,
        description="The experiment whose test conditions pick the measurements: only measurements of the lot taken under conditions comparable to that experiment's are averaged. None: every experiment of the lot.",
    )
    available_mass_mg: float | None = Field(
        default=None, gt=0, description="Mass of the protein available, in mg."
    )
    protein_price_per_g: float | None = Field(default=None, gt=0)
    enzyme_price_per_g: float | None = Field(default=None, gt=0)
    enzyme_to_substrate_ratio: float | None = Field(
        default=None, gt=0, description="Grams of enzyme per gram of protein."
    )
    processing_cost: float | None = Field(default=None, gt=0, description="Per batch.")
    purification_cost: float | None = Field(
        default=None, gt=0, description="Per batch."
    )
    drying_cost: float | None = Field(default=None, gt=0, description="Per batch.")


class Figure(_Strict):
    """One number of the result. value is None (unknown) when an input it needs is None, and basis is None then too. basis is also None for a figure that rests on no experimental or theoretical
    yield figure (a cost from prices alone)."""

    value: float | None
    basis: Literal["THEORETICAL", "MEASURED", "ASSUMED", "PREDICTED"] | None


class MeasuredInput(_Strict):
    """One experimental input (release efficiency, purification recovery or purity), averaged over the measurements of one group of test conditions."""

    mean: float | None = Field(description="None when no measurement qualifies.")
    sd: float | None = Field(description="Sample SD; None for fewer than two measurements.")
    n: int = Field(ge=0, description="Measurements averaged.")
    conditions: Conditions | None = Field(description="The test conditions of the group that was averaged.")
    basis: Literal["MEASURED"] | None = Field(description="MEASURED when n is at least 1, else None.")


class TheoreticalYield(_Strict):
    """A ceiling from the sequences and the digestion pathway alone, not a forecast."""

    intact_copies: int = Field(ge=0, description="Copies of the peptide the pathway releases intact within the missed-cleavage limit.")
    fraction: Figure = Field(description="Intact copies x peptide mass / protein mass.")


class ActualYield(_Strict):
    """The theoretical yield taken through the measured release, recovery and purity."""

    released_fraction: Figure = Field(description="Theoretical yield x release efficiency.")
    recovered_fraction: Figure = Field(description="Released fraction x purification recovery.")
    peptide_mass_mg: Figure = Field(description="Recovered fraction x available mass.")
    ingredient_mass_mg: Figure = Field(description="Peptide mass / purity.")


class ProductionCost(_Strict):
    protein: Figure
    enzyme_mass_g: Figure
    enzyme: Figure
    total: Figure
    per_mg_peptide: Figure
    per_g_ingredient: Figure


class ProductionResult(_Strict):
    """Module D's output for one candidate, one protein, one pathway and one lot."""

    request: ProductionRequest
    release_efficiency: MeasuredInput
    purification_recovery: MeasuredInput
    purity: MeasuredInput
    theoretical_yield: TheoreticalYield
    actual_yield: ActualYield
    cost: ProductionCost
    notes: list[str] = Field(default_factory=list, description="Why an input or figure is unknown, when that is not just a missing request value.")


THEORETICAL, ASSUMED, MEASURED, MEASURED_INPUTS = (
    "THEORETICAL",
    "ASSUMED",
    "MEASURED",
    "MEASURED_INPUTS",
)
INTACT = "intact"  # both ends are cut and nothing inside is cut
NEEDS_MISSED_CLEAVAGES = "needs_missed_cleavages"  # both ends are cut, but the enzymes also cut inside it: it survives only if those cuts are missed
DESTROYED_LATER = "destroyed_in_later_stage"  # released at one stage, cut inside at a later stage of the same route
NOT_RELEASED = "not_released"  # no stage of the route cuts both ends


@dataclass(frozen=True)
class Quantity:
    """A number the user supplies, labelled ASSUMED or MEASURED."""

    value: float
    basis: str


@dataclass(frozen=True)
class ProductionInputs:
    """Everything is optional: what is missing makes the figures that need it unknown."""

    release_efficiency: Quantity | None = (
        None  # fraction of the theoretical yield that is released, 0 to 1
    )
    purification_recovery: Quantity | None = (
        None  # fraction of the released peptide that survives purification, 0 to 1
    )
    purity: Quantity | None = (
        None  # mass fraction of peptide in the final purified ingredient, above 0 to 1
    )
    protein_price_per_g: Quantity | None = None
    enzyme_price_per_g: Quantity | None = None
    enzyme_to_substrate_ratio: Quantity | None = None  # g enzyme per g protein
    processing_cost: Quantity | None = None  # per batch
    purification_cost: Quantity | None = None  # per batch
    drying_cost: Quantity | None = None  # per batch

    def __post_init__(self):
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


@dataclass(frozen=True)
class MassBalance:
    pathway: str  # the pathway whose theoretical yield is used (the selected one)
    theoretical_yield: Value  # peptide mass, from the sequences and the pathway
    released_peptide: Value  # x release efficiency
    recovered_peptide: Value  # x purification recovery
    ingredient: Value  # recovered peptide / purity: the mass of the purified ingredient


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


@dataclass(frozen=True)
class IngredientTypeProfile:
    ingredient_type: str
    production_route: str | None  # None: no production step
    peptide_fraction: Value  # mass fraction of RELEASED peptide in the ingredient
    encoded_peptide_fraction: Value  # intact protein only: the share of its mass that the peptide's copies make up in the sequence; nothing is released
    yield_fraction: Value  # share of the protein mass that can become the peptide; unknown where nothing is released
    cost_per_g_ingredient: Value
    cost_per_g_peptide: Value  # per g of released peptide
    cost_per_g_encoded_peptide_equivalent: (
        Value  # intact protein only: protein price / encoded peptide fraction
    )
    evidence: AssayEvidence


@dataclass(frozen=True)
class InternalCut:
    position_in_peptide: int  # 1-based residue after which the bond is cut
    residue: str
    cleaved_by: tuple[str, ...]  # 'stage:enzyme'


@dataclass(frozen=True)
class ReleaseRoute:
    peptide: str
    protein_id: str
    start: int  # 1-based, in the protein sequence
    end: int
    pathway: str
    release_stage: (
        str | None
    )  # first stage after which both ends are cut; None when no stage does
    n_boundary: tuple[
        str, ...
    ]  # 'stage:enzyme' cutting before the peptide by the end of the route; ('protein_terminus',) when it starts the chain; () when uncut
    c_boundary: tuple[str, ...]
    internal_cuts_at_release: tuple[
        InternalCut, ...
    ]  # inside the peptide when it is released
    internal_cuts_final: tuple[InternalCut, ...]  # inside it after the last stage
    missed_cleavages_required: (
        int  # internal cuts at release that must be missed for the peptide to survive
    )
    verdict: str

    @property
    def releases_intact(self) -> bool:
        return self.verdict == INTACT


@dataclass(frozen=True)
class PathwayYield:
    pathway: str
    intact_copies: int  # places where this pathway alone releases the peptide intact
    max_yield: float | None  # in the unit of available_mass; None without a mass
    yield_fraction: float


@dataclass(frozen=True)
class MolecularProperties:
    sequence: str
    length: int
    monoisotopic_mass: float  # Da: residue masses + water
    net_charge_ph7_4: float  # Henderson-Hasselbalch (Biopython ProtParam: pKa of the termini and side chains)
    gravy: float  # Kyte-Doolittle, mean over the residues
    aromatic_count: int  # F, W, Y
    aromatic_fraction: float
    cysteine_count: int
    mz_plus1: float  # (mass + proton) / 1
    mz_plus2: float  # (mass + 2 protons) / 2


@dataclass(frozen=True)
class IngredientAssessment:
    available_mass: float | None  # None when not given
    max_yield: (
        float | None
    )  # the selected pathway's yield, in the unit of available_mass; None without a mass
    yield_fraction: float  # the selected pathway's: the share of the protein mass that can become the peptide
    pathway_yields: tuple[
        PathwayYield, ...
    ]  # every pathway of the settings, in their order
    production_route: (
        ReleaseRoute  # the best route of the digestion settings, see assess_ingredient
    )
    release_verdict: str
    internal_cleavage_sites: tuple[
        InternalCut, ...
    ]  # every cut inside the peptide by the end of that route
    length: int
    monoisotopic_mass: float
    net_charge_ph7_4: float
    gravy: float  # Kyte-Doolittle
    aromatic_fraction: float
    cysteine_count: int
    mz_plus1: float
    mz_plus2: float
