"""Data classes of Module D for hydrolysates: what the production assessment of one hydrolysate lot takes and returns. Everything is on a dry-solids basis (moisture-corrected), so water lost in drying is no loss."""

from __future__ import annotations

from typing import Literal

from pydantic import ConfigDict, Field, model_validator

from food.d_production.schema import Figure, MeasuredInput
from food.e_validation.derived import EcFit
from food.shared.module_entities import _Strict

Potency_spec = Literal["marker_peptide", "glp1_activity"]
BatchStatus = Literal["not_reproducible_repeat_batches_needed", "preliminary", "reproducible", "not_reproducible_cv_above_limit"]
COST_SCOPE = "materials cost only (protein + enzyme)"
INDICATIVE = "Indicative only: a concentration in a cell assay does not translate directly to the gut."


class HydrolysateProductionRequest(_Strict):
    """Input of Module D for a hydrolysate lot."""

    model_config = ConfigDict(extra="forbid", json_schema_extra={"description": "One final hydrolysate of a hydrolysate run (`<protein id>@<condition id>`) and the lot whose measurements are used."})

    candidate_id: str = Field(min_length=1, description="The hydrolysate: `<protein id>@<condition id>` from GET .../hydrolysates.")
    lot_id: str = Field(min_length=1, description="The batch assessed. A batch is one independent production run; replicate measurements of a lot are not batches.")
    potency_spec: Potency_spec = Field(description="What standardizes the ingredient: `marker_peptide` (mg per g of hydrolysate by LC-MS/MS) or `glp1_activity` (from the effective concentration in the GLP-1 assay).")
    marker_peptide: str | None = Field(default=None, min_length=1, description="The marker peptide's sequence, chosen per request; required with `marker_peptide`, refused otherwise. It must have been observed by LC-MS/MS in the lot. It is a consistency marker for QC, not the active constituent.")
    experiment_id: str | None = Field(default=None, description="The experiment whose test conditions pick the measurements. None: every experiment of the lot.")
    test_data: bool = Field(default=False, description="The data set read: false, the real measurements; true, only the TEST DATA ones. The two are never mixed, and every figure of a TEST DATA assessment is badged as such.")
    fractionation_applied: bool = Field(default=False, description="Whether the soluble hydrolysate was size-fractionated. False: the step is not applied and counts as 1. True: its recovery and retentate mass must be measured, and the yield chain stays UNKNOWN until they are; a missing value is never read as a skipped step.")
    available_mass_mg: float | None = Field(default=None, gt=0, description="Dry mass of the substrate protein, mg.")
    protein_price_per_g: float | None = Field(default=None, gt=0)
    enzyme_prices_per_g: dict[str, float] = Field(default_factory=dict, description="Price per g of each enzyme of the condition's pathway (pepsin, trypsin, chymotrypsin), by name; an enzyme without a price makes the enzyme cost unknown.")
    added_salt_estimate: float | None = Field(default=None, ge=0, le=1, description="ASSUMED added salt (pH adjustment), fraction of the dry solids; used when no measurement exists.")
    residual_enzyme_estimate: float | None = Field(default=None, ge=0, le=1, description="ASSUMED residual enzyme, fraction of the dry solids; used when no measurement exists.")
    serving_mass_g: float | None = Field(default=None, gt=0, description="Serving mass of the ingredient, g.")
    dissolving_volume_ml: float | None = Field(default=None, gt=0, description="Volume the serving is dissolved in, mL; shows the resulting mg/mL next to the effective concentration.")

    @model_validator(mode="after")
    def _marker_goes_with_its_spec(self):
        if (self.potency_spec == "marker_peptide") != (self.marker_peptide is not None):
            raise ValueError("marker_peptide is required with potency_spec marker_peptide and refused with glp1_activity")
        if any(p <= 0 for p in self.enzyme_prices_per_g.values()):
            raise ValueError("an enzyme price must be above 0")
        return self


class EstimableInput(MeasuredInput):
    """A composition figure: measured, or an estimate the request gave until it is measured."""

    basis: Literal["MEASURED", "ASSUMED"] | None = Field(description="MEASURED when n is at least 1, ASSUMED for the request's estimate (n is 0), else None.")


class DegreeOfHydrolysis(_Strict):
    measured_percent: MeasuredInput = Field(description="OPA or pH-stat, % of the peptide bonds cut.")
    predicted_percent: float | None = Field(description="The simulation's DH of this hydrolysate, shown beside the measurement and never combined with it.")
    predicted_basis: Literal["PREDICTED"] | None
    error_points: float | None = Field(default=None, description="Measured minus predicted, in percentage points.")
    relative_error: float | None = Field(default=None, description="|measured - predicted| / measured; none for a measured 0.")
    prediction_flag: str | None = Field(default=None, description="\"prediction differs from measurement\" when the relative error is above the gap threshold. It concerns the prediction method only and never changes the measured value, a rank or an evidence class.")
    gap_threshold: float
    gap_threshold_status: str = "default, review"


class YieldChain(_Strict):
    """substrate protein x soluble fraction x fractionation recovery x drying recovery, all on dry solids."""

    soluble_fraction: MeasuredInput
    fractionation: Literal["applied", "not_applied"]
    fractionation_status: str = Field(description="not applied (counted as 1), measured, or not measured.")
    fractionation_recovery: MeasuredInput = Field(description="Counted as 1 (n 0, no basis) when fractionation is not applied.")
    drying_recovery: MeasuredInput
    soluble_hydrolysate_mg: Figure
    fraction_kept_mg: Figure
    dry_ingredient_mg: Figure
    overall_yield_g_per_g: Figure = Field(description="g dry ingredient per g substrate protein; needs no mass.")


class MassBalance(_Strict):
    """Where the input went, in g of dry solids (process_mass): the ingredient plus the mass discarded at each step."""

    input_g: MeasuredInput
    ingredient_g: MeasuredInput
    pellet_g: MeasuredInput = Field(description="Discarded at solubilization.")
    retentate_g: MeasuredInput = Field(description="Discarded at fractionation; 0 (n 0, no basis) when fractionation is not applied.")
    drying_loss_g: MeasuredInput = Field(description="Dry solids lost in drying, not water.")
    closure_percent: Figure = Field(description="(ingredient + pellet + retentate + drying loss) / input; unknown while any stream is, never defaulted to 100.")
    unaccounted_percent: Figure = Field(description="100 minus the closure: the loss that shows where the process leaks.")


class Composition(_Strict):
    protein_content: MeasuredInput = Field(description="Of the dry solids.")
    moisture: MeasuredInput = Field(description="Of the ingredient as it is.")
    ash: MeasuredInput = Field(description="Of the dry solids.")
    added_salt: EstimableInput = Field(description="Of the dry solids.")
    residual_enzyme: EstimableInput = Field(description="Of the dry solids; the enzyme is itself a protein.")


class EffectiveConcentration(_Strict):
    measured: MeasuredInput = Field(description="mg of hydrolysate per mL in the GLP-1 assay, worked out by Module E from the lot's GLP-1 series (n: the readings behind it).")
    derivation: Literal["EC50", "minimum_effective_concentration"] | None = Field(description="How it was found: a 4-parameter logistic EC50 needs 5 or more concentrations, lies inside the tested range and a response of 1.5 x the vehicle mean, else the minimum effective concentration.")
    method: str | None = None
    source_ids: list[str] = Field(default_factory=list, description="The GLP-1 measurements it came from.")
    fit: EcFit | None = None
    why_not: str | None = Field(default=None, description="Why there is no value, when there is a series but no value.")


class Potency(_Strict):
    specification: Potency_spec
    unit: str
    value: Figure = Field(description="The specification's value: mg marker peptide per g (marker_peptide), or mL brought to the effective concentration per g (glp1_activity: 1000 / effective concentration).")
    marker_peptide: str | None
    marker_observed: bool | None = Field(description="Whether LC-MS/MS observed the marker in this lot's fingerprint.")
    marker_content_mg_per_g: MeasuredInput | None
    effective_concentration: EffectiveConcentration


class Serving(_Strict):
    serving_mass_g: float | None
    dissolving_volume_ml: float | None
    resulting_mg_per_ml: float | None
    effective_concentration_mg_per_ml: float | None
    note: str


class EnzymeCost(_Strict):
    enzyme: str
    derivation: str = Field(description="How the enzyme mass was worked out: the enzyme-to-substrate ratio of the condition times the substrate protein mass.")
    mass_g: Figure
    cost: Figure


class HydrolysateCost(_Strict):
    scope: str
    protein: Figure
    enzymes: list[EnzymeCost]
    enzyme_mass_g: Figure
    enzyme: Figure
    total: Figure
    per_g_dry_ingredient: Figure
    per_effective_dose: Figure = Field(description="Cost per g of dry ingredient x serving mass.")


class BatchMetric(_Strict):
    """One quantity across the independent batches (lots) of the hydrolysate."""

    values: dict[str, float] = Field(description="By lot id; lots without the figure are left out.")
    n_batches: int
    mean: float | None
    sd: float | None
    cv: float | None = Field(description="SD / mean.")
    cv_within_limit: bool | None
    status: BatchStatus


class BatchVariability(_Strict):
    cv_limit: float
    min_batches: int
    overall_yield_g_per_g: BatchMetric
    degree_of_hydrolysis_percent: BatchMetric
    potency: BatchMetric = Field(description="The potency specification's value.")


class LotFingerprint(_Strict):
    lot_id: str
    n_runs: int
    n_peptides: int


class PairSimilarity(_Strict):
    lot_a: str
    lot_b: str
    cosine: float = Field(description="Cosine similarity of the lots' peptide abundance vectors: 1 for identical profiles, 0 when none is shared.")


class FingerprintSummary(_Strict):
    """The lots' peptide lists as made (digestion_state none or before), compared by cosine similarity."""

    basis: Literal["OBSERVED"] = "OBSERVED"
    lots: list[LotFingerprint]
    similarity: list[PairSimilarity]
    min_cosine: float | None = Field(default=None, description="Lowest pair; needs 2 or more lots.")
    mean_cosine: float | None = None


class HydrolysateProductionResult(_Strict):
    request: HydrolysateProductionRequest
    degree_of_hydrolysis: DegreeOfHydrolysis
    yield_chain: YieldChain
    mass_balance: MassBalance
    composition: Composition
    potency: Potency
    serving: Serving
    cost: HydrolysateCost
    batches: BatchVariability
    fingerprint: FingerprintSummary
    notes: list[str] = Field(default_factory=list)
