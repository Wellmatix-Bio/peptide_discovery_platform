"""Data classes of Module F for hydrolysates: the request and the formulation matrix, one row per attribute, form and group of measurements."""

from __future__ import annotations

from typing import Literal, get_args

from pydantic import Field, model_validator

from food.d_production.hydrolysate.schema import Potency_spec
from food.f_formulation.schema import MatrixRow
from food.shared.module_entities import MeasurementType, ProductForm, _Strict

T = MeasurementType
FORMS: tuple[str, ...] = get_args(ProductForm)
DRINKS = ("powder_sachet", "ready_to_drink")
TABLET = ("tablet_capsule",)
# (attribute, item, measurement type or None, forms it fills). An item with no type is UNKNOWN unless it is one of DERIVED: the caller may say what test it needs.
ITEMS: tuple[tuple[str, str, MeasurementType | None, tuple[str, ...]], ...] = (
    ("Dose / serving", "serving_mass", None, FORMS),
    ("Dose / serving", "effective_concentration", None, FORMS),
    ("Dose / serving", "potency", None, FORMS),
    ("Dose / serving", "marker_per_serving", None, FORMS),
    ("Dose / serving", "fill_mass", None, TABLET),
    ("Dose / serving", "units_per_serving", None, TABLET),
    ("Dose / serving", "resulting_mg_per_ml", None, DRINKS),
    ("Dose / serving", "dose_margin", None, DRINKS),
    ("Process", "process", None, FORMS),
    ("Composition", "protein", T.composition, FORMS),
    ("Composition", "moisture", T.composition, FORMS),
    ("Composition", "ash", T.composition, FORMS),
    ("Composition", "salt", T.composition, FORMS),
    ("Composition", "residual_enzyme", T.contaminant_level, FORMS),
    ("Stability", T.stability.value, T.stability, FORMS),
    ("Physical", T.hygroscopicity.value, T.hygroscopicity, FORMS),
    ("Physical", T.water_activity.value, T.water_activity, FORMS),
    ("Physical", T.powder_flow.value, T.powder_flow, TABLET),
    ("Delivery", T.solubility.value, T.solubility, DRINKS),
    ("Delivery", T.turbidity.value, T.turbidity, DRINKS),
    ("Delivery", T.dissolution_time.value, T.dissolution_time, TABLET),
    ("Delivery", "marker_survival", None, TABLET),
    ("Delivery", "digestion_fingerprint_shift", None, TABLET),
    ("Delivery", "reconstitution", None, DRINKS),
    ("Delivery", "precipitation", None, DRINKS),
    ("Sensory", T.bitterness.value, T.bitterness, DRINKS),
    ("Sensory", "swallowability", None, TABLET),
    ("Sensory", "odor", None, FORMS),
    ("QC", T.content_uniformity.value, T.content_uniformity, FORMS),
    ("QC", T.microbial_count.value, T.microbial_count, FORMS),
    ("QC", T.contaminant_level.value, T.contaminant_level, FORMS),
    ("QC", "shelf_life", None, DRINKS),
)
#: Items that are one analyte of a type: composition (protein, moisture, ash, salt) and the residual enzyme, a contaminant. The contaminant_level item shows the other contaminants.
ANALYTE_OF = {"protein": "protein", "moisture": "moisture", "ash": "ash", "salt": "salt", "residual_enzyme": "residual_enzyme"}
DERIVED = ("serving_mass", "effective_concentration", "potency", "marker_per_serving", "fill_mass", "units_per_serving", "resulting_mg_per_ml", "dose_margin", "marker_survival", "digestion_fingerprint_shift")
#: The measurement still to run for a row with no value: the type, its unit and the conditions it needs.
TEST_NEEDED = {
    "protein": "composition, analyte protein (mass_fraction, dry basis)",
    "moisture": "composition, analyte moisture (mass_fraction, as_is basis)",
    "ash": "composition, analyte ash (mass_fraction, dry basis)",
    "salt": "composition, analyte salt (mass_fraction, dry basis)",
    "residual_enzyme": "contaminant_level, analyte residual_enzyme (ppm)",
    "stability": "stability (percent_remaining of the marker or the potency) after storage at a stated temperature, time and relative humidity",
    "hygroscopicity": "hygroscopicity (percent_gain) at a stated relative humidity, temperature and time",
    "water_activity": "water_activity (unitless, 0 to 1) at a stated temperature",
    "powder_flow": "powder_flow (angle of repose, degrees, 0 to 90)",
    "solubility": "solubility (mg/mL) at the drink's pH and temperature",
    "turbidity": "turbidity (NTU) at the drink's pH",
    "dissolution_time": "dissolution_time (minutes) in a stated medium, pH and temperature",
    "marker_survival": "marker_content (mg/g, dry basis) of the marker before and after simulated digestion (conditions.digestion_state before and after)",
    "digestion_fingerprint_shift": "peptide lists before and after simulated digestion (digestion_state before and after)",
    "bitterness": "bitterness (panel_score) by a sensory panel",
    "content_uniformity": "content_uniformity (percent_of_label_claim) of the marker or the potency across units",
    "microbial_count": "microbial_count (CFU/g)",
    "contaminant_level": "contaminant_level (ppm) of each contaminant (analyte)",
    "process": "the process record of the lot",
    "reconstitution": "reconstitution time (minutes) and appearance on stirring",
    "precipitation": "precipitation after standing (time and description)",
    "swallowability": "swallowability by a panel",
    "odor": "odor by a sensory panel",
    "shelf_life": "shelf life by a storage study (months at stated conditions)",
}
UNMEASURED_ITEMS = tuple(item for _, item, type_, _ in ITEMS if type_ is None and item not in DERIVED)
EMPHASIS_HIGH = (T.bitterness.value,)  # hydrolysates are often bitter, and it tends to rise with the degree of hydrolysis


class HydrolysateFormulationRequest(_Strict):
    """Input of Module F for a hydrolysate lot."""

    candidate_id: str = Field(min_length=1, description="The hydrolysate: `<protein id>@<condition id>`, the id Module D takes.")
    lot_id: str = Field(min_length=1, description="The lot (batch) whose measurements fill the matrix; the lot Module D takes.")
    potency_spec: Potency_spec = Field(description="What standardizes the ingredient, as in Module D.")
    marker_peptide: str | None = Field(default=None, min_length=1, description="As in Module D: required with `marker_peptide`, refused with `glp1_activity`.")
    serving_mass_g: float | None = Field(default=None, gt=0, description="Serving mass of the ingredient, g (Module D's).")
    dissolving_volume_ml: float | None = Field(default=None, gt=0, description="Volume the serving is dissolved in, mL (Module D's).")
    fill_mass_mg: float | None = Field(default=None, gt=0, description="ASSUMED mass of one capsule fill or one tablet, mg, until the real capsule size or tablet design is known.")
    max_units_per_serving: int | None = Field(default=None, gt=0, description="ASSUMED most capsules or tablets a serving can practically take. Above it the units-per-serving row is flagged.")
    added_salt_estimate: float | None = Field(default=None, ge=0, le=1, description="ASSUMED, as in Module D.")
    residual_enzyme_estimate: float | None = Field(default=None, ge=0, le=1, description="ASSUMED, as in Module D.")
    test_data: bool = Field(default=False, description="The data set read: false, the real measurements; true, only the TEST DATA ones. The two are never mixed; a TEST DATA matrix is badged as such.")
    tests_needed: dict[str, str] | None = Field(
        default=None, description="Optional text for the 'test needed' of rows that have no measurement type and are not derived, by item: " + ", ".join(UNMEASURED_ITEMS) + ". They stay UNKNOWN."
    )

    @model_validator(mode="after")
    def _known_items(self):
        if (self.potency_spec == "marker_peptide") != (self.marker_peptide is not None):
            raise ValueError("marker_peptide is required with potency_spec marker_peptide and refused with glp1_activity")
        bad = sorted(set(self.tests_needed or {}) - set(UNMEASURED_ITEMS))
        if bad:
            raise ValueError(f"unknown item(s) {bad}; expected some of {list(UNMEASURED_ITEMS)}")
        return self


class HydrolysateMatrixRow(MatrixRow):
    """A matrix row. `source` adds DERIVED (worked out from other figures or from observations) and ASSUMED (an assumption of the request)."""

    source: Literal["MEASURED", "ASSUMED", "PREDICTED", "UNKNOWN"] = Field(description="The weakest label among the inputs of the value (MEASURED, ASSUMED, PREDICTED, UNKNOWN), also for a value worked out from others.")
    derived: bool = Field(default=False, description="True for a value worked out from other figures; `source` is then the weakest label of those.")
    status: Literal["not_started", "pending_qc", "measured", "flagged", "assumed"]
    predicted_value: float | None = Field(default=None, description="What the simulation or a model predicts for this row, when it predicts one.")
    basis: Literal["dry", "as_is"] | None = Field(default=None, description="Dry solids or as is, for a mass-based value.")
    reason: str | None = Field(default=None, description="Why the value is UNKNOWN, when an input of it is missing.")
    note: str | None = None
    owner: str | None = Field(default=None, description="Who runs the test: free text, empty until assigned.")
    variant: str | None = Field(default=None, description="The marker peptide of a marker row, or how an effective concentration was derived.")
    emphasis: Literal["high"] | None = Field(default=None, description="High for bitterness.")
    flag: str | None = Field(default=None, description="Why the row is a problem, for example too many units per serving.")


class HydrolysateFormulationResult(_Strict):
    candidate_id: str
    protein_id: str
    lot_id: str
    forms: list[str]
    test_data: bool
    rows: list[HydrolysateMatrixRow]
    context: dict[str, str] = Field(default_factory=dict, description="A line of context under an item, by item: the degree of hydrolysis under bitterness.")
    notes: list[str] = Field(default_factory=list)
