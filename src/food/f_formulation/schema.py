"""Data classes of Module F: the request and the formulation matrix, one row per attribute, form and group of measurements."""

from __future__ import annotations

from typing import Literal, get_args

from pydantic import Field, model_validator

from food.shared.module_entities import Conditions, MeasurementType, ProductForm, _Strict

T = MeasurementType
FORMS: tuple[str, ...] = get_args(ProductForm)
DRINKS = ("powder_sachet", "ready_to_drink")
TABLET = ("tablet_capsule",)
# (attribute, item, measurement type or None, forms it fills). An item with no type is always UNKNOWN: the caller may say what test it needs.
ITEMS: tuple[tuple[str, str, MeasurementType | None, tuple[str, ...]], ...] = (
    ("Dose / serving", "dose_per_serving", None, FORMS),
    ("Process", "process", None, FORMS),
    ("Stability", T.stability.value, T.stability, FORMS),
    ("Delivery", T.solubility.value, T.solubility, DRINKS),
    ("Delivery", T.dissolution_time.value, T.dissolution_time, TABLET),
    ("Delivery", T.digestion_survival.value, T.digestion_survival, TABLET),
    ("Delivery", "reconstitution", None, DRINKS),
    ("Delivery", "precipitation", None, DRINKS),
    ("Sensory", T.bitterness.value, T.bitterness, DRINKS),
    ("Sensory", "swallowability", None, TABLET),
    ("Sensory", "odor", None, FORMS),
    ("QC", T.content_uniformity.value, T.content_uniformity, FORMS),
    ("QC", T.microbial_count.value, T.microbial_count, DRINKS),
    ("QC", T.purity.value, T.purity, FORMS),
    ("QC", "shelf_life", None, DRINKS),
)
UNMEASURED_ITEMS = tuple(item for _, item, type_, _ in ITEMS if type_ is None)


class FormulationRequest(_Strict):
    """Input of Module F's main function."""

    candidate_id: str = Field(min_length=1, description="ID of the peptide candidate.")
    lot_id: str = Field(min_length=1, description="The lot whose measurements fill the matrix.")
    tests_needed: dict[str, str] | None = Field(
        default=None,
        description="Optional text for the 'test needed' of rows that have no measurement type, by item: " + ", ".join(UNMEASURED_ITEMS) + ". They stay UNKNOWN.",
    )

    @model_validator(mode="after")
    def _known_items(self):
        bad_tests = sorted(set(self.tests_needed or {}) - set(UNMEASURED_ITEMS))
        if bad_tests:
            raise ValueError(f"unknown item(s) {bad_tests}; expected some of {list(UNMEASURED_ITEMS)}")
        return self


class MatrixRow(_Strict):
    """One attribute in one form: one group of measurements of the lot (one type, unit, set of conditions and product form), or nothing measured yet."""

    attribute: str
    item: str = Field(description="The measurement type, or one of the items without a type.")
    measurement_type: MeasurementType | None
    form: ProductForm
    value: float | None = Field(default=None, description="Mean of the group's measurements.")
    sd: float | None = Field(default=None, description="Sample SD; None for a single measurement.")
    unit: str | None = None
    n: int = Field(default=0, ge=0, description="Measurements (replicates) averaged.")
    n_pending: int = Field(default=0, ge=0, description="Of those, the ones whose QC is still pending.")
    spread: float | None = Field(default=None, description="SD / mean; None for a single measurement.")
    predicted_value: None = Field(default=None, description="Left empty in this phase.")
    source: Literal["MEASURED", "UNKNOWN"]
    confidence: Literal["HIGH", "MEDIUM", "LOW", "NONE"]
    n_lots: int = Field(default=0, ge=0, description="Lots of the candidate with the same group; the confidence compares their means.")
    conditions: Conditions | None = None
    product_form: ProductForm | None = Field(default=None, description="The form the measurements were made for; None: a property of the peptide itself, counted for every form of the item.")
    is_test_data: bool = Field(default=False, description="True: TEST DATA, not real experimental evidence.")
    source_ids: list[str] = Field(default_factory=list, description="The measurement IDs behind the value.")
    test_needed: str | None = Field(default=None, description="The measurement type still to run, the text the caller gave, or 'repeat the measurement' for a flagged row.")
    status: Literal["not_started", "pending_qc", "measured", "flagged"]


class FormulationResult(_Strict):
    candidate_id: str
    sequence: str
    lot_id: str
    forms: list[str]
    rows: list[MatrixRow]
    notes: list[str] = Field(default_factory=list)
