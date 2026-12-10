"""The food run's entities: typed records that the run folder stores, one file per kind (food/shared/run_store.py).

Fields come from what the pipeline already produces; a record keeps any further key it was given (`extra="allow"`), so a new field of a stage is stored, not dropped.
Peptide and PeptideOrigin are `FoodPeptideCandidate` and `ParentOrigin`; the run's audit log and the reviews have their own writers.
"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
import hashlib
import json
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Reviewer(BaseModel):
    """Who records a biological review decision. Not used yet: a review record carries the reviewer's name as text."""

    name: str


class ProteaseRule(BaseModel):
    name: str  # e.g. pepsin_ph1.3
    ph_range: Any = None
    description: str = ""
    source: str = ""
    validation: str = ""
    validated: bool = False


class Protease(BaseModel):
    """One protease as the run's digestion settings know it, with its cleavage rules and what the benchmark said about them."""

    name: str
    default_pathway: str
    default_rule: str
    settings_version: str
    rules: list[ProteaseRule]
    warning: str = ""


class Protein(BaseModel):
    """One protein of a run, a line of `proteins.jsonl`: what the upload or the library entry says, and what an exact library match adds."""

    protein_id: str  # PRT-0001, numbered in input order after deduplication
    sequence: str
    sequence_checksum: (
        str  # SHA-256 of the sequence: the library match key and the duplicate check
    )
    ingested_at: str  # UTC time the protein entered the run
    accession: str | None = None
    name: str | None = None
    kind: str | None = None  # chain, propeptide and so on
    food_source: str
    precursor_start: (
        int  # residue 1 of the sequence in the UniProt entry; 1 when not known
    )
    precursor_end: int  # the last residue; the length when not known
    n_terminus: str = "FREE"  # a TERMINUS_MEANING code
    c_terminus: str = "FREE"
    # from the library on an exact match, else empty
    allergen_flag: bool | None = None  # None is not False
    protein_family: str | None = None
    sequence_version: str | None = None
    uniprot_release: str | None = None
    organism: str | None = None
    taxon_id: int | None = None
    source_status: str | None = None
    reviewed: bool | None = None
    # set by the worker after clustering
    cluster: str | None = None
    cluster_source: str | None = None  # family, sequence or protein_id
    # supplied later in the pipeline
    supplier: str | None = None
    lot_id: str | None = None
    price_per_g: Any = None
    available_mass_mg: Any = None


class ProteinQCIssue(BaseModel):
    """An upload record that was dropped (an error), or a duplicate that was left out (a warning)."""

    record: int  # 1-based position of the record in the upload
    protein_id: str | None = None  # empty: no protein was made from the record
    severity: Literal["error", "warning"]
    code: str
    message: str
    header: str = ""


class FoodRun(BaseModel):
    """A food run: what it was asked to do and how it ended."""

    run_id: str
    seed: int
    fasta_path: str
    source_records_path: str = ""
    model_store: str = ""
    food_source: str = ""
    allergen_source: bool | None = None
    status: str = "running"
    n_final: int | None = None
    error: str | None = None


class ModelPrediction(BaseModel):
    """One screening model's result for one peptide."""

    model_config = ConfigDict(extra="allow")

    peptide_id: str
    model: str
    score: float
    label: str = ""
    applicability: str = ""
    detail: str = ""


def _new_id(prefix: str) -> str:
    return f"{prefix}-{uuid4().hex[:8]}"


def _now() -> datetime:
    return datetime.now(timezone.utc)


class MeasurementType(str, Enum):
    release_efficiency = "release_efficiency"
    purification_recovery = "purification_recovery"
    purity = "purity"
    observed_mass = "observed_mass"
    fingerprint_similarity = "fingerprint_similarity"
    contaminant_level = "contaminant_level"
    solubility = "solubility"
    stability = "stability"
    dissolution_time = "dissolution_time"
    digestion_survival = "digestion_survival"
    bitterness = "bitterness"
    content_uniformity = "content_uniformity"
    microbial_count = "microbial_count"
    glp1_secretion = "glp1_secretion"
    cell_viability = "cell_viability"


UNITS: dict[MeasurementType, tuple[str, ...]] = {
    MeasurementType.release_efficiency: ("fraction",),
    MeasurementType.purification_recovery: ("fraction",),
    MeasurementType.digestion_survival: ("fraction",),
    MeasurementType.fingerprint_similarity: ("fraction",),
    MeasurementType.purity: ("mass_fraction",),
    MeasurementType.observed_mass: ("Da",),
    MeasurementType.contaminant_level: ("ppm",),
    MeasurementType.solubility: ("mg/mL",),
    MeasurementType.stability: ("percent_remaining",),
    MeasurementType.dissolution_time: ("minutes",),
    MeasurementType.bitterness: ("panel_score",),
    MeasurementType.content_uniformity: ("percent_of_label_claim",),
    MeasurementType.microbial_count: ("CFU/g",),
    MeasurementType.glp1_secretion: ("pg/mL", "pM", "fold_over_control"),
    MeasurementType.cell_viability: ("percent",),
}
# (low, high, low_is_open)
RANGES: dict[MeasurementType, tuple[float | None, float | None, bool]] = {
    MeasurementType.release_efficiency: (0, 1, False),
    MeasurementType.purification_recovery: (0, 1, False),
    MeasurementType.digestion_survival: (0, 1, False),
    MeasurementType.fingerprint_similarity: (0, 1, False),
    MeasurementType.purity: (0, 1, True),
    MeasurementType.observed_mass: (0, None, True),
    MeasurementType.contaminant_level: (0, None, False),
    MeasurementType.solubility: (0, None, False),
    MeasurementType.stability: (0, 100, False),
    MeasurementType.dissolution_time: (0, None, False),
    MeasurementType.content_uniformity: (0, None, False),
    MeasurementType.microbial_count: (0, None, False),
    MeasurementType.cell_viability: (0, 100, False),
}
ASSAY_TYPES = (MeasurementType.glp1_secretion, MeasurementType.cell_viability)


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")

    def content_hash(self) -> str:
        """SHA-256 of the record's content, without any `version_hash` it carries."""
        body = self.model_dump(mode="json", exclude={"version_hash"})
        return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()


class Conditions(_Strict):
    """Test setup. Same candidate, lot, type and conditions means replicates."""

    ph: float | None = Field(default=None, ge=0, le=14)
    temperature_c: float | None = None  # degrees Celsius
    time_h: float | None = Field(
        default=None,
        ge=0,
        description="Incubation, storage or digestion time in hours.",
    )
    medium: str | None = None
    concentration: float | None = Field(default=None, ge=0)
    concentration_unit: Literal["ug/mL", "mg/mL", "uM", "mM"] | None = None
    digestion_state: Literal["none", "before", "after"] | None = None
    other: dict[str, str] = Field(default_factory=dict)


class AssayContext(_Strict):
    """Biology fields for glp1_secretion and cell_viability."""

    cell_model: str | None = Field(default=None, examples=["STC-1"])
    glp1_form: Literal["active", "total"] | None = None
    normalization: str | None = Field(default=None, examples=["fold over vehicle"])
    baseline_value: float | None = None
    viability_pct: float | None = Field(default=None, ge=0, le=100)
    result_call: Literal["positive", "negative", "inconclusive"] | None = None


class ControlReading(_Strict):
    role: Literal["vehicle", "positive", "negative"]
    name: str = Field(examples=["forskolin"])
    value: float
    unit: str


ProductForm = Literal["tablet_capsule", "powder_sachet", "ready_to_drink"]


class Measurement(_Strict):
    """One measured value of one peptide lot.

    Required (typed by a person): candidate_id, lot_id, type, value, unit, method.
    Everything else has a default. For glp1_secretion also: conditions.concentration
    with unit, assay.cell_model and assay.glp1_form.
    """

    # required
    candidate_id: str = Field(min_length=1, examples=["PEP-001"])
    lot_id: str = Field(
        min_length=1,
        description="Synthesized peptide batch tested.",
        examples=["LOT-001"],
    )
    type: MeasurementType
    value: float = Field(allow_inf_nan=False, examples=[0.91])
    unit: str = Field(min_length=1, examples=["mass_fraction"])
    method: str = Field(min_length=1, examples=["HPLC"])

    # automatic
    measurement_id: str = Field(default_factory=lambda: _new_id("M"))
    recorded_at: datetime = Field(
        default_factory=_now, description="When the record was saved."
    )
    operator: str = "unknown"
    qc_status: Literal["pending", "passed", "failed"] = "pending"
    material_type: Literal["peptide"] = "peptide"
    n_terminus: Literal["free", "acetyl"] = "free"
    c_terminus: Literal["free", "amide"] = "free"
    version_hash: str | None = Field(
        default=None, description="Filled in by the system on save."
    )

    # optional
    performed_at: datetime = Field(
        default_factory=_now, description="When the test was done."
    )
    uncertainty: float | None = Field(default=None, ge=0)
    n_replicates: int | None = Field(default=None, ge=1)
    replicate_kind: Literal["technical", "biological"] | None = None
    product_form: ProductForm | None = Field(
        default=None,
        description="Product form this value was measured for. Empty = a property of the peptide itself, counts for all forms.",
    )
    conditions: Conditions = Field(default_factory=Conditions)
    assay: AssayContext | None = None
    protocol_ref: str | None = None
    standard_used: str | None = None
    raw_data_ref: str | None = None
    analysis_version: str | None = None
    replaces: str | None = Field(
        default=None, description="measurement_id this record corrects."
    )
    notes: str | None = None

    @model_validator(mode="after")
    def _unit_range_assay(self):
        if self.unit not in UNITS[self.type]:
            raise ValueError(
                f"{self.type.value} is measured in {' or '.join(UNITS[self.type])}, not {self.unit}"
            )
        low, high, low_open = RANGES.get(self.type, (None, None, False))
        if (
            low is not None and (self.value <= low if low_open else self.value < low)
        ) or (high is not None and self.value > high):
            raise ValueError(f"{self.type.value} out of range: {self.value}")
        if self.type in ASSAY_TYPES and self.assay is None:
            raise ValueError(f"{self.type.value} needs assay")
        if self.type == MeasurementType.glp1_secretion:
            c, a = self.conditions, self.assay or AssayContext()
            if c.concentration is None or a.cell_model is None or a.glp1_form is None:
                raise ValueError(
                    "glp1_secretion needs concentration, cell_model and glp1_form"
                )
        if self.replaces == self.measurement_id:
            raise ValueError("a measurement cannot replace itself")
        return self


class Experiment(_Strict):
    """One run. Protocol, controls and similar are entered once here."""

    measurements: list[Measurement] = Field(min_length=1)

    id: str = Field(default_factory=lambda: _new_id("EXP"))
    kind: Literal[
        "glp1_assay",
        "hplc",
        "lcms",
        "solubility_test",
        "stability_test",
        "digestion_run",
        "other",
    ] = "other"
    operator: str = "unknown"
    performed_at: datetime = Field(default_factory=_now)
    protocol_ref: str | None = None
    controls: list[ControlReading] = Field(default_factory=list)
    is_test_data: bool = False
    notes: str | None = None


class AssayDataEntry(_Strict):
    """One experiment's results for one peptide, stored under the peptide in the candidates file."""

    candidate_id: str = Field(min_length=1)
    experiment: Experiment


class ReviewDecision(_Strict):
    candidate_id: str = Field(min_length=1)
    decision: Literal["approve", "hold", "reject"]
    reviewer: str = Field(min_length=1)
    decided_at: datetime = Field(default_factory=_now)
    reasons: str = Field(default_factory=str)
