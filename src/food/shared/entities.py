"""The food run's entities: typed records that the run folder stores, one file per kind (food/shared/run_store.py).

Fields come from what the pipeline already produces; a record keeps any further key it was given (`extra="allow"`), so a new field of a stage is stored, not dropped.
Peptide and PeptideOrigin are `FoodPeptideCandidate` and `ParentOrigin`; the run's audit log and the reviews have their own writers.
"""

from __future__ import annotations

from typing import Any, Literal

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
    sequence_checksum: str  # SHA-256 of the sequence: the library match key and the duplicate check
    ingested_at: str  # UTC time the protein entered the run
    accession: str | None = None
    name: str | None = None
    kind: str | None = None  # chain, propeptide and so on
    food_source: str
    precursor_start: int  # residue 1 of the sequence in the UniProt entry; 1 when not known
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


class EvidenceMatch(BaseModel):
    """How one peptide, and for a designed peptide its template, relates to the labelled evidence peptides (the screening stage's `evidence*`, `template_evidence*` and `nearest_*` values)."""

    model_config = ConfigDict(extra="allow")

    peptide_id: str
    evidence_type: str | None = None
    evidence_direction: str | None = None
    evidence_peptide: str | None = None
    evidence_similarity: float | None = None
    evidence_study: str | None = None
    evidence_assay: str | None = None
    evidence_tier: str | None = None
    evidence_applies_to: str | None = None


class Measurement(BaseModel):
    """One raw reading. Technical replicates of the same biological replicate share its `biological_replicate_id`: they are not independent observations."""

    model_config = ConfigDict(extra="forbid")

    value: float = Field(ge=0)
    biological_replicate_id: str = Field(min_length=1)
    technical_replicate_id: str | None = Field(default=None, min_length=1)


def replicate_counts(measurements: list[Measurement]) -> tuple[int, dict[str, int]]:
    """The number of biological replicates (distinct ids) and the number of technical measurements under each."""
    per: dict[str, int] = {}
    for m in measurements:
        per[m.biological_replicate_id] = per.get(m.biological_replicate_id, 0) + 1
    return len(per), per


class AssayResultInput(BaseModel):
    """What the biology team reports about one assay of one peptide (the fields of the dashboard's assay form). It is an observation: it never changes a peptide's rank, its predictions or its evidence class.

    The raw data, controls and the fields after `qc` are optional (not recorded: None), so earlier results stay valid. `replicates` is required only without raw GLP-1 measurements: with them the server
    derives it as the number of biological replicates. `outcome` and `qc` stay as the biology team enters them: no approved acceptance or QC rules exist to derive them.
    """

    model_config = ConfigDict(extra="forbid")

    material: Literal["Purified peptide"]
    endpoint: Literal["Active GLP-1", "Total GLP-1"]
    outcome: Literal["Inconclusive", "Positive", "Negative"]
    concentration: float = Field(ge=0)
    unit: Literal["µM", "nM", "mg/mL", "µg/mL"]
    cell_model: str = Field(min_length=1)
    replicates: int | None = Field(default=None, ge=1)
    qc: Literal["Pending", "Pass", "Fail"]
    is_test_data: bool  # no default: a result is never silently taken as real data or as test data
    experiment_id: str | None = Field(
        default=None,
        min_length=1,
        description="Groups the measurements of one experiment.",
    )
    material_batch_id: str | None = Field(
        default=None,
        min_length=1,
        description="The batch of the ingredient that was actually tested.",
    )
    exposure_time: float | None = Field(
        default=None,
        ge=0,
        description="How long the cells were exposed; with `exposure_time_unit`.",
    )
    exposure_time_unit: Literal["min", "h"] | None = None
    measurement_unit: str | None = Field(
        default=None,
        min_length=1,
        description="Unit of the GLP-1 and control measurements, e.g. pg/mL.",
    )
    glp1: list[Measurement] | None = Field(
        default=None,
        min_length=1,
        description="Raw GLP-1 readings, one entry per technical measurement.",
    )
    vehicle_control: list[Measurement] | None = Field(
        default=None, min_length=1, description="The baseline."
    )
    positive_control: list[Measurement] | None = Field(
        default=None, min_length=1, description="Confirms the assay works."
    )
    negative_control: list[Measurement] | None = Field(
        default=None, min_length=1, description="The negative reference."
    )
    viability: list[Measurement] | None = Field(
        default=None,
        min_length=1,
        description="Cell viability readings; a possible cytotoxic effect.",
    )
    viability_unit: str | None = Field(default=None, min_length=1)
    identity_confirmed: bool | None = Field(
        default=None,
        description="Whether the tested material was confirmed to be what it is meant to be.",
    )
    assay_interference_status: (
        Literal["None detected", "Detected", "Not tested"] | None
    ) = Field(
        default=None,
        description="Whether the material interferes with the assay readout.",
    )

    @model_validator(mode="after")
    def _consistent(self):
        if self.replicates is None and self.glp1 is None:
            raise ValueError("replicates is required without raw GLP-1 measurements")
        if (self.exposure_time is None) != (self.exposure_time_unit is None):
            raise ValueError("exposure_time and exposure_time_unit go together")
        lists = {
            k: getattr(self, k)
            for k in (
                "glp1",
                "vehicle_control",
                "positive_control",
                "negative_control",
                "viability",
            )
            if getattr(self, k) is not None
        }
        if any(k != "viability" for k in lists) and self.measurement_unit is None:
            raise ValueError(
                "measurement_unit is required with GLP-1 or control measurements"
            )
        if "viability" in lists and self.viability_unit is None:
            raise ValueError("viability_unit is required with viability measurements")
        for name, ms in lists.items():
            ids = [(m.biological_replicate_id, m.technical_replicate_id) for m in ms]
            if len(set(ids)) != len(ids):
                raise ValueError(
                    f"{name}: a biological and technical replicate id pair appears twice"
                )
        return self


class AssayResult(AssayResultInput):
    """One assay result as stored under its peptide in the run's candidates file."""

    replicates: int = Field(
        ge=1,
        description="As entered; derived from the raw GLP-1 measurements (their biological replicates) when they are given.",
    )
    biological_replicates: int | None = Field(
        default=None,
        description="Distinct biological replicates among the raw GLP-1 measurements; None without them.",
    )
    technical_measurements: dict[str, int] | None = Field(
        default=None,
        description="Technical measurements under each biological replicate id of the raw GLP-1 measurements.",
    )
    id: str
    peptide_id: str
    recorded_at: str  # UTC, set by the server


class ValidationApprovalInput(BaseModel):
    """A reviewer's decision on the biological validation of one peptide as one material, grounded in stored assay results. The latest decision for a peptide and material stands; no other module uses it for now."""

    model_config = ConfigDict(extra="forbid")

    material: Literal["Purified peptide"]
    decision: Literal["Approved", "Not approved"]
    reviewer: str = Field(min_length=1)
    assay_result_ids: list[str] = Field(
        min_length=1,
        description="The stored results of this peptide and material the decision rests on: real data (not test data) with QC Pass.",
    )
    comment: str | None = Field(default=None, min_length=1)


class ValidationApproval(ValidationApprovalInput):
    id: str
    peptide_id: str
    material_batch_id: str | None = (
        None  # the preparation the cited results tested: they all name the same batch, or none; set by the server
    )
    recorded_at: str  # UTC, set by the server
