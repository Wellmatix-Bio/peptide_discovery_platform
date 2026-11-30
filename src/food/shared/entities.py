"""The food run's entities: typed records that the run folder stores, one file per kind (food/shared/run_store.py).

Fields come from what the pipeline already produces; a record keeps any further key it was given (`extra="allow"`), so a new field of a stage is stored, not dropped.
Peptide, PeptideOrigin and Protein are `FoodCandidate`, `ParentOrigin` and `Protein`; the run's audit log and the reviews have their own writers.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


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


class ProteinFamily(BaseModel):
    """The family cluster a protein of the run was assigned to, and where that assignment came from."""

    protein_id: str
    cluster: str | None = None
    source: str | None = None  # family, sequence or protein_id
    protein_family: str | None = None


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


class RankingResult(BaseModel):
    """What the ranking stage decided about one peptide: its objectives, applicability, rank, Pareto front, cluster and shortlist place, with the reasons."""

    model_config = ConfigDict(extra="allow")

    peptide_id: str
    rank: int
    pareto_front: int | None = None
    n_fronts: int | None = None
    cluster: int | None = None
    shortlist_position: int | None = None
    shortlist_reason: str | None = None
    rationale: str = ""
    limitations: str = ""


class AssayResultInput(BaseModel):
    """What the biology team reports about one assay of one peptide (the fields of the dashboard's assay form). It is an observation: it never changes a peptide's rank, its predictions or its evidence class."""

    model_config = ConfigDict(extra="forbid")

    material: Literal["Purified peptide", "Hydrolysate", "Intact protein"]
    endpoint: Literal["Active GLP-1", "Total GLP-1"]
    outcome: Literal["Inconclusive", "Positive", "Negative"]
    concentration: float = Field(ge=0)
    unit: Literal["\u00b5M", "nM", "mg/mL", "\u00b5g/mL"]
    cell_model: str = Field(min_length=1)
    replicates: int = Field(ge=1)
    qc: Literal["Pending", "Pass", "Fail"]
    is_test_data: bool  # no default: a result is never silently taken as real data or as test data


class AssayResult(AssayResultInput):
    """One assay result as stored under its peptide in the run's candidates file."""

    id: str
    peptide_id: str
    recorded_at: str  # UTC, set by the server
