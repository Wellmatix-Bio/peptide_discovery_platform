"""The food pipeline's candidate: a `Candidate` that also carries where the peptide came from, how it was made, and whether it was observed or only predicted."""

from __future__ import annotations

from collections import defaultdict
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, computed_field, model_validator

from food.b_digestion.hydrolysate.condition import HydrolysisCondition
from food.b_digestion.hydrolysate.masses import molecular_weight
from food.b_digestion.purified_peptide import masses
from schemas.candidate import Candidate

OriginType = Literal["DIGESTION_DERIVED", "SYNTHETIC_DESIGN", "LITERATURE_KNOWN"]

#: THEORETICAL is a prediction (an enzyme rule or a model); OBSERVED is a measurement (e.g. LC-MS/MS). They are never merged.
EvidenceClass = Literal["THEORETICAL", "OBSERVED"]

MaterialClass = Literal["peptide"]


def origin_product_type(is_limit_product: bool | None) -> str | None:
    """FINAL_PRODUCT when no enzyme of the pathway cuts inside the peptide any more (a limit product); INTERMEDIATE_PRODUCT when one still could; None when unknown."""
    if is_limit_product is None:
        return None
    return "FINAL_PRODUCT" if is_limit_product else "INTERMEDIATE_PRODUCT"


def peptide_product_type(
    origin_type: str, is_limit_flags: list[bool | None]
) -> str | None:
    """For a digestion-derived peptide: FINAL_PRODUCT if some pathway leaves it uncut inside, otherwise INTERMEDIATE_PRODUCT. None for a designed peptide, which is not a digestion product."""
    if origin_type != "DIGESTION_DERIVED" or not is_limit_flags:
        return None
    return "FINAL_PRODUCT" if any(is_limit_flags) else "INTERMEDIATE_PRODUCT"


def any_allergen_source(flags: list[bool | None]) -> bool | None:
    """True if any parent is an allergen source; False only if every parent is known not to be; None if that is unknown."""
    if any(f is True for f in flags):
        return True
    if flags and all(f is False for f in flags):
        return False
    return None


class ParentOrigin(BaseModel):
    """One way a peptide arises from one parent protein (one digestion pathway and stage, or one generation template)."""

    protein_id: str = Field(min_length=1)  # the library record, e.g. "P02754:17-178"
    accession: str = ""
    #: The six protein facts below are held here while the run is in memory but are not saved with the candidate: they are saved once per protein in the run's `proteins.json`
    #: and put back on load (food/shared/io.py), so a peptide with many parents does not repeat them.
    protein_version: str | None = Field(
        default=None, exclude=True
    )  # UniProt entry version, when known
    protein_checksum: str | None = Field(
        default=None, exclude=True
    )  # of the parent sequence, so the lineage survives a registry change
    food_source: str = Field(default="", exclude=True)
    #: True / False when the library says so, None when it has not been assessed. None is not False.
    allergen_source: bool | None = Field(default=None, exclude=True)
    #: The two ends of the parent protein chain, from the library FASTA (a TERMINUS_MEANING code); None when the input did not say. Not the peptide's own ends (`n_term`, `c_term`).
    protein_n_terminus: str | None = Field(default=None, exclude=True)
    protein_c_terminus: str | None = Field(default=None, exclude=True)

    start_in_product: int | None = Field(default=None, ge=1)
    end_in_product: int | None = Field(default=None, ge=1)
    start_in_precursor: int | None = Field(default=None, ge=1)
    end_in_precursor: int | None = Field(default=None, ge=1)

    pathway: str = ""
    stage: str = ""
    enzymes: list[str] = Field(default_factory=list)
    ph: float | None = None
    missed_cleavages_stage: int | None = Field(default=None, ge=0)
    missed_cleavages_final: int | None = Field(default=None, ge=0)
    n_term: str = ""  # "protein_terminus" or the stage:enzyme that cuts there
    c_term: str = ""
    is_limit_product: bool | None = None
    degree_of_hydrolysis: float | None = Field(default=None, ge=0, le=1)  # of the parent protein by this pathway: its cut bonds over all its bonds, once every stage has run; the same on every origin of the pair, a theoretical ceiling (no kinetics)
    #: The digestion run again for this origin (food/b_digestion/purified_peptide/explain.py): the stages with their enzymes and pH, the cut on each side with its flanking residues, the cuts still inside it,
    #: and final or intermediate. For a designed peptide it describes the template fragment. None for runs made before it existed.
    digestion_detail: dict | None = None

    @computed_field
    @property
    def digestion_product_type(self) -> str | None:
        return origin_product_type(self.is_limit_product)


class FoodPeptideCandidate(Candidate):
    id: str = Field(
        pattern=r"^PEP-[0-9A-F]{12}$"
    )  # PEP- and the first 12 hex digits of the sequence's SHA-256, in capitals (food/b_digestion/purified_peptide/engine.py peptide_id)
    origin_type: OriginType
    evidence_class: EvidenceClass = "THEORETICAL"
    material_class: MaterialClass = "peptide"
    generation_method: str = ""  # e.g. "in_silico_digestion"
    parents: list[ParentOrigin] = Field(default_factory=list)
    parent_clusters: list[str] = Field(
        default_factory=list
    )  # held in memory; the saved files leave it out and food/shared/derived.py puts it back
    chemistry_notes: str = ""
    #: LC-MS/MS records that observed the peptide. The shape is not defined yet (no measured data enters the pipeline); `OBSERVED` is refused without at least one.
    lcms_evidence: list[dict] = Field(default_factory=list)

    @model_validator(mode="after")
    def _digestion_needs_a_parent(self) -> "FoodPeptideCandidate":
        if self.origin_type == "DIGESTION_DERIVED" and not self.parents:
            raise ValueError(
                "a DIGESTION_DERIVED peptide needs at least one parent origin"
            )
        return self

    @model_validator(mode="after")
    def _observed_needs_lcms_evidence(self) -> "FoodPeptideCandidate":
        if self.evidence_class == "OBSERVED" and not self.lcms_evidence:
            raise ValueError(
                "a peptide is OBSERVED only with LC-MS/MS evidence; without it, it stays THEORETICAL"
            )
        return self

    @computed_field
    @property
    def digestion_product_type(self) -> str | None:
        return peptide_product_type(
            self.origin_type, [p.is_limit_product for p in self.parents]
        )

    @computed_field
    @property
    def any_parent_allergen_source(self) -> bool | None:
        return any_allergen_source([p.allergen_source for p in self.parents])

    @computed_field
    @property
    def mono_mass(self) -> float:
        """Monoisotopic mass of the linear peptide with free ends, in Da."""
        return round(masses.mono_mass(self.sequence), 5)

    @computed_field
    @property
    def avg_mass(self) -> float:
        """Average mass of the linear peptide with free ends, in Da."""
        return masses.avg_mass(self.sequence)


class HydrolysateCandidate(BaseModel):
    """Result of a simulated hydrolysis; expected abundances are per parent molecule."""

    model_config = ConfigDict(arbitrary_types_allowed=True, frozen=True)

    protein: str = Field(description="Original (intact) protein sequence")
    bond_probabilities: np.ndarray = Field(
        description="Final cumulative cleavage probability of each peptide bond; "
        "length len(protein) - 1, entry i is the bond after residue i"
    )
    stage_dh: list[float] = Field(
        description="Cumulative degree of hydrolysis (0-1) after each stage"
    )
    copies: dict[str, float] = Field(
        description="Expected copies per parent molecule of each fragment sequence "
        "(identical sequences aggregated; fractional values are population averages)"
    )

    @property
    def degree_of_hydrolysis(self) -> float:
        return self.stage_dh[-1]

    def molar_fractions(self) -> dict[str, float]:
        total = sum(self.copies.values())
        return {s: n / total for s, n in self.copies.items()}

    def mass_fractions(self) -> dict[str, float]:
        mass = {s: n * molecular_weight(s) for s, n in self.copies.items()}
        total = sum(mass.values())
        return {s: m / total for s, m in mass.items()}

    def length_distribution(self) -> dict[int, float]:
        """Expected copies per parent molecule by peptide length."""
        out: dict[int, float] = defaultdict(float)
        for s, n in self.copies.items():
            out[len(s)] += n
        return dict(sorted(out.items()))

    def mw_distribution(self, bin_width: float = 500.0) -> dict[float, float]:
        """Mass fraction by molecular-weight bin, keyed by the bin's lower edge (Da)."""
        out: dict[float, float] = defaultdict(float)
        for s, f in self.mass_fractions().items():
            out[bin_width * (molecular_weight(s) // bin_width)] += f
        return dict(sorted(out.items()))

    def yield_of(self, peptide: str) -> float:
        """Expected copies of a peptide per parent molecule."""
        return self.copies.get(peptide, 0.0)


class FoodHydrolysateCandidate(Candidate):
    """One (protein, hydrolysis condition) pair as it moves through the hydrolysate pipeline. `sequence` is the parent protein; `hydrolysate` is its simulated composition once the simulation has run."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    substrate_id: str
    accession: str = ""
    food_source: str = ""
    allergen_source: bool | None = None  # True / False when the library or the run says so, None when not established
    condition: HydrolysisCondition
    hydrolysate: HydrolysateCandidate | None = Field(default=None, exclude=True)  # the composition is large: it is saved on its own, not inside every snapshot
