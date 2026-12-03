"""What it takes to make a candidate peptide from its parent protein: theoretical yield, enzymatic release routes and molecular properties. All values are theoretical."""

from __future__ import annotations

import json
from dataclasses import dataclass, replace

from Bio.SeqUtils.ProtParam import ProteinAnalysis

from food.a_proteins.fasta import Substrate
from food.b_digestion.engine import cumulative_cleavages
from food.b_digestion.masses import avg_mass, mono_mass
from food.b_digestion.settings import DEFAULT_SETTINGS, Pathway, Settings, Stage

INTACT = "intact"  # both ends are cut and nothing inside is cut
NEEDS_MISSED_CLEAVAGES = "needs_missed_cleavages"  # both ends are cut, but the enzymes also cut inside it: it survives only if those cuts are missed
DESTROYED_LATER = "destroyed_in_later_stage"  # released at one stage, cut inside at a later stage of the same route
NOT_RELEASED = "not_released"  # no stage of the route cuts both ends


THERMOLYSIN_RULE = {
    "pattern": r"[^DE](?=[AFILMV][^P])",
    "source": "Expasy PeptideCutter (Gasteiger 2005), https://web.expasy.org/peptide_cutter/",
    "description": "Thermolysin: before A/F/I/L/M/V (not before P), not after D/E. No pH range: the rule does not state one.",
}
PRODUCTION_SETTINGS = replace(
    DEFAULT_SETTINGS,
    name=f"{DEFAULT_SETTINGS.name}+thermolysin",
    pathways=(
        *DEFAULT_SETTINGS.pathways,
        Pathway("thermolysin_only", (Stage("hydrolysis", ("thermolysin",)),)),
    ),
    custom_enzymes=(("thermolysin", json.dumps(THERMOLYSIN_RULE, sort_keys=True)),),
)
PRODUCTION_SETTINGS.validate()

PROTON_MASS = 1.007276466621  # Da
PH = 7.4


# 1. Theoretical yield


def theoretical_yield(
    protein_sequence: str,
    peptide_sequence: str,
    available_protein_mass: float,
    copies: int | None = None,
) -> float:
    """Y_max = n x MW_peptide / MW_protein x available protein mass, in the unit of the mass given.

    n is `copies` when given (`assess_ingredient` passes the copies released intact), else the number of non-overlapping copies of the peptide in the protein; the yield is 0 when n is 0. Molecular weights are average masses of the
    free chain and peptide (`avg_mass`). Release is assumed complete: no losses, no missed cleavages, no further cuts. Pass 1 as the mass to get the fraction of the protein mass.
    """
    if available_protein_mass < 0:
        raise ValueError("available_protein_mass must be >= 0")
    if copies is None:
        copies = protein_sequence.count(peptide_sequence) if peptide_sequence else 0
    if not copies:
        return 0.0
    try:
        return (
            copies
            * avg_mass(peptide_sequence)
            / avg_mass(protein_sequence)
            * available_protein_mass
        )
    except KeyError as exc:
        raise ValueError(f"non-standard residue {exc} in the sequence") from exc


# 2. Enzymatic release routes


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


def _boundary(cuts: dict[int, list[str]], site: int, terminus: bool) -> tuple[str, ...]:
    return ("protein_terminus",) if terminus else tuple(sorted(cuts.get(site, ())))


def _internal(
    cuts: dict[int, list[str]], start: int, end: int, sequence: str
) -> tuple[InternalCut, ...]:
    return tuple(
        InternalCut(i - start + 1, sequence[i], tuple(sorted(cuts[i])))
        for i in sorted(cuts)
        if start <= i < end
    )


def release_routes(
    peptide: str, protein: Substrate, settings: Settings = DEFAULT_SETTINGS
) -> list[ReleaseRoute]:
    """One route per place the peptide sits in the protein and per digestion pathway of `settings` (single-enzyme and sequential).

    A route's stages run in order and cleavage is irreversible, so a bond cut at one stage stays cut. Raises ValueError when the protein does not contain the peptide.
    """
    seq = protein.sequence
    starts = (
        [i for i in range(len(seq) - len(peptide) + 1) if seq.startswith(peptide, i)]
        if peptide
        else []
    )
    if not starts:
        raise ValueError(f"{peptide} does not occur in {protein.substrate_id}")
    registry = settings.registry()
    routes: list[ReleaseRoute] = []
    for pathway in settings.pathways:
        by_stage = cumulative_cleavages(seq, pathway, registry)
        for start in starts:
            end = start + len(peptide) - 1  # 0-based, inclusive
            n_term, c_term = start == 0, end == len(seq) - 1
            released = next(
                (
                    k
                    for k, cuts in enumerate(by_stage)
                    if (n_term or start - 1 in cuts) and (c_term or end in cuts)
                ),
                None,
            )
            final = by_stage[-1]
            at_release = (
                _internal(by_stage[released], start, end, seq)
                if released is not None
                else ()
            )
            after = _internal(final, start, end, seq)
            if released is None:
                verdict = NOT_RELEASED
            elif at_release:
                verdict = NEEDS_MISSED_CLEAVAGES
            elif after:
                verdict = DESTROYED_LATER
            else:
                verdict = INTACT
            routes.append(
                ReleaseRoute(
                    peptide=peptide,
                    protein_id=protein.substrate_id,
                    start=start + 1,
                    end=end + 1,
                    pathway=pathway.id,
                    release_stage=(
                        None if released is None else pathway.stages[released].name
                    ),
                    n_boundary=_boundary(final, start - 1, n_term),
                    c_boundary=_boundary(final, end, c_term),
                    internal_cuts_at_release=at_release,
                    internal_cuts_final=after,
                    missed_cleavages_required=len(at_release),
                    verdict=verdict,
                )
            )
    return routes


# 3. Molecular properties: linear, free termini, no modifications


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


def molecular_properties(sequence: str) -> MolecularProperties:
    """Raises ValueError on an empty sequence or a residue other than the 20 standard amino acids."""
    if not sequence:
        raise ValueError("empty sequence")
    try:
        mass = mono_mass(sequence)
    except KeyError as exc:
        raise ValueError(f"non-standard residue {exc} in {sequence}") from exc
    analysis = ProteinAnalysis(sequence)
    aromatic = sum(sequence.count(a) for a in "FWY")
    return MolecularProperties(
        sequence=sequence,
        length=len(sequence),
        monoisotopic_mass=mass,
        net_charge_ph7_4=analysis.charge_at_pH(PH),
        gravy=analysis.gravy(),
        aromatic_count=aromatic,
        aromatic_fraction=aromatic / len(sequence),
        cysteine_count=sequence.count("C"),
        mz_plus1=mass + PROTON_MASS,
        mz_plus2=(mass + 2 * PROTON_MASS) / 2,
    )


# 4. One peptide from one protein: yield, production route and molecular properties together

_VERDICT_ORDER = (
    INTACT,
    NEEDS_MISSED_CLEAVAGES,
    DESTROYED_LATER,
    NOT_RELEASED,
)  # best first


@dataclass(frozen=True)
class PathwayYield:
    pathway: str
    intact_copies: int  # places where this pathway alone releases the peptide intact
    max_yield: float | None  # in the unit of available_mass; None without a mass
    yield_fraction: float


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


def assess_ingredient(
    peptide_sequence: str,
    protein_sequence: str,
    available_mass: float | None,
    digestion_settings: Settings,
) -> IngredientAssessment:
    """The theoretical yield, the best production route and the molecular properties of one peptide made from one protein.

    The yield is worked out for each pathway on its own: it counts the places where that pathway alone releases the peptide intact, so it is 0 for a pathway that releases it intact
    nowhere. The selected pathway is the one with the highest yield (the first in the settings' order among equals) and the best route is its first intact place. When no pathway
    releases the peptide intact the best route is the one with the best verdict (needs missed cleavages, then destroyed later, then not released); among equals the fewest missed
    cleavages, then the fewest internal cuts, then the first in the order of the settings' pathways and of the places in the protein. Raises ValueError when the protein does not
    contain the peptide, for a negative mass or a residue other than the 20 standard amino acids. Without an available mass the maximum yield is None and the yield fraction is
    still given.
    """
    protein = Substrate(
        substrate_id="protein",
        accession="protein",
        precursor_start=1,
        precursor_end=len(protein_sequence),
        sequence=protein_sequence,
    )
    routes = release_routes(peptide_sequence, protein, digestion_settings)
    pathway_yields = tuple(
        PathwayYield(
            pathway=pathway.id,
            intact_copies=copies,
            max_yield=(
                None
                if available_mass is None
                else theoretical_yield(
                    protein_sequence, peptide_sequence, available_mass, copies
                )
            ),
            yield_fraction=theoretical_yield(
                protein_sequence, peptide_sequence, 1.0, copies
            ),
        )
        for pathway in digestion_settings.pathways
        for copies in [
            sum(1 for r in routes if r.pathway == pathway.id and r.releases_intact)
        ]
    )  # one route per place and pathway
    chosen = max(
        pathway_yields, key=lambda y: y.intact_copies
    )  # max keeps the first of equals
    if chosen.intact_copies:
        best = next(
            r for r in routes if r.pathway == chosen.pathway and r.releases_intact
        )
    else:
        best = min(
            enumerate(routes),
            key=lambda item: (
                _VERDICT_ORDER.index(item[1].verdict),
                item[1].missed_cleavages_required,
                len(item[1].internal_cuts_final),
                item[0],
            ),
        )[1]
    props = molecular_properties(peptide_sequence)
    return IngredientAssessment(
        available_mass=available_mass,
        max_yield=chosen.max_yield,
        yield_fraction=chosen.yield_fraction,
        pathway_yields=pathway_yields,
        production_route=best,
        release_verdict=best.verdict,
        internal_cleavage_sites=best.internal_cuts_final,
        length=props.length,
        monoisotopic_mass=props.monoisotopic_mass,
        net_charge_ph7_4=props.net_charge_ph7_4,
        gravy=props.gravy,
        aromatic_fraction=props.aromatic_fraction,
        cysteine_count=props.cysteine_count,
        mz_plus1=props.mz_plus1,
        mz_plus2=props.mz_plus2,
    )
