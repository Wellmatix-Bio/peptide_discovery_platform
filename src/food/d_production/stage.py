"""What it takes to make a candidate peptide from its parent protein: theoretical yield, enzymatic release routes and molecular properties. All values are theoretical."""
from __future__ import annotations

from dataclasses import dataclass

from Bio.SeqUtils.ProtParam import ProteinAnalysis

from food.a_proteins.fasta import Substrate
from food.b_digestion.engine import cumulative_cleavages
from food.b_digestion.masses import avg_mass, mono_mass
from food.b_digestion.settings import DEFAULT_SETTINGS, Settings

INTACT = "intact"  # both ends are cut and nothing inside is cut
NEEDS_MISSED_CLEAVAGES = "needs_missed_cleavages"  # both ends are cut, but the enzymes also cut inside it: it survives only if those cuts are missed
DESTROYED_LATER = "destroyed_in_later_stage"  # released at one stage, cut inside at a later stage of the same route
NOT_RELEASED = "not_released"  # no stage of the route cuts both ends

PROTON_MASS = 1.007276466621  # Da
PH = 7.4


# 1. Theoretical yield

def theoretical_yield(protein_sequence: str, peptide_sequence: str, available_protein_mass: float) -> float:
    """Y_max = n x MW_peptide / MW_protein x available protein mass, in the unit of the mass given.

    n is the number of non-overlapping copies of the peptide in the protein; the yield is 0 when the protein does not contain it. Molecular weights are average masses of the
    free chain and peptide (`avg_mass`). Release is assumed complete: no losses, no missed cleavages, no further cuts. Pass 1 as the mass to get the fraction of the protein mass.
    """
    if available_protein_mass < 0:
        raise ValueError("available_protein_mass must be >= 0")
    copies = protein_sequence.count(peptide_sequence) if peptide_sequence else 0
    if not copies:
        return 0.0
    try:
        return copies * avg_mass(peptide_sequence) / avg_mass(protein_sequence) * available_protein_mass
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
    release_stage: str | None  # first stage after which both ends are cut; None when no stage does
    n_boundary: tuple[str, ...]  # 'stage:enzyme' cutting before the peptide by the end of the route; ('protein_terminus',) when it starts the chain; () when uncut
    c_boundary: tuple[str, ...]
    internal_cuts_at_release: tuple[InternalCut, ...]  # inside the peptide when it is released
    internal_cuts_final: tuple[InternalCut, ...]  # inside it after the last stage
    missed_cleavages_required: int  # internal cuts at release that must be missed for the peptide to survive
    verdict: str

    @property
    def releases_intact(self) -> bool:
        return self.verdict == INTACT


def _boundary(cuts: dict[int, list[str]], site: int, terminus: bool) -> tuple[str, ...]:
    return ("protein_terminus",) if terminus else tuple(sorted(cuts.get(site, ())))


def _internal(cuts: dict[int, list[str]], start: int, end: int, sequence: str) -> tuple[InternalCut, ...]:
    return tuple(InternalCut(i - start + 1, sequence[i], tuple(sorted(cuts[i]))) for i in sorted(cuts) if start <= i < end)


def release_routes(peptide: str, protein: Substrate, settings: Settings = DEFAULT_SETTINGS) -> list[ReleaseRoute]:
    """One route per place the peptide sits in the protein and per digestion pathway of `settings` (single-enzyme and sequential).

    A route's stages run in order and cleavage is irreversible, so a bond cut at one stage stays cut. Raises ValueError when the protein does not contain the peptide.
    """
    seq = protein.sequence
    starts = [i for i in range(len(seq) - len(peptide) + 1) if seq.startswith(peptide, i)] if peptide else []
    if not starts:
        raise ValueError(f"{peptide} does not occur in {protein.substrate_id}")
    registry = settings.registry()
    routes: list[ReleaseRoute] = []
    for pathway in settings.pathways:
        by_stage = cumulative_cleavages(seq, pathway, registry)
        for start in starts:
            end = start + len(peptide) - 1  # 0-based, inclusive
            n_term, c_term = start == 0, end == len(seq) - 1
            released = next((k for k, cuts in enumerate(by_stage) if (n_term or start - 1 in cuts) and (c_term or end in cuts)), None)
            final = by_stage[-1]
            at_release = _internal(by_stage[released], start, end, seq) if released is not None else ()
            after = _internal(final, start, end, seq)
            if released is None:
                verdict = NOT_RELEASED
            elif at_release:
                verdict = NEEDS_MISSED_CLEAVAGES
            elif after:
                verdict = DESTROYED_LATER
            else:
                verdict = INTACT
            routes.append(ReleaseRoute(
                peptide=peptide, protein_id=protein.substrate_id, start=start + 1, end=end + 1, pathway=pathway.id,
                release_stage=None if released is None else pathway.stages[released].name,
                n_boundary=_boundary(final, start - 1, n_term), c_boundary=_boundary(final, end, c_term),
                internal_cuts_at_release=at_release, internal_cuts_final=after, missed_cleavages_required=len(at_release), verdict=verdict))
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
        sequence=sequence, length=len(sequence), monoisotopic_mass=mass, net_charge_ph7_4=analysis.charge_at_pH(PH), gravy=analysis.gravy(),
        aromatic_count=aromatic, aromatic_fraction=aromatic / len(sequence), cysteine_count=sequence.count("C"),
        mz_plus1=mass + PROTON_MASS, mz_plus2=(mass + 2 * PROTON_MASS) / 2)
