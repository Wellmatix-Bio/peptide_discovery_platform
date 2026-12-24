"""Hydrolysis engine: staged, probabilistic protein digestion built on enzyme.PROTEASES.

Within a stage, enzymes share one environment and act independently, so their per-bond
cleavage probabilities combine as 1 - prod(1 - p_e). Across stages, cumulative bond
probabilities follow P = P_prev + (1 - P_prev) * p_stage, so a bond cleaved earlier
cannot be cleaved again. Each bond's rate is scaled by a fixed MEROPS P1-P1' weight,
evaluated once on the intact protein (not re-evaluated at fragment termini).
"""

import math
from collections import defaultdict

import numpy as np

from food.shared.candidate import HydrolysateCandidate

from ..masses import RESIDUE_MASS
from .enzyme import PROTEASES


def cleavage_probabilities(
    protein: str,
    enzyme: str,
    temperature: float,
    ph: float,
    time: float,
    dose: float,
    substrate_concentration: float,
) -> np.ndarray:
    """Per-bond cleavage probability for one enzyme.

    Returns an array of length len(protein) - 1; entry i is the bond after residue i.
    Temperature is in deg C, time in minutes; dose / substrate is the enzyme-to-protein
    mass ratio (both in the same units).
    """
    return PROTEASES[enzyme].cleavage_probability(
        protein, temperature + 273.15, ph, time, dose, substrate_concentration
    )


def combine_independent(probabilities: list[np.ndarray]) -> np.ndarray:
    return 1 - np.prod([1 - p for p in probabilities], axis=0)


def fragment_copies(
    protein: str, bond_p: np.ndarray, min_copies: float = 1e-9
) -> dict[str, float]:
    """Expected copies per parent molecule of every fragment, aggregated by sequence.

    N_ij = p_i * p_j * prod_{i<k<j}(1 - p_k); the termini have boundary probability 1.
    Fragments whose expected copies fall below min_copies are dropped.
    """
    cuts = [0] + [int(i) + 1 for i in np.flatnonzero(bond_p)] + [len(protein)]
    probs = [1.0] + [float(bond_p[c - 1]) for c in cuts[1:-1]] + [1.0]
    copies: dict[str, float] = defaultdict(float)
    for a in range(len(cuts) - 1):
        intact = 1.0  # probability that every bond strictly between a and b survives
        for b in range(a + 1, len(cuts)):
            if probs[a] * intact < min_copies:
                break
            copies[protein[cuts[a] : cuts[b]]] += probs[a] * probs[b] * intact
            intact *= 1 - probs[b]
    return dict(copies)


# Allowed digestion pathways: the enzymes of each stage (enzymes in a stage act together).
# Stage names: pepsin acts in the gastric stage, trypsin/chymotrypsin in the intestinal one.
PATHWAYS: dict[str, list[list[str]]] = {
    "pepsin_only": [["pepsin"]],  # gastric
    "trypsin_only": [["trypsin"]],  # intestinal
    "chymotrypsin_only": [["chymotrypsin"]],  # intestinal
    "intestinal": [["trypsin", "chymotrypsin"]],  # intestinal
    "gastric_to_intestinal": [
        ["pepsin"],
        ["trypsin", "chymotrypsin"],
    ],  # gastric, intestinal
}


def simulate_pathway(pathway: str, protein: str, **conditions) -> HydrolysateCandidate:
    """simulate_hydrolysis for a named pathway; conditions are its remaining arguments."""
    if pathway not in PATHWAYS:
        raise ValueError(f"unknown pathway {pathway!r}; choose from {sorted(PATHWAYS)}")
    return simulate_hydrolysis(protein, PATHWAYS[pathway], **conditions)


def simulate_hydrolysis(
    protein: str,
    enzymes: list[list[str]],
    temperature: list[float],
    ph: list[float],
    time: list[float],
    dose: list[list[float]],
    substrate_concentration: float,
    min_copies: float = 1e-9,
) -> HydrolysateCandidate:
    """Simulate sequential stages of simultaneous enzyme digestion.

    Per stage: temperature (deg C), ph, time (min); per enzyme: dose (mg/L).
    substrate_concentration is the original protein concentration (mg/L).
    """
    n = len(enzymes)
    if not (len(temperature) == len(ph) == len(time) == len(dose) == n):
        raise ValueError("temperature, ph, time and dose need one entry per stage")
    if any(len(e) != len(d) for e, d in zip(enzymes, dose)):
        raise ValueError("each stage needs one dose per enzyme")
    finite = lambda *xs: all(math.isfinite(x) for x in xs)
    if not (finite(substrate_concentration) and substrate_concentration > 0):  # the same limits as a HydrolysisCondition: a value outside them gives an impossible DH
        raise ValueError("substrate_concentration must be a finite number above 0")
    for T, pH, t, ds in zip(temperature, ph, time, dose):
        if not (finite(T, pH, t, *ds) and T > -273.15 and 0 <= pH <= 14 and t >= 0 and all(d >= 0 for d in ds)):
            raise ValueError("each stage needs a finite temperature above -273.15 C, pH 0 to 14, time of 0 or more and doses of 0 or more")
    unknown = {e for stage in enzymes for e in stage} - PROTEASES.keys()
    if unknown:
        raise ValueError(f"unknown enzymes: {sorted(unknown)}")
    if len(protein) < 2 or set(protein) - RESIDUE_MASS.keys():
        raise ValueError("protein must be 2+ residues of the 20 standard amino acids")

    cumulative = np.zeros(len(protein) - 1)
    stage_dh = []
    for stage, T, pH, t, doses in zip(enzymes, temperature, ph, time, dose):
        p_stage = combine_independent(
            [
                cleavage_probabilities(protein, e, T, pH, t, d, substrate_concentration)
                for e, d in zip(stage, doses)
            ]
        )
        cumulative = cumulative + (1 - cumulative) * p_stage
        stage_dh.append(float(cumulative.mean()))
    return HydrolysateCandidate(
        protein=protein,
        bond_probabilities=cumulative,
        stage_dh=stage_dh,
        copies=fragment_copies(protein, cumulative, min_copies),
    )
