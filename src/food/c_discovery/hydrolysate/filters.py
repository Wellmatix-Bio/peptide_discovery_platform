"""The cheap filters of a hydrolysate recipe (a protein and the enzyme rules that cut it), run before the slow kinetic simulation.

The fragments are the theoretical best case: the parent is cut at every site of every rule (the Expasy rules of `purified_peptide`), with no kinetics. A fragment weighs the sum of its
average residue masses plus one water. Each rule scores 0 to 1, higher is better, and says whether the recipe is dropped. A score is a heuristic, not a measurement.
"""

from __future__ import annotations

from dataclasses import dataclass

from food.b_digestion.hydrolysate.masses import RESIDUE_MASS, molecular_weight
from food.b_digestion.purified_peptide.rules import BUILTIN_ENZYMES

from . import settings


@dataclass(frozen=True)
class RuleResult:
    score: float  # 0 to 1, higher is better
    share: float  # the share of the fragment mass the rule measures (M, P or B)
    dropped: bool


@dataclass(frozen=True)
class RecipeScreen:
    size_window_rule: RuleResult
    large_fragment_rule: RuleResult
    fragment_bitterness_rule: RuleResult

    @property
    def dropped_by(self) -> list[str]:
        return [name for name, r in vars(self).items() if r.dropped]


RULE_NAMES = ("size_window_rule", "large_fragment_rule", "fragment_bitterness_rule")  # the objectives of the cheap filters, in the order of `RecipeScreen`


def rules_of(pathway: str) -> list[str]:
    """The Expasy rule of each enzyme of the pathway: the rule the purified-peptide digestion uses for that enzyme."""
    from food.b_digestion.hydrolysate.simulation.engine import PATHWAYS
    from food.b_digestion.purified_peptide.proteases import default_rule

    return list(dict.fromkeys(default_rule(enzyme) for stage in PATHWAYS[pathway] for enzyme in stage))


def fragments(protein: str, rules: list[str]) -> list[str]:
    """The parent cut at every site of every rule."""
    if not rules:
        raise ValueError("at least one enzyme rule is needed")
    unknown = sorted(set(rules) - BUILTIN_ENZYMES.keys())
    if unknown:
        raise ValueError(f"unknown enzyme rules: {unknown}")
    if len(protein) < 2 or set(protein) - RESIDUE_MASS.keys():
        raise ValueError("protein must be 2+ residues of the 20 standard amino acids")
    cuts = sorted({i + 1 for r in rules for i in BUILTIN_ENZYMES[r].sites(protein)})
    edges = [0, *cuts, len(protein)]
    return [protein[a:b] for a, b in zip(edges, edges[1:])]


def _mass_share(pieces: list[str], masses: list[float], keep) -> float:
    return sum(m for p, m in zip(pieces, masses) if keep(p, m)) / sum(masses)


def screen_recipe(protein: str, rules: list[str]) -> RecipeScreen:
    pieces = fragments(protein, rules)
    masses = [molecular_weight(p) for p in pieces]

    small = _mass_share(pieces, masses, lambda p, m: m < settings.SMALL_FRAGMENT_DA)
    size_score = min(1.0, small / settings.SIZE_WINDOW_FULL)

    large = _mass_share(pieces, masses, lambda p, m: m >= settings.LARGE_FRAGMENT_DA)
    large_score = 1 - min(1.0, large / settings.LARGE_FRAGMENT_CAP)

    bitter = _mass_share(pieces, masses, lambda p, m: p[-1] in settings.BITTER_ENDS)
    bitter_score = 1 - min(1.0, max(0.0, bitter - settings.BITTER_FLOOR) / (settings.BITTER_CAP - settings.BITTER_FLOOR))

    return RecipeScreen(
        size_window_rule=RuleResult(size_score, small, size_score < settings.SIZE_WINDOW_DROP_SCORE),
        large_fragment_rule=RuleResult(large_score, large, large >= settings.LARGE_FRAGMENT_CAP),
        fragment_bitterness_rule=RuleResult(bitter_score, bitter, bitter >= settings.BITTER_CAP),
    )
