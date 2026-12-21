"""The ordering of hydrolysate candidates: the purified-peptide method (fewest dominators on the objectives, ties by the first objective, a near-duplicate of a better one skipped) applied to hydrolysates.

The objectives are all oriented so that higher is better. The orientation is for the ordering only; a report keeps each model's own output.
"""

from __future__ import annotations

import numpy as np

from food.c_discovery import settings
from food.c_discovery.ranking.ranking import dominator_counts, pareto_fronts
from food.c_discovery.screening.screening import jaccard, kmers

OBJECTIVES = ("glp1_positive_fraction", "glp1_positive_yield", "aggregation", "cytotoxic_fraction", "cytotoxic_worst_case", "soluble_fraction", "ige_worst_case", "parent_allergen_source", "bitterness")


def order_and_select(sequences: list[str], groups: list[str], objectives: np.ndarray, n: int) -> tuple[list[int], np.ndarray, np.ndarray]:
    """The indices of the best `n` candidates, best first, with every candidate's dominator count and Pareto front.
    A candidate is skipped when its protein is a near-duplicate (3-mer Jaccard) of one already kept that has the same `group`: the same protein under another condition is a different candidate."""
    if not len(sequences):
        return [], np.zeros(0, dtype=int), np.zeros(0, dtype=int)
    dominators = dominator_counts(objectives)
    order = np.lexsort((-objectives[:, 0], dominators))
    kept, kept_kmers = [], {}
    for i in order:
        k = kmers(sequences[i])
        same_group = kept_kmers.setdefault(groups[i], [])
        if all(jaccard(k, o) < settings.SHORTLIST_SIMILARITY for o in same_group):
            kept.append(int(i))
            same_group.append(k)
            if len(kept) == n:
                break
    return kept, dominators, pareto_fronts(objectives)


def endpoint_objectives(endpoints: dict) -> list[float]:
    """The ranking objectives of one candidate's endpoint report (`EndpointReport.model_dump()`), in the order of `OBJECTIVES`:
    GLP-1 positive fraction, GLP-1 positive yield, 100 - aggregation-prone mass %, 100 - cytotoxic mass %, 100 - the worst constituent's cytotoxicity output %, soluble mass %,
    100 - the worst constituent's IgE-binding output %, parent is not an allergen source (1/0), 100 - bitter mass %.
    The worst case is the model's own output for the constituent it rates highest, a score that tells candidates apart; the yes/no alert that comes with it does not. Nothing scored counts as the worst case (0).
    The parent-source alert is a library flag with no score: 1 when the parent is known not to be an allergen source, 0 when it is one or this is not established."""

    def not_flagged(alert) -> int:
        return 1 if alert is False else 0

    def worst(summary) -> float:
        return 100 - summary["worst_case"]["probability_pct"] if summary["worst_case"] else 0.0

    s, g = endpoints["summaries"], endpoints["glp1_activity"]
    return [
        g["positive_fraction_pct"],
        g["positive_yield_umol_per_g"],
        100 - s["aggregation"]["mass_fraction_pct"],
        100 - s["toxicity"]["mass_fraction_pct"],
        worst(s["toxicity"]),
        s["solubility"]["mass_fraction_pct"],
        worst(s["allergenicity"]),
        not_flagged(endpoints["parent_allergen_source"]),
        100 - s["bitterness"]["mass_fraction_pct"],
    ]
