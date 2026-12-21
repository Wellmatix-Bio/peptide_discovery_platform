# Hybrid Inverse Engine

Given a protein sequence, a digestion pathway and a **target degree of hydrolysis (DH)**, find process conditions
(and, if allowed, a few single-residue swaps) that make a forward model predict that DH.

It is a search procedure around a forward model you supply. It contains no model of digestion itself.

## What it does

Input: `sequence`, `pathway`, `target` DH (0–1), `max_edits` (the mutation budget, 0 or more).
Output (`Design`): per-stage conditions `(pH, temperature °C, time min, enzyme:substrate ratio)`, a list of swaps
`[(position, new_residue)]`, the predicted DH, a success flag, a status, the number of forward-model calls and the seconds used.

Algorithm, in order:
1. **Conditions only.** CMA-ES (derivative-free) searches the condition box for DH = target. If it lands within ±1 pp (0.01), stop.
2. **Add swaps if needed.** Find the maximum-DH conditions. At those conditions, greedily pick the single swap that raises DH most,
   re-solve the conditions with warm-started CMA-ES, and repeat until the target is hit or `max_edits` swaps are used.

Swaps are only tried when conditions alone cannot reach the target. Most targets need none.

## Quick start

```
pip install -r requirements.txt
python example_usage.py          # runs against a toy evaluator, no forward model needed
```

To use it, subclass `hybrid_inverse.Evaluator` and implement:
- `dh(sequence, pathway, conditions, edits=()) -> float`: predicted DH in [0, 1] with `edits` applied (0-based positions).
- `bounds(pathway)`: per stage, `[(pH), (T), (time), (E/S)]` as `(lo, hi)` pairs. Time and E/S must be positive (searched on a log scale).
- optional `candidate_positions(sequence, pathway)`: which positions the swap search may try (default: all).

Then `design(evaluator, sequence, pathway, target, max_edits=3, seed=0)`.

## Operating range (as validated)

| Item | Validated range |
|---|---|
| Pathways | `pepsin_only` (1 stage), `intestinal` (1 stage, trypsin + chymotrypsin), `gastric_to_intestinal` (2 stages) |
| pH | pepsin 1.5–4.0; intestinal 6.0–9.0 |
| Temperature | 25–60 °C |
| Time | 5–1440 min (log scale) |
| Enzyme:substrate ratio | 5e-4 – 5e-2 (log scale) |
| Sequence | 20 standard amino acids, length 37–974 (single chains) |
| Mutation budget | 0–5 point substitutions |
| Target DH | 0.02 up to the maximum reachable for that protein and budget |
| Success criterion | \|predicted DH − target\| ≤ 0.01 |

These condition bounds are working placeholders, not laboratory limits. Replace them through `Evaluator.bounds` with your real limits.

**Achievable DH without swaps** (516 food and reference proteins, within the bounds above):
`pepsin_only` 0.135–0.326, `intestinal` 0.175–0.410, `gastric_to_intestinal` 0.215–0.454.
Targets above a protein's ceiling can only be reached by swaps, and swaps add little (see limitations).

## Validation results

Held-out test proteins (76 chains from families not used in tuning), 2,736 targets across the three pathways, budgets 0–5,
targets drawn uniformly between 0.02 and the DH reachable within the budget:

| Metric | Result |
|---|---|
| Success within ±1 pp | 100% |
| Mean absolute DH error | 0.08 pp |
| Targets that needed swaps | 5.7% (mean 0.06 swaps per target) |
| Mean forward-model calls | about 207 |
| Mean wall time | about 0.05 s with a fast (sub-millisecond) forward model; scales with its call time |

Success is measured against the forward model's own prediction, not against laboratory measurements.

## Files

- `hybrid_inverse/core.py`: the whole solver (`Evaluator`, `design`, `decode`).
- `example_usage.py`: runnable demo with a toy evaluator.
- `LIMITATIONS.md`: constraints, limitations, domain of applicability. **Read before relying on results.**
