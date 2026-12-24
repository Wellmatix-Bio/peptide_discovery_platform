# Hybrid Inverse Engine

Given a protein sequence, a digestion pathway and a **target degree of hydrolysis (DH)**, find process conditions
(and, if allowed, a few single-residue swaps) that make a forward model predict that DH.

It is a search procedure around a forward model you supply. It contains no model of digestion itself.

## What it does

Input: `sequence`, `pathway`, `target` DH (0–1), `max_edits` (the mutation budget, 0 or more).
Output (`Design`): per-stage conditions `(pH, temperature °C, time min, enzyme:substrate ratio)`, a list of swaps
`[(position, new_residue)]`, the predicted DH, the ceiling (the most the conditions alone reach), a success flag, a status, the number of forward-model calls and the seconds used.

Algorithm, in order:
0. **Verdict check.** CMA-ES finds the ceiling: the highest DH the conditions reach for this protein and pathway. With `max_edits` 0 and a target above the ceiling (plus 1 pp), it stops here with `target_above_reachable`, the ceiling as the prediction and the conditions that reach it.
1. **Conditions only.** CMA-ES (derivative-free) searches the condition box for DH = target. If it lands within ±1 pp (0.01), stop.
2. **Add swaps if needed.** At the maximum-DH conditions from step 0, greedily pick the single swap that raises DH most,
   re-solve the conditions with warm-started CMA-ES, and repeat until the target is hit or `max_edits` swaps are used.

3. **Cheapen.** If the evaluator has a `cost(pathway, conditions)`, CMA-ES restarts from the hit and lowers the cost while the DH stays within 0.9 of the tolerance. `EngineEvaluator` costs `(enzyme ratio × enzymes per stage × price) / max + total time / max time` (0 to 2) at one average price, `ENZYME_PRICE_PER_G`.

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

**Achievable DH without swaps** (the 524 proteins of the food library, 37–974 residues, within the bounds above; forward model cutting only at Expasy sites; lowest to highest ceiling, with the median):
`pepsin_only` 0.024–0.183 (median 0.070), `intestinal` 0.031–0.247 (median 0.084), `gastric_to_intestinal` 0.090–0.354 (median 0.140).
Targets above a protein's ceiling can only be reached by swaps, and swaps add little (see limitations).

## Validation results

76 proteins drawn at random (seed 0) from the same food library, 12 targets each per pathway (2,736 in all), no swaps (budget 0),
targets drawn uniformly between 0.02 and the protein's ceiling. These proteins are not held out from anything, and swap budgets 1–5 were not re-run:

| Metric | Result |
|---|---|
| Success within ±1 pp | 100% |
| Mean / largest absolute DH error | 0.05 pp / 0.10 pp |
| Mean forward-model calls | about 1,200 (the verdict check is most of them) |
| Mean wall time | about 1.3 s per design on a loaded 16-process run, with a forward model of about 1 ms per call |

Success is measured against the forward model's own prediction, not against laboratory measurements.

## Files

- `hybrid_inverse/core.py`: the whole solver (`Evaluator`, `design`, `decode`).
- `example_usage.py`: runnable demo with a toy evaluator.
- `LIMITATIONS.md`: constraints, limitations, domain of applicability. **Read before relying on results.**
