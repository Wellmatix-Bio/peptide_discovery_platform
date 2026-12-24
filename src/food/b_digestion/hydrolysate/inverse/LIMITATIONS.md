# Constraints, limitations, domain of applicability

## Constraints on use
- **Needs a forward model.** Every design costs forward-model calls (about 1,200 for conditions only, most of them the ceiling check; thousands if swaps
  are searched). If one call is slow (seconds), the swap search is expensive. Restrict `candidate_positions` or cap `max_edits`.
- **The forward model must be deterministic** and return DH in [0, 1]. A noisy or stochastic model breaks the ±1 pp stopping rule and the greedy swap choice.
- **Objective: DH, then cost.** The target DH window (±1 pp) comes first; among designs inside it the cheapest is kept. Cost is only enzyme ratio and time, at one average enzyme price for all enzymes (a placeholder from unverified online listings). Peptide size distribution, bioactivity, safety and taste are not considered or constrained.
- **Swaps are single-residue substitutions only**, at most `max_edits`, no insertions or deletions, no repeated positions,
  always one of the 20 standard residues. Whether a swapped protein can be expressed, folds, or stays functional is not checked.
- **Conditions are boxed** by `Evaluator.bounds`. The solver never leaves the box and does not know if a combination is practical or safe in a lab.
- **Two-stage pathway:** the stages are searched jointly (8 parameters); no constraint links them (for example, matching stage times).

## Limitations
- **Not an optimum.** Hill-climbing swaps are greedy: the best single swap now, not the best set of swaps. Swap sets can be missed.
  Swaps are chosen at the maximum-DH conditions, then conditions are re-solved. This is a heuristic.
- **Swaps rarely matter.** (The swap figures in this item were measured on the earlier forward model, before it cut only at Expasy sites, and have not been re-measured.) A single swap moved DH by at most about 1.3 pp on short proteins and about 0.2 pp on long ones. Three swaps
  at maximum-DH conditions added a median of about 2.4 pp. If a target exceeds a protein's ceiling by more than a few pp, expect `target_above_reachable`.
- **Targets near the ceiling** are the hardest: only swaps can help and the reachable gain is small. The test set drew targets uniformly,
  so near-ceiling targets were a minority of cases; a test weighted toward them would show lower success.
- **Many equally good designs exist** (different conditions give the same DH). The solver returns one, not the set. Different seeds give different answers.
- **Call counts depend on setup.** Every design now includes the ceiling check (the search for the maximum-DH conditions); swaps cost more on top. With every position as a swap candidate, one greedy round is about 19 × length calls.
- **Validated with a restricted swap-candidate set** chosen by the forward-model owner. The default here (all positions) was not validated and is far slower. Results can differ.
- **Re-implementation.** The validated numbers come from the original research implementation of the same algorithm. This packaged version was run only against a toy evaluator.
  Re-run the validation on your forward model before relying on the figures.

## Domain of applicability
Valid when **all** of these hold:
- The sequence is a single chain of the 20 standard amino acids, length about 37–974. No modified residues, no multi-chain complexes, no sequences with unusual composition not represented in the validation set (food proteins: wheat, whey, pea, soy, casein, plus 1,993 general reference proteins of length 50–600).
- The pathway is one of the three above, with conditions inside the stated bounds.
- The target DH lies between about 0.02 and the DH reachable for that protein (use the unedited ceiling to check; see README ranges).
- Mutation budget is 0–5.

Outside this domain (other enzymes, other pathways, longer or shorter chains, targets below 0.02 or far above the ceiling, budgets above 5, DH defined differently) the behavior is untested. The search will run, but success is not established.

## Predictive meaning
- A "hit" means the **forward model predicts** DH within ±1 pp. It is only as accurate as that model. Experimental DH will deviate by whatever the forward model's error is; this package adds none of its own and does not estimate it.
- No uncertainty estimate is produced. Predictive ranges quoted here are properties of the validation proteins under the stated bounds, not guarantees for new proteins.
- Placeholder bounds mean the "achievable DH" ranges would change with real laboratory limits.
