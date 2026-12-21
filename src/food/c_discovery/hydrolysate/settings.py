"""Settings of the cheap hydrolysate filters. Every threshold is a starting value to tune with Hazara and Anis."""

from __future__ import annotations

# size_window_rule: share M of the fragment mass under SMALL_FRAGMENT_DA. Score min(1, M / SIZE_WINDOW_FULL); dropped when the score is below SIZE_WINDOW_DROP_SCORE.
SMALL_FRAGMENT_DA = 1000.0
SIZE_WINDOW_FULL = 0.5
SIZE_WINDOW_DROP_SCORE = 0.5

# large_fragment_rule: share P of the fragment mass at LARGE_FRAGMENT_DA or more. Score 1 - min(1, P / LARGE_FRAGMENT_CAP); dropped when P reaches the cap (score 0).
LARGE_FRAGMENT_DA = 5000.0
LARGE_FRAGMENT_CAP = 0.10

# fragment_bitterness_rule: share B of the fragment mass in fragments ending in BITTER_ENDS. Score 1 - min(1, max(0, B - BITTER_FLOOR) / (BITTER_CAP - BITTER_FLOOR)); dropped when B reaches the cap (score 0).
BITTER_ENDS = set("VILFWY")
BITTER_FLOOR = 0.30
BITTER_CAP = 0.60

# Funnel. The cheap filters drop recipes; the best POOL_SIZE of the rest are simulated and scored by the models; the best FINAL_SIZE of those are the run's result (near-duplicates removed on the way).
POOL_SIZE = 100
FINAL_SIZE = 25
ENDPOINT_PEPTIDES = 300  # the fragments of a hydrolysate that are scored for each endpoint (the heaviest; for GLP-1 the most abundant)
