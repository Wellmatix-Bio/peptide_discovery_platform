"""Hybrid inverse design: CMA-ES for process conditions + steepest-ascent hill-climbing for residue swaps.

The forward model is a black box behind `Evaluator`. Nothing here depends on how it computes DH.
"""
from __future__ import annotations
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np
import cma

AA = "ACDEFGHIKLMNPQRSTVWY"
TOL = 0.01                      # success = |DH - target| <= TOL (1 percentage point of DH)
Conditions = tuple              # per stage: (pH, temperature_C, time_min, enzyme_to_substrate_ratio)


class Evaluator(ABC):
    """Black-box forward model supplied by the user."""

    @abstractmethod
    def dh(self, sequence: str, pathway: str, conditions: Conditions, edits: tuple = ()) -> float:
        """Degree of hydrolysis in [0, 1] after applying `edits` = ((position0, new_aa), ...) to `sequence`."""

    @abstractmethod
    def bounds(self, pathway: str) -> list:
        """Per stage: [(pH_lo, pH_hi), (T_lo, T_hi), (time_lo, time_hi), (ES_lo, ES_hi)].
        time and ES must be > 0 (they are searched on a log scale)."""

    def candidate_positions(self, sequence: str, pathway: str) -> list[int]:
        """Positions the swap search may change. Default: all. Override to restrict (cost grows with the count)."""
        return list(range(len(sequence)))


def decode(bounds: list, u) -> Conditions:
    """Unit-cube vector (4 values per stage) -> conditions. pH, T linear; time, ES log-scaled."""
    u = np.clip(np.asarray(u, float), 0, 1).reshape(-1, 4)
    out = []
    for ui, b in zip(u, bounds):
        out.append(tuple(float(lo + x * (hi - lo)) if j < 2 else float(np.exp(np.log(lo) + x * (np.log(hi) - np.log(lo))))
                         for j, (x, (lo, hi)) in enumerate(zip(ui, b))))
    return tuple(out)


class _Counted:
    def __init__(self, ev): self.ev, self.calls = ev, 0
    def dh(self, *a):
        self.calls += 1
        return self.ev.dh(*a)


@dataclass
class Design:
    conditions: Conditions            # per stage (pH, T_C, time_min, ES)
    edits: list                       # [(position0, new_aa), ...]
    predicted_dh: float
    target: float
    success: bool
    status: str                       # "hit" | "target_above_reachable" | "not_converged"
    calls: int
    seconds: float
    meta: dict = field(default_factory=dict)

    @property
    def error(self): return abs(self.predicted_dh - self.target)


def _cma(ev, seq, pw, bnds, muts, objective, seed, x0, sigma, maxfevals):
    es = cma.CMAEvolutionStrategy(np.full(4 * len(bnds), 0.5) if x0 is None else x0, sigma,
                                  {"seed": seed, "bounds": [0, 1], "verbose": -9, "maxfevals": maxfevals, "ftarget": 1e-3})
    best = (1e9, es.x0)
    while not es.stop():
        X = es.ask()
        F = [objective(ev.dh(seq, pw, decode(bnds, x), muts)) for x in X]
        es.tell(X, F)
        i = int(np.argmin(F))
        if F[i] < best[0]: best = (F[i], np.array(X[i]))
    return best[1]


def design(ev: Evaluator, sequence: str, pathway: str, target: float, max_edits: int = 0,
           seed: int = 0, tol: float = TOL) -> Design:
    """Find conditions (and at most `max_edits` swaps) so that predicted DH is within `tol` of `target`.

    1. CMA-ES on conditions alone. 2. If that misses: compute the max-DH conditions, then greedily add the best single
    swap (evaluated there) one at a time, re-solving conditions after each, until the target is hit or the budget is used.
    """
    t0, c = time.perf_counter(), _Counted(ev)
    bnds = ev.bounds(pathway)
    u = _cma(c, sequence, pathway, bnds, (), lambda d: abs(d - target), seed, None, 0.3, 3000)
    dh, muts = c.dh(sequence, pathway, decode(bnds, u), ()), []
    status = "hit" if abs(dh - target) <= tol else "not_converged"
    if status != "hit" and max_edits > 0:
        umax = _cma(c, sequence, pathway, bnds, (), lambda d: -d, seed, None, 0.3, 2500)
        cond_max = decode(bnds, umax)
        pos = ev.candidate_positions(sequence, pathway)
        cur = c.dh(sequence, pathway, cond_max, ())
        greedy = []
        for k in range(1, max_edits + 1):
            best = (cur, None)
            for p in pos:
                for a in AA:
                    if a != sequence[p] and all(p != q for q, _ in greedy):
                        v = c.dh(sequence, pathway, cond_max, tuple(greedy) + ((int(p), a),))
                        if v > best[0]: best = (v, (int(p), a))
            if best[1] is None: break
            greedy.append(best[1]); cur = best[0]
            u = _cma(c, sequence, pathway, bnds, tuple(greedy), lambda d: abs(d - target), seed, umax, 0.1, 800)
            dh, muts = c.dh(sequence, pathway, decode(bnds, u), tuple(greedy)), list(greedy)
            if abs(dh - target) <= tol: status = "hit"; break
        if status != "hit" and cur < target - tol: status = "target_above_reachable"
    elif status != "hit":
        status = "not_converged"
    return Design(decode(bnds, u), muts, float(dh), float(target), abs(dh - target) <= tol, status, c.calls,
                  time.perf_counter() - t0)
