"""Evaluator that calls `simulation.engine.simulate_pathway` and reads DH from the returned hydrolysate. Every DH value comes from the engine itself."""
from ..simulation.engine import PATHWAYS, simulate_pathway
from .core import Evaluator

S0 = 1000.0                                            # nominal substrate mg/L; only the dose/substrate ratio matters
PH_RANGE = {"pepsin": (1.5, 4.0), "trypsin": (6.0, 9.0), "chymotrypsin": (6.0, 9.0)}   # placeholders: set your real limits
T_RANGE, TIME_RANGE, ES_RANGE = (25.0, 60.0), (5.0, 1440.0), (5e-4, 5e-2)


class EngineEvaluator(Evaluator):
    def __init__(self, candidate_fn=None):
        """candidate_fn(sequence, pathway) -> list of positions the swap search may try (default: all; slow)."""
        self.candidate_fn = candidate_fn
        self._cache: dict = {}  # per evaluator, so a long-running service does not keep every sequence it ever designed for

    def bounds(self, pathway):
        return [[(max(PH_RANGE[e][0] for e in st), min(PH_RANGE[e][1] for e in st)), T_RANGE, TIME_RANGE, ES_RANGE]
                for st in PATHWAYS[pathway]]

    def dh(self, sequence, pathway, conditions, edits=()):
        seq = list(sequence)
        for p, a in edits: seq[p] = a
        key = ("".join(seq), pathway, tuple(tuple(round(float(v), 9) for v in st) for st in conditions))
        if key not in self._cache:
            self._cache[key] = _dh(*key)
        return self._cache[key]

    def candidate_positions(self, sequence, pathway):
        return self.candidate_fn(sequence, pathway) if self.candidate_fn else super().candidate_positions(sequence, pathway)


def _dh(seq, pathway, cond):
    h = simulate_pathway(pathway, seq, temperature=[c[1] for c in cond], ph=[c[0] for c in cond], time=[c[2] for c in cond],
                         dose=[[c[3] * S0] * len(st) for c, st in zip(cond, PATHWAYS[pathway])], substrate_concentration=S0,
                         min_copies=float("inf"))  # only the DH is read: the fragments are not enumerated, which is about ten times faster
    return h.degree_of_hydrolysis
