"""The hydrolysate forward simulation and inverse design (src/food/b_digestion/hydrolysate)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from food.b_digestion.hydrolysate.inverse import TOL, EngineEvaluator, Evaluator, decode, design  # noqa: E402
from food.b_digestion.hydrolysate.simulation import PATHWAYS, simulate_hydrolysis, simulate_pathway  # noqa: E402

PROTEIN = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVV"


def conditions(**over):
    base = dict(temperature=[37.0], ph=[2.0], time=[60.0], dose=[[10.0]], substrate_concentration=1000.0)
    return {**base, **over}


def test_dh_grows_with_time_and_with_dose():
    short = simulate_pathway("pepsin_only", PROTEIN, **conditions(time=[10.0])).degree_of_hydrolysis
    long = simulate_pathway("pepsin_only", PROTEIN, **conditions(time=[240.0])).degree_of_hydrolysis
    more = simulate_pathway("pepsin_only", PROTEIN, **conditions(dose=[[40.0]])).degree_of_hydrolysis
    assert 0 < short < long <= 1
    assert more > simulate_pathway("pepsin_only", PROTEIN, **conditions()).degree_of_hydrolysis


def test_a_second_stage_only_adds_to_the_cumulative_dh():
    h = simulate_pathway("gastric_to_intestinal", PROTEIN, temperature=[37, 37], ph=[2.0, 7.0], time=[60, 120], dose=[[10], [10, 10]], substrate_concentration=1000.0)
    assert len(h.stage_dh) == 2 and h.stage_dh[0] < h.stage_dh[1] <= 1
    assert h.degree_of_hydrolysis == h.stage_dh[-1]


def test_the_fragments_hold_every_residue_of_the_parent():
    h = simulate_pathway("intestinal", PROTEIN, **conditions(ph=[7.5], dose=[[10.0, 10.0]]))
    assert sum(len(s) * n for s, n in h.copies.items()) == pytest.approx(len(PROTEIN), rel=1e-6)
    assert sum(h.mass_fractions().values()) == pytest.approx(1.0)


@pytest.mark.parametrize(
    "call, message",
    [
        (lambda: simulate_pathway("nope", PROTEIN, **conditions()), "unknown pathway"),
        (lambda: simulate_hydrolysis(PROTEIN, [["papain"]], **conditions()), "unknown enzymes"),
        (lambda: simulate_pathway("pepsin_only", "AXB", **conditions()), "20 standard amino acids"),
        (lambda: simulate_pathway("pepsin_only", PROTEIN, **conditions(dose=[[1.0, 2.0]])), "one dose per enzyme"),
    ],
)
def test_bad_input_is_refused(call, message):
    with pytest.raises(ValueError, match=message):
        call()


def test_the_inverse_design_reaches_a_target_dh_within_the_tolerance():
    d = design(EngineEvaluator(), PROTEIN, "pepsin_only", 0.05)
    assert d.success and d.status == "hit" and d.edits == []
    assert abs(d.predicted_dh - 0.05) <= TOL
    ph, temp, minutes, ratio = d.conditions[0]
    assert (1.5 <= ph <= 4.0) and (25 <= temp <= 60) and (5 <= minutes <= 1440) and (5e-4 <= ratio <= 5e-2)  # inside the bounds of the evaluator


def test_the_design_is_what_the_forward_model_predicts():
    ev = EngineEvaluator()
    d = design(ev, PROTEIN, "gastric_to_intestinal", 0.15)
    assert ev.dh(PROTEIN, "gastric_to_intestinal", d.conditions) == pytest.approx(d.predicted_dh)


def test_a_target_above_the_ceiling_with_no_swaps_is_not_reported_as_a_hit():
    d = design(EngineEvaluator(), PROTEIN, "pepsin_only", 0.95)
    assert not d.success and d.status != "hit" and d.edits == []


class Toy(Evaluator):
    """DH = 0.5 * the time share of the box, +0.1 per 'W' in the sequence; swaps to 'W' are the only way past the ceiling."""

    def bounds(self, pathway):
        return [[(1.5, 4.0), (25.0, 60.0), (5.0, 1440.0), (5e-4, 5e-2)]]

    def dh(self, sequence, pathway, conditions, edits=()):
        seq = list(sequence)
        for p, a in edits:
            seq[p] = a
        (_, _, t, _), = conditions
        return min(1.0, 0.5 * t / 1440.0 + 0.1 * seq.count("W"))

    def candidate_positions(self, sequence, pathway):
        return list(range(5))


def test_swaps_are_used_only_when_conditions_alone_cannot_reach_the_target():
    assert design(Toy(), "AAAAAAAA", "demo", 0.3).edits == []
    d = design(Toy(), "AAAAAAAA", "demo", 0.7, max_edits=3)
    assert d.status == "hit" and 1 <= len(d.edits) <= 3 and all(a == "W" and p < 5 for p, a in d.edits)


def test_the_target_above_what_the_budget_reaches_is_named():
    assert design(Toy(), "AAAAAAAA", "demo", 0.95, max_edits=1).status == "target_above_reachable"


def test_decode_keeps_time_and_ratio_on_a_log_scale_inside_the_bounds():
    bounds = [[(1.5, 4.0), (25.0, 60.0), (5.0, 1440.0), (5e-4, 5e-2)]]
    assert decode(bounds, [0.0] * 4) == ((1.5, 25.0, pytest.approx(5.0), pytest.approx(5e-4)),)
    (ph, temp, minutes, ratio), = decode(bounds, [1.5, 0.5, 0.5, 0.5])  # a value outside [0, 1] is clipped
    assert ph == 4.0 and temp == 42.5 and minutes == pytest.approx((5 * 1440) ** 0.5) and ratio == pytest.approx((5e-4 * 5e-2) ** 0.5)


def test_every_named_pathway_runs_in_the_evaluator_bounds():
    ev = EngineEvaluator()
    assert set(PATHWAYS) >= {"pepsin_only", "intestinal", "gastric_to_intestinal"}
    for pathway in PATHWAYS:
        assert len(ev.bounds(pathway)) == len(PATHWAYS[pathway])


def test_the_ceiling_is_the_most_the_conditions_reach_and_a_target_above_it_is_refused_before_the_search():
    ev, rng = EngineEvaluator(), __import__("numpy").random.default_rng(0)
    bounds = ev.bounds("pepsin_only")
    d = design(ev, PROTEIN, "pepsin_only", 0.5)
    assert d.status == "target_above_reachable" and not d.success and d.predicted_dh == d.ceiling and d.edits == []
    assert d.ceiling >= max(ev.dh(PROTEIN, "pepsin_only", decode(bounds, rng.random(4))) for _ in range(500))
    assert design(ev, PROTEIN, "pepsin_only", d.ceiling - 0.005).status == "hit"


def test_a_hit_is_the_cheapest_design_found_inside_the_window():
    class NoCost(EngineEvaluator):
        def cost(self, pathway, conditions):
            return None

    ev = EngineEvaluator()
    cheap, plain = design(ev, PROTEIN, "intestinal", 0.15), design(NoCost(), PROTEIN, "intestinal", 0.15)
    assert cheap.success and abs(cheap.predicted_dh - 0.15) <= TOL and plain.cost is None
    assert cheap.cost < ev.cost("intestinal", plain.conditions)


@pytest.mark.parametrize(
    "over",
    [{"dose": [[-10.0]]}, {"time": [-1.0]}, {"substrate_concentration": 0.0}, {"substrate_concentration": -5.0}, {"temperature": [-273.15]}, {"temperature": [-300.0]},
     {"ph": [15.0]}, {"ph": [-1.0]}, {"dose": [[float("nan")]]}, {"time": [float("inf")]}],
)
def test_the_simulation_refuses_values_that_would_give_an_impossible_dh(over):
    kw = dict(temperature=[37.0], ph=[8.0], time=[240.0], dose=[[10.0]], substrate_concentration=1000.0)
    with pytest.raises(ValueError):
        simulate_pathway("trypsin_only", PROTEIN, **{**kw, **over})
    assert simulate_pathway("trypsin_only", PROTEIN, **{**kw, "dose": [[0.0]], "time": [0.0]}).degree_of_hydrolysis == 0
