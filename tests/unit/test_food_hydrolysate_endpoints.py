"""Hydrolysate-level endpoint aggregation (src/food/c_discovery/hydrolysate/endpoints.py)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from food.b_digestion.hydrolysate.masses import molecular_weight  # noqa: E402
from food.c_discovery.hydrolysate import endpoints  # noqa: E402
from food.c_discovery.hydrolysate.endpoints import EndpointPredictors, aggregate_endpoint, aggregate_glp1_activity  # noqa: E402

COPIES = {"AAAA": 6.0, "FFFF": 3.0, "KKKK": 1.0}
MASS = {p: c * molecular_weight(p) for p, c in COPIES.items()}  # the heavier the peptide, the more it weighs
TOTAL = sum(MASS.values())


def result(output, applicability="in_domain"):
    return {"output": output, "score": 1 - output, "label": "x", "applicability": applicability, "detail": ""}


def test_a_mass_fraction_weighs_each_peptide_by_its_mass_not_its_copies():
    s = aggregate_endpoint("bitterness", MASS, {"AAAA": result(0.2), "FFFF": result(0.8)})
    assert s.mass_fraction_pct == pytest.approx(100 * MASS["FFFF"] / TOTAL)  # only FFFF is positive; AAAA has more copies and less mass
    assert s.mass_fraction_pct != pytest.approx(30.0)  # the share of its copies
    assert s.alert is None and s.worst_case is None and s.flagged_constituents == []  # bitterness has no alert


def test_an_unscored_peptide_stays_in_the_total_so_a_hydrolysate_scored_less_is_not_inflated():
    s = aggregate_endpoint("aggregation", MASS, {"AAAA": result(0.9)})
    assert s.mass_fraction_pct == pytest.approx(100 * MASS["AAAA"] / TOTAL)
    assert s.coverage.not_scored_pct == pytest.approx(100 * (MASS["FFFF"] + MASS["KKKK"]) / TOTAL)


def test_solubility_reports_the_mass_predicted_soluble():
    s = aggregate_endpoint("solubility", MASS, {"AAAA": result(0.9), "FFFF": result(0.2)})
    assert s.mass_fraction_pct == pytest.approx(100 * MASS["AAAA"] / TOTAL)


def test_cytotoxicity_gives_the_flagged_mass_fraction_and_the_worst_case_constituent_as_an_alert():
    s = aggregate_endpoint("toxicity", MASS, {"AAAA": result(0.6), "FFFF": result(0.95), "KKKK": result(0.1)})
    assert s.mass_fraction_pct == pytest.approx(100 * (MASS["AAAA"] + MASS["FFFF"]) / TOTAL)
    assert s.alert is True and s.worst_case.peptide == "FFFF" and s.worst_case.probability_pct == pytest.approx(95.0)  # the output, not 1 minus it
    assert [c.peptide for c in s.flagged_constituents] == sorted(["AAAA", "FFFF"], key=lambda p: -MASS[p])


def test_no_positive_constituent_is_no_alert_and_nothing_scored_is_not_established():
    s = aggregate_endpoint("toxicity", MASS, {"AAAA": result(0.1)})
    assert s.alert is False and s.mass_fraction_pct == 0 and s.worst_case.peptide == "AAAA"
    n = aggregate_endpoint("toxicity", MASS, {})
    assert n.alert is None and n.worst_case is None


def test_allergenicity_is_an_alert_and_has_no_fraction():
    s = aggregate_endpoint("allergenicity", MASS, {"AAAA": result(0.1), "KKKK": result(0.7)})
    assert s.alert is True and s.mass_fraction_pct is None and [c.peptide for c in s.flagged_constituents] == ["KKKK"]
    assert aggregate_endpoint("allergenicity", MASS, {"AAAA": result(0.1)}).alert is False


def test_the_coverage_adds_to_one_hundred_percent():
    s = aggregate_endpoint("allergenicity", MASS, {"AAAA": result(0.1), "FFFF": result(0.1, "limited"), "KKKK": result(0.1, "out_of_domain")})
    c = s.coverage
    assert c.in_domain_pct + c.limited_pct + c.out_of_domain_pct + c.not_scored_pct == pytest.approx(100.0)
    assert c.not_scored_pct == pytest.approx(0.0)


def test_a_hydrolysate_without_abundance_is_refused():
    with pytest.raises(ValueError, match="no peptide abundance"):
        aggregate_endpoint("bitterness", {}, {})


def test_glp1_gives_a_positive_fraction_for_composition_and_a_yield_for_production():
    copies = {"AAAAAA": 6.0, "FFFFFF": 3.0, "KK": 1.0}  # 60 %, 30 %, 10 % of the abundance; KK is shorter than the window
    preds = {"AAAAAA": result(0.5), "FFFFFF": result(0.9, "limited"), "KK": result(0.4)}
    g = aggregate_glp1_activity(copies, preds, parent_mw=10_000.0)
    assert g.positive_fraction_pct == pytest.approx(90.0)  # AAAAAA (0.5 counts as positive) and FFFFFF, whatever their applicability; KK is not positive
    assert g.positive_yield_umol_per_g == pytest.approx(1e6 * 6.0 / 10_000.0)  # only a positive, in-domain peptide of 5-40 residues counts, as one whole copy each
    assert g.yield_in_domain_pct == pytest.approx(100 * 6.0 / 9.0)  # of the windowed abundance
    assert g.coverage.not_scored_pct == pytest.approx(0.0)


def test_scaling_the_copies_changes_no_proportion_and_the_yield_stays_per_gram_of_starting_protein():
    preds = {"AAAAAA": result(0.9), "FFFFFF": result(0.1)}
    a = aggregate_glp1_activity({"AAAAAA": 6.0, "FFFFFF": 3.0}, preds, 10_000.0)
    b = aggregate_glp1_activity({"AAAAAA": 12.0, "FFFFFF": 6.0}, preds, 10_000.0)  # twice the copies: the proportions are the same, the yield doubles
    assert a.positive_fraction_pct == pytest.approx(b.positive_fraction_pct) and b.positive_yield_umol_per_g == pytest.approx(2 * a.positive_yield_umol_per_g)


def test_the_glp1_yield_halves_when_the_parent_weighs_twice_as_much_and_is_zero_with_no_peptide_in_the_window():
    copies, preds = {"AAAAAA": 2.0}, {"AAAAAA": result(0.8)}
    assert aggregate_glp1_activity(copies, preds, 20_000.0).positive_yield_umol_per_g == pytest.approx(aggregate_glp1_activity(copies, preds, 10_000.0).positive_yield_umol_per_g / 2)
    g = aggregate_glp1_activity({"AA": 1.0}, {"AA": result(0.8)}, 10_000.0)
    assert g.positive_yield_umol_per_g == 0 and g.yield_in_domain_pct is None and g.positive_fraction_pct == pytest.approx(100.0)
    assert aggregate_glp1_activity({"AAAAAA": 1.0, "FFFFFF": 1.0}, {"AAAAAA": result(0.9)}, 10_000.0).positive_fraction_pct == pytest.approx(50.0)  # an unscored peptide is not positive
    with pytest.raises(ValueError, match="molecular weight"):
        aggregate_glp1_activity(copies, preds, 0.0)


class FakeAdapter:
    calls: list[list[str]] = []

    def __init__(self, extractor):
        pass

    def predict(self, seqs):
        FakeAdapter.calls.append(list(seqs))
        return {s: result(0.7) for s in seqs if s != "KKKK"}  # the model cannot score KKKK


def test_assess_scores_the_heaviest_for_the_endpoints_and_each_peptide_once(monkeypatch):
    for cls_name in [e.adapter for e in endpoints.ENDPOINTS.values()] + [endpoints.GLP1_ADAPTER]:
        monkeypatch.setattr(endpoints.adapters, cls_name, FakeAdapter)
    FakeAdapter.calls = []
    predictors = EndpointPredictors(object())
    n_endpoints = len(endpoints.ENDPOINTS) + 1  # and GLP-1 activity
    copies = {"AAAA": 6.0, "FFFF": 3.0, "KKKK": 1.0, "WWWWWW": 2.0}  # WWWWWW weighs the most in all; AAAA and FFFF are the most abundant
    report = predictors.assess(copies, 10_000.0, parent_allergen_source=True, max_peptides=2)
    assert set(report.summaries) == set(endpoints.ENDPOINTS) and report.glp1_activity.positive_fraction_pct > 0
    assert (report.n_peptides_total, report.max_peptides, report.parent_allergen_source) == (4, 2, True)
    heaviest = sorted(copies, key=lambda p: -copies[p] * molecular_weight(p))[:2]
    assert heaviest == ["WWWWWW", "FFFF"]
    assert FakeAdapter.calls[0] == ["AAAA", "FFFF"]  # GLP-1: the most abundant, by copies
    assert FakeAdapter.calls[1] == ["WWWWWW"]  # GLP-1 also scores the peptides of 5-40 residues, the only one here
    assert FakeAdapter.calls[2:] == [heaviest] * len(endpoints.ENDPOINTS)  # the endpoints: the heaviest, by mass
    n = len(FakeAdapter.calls)
    assert n == n_endpoints + 1  # the GLP-1 window was a second call
    predictors.assess(copies, 10_000.0, max_peptides=4)
    again = len(FakeAdapter.calls)
    predictors.assess(copies, 10_000.0, max_peptides=4)
    assert len(FakeAdapter.calls) == again  # nothing is asked twice, rejected peptides included
