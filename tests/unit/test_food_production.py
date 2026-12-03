"""Module D: theoretical yield, enzymatic release routes and molecular properties (src/food/d_production)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from food.a_proteins.fasta import Substrate  # noqa: E402
from food.b_digestion.masses import avg_mass  # noqa: E402
from food.d_production.stage import (  # noqa: E402
    INTACT, NEEDS_MISSED_CLEAVAGES, NOT_RELEASED, PROTON_MASS, molecular_properties, release_routes, theoretical_yield)


def protein(seq: str) -> Substrate:
    return Substrate(substrate_id="P1", accession="P1", precursor_start=1, precursor_end=len(seq), sequence=seq)


def by_pathway(routes):
    return {r.pathway: r for r in routes}


def test_yield_is_copies_times_peptide_weight_over_protein_weight_times_mass():
    seq = "AAKGGRCCDDKEE"
    assert theoretical_yield(seq, "GGR", 10.0) == pytest.approx(10.0 * avg_mass("GGR") / avg_mass(seq))
    twice = "GGRAAGGR"
    assert theoretical_yield(twice, "GGR", 1.0) == pytest.approx(2 * avg_mass("GGR") / avg_mass(twice))


def test_yield_is_zero_when_the_protein_lacks_the_peptide_and_rejects_bad_input():
    assert theoretical_yield("AAKGGR", "WWW", 5.0) == 0.0
    with pytest.raises(ValueError):
        theoretical_yield("AAKGGR", "GGR", -1.0)
    with pytest.raises(ValueError):
        theoretical_yield("AAKGGX", "GGX", 1.0)


def test_trypsin_releases_a_peptide_between_two_cut_sites_intact():
    r = by_pathway(release_routes("GGR", protein("AAKGGRCCDDKEE")))["trypsin_only"]
    assert r.verdict == INTACT and r.releases_intact and (r.start, r.end) == (4, 6)
    assert r.n_boundary == ("intestinal:trypsin",) and r.c_boundary == ("intestinal:trypsin",)
    assert r.release_stage == "intestinal" and r.missed_cleavages_required == 0


def test_a_peptide_with_a_cut_site_inside_needs_missed_cleavages():
    r = by_pathway(release_routes("AAKGGR", protein("AAKGGRCCDDKEE")))["trypsin_only"]
    assert r.verdict == NEEDS_MISSED_CLEAVAGES and r.missed_cleavages_required == 1
    cut = r.internal_cuts_at_release[0]
    assert (cut.position_in_peptide, cut.residue, cut.cleaved_by) == (3, "K", ("intestinal:trypsin",))
    assert r.n_boundary == ("protein_terminus",)


def test_a_peptide_whose_end_is_not_cut_is_not_released():
    r = by_pathway(release_routes("AAKG", protein("AAKGGRCCDDKEE")))["trypsin_only"]
    assert r.verdict == NOT_RELEASED and r.release_stage is None and r.c_boundary == ()


def test_single_enzyme_and_sequential_pathways_are_all_evaluated():
    routes = by_pathway(release_routes("GGR", protein("AAKGGRCCDDKEE")))
    assert set(routes) == {"pepsin_only", "trypsin_only", "chymotrypsin_only", "trypsin_chymotrypsin", "gastric_to_intestinal"}


def test_every_copy_of_the_peptide_gets_its_own_route_and_a_missing_peptide_raises():
    routes = [r for r in release_routes("GGR", protein("AAKGGRAAKGGR")) if r.pathway == "trypsin_only"]
    assert [(r.start, r.end) for r in routes] == [(4, 6), (10, 12)]
    with pytest.raises(ValueError):
        release_routes("WWW", protein("AAKGGR"))


def test_molecular_properties_of_a_known_peptide():
    p = molecular_properties("GGR")
    assert p.length == 3 and p.cysteine_count == 0 and p.aromatic_count == 0
    assert p.monoisotopic_mass == pytest.approx(57.02146372057 * 2 + 156.10111102360 + 18.0105646837)
    assert p.mz_plus1 == pytest.approx(p.monoisotopic_mass + PROTON_MASS)
    assert p.mz_plus2 == pytest.approx((p.monoisotopic_mass + 2 * PROTON_MASS) / 2)
    assert p.net_charge_ph7_4 > 0 and p.gravy == pytest.approx((-0.4 - 0.4 - 4.5) / 3)


def test_aromatic_and_cysteine_content_and_bad_input():
    p = molecular_properties("FWYCC")
    assert (p.aromatic_count, p.aromatic_fraction, p.cysteine_count) == (3, 0.6, 2)
    for bad in ("", "AXA"):
        with pytest.raises(ValueError):
            molecular_properties(bad)


def test_assess_ingredient_gives_the_yield_the_best_route_and_the_properties_together():
    from food.b_digestion.settings import DEFAULT_SETTINGS
    from food.d_production.stage import assess_ingredient

    seq = "AAKGGRCCDDKEE"
    a = assess_ingredient("GGR", seq, 10.0, DEFAULT_SETTINGS)
    p = molecular_properties("GGR")
    assert a.available_mass == 10.0 and a.max_yield == pytest.approx(theoretical_yield(seq, "GGR", 10.0))
    assert a.yield_fraction == pytest.approx(avg_mass("GGR") / avg_mass(seq)) and a.max_yield == pytest.approx(a.yield_fraction * 10.0)
    assert a.release_verdict == INTACT and a.production_route.releases_intact and a.production_route.pathway == "trypsin_only"  # the first intact pathway of the settings
    assert a.internal_cleavage_sites == ()
    assert (a.length, a.cysteine_count, a.aromatic_fraction, a.gravy) == (3, 0, 0.0, p.gravy)
    assert (a.monoisotopic_mass, a.net_charge_ph7_4, a.mz_plus1, a.mz_plus2) == (p.monoisotopic_mass, p.net_charge_ph7_4, p.mz_plus1, p.mz_plus2)


def test_assess_ingredient_prefers_an_intact_route_then_fewer_missed_cleavages_and_reports_the_internal_cuts():
    from food.b_digestion.settings import DEFAULT_SETTINGS
    from food.d_production.stage import assess_ingredient

    a = assess_ingredient("AAKGGR", "AAKGGRCCDDKEE", 1.0, DEFAULT_SETTINGS)  # the K inside is cut by trypsin: it survives only if that cut is missed
    assert a.release_verdict == NEEDS_MISSED_CLEAVAGES and a.production_route.missed_cleavages_required == 1
    assert [(c.position_in_peptide, c.residue) for c in a.internal_cleavage_sites] == [(3, "K")]
    n = assess_ingredient("AAKG", "AAKGGRCCDDKEE", 1.0, DEFAULT_SETTINGS)  # no pathway cuts both ends
    assert n.release_verdict == NOT_RELEASED
    assert (a.max_yield, a.yield_fraction, n.max_yield, n.yield_fraction) == (0.0, 0.0, 0.0, 0.0)  # nothing is released intact: nothing is yielded


def test_assess_ingredient_yields_only_the_copies_released_intact():
    from food.b_digestion.settings import DEFAULT_SETTINGS
    from food.d_production.stage import assess_ingredient

    seq = "GGRGGRAAGG"  # both GGR are cut at both ends (trypsin cuts after R)
    a = assess_ingredient("GGR", seq, 1.0, DEFAULT_SETTINGS)
    assert a.max_yield == pytest.approx(2 * avg_mass("GGR") / avg_mass(seq))
    o = assess_ingredient("AA", "KAAAK", 1.0, DEFAULT_SETTINGS)  # two overlapping places, neither intact: the cut inside is missed or the ends are
    assert o.max_yield == 0.0


def test_assess_ingredient_refuses_what_the_protein_does_not_contain_and_bad_input():
    from food.b_digestion.settings import DEFAULT_SETTINGS
    from food.d_production.stage import assess_ingredient

    for args in (("WWW", "AAKGGR", 1.0), ("GGR", "AAKGGR", -1.0), ("GGX", "AAKGGX", 1.0)):
        with pytest.raises(ValueError):
            assess_ingredient(*args, DEFAULT_SETTINGS)


def test_assess_ingredient_without_an_available_mass_gives_the_fraction_and_no_maximum_yield():
    from food.b_digestion.settings import DEFAULT_SETTINGS
    from food.d_production.stage import assess_ingredient

    a = assess_ingredient("GGR", "AAKGGRCCDDKEE", None, DEFAULT_SETTINGS)
    assert a.available_mass is None and a.max_yield is None and a.yield_fraction == pytest.approx(avg_mass("GGR") / avg_mass("AAKGGRCCDDKEE"))
    assert a.release_verdict == INTACT and a.length == 3


def test_assess_ingredient_counts_the_intact_copies_of_each_pathway_on_its_own_and_picks_the_highest_yield():
    import dataclasses

    from food.b_digestion.settings import DEFAULT_SETTINGS
    from food.d_production.stage import assess_ingredient

    seq = "GKAAAFGK"  # trypsin releases the GK at the start, chymotrypsin the one at the end; a pathway with both enzymes releases both
    by_id = {p.id: p for p in DEFAULT_SETTINGS.pathways}
    single = dataclasses.replace(DEFAULT_SETTINGS, pathways=(by_id["trypsin_only"], by_id["chymotrypsin_only"]))
    a = assess_ingredient("GK", seq, 2.0, single)
    assert [(y.pathway, y.intact_copies) for y in a.pathway_yields] == [("trypsin_only", 1), ("chymotrypsin_only", 1)]  # never 2: no single pathway releases both
    assert a.max_yield == pytest.approx(2.0 * avg_mass("GK") / avg_mass(seq)) and a.production_route.pathway == "trypsin_only"
    both = dataclasses.replace(DEFAULT_SETTINGS, pathways=(by_id["trypsin_only"], by_id["trypsin_chymotrypsin"]))
    b = assess_ingredient("GK", seq, 2.0, both)
    assert [y.intact_copies for y in b.pathway_yields] == [1, 2] and b.production_route.pathway == "trypsin_chymotrypsin"
    assert b.max_yield == pytest.approx(2 * a.max_yield) and b.max_yield == b.pathway_yields[1].max_yield


def _inputs(**kw):
    from food.d_production.ingredient import ProductionInputs, Quantity

    return ProductionInputs(**{k: Quantity(v, "ASSUMED") for k, v in kw.items()})


def _assessed(mass=1000.0):
    from food.b_digestion.settings import DEFAULT_SETTINGS
    from food.d_production.stage import assess_ingredient

    return assess_ingredient("GGR", "GGRAAKCC", mass, DEFAULT_SETTINGS)


def test_mass_balance_chains_yield_efficiency_recovery_and_purity_and_leaves_missing_inputs_unknown():
    from food.d_production.ingredient import ASSUMED, THEORETICAL, mass_balance

    a = _assessed()
    full = mass_balance(a, _inputs(release_efficiency=0.8, purification_recovery=0.5, purity=0.9))
    assert full.theoretical_yield.basis == THEORETICAL and full.released_peptide.value == pytest.approx(a.max_yield * 0.8)
    assert full.recovered_peptide.value == pytest.approx(a.max_yield * 0.4) and full.ingredient.value == pytest.approx(a.max_yield * 0.4 / 0.9) and full.ingredient.basis == ASSUMED
    partial = mass_balance(a, _inputs(release_efficiency=0.8, purity=0.9))
    assert partial.released_peptide.value is not None and partial.recovered_peptide.value is None and partial.ingredient.value is None
    assert mass_balance(_assessed(None), _inputs(release_efficiency=0.8)).released_peptide.value is None


def test_measured_inputs_on_the_theoretical_yield_are_not_called_measured_and_bad_fractions_are_refused():
    from food.d_production.ingredient import MEASURED_INPUTS, ProductionInputs, Quantity, mass_balance

    m = mass_balance(_assessed(), ProductionInputs(release_efficiency=Quantity(0.8, "MEASURED")))
    assert m.released_peptide.basis == MEASURED_INPUTS
    with pytest.raises(ValueError):
        _inputs(release_efficiency=1.2)
    with pytest.raises(ValueError):
        _inputs(purity=0.0)


def test_cost_sums_the_five_parts_and_divides_by_the_ingredient_and_the_recovered_peptide():
    from food.d_production.ingredient import mass_balance, production_cost

    a = _assessed(2000.0)  # 2 g of protein
    inputs = _inputs(release_efficiency=1.0, purification_recovery=0.5, purity=0.5, protein_price_per_g=3.0, enzyme_price_per_g=10.0, enzyme_to_substrate_ratio=0.1,
                     processing_cost=1.0, purification_cost=2.0, drying_cost=0.5)
    b = mass_balance(a, inputs)
    c = production_cost(a, inputs, b)
    assert (c.protein.value, c.enzyme.value, c.total.value) == (pytest.approx(6.0), pytest.approx(2.0), pytest.approx(11.5))
    assert c.per_g_peptide.value == pytest.approx(11.5 / (b.recovered_peptide.value / 1000)) and c.per_g_ingredient.value == pytest.approx(11.5 / (b.ingredient.value / 1000))
    missing = production_cost(a, _inputs(release_efficiency=1.0, purification_recovery=0.5, purity=0.5, protein_price_per_g=3.0), b)
    assert missing.protein.value == pytest.approx(6.0) and missing.total.value is None and missing.per_g_peptide.value is None


def test_ingredient_types_are_listed_side_by_side_with_their_own_assay_evidence():
    from types import SimpleNamespace

    from food.d_production.ingredient import PURIFIED_PEPTIDE, ingredient_types, mass_balance, production_cost

    a = _assessed(1000.0)
    inputs = _inputs(release_efficiency=0.5, purification_recovery=0.5, purity=0.8, protein_price_per_g=2.0, enzyme_price_per_g=1.0,
                     enzyme_to_substrate_ratio=0.1, processing_cost=1.0, purification_cost=5.0, drying_cost=1.0)
    b = mass_balance(a, inputs)
    c = production_cost(a, inputs, b)
    r = lambda material, outcome, qc="Pass", test=False, pid="P": SimpleNamespace(peptide_id=pid, material=material, outcome=outcome, qc=qc, is_test_data=test)  # noqa: E731
    assays = [r("Purified peptide", "Positive"), r("Purified peptide", "Negative", qc="Fail"), r("Purified peptide", "Positive", qc="Pending"), r("Purified peptide", "Positive", test=True),
              r("Purified peptide", "Positive", pid="OTHER"), r("Purified peptide", "Inconclusive")]
    # MARK: HYDROLYSATE
    # the hydrolysate profile and its assays are switched off; the list is the intact protein and the purified peptide
    # MARK: HYDROLYSATE
    # the intact protein profile is switched off: the list is the purified peptide only
    (pure,) = ingredient_types(a, "GGRAAKCC", "GGR", "P", inputs, b, c, assays)
    assert pure.ingredient_type == PURIFIED_PEPTIDE and pure.peptide_fraction.value == 0.8 and pure.cost_per_g_peptide.value == c.per_g_peptide.value
    assert (pure.evidence.results, pure.evidence.positive, pure.evidence.inconclusive, pure.evidence.qc_failed, pure.evidence.qc_pending, pure.evidence.test_data) == (2, 1, 1, 1, 1, 1)  # the other peptide's result is not counted


def test_thermolysin_is_a_pathway_of_module_d_only():
    from food.b_digestion.rules import BUILTIN_ENZYMES
    from food.b_digestion.settings import DEFAULT_SETTINGS, with_options
    from food.d_production.stage import PRODUCTION_SETTINGS, assess_ingredient

    assert "thermolysin" not in BUILTIN_ENZYMES and "thermolysin_only" not in [p.id for p in DEFAULT_SETTINGS.pathways]
    assert [p.id for p in PRODUCTION_SETTINGS.pathways] == [p.id for p in DEFAULT_SETTINGS.pathways] + ["thermolysin_only"]
    # thermolysin cuts before A/F/I/L/M/V (not before P) and not after D/E: AAG|LGG|AFAA releases LGG
    a = assess_ingredient("LGG", "AAGLGGAFAA", 1.0, with_options(PRODUCTION_SETTINGS, pathways=["thermolysin_only"]))
    assert a.production_route.pathway == "thermolysin_only" and a.production_route.verdict == INTACT and a.pathway_yields[0].intact_copies == 1


# MARK: HYDROLYSATE
# def test_the_hydrolysate_has_its_own_mass_balance_and_cost_without_purification():
#     from food.d_production.ingredient import ASSUMED, hydrolysate_balance, hydrolysate_cost, mass_balance, production_cost
#
#     a = _assessed()
#     inputs = _inputs(release_efficiency=0.5, processing_drying_recovery=0.8, protein_price_per_g=2.0, processing_cost=10.0, drying_cost=5.0, purification_cost=100.0)
#     b = mass_balance(a, inputs)
#     h = hydrolysate_balance(a, inputs, b)
#     assert h.hydrolysate.value == a.available_mass * 0.8 and h.peptide_in_hydrolysate.value == b.released_peptide.value * 0.8 and h.peptide_content.value == a.yield_fraction * 0.5
#     c = hydrolysate_cost(production_cost(a, inputs, b), h)
#     assert c.processing.value == 10.0 and c.drying.value == 5.0 and c.total.value is None  # the enzyme price is missing: the total is unknown, never partial
#     assert not hasattr(c, "purification")  # purification is a step of the purified peptide only
#     none = hydrolysate_balance(a, _inputs(release_efficiency=0.5), b)
#     assert none.hydrolysate.value is None and none.peptide_in_hydrolysate.value is None and none.peptide_content.basis == ASSUMED  # no recovery: the mass is unknown, the content is not
