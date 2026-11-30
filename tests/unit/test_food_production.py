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
    assert (a.length, a.cysteine_count, a.aromatic_fraction) == (3, 0, 0.0)
    assert (a.monoisotopic_mass, a.net_charge_ph7_4, a.mz_plus1, a.mz_plus2) == (p.monoisotopic_mass, p.net_charge_ph7_4, p.mz_plus1, p.mz_plus2)


def test_assess_ingredient_prefers_an_intact_route_then_fewer_missed_cleavages_and_reports_the_internal_cuts():
    from food.b_digestion.settings import DEFAULT_SETTINGS
    from food.d_production.stage import assess_ingredient

    a = assess_ingredient("AAKGGR", "AAKGGRCCDDKEE", 1.0, DEFAULT_SETTINGS)  # the K inside is cut by trypsin: it survives only if that cut is missed
    assert a.release_verdict == NEEDS_MISSED_CLEAVAGES and a.production_route.missed_cleavages_required == 1
    assert [(c.position_in_peptide, c.residue) for c in a.internal_cleavage_sites] == [(3, "K")]
    n = assess_ingredient("AAKG", "AAKGGRCCDDKEE", 1.0, DEFAULT_SETTINGS)  # no pathway cuts both ends
    assert n.release_verdict == NOT_RELEASED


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
