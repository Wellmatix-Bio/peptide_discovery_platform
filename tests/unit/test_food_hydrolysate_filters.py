"""The cheap filters of a hydrolysate recipe (src/food/c_discovery/hydrolysate/filters.py)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from food.b_digestion.hydrolysate.masses import molecular_weight  # noqa: E402
from food.c_discovery.hydrolysate import filters, settings  # noqa: E402
from food.c_discovery.hydrolysate.filters import fragments, screen_recipe  # noqa: E402


def test_the_parent_is_cut_at_every_site_of_every_rule():
    assert fragments("AAKAAAKP" + "AAR", ["trypsin"]) == ["AAK", "AAAKPAAR"]  # K before P is not cut
    assert fragments("AAKAAFAA", ["trypsin"]) == ["AAK", "AAFAA"]
    assert fragments("AAKAAFAA", ["trypsin", "chymotrypsin_high"]) == ["AAK", "AAF", "AA"]  # the sites of both rules
    assert fragments("AAAA", ["trypsin"]) == ["AAAA"]  # nothing to cut


def test_bad_input_is_refused():
    for args, message in [(("AAKA", []), "at least one"), (("AAKA", ["papain"]), "unknown enzyme"), (("AXKA", ["trypsin"]), "20 standard")]:
        with pytest.raises(ValueError, match=message):
            fragments(*args)


def test_a_tryptic_recipe_of_small_fragments_passes_all_three_rules():
    s = screen_recipe("AGAGAGK" * 6, ["trypsin"])
    assert s.size_window_rule.score == 1 and s.large_fragment_rule.score == 1 and s.fragment_bitterness_rule.score == 1  # all under 1 kDa, none large, every fragment ends in K
    assert s.dropped_by == []


def test_size_window_scores_the_share_under_1000_da_and_drops_below_a_score_of_one_half():
    # one fragment under 1 kDa (7 residues), one over (6 W and a K)
    small, big = "AGAGAGK", "W" * 6 + "K"
    s = screen_recipe(small + big, ["trypsin"])
    m_small, m_big = molecular_weight(small), molecular_weight(big)
    assert m_small < 1000 < m_big
    share = m_small / (m_small + m_big)
    assert s.size_window_rule.share == pytest.approx(share) and s.size_window_rule.score == pytest.approx(min(1, share / 0.5))
    assert s.size_window_rule.dropped == (share < 0.25)
    nothing_small = screen_recipe("W" * 8 + "K", ["trypsin"])  # one fragment of 1.5 kDa
    assert nothing_small.size_window_rule.score == 0 and nothing_small.size_window_rule.dropped


def test_large_fragment_is_dropped_when_a_tenth_of_the_mass_is_in_pieces_of_5000_da_or_more():
    uncut = screen_recipe("A" * 80, ["trypsin"])  # one 5.7 kDa piece: all the mass
    assert uncut.large_fragment_rule.share == 1 and uncut.large_fragment_rule.score == 0 and uncut.large_fragment_rule.dropped
    assert "large_fragment_rule" in uncut.dropped_by
    ok = screen_recipe("AGAGAGK" * 10, ["trypsin"])
    assert ok.large_fragment_rule.share == 0 and ok.large_fragment_rule.score == 1 and not ok.large_fragment_rule.dropped


def test_large_fragment_score_falls_in_a_straight_line_to_zero_at_ten_percent(monkeypatch):
    monkeypatch.setattr(settings, "LARGE_FRAGMENT_DA", 500.0)  # so that a small recipe can have a large share
    big, small = "A" * 10, "AGK"
    s = screen_recipe(small + big, ["trypsin"])
    share = s.large_fragment_rule.share
    assert 0 < share < 1 and s.large_fragment_rule.score == pytest.approx(max(0.0, 1 - share / 0.10))


def test_bitterness_scores_one_up_to_thirty_percent_and_drops_at_sixty():
    # trypsin: fragments end in K, which is not a bitter end
    assert screen_recipe("AGAGAGK" * 3, ["trypsin"]).fragment_bitterness_rule.share == 0
    # chymotrypsin: fragments end in F, W or Y; every piece but the last ends bitter
    s = screen_recipe("AAAFAAAFAAAFAAAA", ["chymotrypsin_high"])
    assert s.fragment_bitterness_rule.share == pytest.approx(0.75, abs=0.05)
    assert s.fragment_bitterness_rule.score == 0 and s.fragment_bitterness_rule.dropped
    mid = screen_recipe("AAAFAAAAAAAAAAAA", ["chymotrypsin_high"])  # one bitter piece of 4 of 16 residues
    b = mid.fragment_bitterness_rule
    assert 0.30 < b.share < 0.60 and b.score == pytest.approx(1 - (b.share - 0.30) / 0.30) and not b.dropped


def test_the_last_residue_of_the_protein_counts_as_an_ending():
    s = screen_recipe("AAAAAAL", ["trypsin"])  # uncut; the single fragment ends in L
    assert s.fragment_bitterness_rule.share == 1 and s.fragment_bitterness_rule.dropped
