"""Food candidate generation: edit operations and filters, and the loop on the real substrates (the food protein library)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))

from food.c_discovery import settings  # noqa: E402
from food.b_digestion.purified_peptide import DEFAULT_SETTINGS, run  # noqa: E402
from food.c_discovery.evidence import load_evidence  # noqa: E402
from food.c_discovery.generation import edits as E  # noqa: E402
from food.c_discovery.generation import filters as Fl  # noqa: E402
from food.c_discovery.generation import generate as G  # noqa: E402
from food.c_discovery.generation import settings as S  # noqa: E402
from food.a_proteins.fasta import read_fasta  # noqa: E402
from food.a_proteins.library import BUNDLED_DATA  # noqa: E402
from food.c_discovery.screening.screening import physchem  # noqa: E402



# ---------------------------------------------------------------- edits
def test_edit_operations():
    t = "RQGDVIALPAGIVHW"
    assert E.apply_edits(t, (("sub", 0, "R", "K", "conservative"),)) == "KQGDVIALPAGIVHW"
    assert E.apply_edits(t, (("del", 14, "W", "", "deletion"),)) == "RQGDVIALPAGIVH"
    assert E.apply_edits(t, (("del", 0, "R", "", "deletion"), ("sub", 3, "D", "E", "conservative"))) == "QGEVIALPAGIVHW"
    assert E.describe((("sub", 0, "R", "K", "c"), ("del", 14, "W", "", "d"))) == "R1>K;W15>del"
    assert all(a not in E.CONSERVATIVE[a] for a in E.AA)
    v = E.enumerate_variants("LKPTA", [])
    assert "LKPTA" not in v
    assert all(len(ed) <= S.MAX_EDITS and sum(e[0] == "del" for e in ed) <= 1 for ed in v.values())


# ---------------------------------------------------------------- filters
def test_length_composition_and_synthesis_filters_say_why():
    assert Fl.length_ok("AKV") == (False, "length")
    assert Fl.length_ok("A" * 21) == (False, "length")
    assert Fl.length_ok("AKVL") == (False, "length")  # MIN_LENGTH is 5 since 81c6577
    assert Fl.length_ok("AKVLE") == (True, "")
    assert Fl.composition_ok("AAAAAAKV", physchem("AAAAAAKV")) == (False, "composition_dominant_residue")
    assert Fl.composition_ok("KKKKKRRRR", physchem("KKKKKRRRR"))[1] == "composition_charge"
    assert Fl.synthesis_ok(physchem("AKCVLE")) == (False, "synthesis_cysteine")


def test_novelty_filter():
    assert Fl.novelty_ok("AKVL", {"AKVL"}, set()) == (False, "novelty_digestion_fragment")
    assert Fl.novelty_ok("AKVL", set(), {"AKVL"}) == (False, "novelty_known_peptide")
    assert Fl.novelty_ok("AKVL", set(), set()) == (True, "")


def test_an_edit_must_move_toward_the_guide_and_not_toward_a_negative():
    near = {"nearest_positive_sim": 0.8, "nearest_negative_sim": 0.1}
    assert Fl.guidance_ok(near, 0.6, 0.1) == (True, "")
    assert Fl.guidance_ok({**near, "nearest_positive_sim": 0.5}, 0.6, 0.1) == (False, "guidance_away_from_positive")
    assert Fl.guidance_ok({**near, "nearest_positive_sim": 0.6}, 0.6, 0.1) == (False, "guidance_no_improvement")
    assert Fl.guidance_ok({"nearest_positive_sim": 0.8, "nearest_negative_sim": 0.9}, 0.6, 0.1) == (False, "guidance_toward_negative")


# ---------------------------------------------------------------- the loop against Phase 1
@pytest.fixture(scope="module")
def digested():
    subs, issues = read_fasta(BUNDLED_DATA / "digestion_substrates.fasta")
    assert not issues
    origins, peptides, _ = run(subs, DEFAULT_SETTINGS)
    return subs, origins, peptides


def test_every_generated_peptide_is_tagged_and_traceable(digested):
    subs, origins, peptides = digested
    evidence = load_evidence()
    _, guide_scorer, evidence_seqs = G.guides_and_scorers(evidence)
    templates = G.select_templates(peptides, evidence_seqs, guide_scorer, 3)
    by_peptide: dict[str, list] = {}
    for o in origins:
        by_peptide.setdefault(o["peptide_id"], []).append(o)
    passed, _, _, _ = G.generate(templates, lambda pid: G.pick_origin(by_peptide[pid]), {s.substrate_id: s.sequence for s in subs},
                                 {p["sequence"] for p in peptides}, evidence)
    assert passed
    for r in passed:
        assert (r["origin_type"], r["template_origin_type"], r["guide_origin_type"]) == ("SYNTHETIC_DESIGN", "DIGESTION_DERIVED", "LITERATURE_KNOWN")
        assert r["plausible_pathways"] and r["template_sequence"] and r["guide_peptide"]
