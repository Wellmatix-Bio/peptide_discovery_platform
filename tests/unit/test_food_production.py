"""Module D: theoretical yield, actual yield and cost of one candidate peptide made from one protein, for one lot (src/food/d_production)."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from food.a_proteins.fasta import Substrate  # noqa: E402
from food.b_digestion.purified_peptide.masses import avg_mass  # noqa: E402
from food.d_production import stage  # noqa: E402
from food.d_production.schema import ProductionRequest  # noqa: E402
from food.e_validation.stage import add_experiment  # noqa: E402
from food.shared.run_store import write_ranked_peptides  # noqa: E402

PROTEIN, PEPTIDE = "GGAAKGGAAKGG", "GGAAK"  # trypsin cuts after both K: two copies are released intact
THETA = 2 * avg_mass(PEPTIDE) / avg_mass(PROTEIN)


def m(mid, mtype, value, unit="fraction", exp="EXP-1", **kw):
    return {"measurement_id": mid, "candidate_id": "PEP-1", "lot_id": "LOT-1", "type": mtype, "value": value, "unit": unit, "method": "HPLC", **kw}


@pytest.fixture
def run_dir(tmp_path, monkeypatch):
    write_ranked_peptides(str(tmp_path), [{"id": "PEP-1", "sequence": PEPTIDE, "origin_type": "DIGESTION"}, {"id": "PEP-D", "sequence": PEPTIDE, "origin_type": "SYNTHETIC_DESIGN"}])
    substrate = Substrate(substrate_id="PRT-1", accession="PRT-1", precursor_start=1, precursor_end=len(PROTEIN), sequence=PROTEIN)
    monkeypatch.setattr(stage, "read_proteins", lambda _: [SimpleNamespace(protein_id="PRT-1")])
    monkeypatch.setattr(stage, "working_protein", lambda _: substrate)
    return str(tmp_path)


def request(**kw):
    return ProductionRequest(**{"candidate_id": "PEP-1", "protein_id": "PRT-1", "pathway": "trypsin_only", "max_missed_cleavages": 0, "lot_id": "LOT-1", **kw})


def measure(run_dir, *measurements, exp="EXP-1"):
    add_experiment(run_dir, "PEP-1", {"id": exp, "measurements": list(measurements)})


ALL = [m("M-1", "release_efficiency", 0.8), m("M-2", "purification_recovery", 0.5), m("M-3", "purity", 0.9, "mass_fraction")]


def test_without_measurements_only_the_theoretical_yield_is_known(run_dir):
    r = stage.produce(run_dir, request(available_mass_mg=1000))
    assert r.theoretical_yield.intact_copies == 2 and r.theoretical_yield.fraction.basis == "THEORETICAL"
    assert r.theoretical_yield.fraction.value == pytest.approx(THETA)
    assert r.actual_yield.peptide_mass_mg.value is None and r.actual_yield.peptide_mass_mg.basis is None
    assert r.release_efficiency.n == 0 and len(r.notes) == 3


def test_actual_yield_follows_the_steps_and_is_measured(run_dir):
    measure(run_dir, *ALL, m("M-4", "release_efficiency", 0.6))
    r = stage.produce(run_dir, request(available_mass_mg=1000))
    assert r.release_efficiency.mean == pytest.approx(0.7) and r.release_efficiency.n == 2 and r.release_efficiency.sd == pytest.approx(0.1414213)
    a = r.actual_yield
    assert a.released_fraction.value == pytest.approx(THETA * 0.7) and a.recovered_fraction.value == pytest.approx(THETA * 0.35)
    assert a.peptide_mass_mg.value == pytest.approx(THETA * 0.35 * 1000) and a.ingredient_mass_mg.value == pytest.approx(THETA * 0.35 * 1000 / 0.9)
    assert {a.released_fraction.basis, a.ingredient_mass_mg.basis} == {"MEASURED"}


def test_cost_is_null_while_any_input_is_missing_and_a_cost_from_prices_alone_has_no_basis(run_dir):
    measure(run_dir, *ALL)
    partial = stage.produce(run_dir, request(available_mass_mg=2000, protein_price_per_g=10, enzyme_to_substrate_ratio=0.01, enzyme_price_per_g=100)).cost
    assert partial.protein.value == pytest.approx(20) and partial.protein.basis is None and partial.enzyme_mass_g.value == pytest.approx(0.02) and partial.enzyme.value == pytest.approx(2)
    assert partial.total.value is None and partial.per_mg_peptide.value is None
    full = stage.produce(run_dir, request(available_mass_mg=2000, protein_price_per_g=10, enzyme_to_substrate_ratio=0.01, enzyme_price_per_g=100, processing_cost=1, purification_cost=2, drying_cost=3))
    peptide_mg = THETA * 0.8 * 0.5 * 2000
    assert full.cost.total.value == pytest.approx(28) and full.cost.total.basis is None
    assert full.cost.per_mg_peptide.value == pytest.approx(28 / peptide_mg) and full.cost.per_g_ingredient.value == pytest.approx(28 / (peptide_mg / 0.9 / 1000))
    assert full.cost.per_mg_peptide.basis == "MEASURED"


def test_conditions_are_chosen_by_experiment_or_the_figure_is_null_with_a_note(run_dir):
    measure(run_dir, *ALL)
    measure(run_dir, m("M-5", "release_efficiency", 0.4, conditions={"ph": 3}), exp="EXP-2")
    both = stage.produce(run_dir, request(available_mass_mg=1000))
    assert both.release_efficiency.mean is None and any("2 sets of test conditions" in n for n in both.notes)
    first = stage.produce(run_dir, request(available_mass_mg=1000, experiment_id="EXP-1"))
    second = stage.produce(run_dir, request(available_mass_mg=1000, experiment_id="EXP-2"))
    assert first.release_efficiency.mean == pytest.approx(0.8) and second.release_efficiency.mean == pytest.approx(0.4)
    assert second.purification_recovery.mean is None  # no recovery under pH 3
    with pytest.raises(stage.ProductionError, match="EXP-9"):
        stage.produce(run_dir, request(experiment_id="EXP-9"))


def test_test_data_and_failed_measurements_are_left_out(run_dir):
    add_experiment(run_dir, "PEP-1", {"id": "EXP-T", "is_test_data": True, "measurements": [m("M-9", "release_efficiency", 0.1)]})
    measure(run_dir, m("M-1", "release_efficiency", 0.8), m("M-8", "release_efficiency", 0.2, qc_status="failed"))
    assert stage.produce(run_dir, request()).release_efficiency.mean == pytest.approx(0.8)


def test_the_missed_cleavage_limit_decides_which_copies_count(run_dir, monkeypatch):
    """GGKGGAAK sits between two trypsin cuts and has one more cut inside it: it is released only by missing that cut."""
    protein = "AAKGGKGGAAKGG"
    monkeypatch.setattr(stage, "working_protein", lambda _: Substrate(substrate_id="PRT-1", accession="x", precursor_start=1, precursor_end=len(protein), sequence=protein))
    write_ranked_peptides(run_dir, [{"id": "PEP-1", "sequence": "GGKGGAAK", "origin_type": "DIGESTION"}])
    assert stage.produce(run_dir, request(max_missed_cleavages=0)).theoretical_yield.intact_copies == 0
    assert stage.produce(run_dir, request(max_missed_cleavages=1)).theoretical_yield.intact_copies == 1


@pytest.mark.parametrize("change,message", [({"candidate_id": "PEP-9"}, "not among"), ({"candidate_id": "PEP-D"}, "designed"), ({"protein_id": "PRT-9"}, "not a protein")])
def test_what_cannot_be_assessed_is_refused(run_dir, change, message):
    with pytest.raises(stage.ProductionError, match=message):
        stage.produce(run_dir, request(**change))


def test_an_unknown_pathway_is_refused(run_dir):
    with pytest.raises(ValueError, match="nope"):
        stage.produce(run_dir, request(pathway="nope"))


def test_measurements_made_for_a_product_form_are_not_used_and_are_named_in_a_note(run_dir):
    measure(run_dir, m("M-1", "release_efficiency", 0.8), m("M-9", "release_efficiency", 0.1, product_form="powder_sachet"))
    r = stage.produce(run_dir, request())
    assert r.release_efficiency.mean == pytest.approx(0.8) and r.release_efficiency.n == 1
    assert any("M-9" in n and "product form" in n for n in r.notes)
