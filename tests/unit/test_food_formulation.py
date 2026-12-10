"""Module F: the formulation matrix of one candidate lot, filled from the measurements of Module E (src/food/f_formulation)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from food.e_validation.stage import UnknownPeptide, add_experiment  # noqa: E402
from food.f_formulation.schema import FORMS, ITEMS, UNMEASURED_ITEMS, FormulationRequest  # noqa: E402
from food.f_formulation.stage import formulation_matrix  # noqa: E402
from food.shared.run_store import write_ranked_peptides  # noqa: E402


def m(mid, mtype, value, unit, lot="LOT-1", **kw):
    return {"measurement_id": mid, "candidate_id": "PEP-1", "lot_id": lot, "type": mtype, "value": value, "unit": unit, "method": "HPLC", **kw}


@pytest.fixture
def run_dir(tmp_path):
    write_ranked_peptides(str(tmp_path), [{"id": "PEP-1", "sequence": "AAK"}])
    return str(tmp_path)


def matrix(run_dir, **kw):
    out = formulation_matrix(run_dir, FormulationRequest(candidate_id="PEP-1", lot_id="LOT-1", **kw))
    return out, lambda item, form: [r for r in out.rows if r.item == item and r.form == form]


def test_the_row_list_is_fixed_and_untyped_items_can_take_a_test_text():
    assert {i for _, i, t, _ in ITEMS if t is None} == set(UNMEASURED_ITEMS)
    assert all(set(forms) <= set(FORMS) for *_, forms in ITEMS)


def test_with_no_measurements_every_row_is_unknown_with_no_confidence_and_names_the_test(run_dir):
    out, rows = matrix(run_dir, tests_needed={"odor": "panel"},)
    assert out.forms == list(FORMS) and out.sequence == "AAK" and out.notes == [] and len(out.rows) == sum(len(f) for *_, f in ITEMS)
    assert all((r.source, r.confidence, r.status, r.predicted_value) == ("UNKNOWN", "NONE", "not_started", None) for r in out.rows)
    assert rows("dissolution_time", "tablet_capsule")[0].test_needed == "dissolution_time" and rows("odor", "ready_to_drink")[0].test_needed == "panel"
    assert {r.form for r in out.rows if r.item == "microbial_count"} == {"powder_sachet", "ready_to_drink"} and rows("stability", "ready_to_drink")[0].status == "not_started"


def test_the_example_row_mean_sd_spread_and_a_single_lot(run_dir):
    add_experiment(run_dir, "PEP-1", {"id": "EXP-1", "measurements": [m(f"M-{i}", "solubility", v, "mg/mL", qc_status="passed") for i, v in enumerate((40, 44, 38))]})
    _, rows = matrix(run_dir)
    (row,) = rows("solubility", "powder_sachet")
    assert (row.value, row.sd, row.n) == (pytest.approx(40.667, abs=1e-3), pytest.approx(3.055, abs=1e-3), 3) and row.spread == pytest.approx(0.0751, abs=1e-3)
    assert (row.source, row.confidence, row.status, row.test_needed, row.n_lots) == ("MEASURED", "MEDIUM", "measured", None, 1)
    assert rows("solubility", "tablet_capsule") == []  # the item has no tablet row


def test_a_spread_over_25_percent_flags_the_row_and_asks_for_a_repeat(run_dir):
    add_experiment(run_dir, "PEP-1", {"id": "EXP-1", "measurements": [m("M-1", "solubility", 10, "mg/mL"), m("M-2", "solubility", 20, "mg/mL")]})
    (row,) = matrix(run_dir)[1]("solubility", "ready_to_drink")
    assert row.spread > 0.25 and (row.status, row.confidence, row.test_needed) == ("flagged", "LOW", "repeat the measurement")


def test_two_lots_that_agree_give_high_confidence_and_lots_that_disagree_do_not(run_dir):
    add_experiment(run_dir, "PEP-1", {"id": "EXP-1", "measurements": [m("M-1", "purity", 0.90, "mass_fraction"), m("M-2", "purity", 0.92, "mass_fraction"), m("M-3", "purity", 0.91, "mass_fraction", lot="LOT-2")]})
    (row,) = matrix(run_dir)[1]("purity", "tablet_capsule")
    assert row.confidence == "HIGH" and row.n_lots == 2
    add_experiment(run_dir, "PEP-1", {"id": "EXP-2", "measurements": [m("M-4", "purity", 0.2, "mass_fraction", lot="LOT-3")]})
    (row,) = matrix(run_dir)[1]("purity", "tablet_capsule")
    assert row.confidence == "MEDIUM" and row.n_lots == 3


def test_a_single_record_with_nothing_to_compare_is_low_and_all_pending_records_show_pending_qc(run_dir):
    add_experiment(run_dir, "PEP-1", {"id": "EXP-1", "measurements": [m("M-1", "microbial_count", 10, "CFU/g")]})
    (row,) = matrix(run_dir)[1]("microbial_count", "powder_sachet")
    assert (row.confidence, row.status, row.n_pending, row.spread) == ("LOW", "pending_qc", 1, None)


def test_failed_records_are_dropped_replaced_ones_too_and_each_group_of_conditions_is_its_own_row(run_dir):
    add_experiment(run_dir, "PEP-1", {"id": "EXP-1", "measurements": [
        m("M-1", "solubility", 5.0, "mg/mL", conditions={"ph": 7}), m("M-2", "solubility", 9.0, "mg/mL", conditions={"ph": 3}),
        m("M-3", "solubility", 1.0, "mg/mL", conditions={"ph": 3}, qc_status="failed"), m("M-4", "purity", 0.8, "mass_fraction"), m("M-5", "purity", 0.9, "mass_fraction", replaces="M-4"),
    ]})
    _, rows = matrix(run_dir)
    assert sorted(r.value for r in rows("solubility", "powder_sachet")) == [5.0, 9.0]
    (pur,) = rows("purity", "tablet_capsule")
    assert pur.value == 0.9 and pur.source_ids == ["M-5"]


def test_a_measurement_with_a_product_form_fills_that_form_only_and_the_others_stay_unknown(run_dir):
    add_experiment(run_dir, "PEP-1", {"id": "EXP-1", "measurements": [
        m("M-1", "stability", 90, "percent_remaining", product_form="ready_to_drink"), m("M-2", "dissolution_time", 15, "minutes", product_form="tablet_capsule"),
        m("M-3", "bitterness", 4, "panel_score", product_form="tablet_capsule"),
    ]})
    out, rows = matrix(run_dir)
    assert rows("stability", "ready_to_drink")[0].status == "pending_qc" and rows("stability", "powder_sachet")[0].source == "UNKNOWN" and rows("stability", "tablet_capsule")[0].test_needed == "stability"
    assert any("bitterness for tablet_capsule (M-3)" in n for n in out.notes)  # bitterness has no tablet row


def test_test_data_is_included_and_marked_and_a_note_says_so(run_dir):
    add_experiment(run_dir, "PEP-1", {"id": "EXP-T", "is_test_data": True, "measurements": [m("M-1", "bitterness", 3.0, "panel_score")]})
    out, rows = matrix(run_dir)
    assert rows("bitterness", "ready_to_drink")[0].is_test_data and any("TEST DATA" in n for n in out.notes)


def test_an_unranked_candidate_and_an_unknown_item_are_refused(run_dir):
    with pytest.raises(UnknownPeptide):
        formulation_matrix(run_dir, FormulationRequest(candidate_id="PEP-9", lot_id="LOT-1"))
    with pytest.raises(ValueError, match="unknown item"):
        FormulationRequest(candidate_id="PEP-1", lot_id="LOT-1", tests_needed={"nope": "x"})
