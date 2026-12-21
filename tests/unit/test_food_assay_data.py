"""Module E, measurement model: experiments saved under a peptide's id in assay_data.json, the checks against the stored records, and the summary of a candidate lot."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from food.e_validation.stage import InvalidMeasurement, UnknownPeptide, add_experiment, assay_entries, summarize  # noqa: E402
from food.shared.run_store import write_ranked_peptides  # noqa: E402


def m(mid, value=0.9, **kw):
    return {"measurement_id": mid, "candidate_id": "PEP-1", "lot_id": "LOT-1", "type": "purity", "value": value, "unit": "mass_fraction", "method": "HPLC", **kw}


GLP1 = {"type": "glp1_secretion", "unit": "fold_over_control", "value": 2.0, "conditions": {"concentration": 10, "concentration_unit": "uM", "time_h": 2},
        "assay": {"cell_model": "STC-1", "glp1_form": "active"}}


@pytest.fixture
def run_dir(tmp_path):
    write_ranked_peptides(str(tmp_path), [{"id": "PEP-1", "sequence": "AAK", "evidence_class": "THEORETICAL"}, {"id": "PEP-2", "sequence": "GGR", "evidence_class": "THEORETICAL"}])
    return str(tmp_path)


def test_an_experiment_is_stored_under_the_peptide_with_a_hash_on_each_measurement(run_dir):
    saved = add_experiment(run_dir, "PEP-1", {"id": "EXP-1", "measurements": [m("M-1")]})
    stored = json.loads(Path(run_dir, "assay_data.json").read_text(encoding="utf-8"))
    assert list(stored) == ["PEP-1"] and stored["PEP-1"][0]["id"] == "EXP-1" and saved.measurements[0].version_hash == stored["PEP-1"][0]["measurements"][0]["version_hash"]
    assert saved.measurements[0].version_hash == saved.measurements[0].content_hash() and saved.is_test_data is False
    (entry,) = assay_entries(run_dir)
    assert entry.candidate_id == "PEP-1" and entry.experiment.measurements[0].measurement_id == "M-1" and assay_entries(run_dir, "PEP-2") == []


def test_a_measurement_added_to_a_stored_experiment_joins_it_but_the_test_data_flag_must_match(run_dir):
    add_experiment(run_dir, "PEP-1", {"id": "EXP-1", "measurements": [m("M-1")], "is_test_data": True})
    joined = add_experiment(run_dir, "PEP-1", {"id": "EXP-1", "measurements": [m("M-2")], "is_test_data": True})
    assert [x.measurement_id for x in joined.measurements] == ["M-1", "M-2"] and len(assay_entries(run_dir)) == 1
    with pytest.raises(InvalidMeasurement, match="is_test_data"):
        add_experiment(run_dir, "PEP-1", {"id": "EXP-1", "measurements": [m("M-3")], "is_test_data": False})


def test_unknown_peptide_other_candidate_and_reused_ids_are_refused_and_nothing_is_written(run_dir):
    with pytest.raises(UnknownPeptide):
        add_experiment(run_dir, "PEP-9", {"measurements": [m("M-1", candidate_id="PEP-9")]})
    with pytest.raises(InvalidMeasurement, match="not of PEP-1"):
        add_experiment(run_dir, "PEP-1", {"measurements": [m("M-1", candidate_id="PEP-2")]})
    add_experiment(run_dir, "PEP-1", {"id": "EXP-1", "measurements": [m("M-1")]})
    with pytest.raises(InvalidMeasurement, match="already exists"):
        add_experiment(run_dir, "PEP-1", {"id": "EXP-2", "measurements": [m("M-1")]})
    assert len(assay_entries(run_dir)) == 1


def test_a_measurement_id_is_unique_across_peptides(run_dir):
    add_experiment(run_dir, "PEP-1", {"measurements": [m("M-1")]})
    with pytest.raises(InvalidMeasurement, match="already exists"):
        add_experiment(run_dir, "PEP-2", {"measurements": [m("M-1", candidate_id="PEP-2")]})


def test_replaces_must_point_at_a_stored_measurement_of_the_same_candidate_lot_and_type(run_dir):
    add_experiment(run_dir, "PEP-1", {"measurements": [m("M-1")]})
    add_experiment(run_dir, "PEP-1", {"measurements": [m("M-2", replaces="M-1")]})
    for bad in (m("M-3", replaces="M-404"), m("M-4", replaces="M-1", lot_id="LOT-2"), m("M-5", replaces="M-1", type="solubility", unit="mg/mL")):
        with pytest.raises(InvalidMeasurement, match="replaces"):
            add_experiment(run_dir, "PEP-1", {"measurements": [bad]})


def test_a_correction_may_change_the_conditions_and_then_sits_in_its_own_group(run_dir):
    add_experiment(run_dir, "PEP-1", {"measurements": [m("M-1", 0.9, conditions={"ph": 3})]})
    add_experiment(run_dir, "PEP-1", {"measurements": [m("M-2", 0.9, replaces="M-1", conditions={"ph": 7})]})  # the pH was entered wrongly
    (row,) = summarize(assay_entries(run_dir), "PEP-1", "LOT-1")
    assert row.conditions.ph == 7 and row.measurement_ids == ["M-2"]  # the replaced row is left out, and both stay stored
    assert [x.measurement_id for e in assay_entries(run_dir) for x in e.experiment.measurements] == ["M-1", "M-2"]


def summary(run_dir, lot="LOT-1", test=True):
    return summarize(assay_entries(run_dir), "PEP-1", lot, test)


def test_replicates_are_averaged_failed_and_replaced_ones_are_left_out_and_pending_ones_are_counted(run_dir):
    add_experiment(run_dir, "PEP-1", {"measurements": [m("M-1", 0.90, qc_status="passed"), m("M-2", 0.80, qc_status="pending"), m("M-3", 0.10, qc_status="failed"), m("M-4", 0.50, qc_status="passed")]})
    add_experiment(run_dir, "PEP-1", {"measurements": [m("M-5", 0.60, replaces="M-4", qc_status="passed")]})
    (row,) = summary(run_dir)
    assert (row.type.value, row.unit, row.n, row.n_pending) == ("purity", "mass_fraction", 3, 1) and row.mean == pytest.approx((0.90 + 0.80 + 0.60) / 3) and row.sd == pytest.approx(0.1527525, abs=1e-6)


def test_a_replacement_whose_own_qc_failed_does_not_replace_the_original(run_dir):
    add_experiment(run_dir, "PEP-1", {"measurements": [m("M-1", 0.90, qc_status="passed")]})
    add_experiment(run_dir, "PEP-1", {"measurements": [m("M-2", 0.10, replaces="M-1", qc_status="failed")]})
    (row,) = summary(run_dir)
    assert row.n == 1 and row.mean == 0.9 and row.sd is None


def test_conditions_unit_and_test_data_keep_values_apart_and_the_test_filter_and_lot_apply(run_dir):
    add_experiment(run_dir, "PEP-1", {"id": "EXP-REAL", "measurements": [m("M-1", **GLP1), m("M-2", **{**GLP1, "value": 3.0})]})
    add_experiment(run_dir, "PEP-1", {"id": "EXP-TEST", "is_test_data": True, "measurements": [m("M-3", **{**GLP1, "value": 9.0}), m("M-4", **{**GLP1, "value": 100, "unit": "pg/mL"}),
                                                                                              m("M-5", **{**GLP1, "conditions": {**GLP1["conditions"], "concentration": 20}}),
                                                                                              m("M-6", lot_id="LOT-2")]})
    rows = summary(run_dir)
    assert [(r.unit, r.conditions.concentration, r.is_test_data, r.n, r.mean) for r in rows] == [
        ("fold_over_control", 10, False, 2, 2.5), ("fold_over_control", 10, True, 1, 9.0), ("fold_over_control", 20, True, 1, 2.0), ("pg/mL", 10, True, 1, 100)]
    assert [r.is_test_data for r in summary(run_dir, test=False)] == [False]
    assert [r.type.value for r in summary(run_dir, lot="LOT-2")] == ["purity"] and summary(run_dir, lot="LOT-9") == []


def test_controls_sent_with_a_measurement_are_stored_and_added_to_an_existing_experiment(run_dir):
    vehicle = {"role": "vehicle", "name": "DMSO", "value": 1.0, "unit": "fold_over_control"}
    positive = {"role": "positive", "name": "forskolin", "value": 8.5, "unit": "fold_over_control"}
    add_experiment(run_dir, "PEP-1", {"id": "EXP-1", "measurements": [m("M-1")], "controls": [vehicle]})
    joined = add_experiment(run_dir, "PEP-1", {"id": "EXP-1", "measurements": [m("M-2")], "controls": [positive]})
    assert [c.name for c in joined.controls] == ["DMSO", "forskolin"]
    assert [c.name for c in assay_entries(run_dir)[0].experiment.controls] == ["DMSO", "forskolin"]


def test_a_product_form_splits_groups_and_a_correction_may_change_it(run_dir):
    add_experiment(run_dir, "PEP-1", {"id": "EXP-1", "measurements": [m("M-1", 0.9), m("M-2", 0.8, product_form="powder_sachet"), m("M-3", 0.7, product_form="powder_sachet")]})
    rows = summarize(assay_entries(run_dir), "PEP-1", "LOT-1")
    assert [(r.product_form, r.n) for r in rows] == [(None, 1), ("powder_sachet", 2)] and rows[1].mean == pytest.approx(0.75)
    add_experiment(run_dir, "PEP-1", {"id": "EXP-1", "measurements": [m("M-4", 0.85, replaces="M-2", product_form="ready_to_drink")]})  # entered for the wrong form
    assert [(r.product_form, r.n) for r in summarize(assay_entries(run_dir), "PEP-1", "LOT-1")] == [(None, 1), ("powder_sachet", 1), ("ready_to_drink", 1)]
    add_experiment(run_dir, "PEP-1", {"id": "EXP-1", "measurements": [m("M-5", 0.85, replaces="M-4", product_form="powder_sachet")]})
    with pytest.raises(ValueError):
        m_bad = m("M-6", 0.5, product_form="gummy")
        add_experiment(run_dir, "PEP-1", {"measurements": [m_bad]})
