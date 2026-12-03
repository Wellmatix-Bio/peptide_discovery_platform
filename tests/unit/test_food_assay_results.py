"""Module E: assay results kept in the run's assays.json under the peptide's id, and the checked write that keeps two saves from losing one."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from common import storage  # noqa: E402
from food.e_validation import stage  # noqa: E402
from food.e_validation.stage import ConcurrentUpdate, UnknownPeptide, add_assay_result, assay_results  # noqa: E402

RESULT = {"material": "Purified peptide", "endpoint": "Active GLP-1", "outcome": "Positive", "concentration": 10, "unit": "\u00b5M", "cell_model": "STC-1", "replicates": 3, "qc": "Pass",
          "is_test_data": False}


@pytest.fixture
def run_dir(tmp_path):
    (tmp_path / "candidates").mkdir()
    ranked = [{"id": "PEP-1", "sequence": "AAK", "evidence_class": "THEORETICAL"}, {"id": "PEP-2", "sequence": "GGR", "evidence_class": "THEORETICAL"}]
    (tmp_path / "candidates" / "s07_food_ranking_decision.jsonl").write_text("".join(json.dumps(c) + "\n" for c in ranked), encoding="utf-8")
    (tmp_path / "candidates_final.json").write_text(json.dumps(ranked, indent=2), encoding="utf-8")
    return str(tmp_path)


def assays(run_dir):
    return json.loads(Path(run_dir, "assays.json").read_text(encoding="utf-8"))


def test_a_result_is_stored_in_assays_json_under_the_peptides_id_and_no_candidate_file_changes(run_dir):
    files = {p: Path(run_dir, p).read_text(encoding="utf-8") for p in ("candidates_final.json", "candidates/s07_food_ranking_decision.jsonl")}
    assert not Path(run_dir, "assays.json").exists()
    saved = add_assay_result(run_dir, "PEP-1", RESULT)
    assert saved.id.startswith("assay-") and saved.peptide_id == "PEP-1" and saved.recorded_at and saved.is_test_data is False
    assert assays(run_dir) == {"PEP-1": [saved.model_dump(mode="json")]}  # addressed by id, not a copy of the candidate
    assert {p: Path(run_dir, p).read_text(encoding="utf-8") for p in files} == files  # the candidates, their ranks and evidence class are untouched


def test_results_accumulate_per_peptide_and_can_be_listed_for_the_run_or_one_peptide(run_dir):
    a = add_assay_result(run_dir, "PEP-1", RESULT)
    b = add_assay_result(run_dir, "PEP-2", {**RESULT, "outcome": "Negative"})
    c = add_assay_result(run_dir, "PEP-1", {**RESULT, "outcome": "Inconclusive", "is_test_data": True})
    assert len({a.id, b.id, c.id}) == 3 and list(assays(run_dir)) == ["PEP-1", "PEP-2"]
    assert [r.id for r in assay_results(run_dir)] == [a.id, c.id, b.id]  # by peptide, then as saved
    assert [r.id for r in assay_results(run_dir, "PEP-1")] == [a.id, c.id] and [r.id for r in assay_results(run_dir, "PEP-2")] == [b.id] and assay_results(run_dir, "PEP-9") == []


def test_before_any_result_the_list_is_empty(run_dir):
    assert assay_results(run_dir) == []


def test_an_unranked_peptide_a_missing_run_and_an_invalid_result_are_refused_and_write_nothing(run_dir, tmp_path):
    with pytest.raises(UnknownPeptide):
        add_assay_result(run_dir, "PEP-9", RESULT)
    for bad in ({**RESULT, "unit": "mol"}, {**RESULT, "concentration": -1}, {**RESULT, "replicates": 0}, {**RESULT, "cell_model": ""}, {**RESULT, "outcome": "Great"}, {**RESULT, "extra": 1},
                {k: v for k, v in RESULT.items() if k != "is_test_data"}):  # is_test_data has no default
        with pytest.raises(ValidationError):
            add_assay_result(run_dir, "PEP-1", bad)
    assert not Path(run_dir, "assays.json").exists()
    with pytest.raises(FileNotFoundError):
        add_assay_result(str(tmp_path / "no_such_run"), "PEP-1", RESULT)


def test_the_checked_write_refuses_a_file_that_changed_since_it_was_read_and_a_first_write_needs_no_file(tmp_path):
    path = storage.join(str(tmp_path), "f.json")
    assert storage.write_text_if_version(path, "[1]", None) is True and storage.write_text_if_version(path, "[2]", None) is False  # None: the file must not exist
    text, version = storage.read_text_versioned(path)
    Path(path).write_text(text + " ", encoding="utf-8")  # someone else writes first
    assert storage.write_text_if_version(path, "[]", version) is False and Path(path).read_text(encoding="utf-8") == text + " "
    text, version = storage.read_text_versioned(path)
    assert storage.write_text_if_version(path, "[]", version) is True and Path(path).read_text(encoding="utf-8") == "[]"


def test_a_save_that_loses_the_race_reads_again_and_keeps_both_results(run_dir, monkeypatch):
    add_assay_result(run_dir, "PEP-1", RESULT)
    real, state = storage.write_text_if_version, {"raced": False}

    def racing(path, data, version, **kw):
        if not state["raced"]:  # another save lands between this one's read and write
            state["raced"] = True
            other = json.loads(Path(path).read_text(encoding="utf-8"))
            other["PEP-1"].append({"id": "assay-other", "peptide_id": "PEP-1", **RESULT, "recorded_at": "t"})
            Path(path).write_text(json.dumps(other, indent=2), encoding="utf-8")
        return real(path, data, version, **kw)

    monkeypatch.setattr(storage, "write_text_if_version", racing)
    mine = add_assay_result(run_dir, "PEP-1", RESULT)
    assert [r["id"] for r in assays(run_dir)["PEP-1"]][1:] == ["assay-other", mine.id]


def test_two_first_saves_at_the_same_moment_both_survive(run_dir, monkeypatch):
    real, state = storage.write_text_if_version, {"raced": False}

    def racing(path, data, version, **kw):
        if not state["raced"]:  # the other save creates the file first
            state["raced"] = True
            Path(path).write_text(json.dumps({"PEP-2": [{"id": "assay-other", "peptide_id": "PEP-2", **RESULT, "recorded_at": "t"}]}), encoding="utf-8")
        return real(path, data, version, **kw)

    monkeypatch.setattr(storage, "write_text_if_version", racing)
    mine = add_assay_result(run_dir, "PEP-1", RESULT)
    assert [r.id for r in assay_results(run_dir)] == ["assay-other", mine.id]


def test_a_file_that_never_stops_changing_fails_loudly_and_writes_nothing(run_dir, monkeypatch):
    calls = []
    monkeypatch.setattr(storage, "write_text_if_version", lambda *a, **k: calls.append(1) or False)
    with pytest.raises(ConcurrentUpdate):
        add_assay_result(run_dir, "PEP-1", RESULT)
    assert len(calls) == stage.MAX_ATTEMPTS and not Path(run_dir, "assays.json").exists()


def raw(*pairs, unit_ok=True):
    return [{"value": v, "biological_replicate_id": b, "technical_replicate_id": t} for v, b, t in pairs]


FULL = {**{k: v for k, v in RESULT.items() if k != "replicates"}, "experiment_id": "EXP-1", "material_batch_id": "LOT-7", "exposure_time": 2, "exposure_time_unit": "h", "measurement_unit": "pg/mL",
        "glp1": raw((75.2, "B1", "T1"), (76.8, "B1", "T2"), (72.5, "B2", "T1"), (73.0, "B2", "T2"), (70.1, "B3", "T1"), (71.9, "B3", "T2")),
        "vehicle_control": raw((10.0, "B1", "T1"), (11.0, "B2", "T1")), "positive_control": raw((120.0, "B1", "T1")), "negative_control": raw((9.0, "B1", "T1")),
        "viability": raw((98.0, "B1", "T1")), "viability_unit": "%", "identity_confirmed": True, "assay_interference_status": "None detected"}


def test_replicate_counts_are_derived_from_the_raw_measurements_not_their_number(run_dir):
    saved = add_assay_result(run_dir, "PEP-1", {**FULL, "replicates": 99})  # a stated count is replaced by the derived one
    assert saved.replicates == 3 and saved.biological_replicates == 3 and saved.technical_measurements == {"B1": 2, "B2": 2, "B3": 2}  # six entries, three biological replicates
    stored = assays(run_dir)["PEP-1"][0]
    assert stored["experiment_id"] == "EXP-1" and stored["glp1"][0] == {"value": 75.2, "biological_replicate_id": "B1", "technical_replicate_id": "T1"} and stored["viability_unit"] == "%"


def test_a_result_without_raw_data_keeps_its_entered_replicates_and_the_new_fields_stay_unrecorded(run_dir):
    saved = add_assay_result(run_dir, "PEP-1", RESULT)
    assert saved.replicates == 3 and saved.biological_replicates is None and saved.technical_measurements is None and saved.glp1 is None and saved.identity_confirmed is None


@pytest.mark.parametrize("change", [
    {"replicates": None, "glp1": None},  # neither a count nor raw data
    {"measurement_unit": None},  # raw data without its unit
    {"viability_unit": None},
    {"exposure_time_unit": None},
    {"glp1": raw((1.0, "B1", "T1"), (2.0, "B1", "T1"))},  # the same replicate pair twice
    {"glp1": []},
    {"glp1": raw((-1.0, "B1", "T1"))},
    {"assay_interference_status": "Maybe"},
])
def test_inconsistent_raw_data_is_refused(run_dir, change):
    with pytest.raises(ValidationError):
        add_assay_result(run_dir, "PEP-1", {**FULL, **change})


def _approval(ids, **kw):
    return {"material": "Purified peptide", "decision": "Approved", "reviewer": "R. Reviewer", "assay_result_ids": ids, **kw}


def test_a_validation_approval_rests_on_real_qc_pass_results_of_the_peptide_and_material(run_dir):
    from food.e_validation.stage import InvalidApproval, add_validation_approval, validation_approvals

    good = add_assay_result(run_dir, "PEP-1", RESULT)
    test = add_assay_result(run_dir, "PEP-1", {**RESULT, "is_test_data": True})
    pending = add_assay_result(run_dir, "PEP-1", {**RESULT, "qc": "Pending"})
    # MARK: HYDROLYSATE
    # other_material = add_assay_result(run_dir, "PEP-1", {**RESULT, "material": "Hydrolysate"})  # only "Purified peptide" is accepted now
    other_peptide = add_assay_result(run_dir, "PEP-2", RESULT)
    for bad in (test, pending, other_peptide):
        with pytest.raises(InvalidApproval):
            add_validation_approval(run_dir, "PEP-1", _approval([bad.id]))
    with pytest.raises(InvalidApproval):
        add_validation_approval(run_dir, "PEP-1", _approval(["assay-nope"]))
    with pytest.raises(UnknownPeptide):
        add_validation_approval(run_dir, "PEP-9", _approval([good.id]))
    with pytest.raises(ValidationError):
        add_validation_approval(run_dir, "PEP-1", _approval([]))
    first = add_validation_approval(run_dir, "PEP-1", _approval([good.id]))
    second = add_validation_approval(run_dir, "PEP-1", _approval([good.id], decision="Not approved", comment="re-read"))
    assert first.id.startswith("approval-") and [a.decision for a in validation_approvals(run_dir, "PEP-1")] == ["Approved", "Not approved"] and validation_approvals(run_dir, "PEP-2") == []
    assert json.loads(Path(run_dir, "validation_approvals.json").read_text(encoding="utf-8"))["PEP-1"][1]["id"] == second.id and set(assays(run_dir)) == {"PEP-1", "PEP-2"}  # kept apart from the assay results


def test_a_validation_approval_belongs_to_one_batch_of_the_material(run_dir):
    from food.e_validation.stage import InvalidApproval, add_validation_approval

    a = add_assay_result(run_dir, "PEP-1", {**RESULT, "material_batch_id": "LOT-A"})
    b = add_assay_result(run_dir, "PEP-1", {**RESULT, "material_batch_id": "LOT-B"})
    none = add_assay_result(run_dir, "PEP-1", RESULT)
    assert add_validation_approval(run_dir, "PEP-1", _approval([a.id])).material_batch_id == "LOT-A"
    assert add_validation_approval(run_dir, "PEP-1", _approval([none.id])).material_batch_id is None
    for mixed in ([a.id, b.id], [a.id, none.id]):
        with pytest.raises(InvalidApproval):
            add_validation_approval(run_dir, "PEP-1", _approval(mixed))
