"""The GLP-1 gate of a purified peptide is decided by the GLP-1 activity model; the model is also a ranking objective and the gate is no longer an evidence match."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))

from food.pipeline.stages import ranking as stage  # noqa: E402


def glp1(label: str = "predicted_active", applicability: str = "in_domain", score: float = 0.8) -> dict:
    return {"score": score, "output": score, "label": label, "applicability": applicability}


def base_row(**extra) -> dict:
    return {"digestion_support": 0.5, "developability_rule": 0.8, "evidence_type": "NO_EVIDENCE", "evidence_direction": "none", "evidence_similarity": 0.0, **extra}


@pytest.mark.parametrize("models, passes", [
    ({"glp1_activity": glp1()}, True),
    ({"glp1_activity": glp1(applicability="limited")}, True),  # in scope: a limited result still counts, as it does for scoring
    ({"glp1_activity": glp1(label="predicted_inactive", score=0.2)}, False),
    ({"glp1_activity": glp1(applicability="out_of_domain")}, False),  # active, but the model does not apply to this peptide
    ({}, False),  # the model did not run, or skipped this peptide: never a pass
])
def test_the_gate_passes_only_a_peptide_the_model_calls_active_in_its_scope(models, passes):
    assert stage.passes_gate(base_row(), models) is passes


def test_an_exact_evidence_match_no_longer_passes_the_gate():
    row = base_row(evidence_type="EXACT_SEQUENCE", evidence_direction="positive")
    assert stage.passes_gate(row, {}) is False
    assert stage.passes_gate(row, {"glp1_activity": glp1(label="predicted_inactive", score=0.1)}) is False


def test_derive_sets_the_gate_the_objective_and_the_status_from_the_model():
    models = {"glp1_activity": glp1(score=0.73)}
    row = stage.derive(base_row(), models, {"glp1_activity"})
    assert row["glp1_gate_passed"] is True
    assert row["model_glp1_activity_score"] == 0.73 and row["model_glp1_activity_label"] == "predicted_active" and row["applicability_glp1_activity"] == "in_domain"
    assert row["glp1_classifier_status"] == "Not validated"
    assert "glp1_activity" not in row["predictions_not_run"]


def test_a_peptide_the_model_did_not_score_lists_it_as_not_run_and_fails_the_gate():
    row = stage.derive(base_row(), {}, {"glp1_activity"})
    assert row["glp1_gate_passed"] is False and "glp1_activity" in row["predictions_not_run"].split(";")
    assert "applicability_glp1_activity" not in row  # nothing was assessed


def test_the_model_is_neither_a_safety_nor_a_developability_model():
    assert stage.MODEL_OBJECTIVES["glp1_activity"] == "activity"
    row = stage.derive(base_row(), {"glp1_activity": glp1(label="predicted_inactive", score=0.05)}, {"glp1_activity"})
    assert row["safety_basis"] != "glp1_activity" and "glp1_activity" not in str(row["developability_flagged_models"])  # a low GLP-1 score does not make a peptide unsafe or undevelopable
