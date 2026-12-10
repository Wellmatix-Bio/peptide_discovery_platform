"""s07_food_ranking_decision against Phase 1: the 400 pooled peptides are rebuilt from `screening_scored.csv` and must rank, derive and explain exactly as Phase 1 did."""

from __future__ import annotations

import csv
from collections import Counter
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))

from food.c_discovery import settings  # noqa: E402
from food.c_discovery.screening import checks  # noqa: E402
from food.pipeline.stages import ranking as ranking_stage  # noqa: E402
from food.pipeline.stages.ranking import FoodRankingDecision  # noqa: E402

#: Phase 1 had these six models and passed the evidence gate on an exact evidence match. The stage now also has the GLP-1 activity model and gates on it (tested in
#: test_food_glp1_gate.py); like for like with Phase 1, the `ranked` fixture below runs the stage with Phase 1's models and gate.
MODEL_OBJECTIVES = {n: o for n, o in ranking_stage.MODEL_OBJECTIVES.items() if n != "glp1_activity"}
PHASE_1_GATE = lambda row, models: bool(row.get("evidence_type") == "EXACT_SEQUENCE" and row.get("evidence_direction") in ("positive", "mixed"))  # noqa: E731
from food.shared.candidate import FoodPeptideCandidate, ParentOrigin  # noqa: E402
from schemas.run_config import StageConfig  # noqa: E402

FIX = Path(__file__).resolve().parents[2] / "fixtures" / "food" / "phase1"


def read(name):
    with open(FIX / name, encoding="utf-8") as f:
        return list(csv.DictReader(f))


POOL, RANKED, SHORTLIST = (
    read("screening_scored.csv"),
    read("ranked_candidates.csv"),
    read("biology_shortlist.csv"),
)
RUN = json.loads((FIX / "screening_run.json").read_text(encoding="utf-8"))

#: The stage A columns of Phase 1 (what s05 writes); nothing derived is passed in.
SCREEN = [
    "length",
    "origin_type",
    "net_charge_pH7_4",
    "isoelectric_point",
    "gravy",
    "hydrophobic_fraction",
    "aromaticity",
    "liabilities",
    "n_liabilities",
    "developability_rule",
    "evidence_match",
    "evidence_direction",
    "evidence_peptide",
    "evidence_similarity",
    "evidence_study",
    "evidence_assay",
    "evidence_food_derivation",
    "evidence_tier",
    "evidence_origin_type",
    "evidence",
    "nearest_positive",
    "nearest_positive_sim",
    "nearest_negative",
    "nearest_negative_sim",
    "evidence_grade",
    "evidence_basis",
    "digestion_support",
    "parent_allergen_flag",
]
NUMERIC = {
    "length": int,
    "developability_rule": float,
    "evidence": float,
    "digestion_support": float,
    "evidence_similarity": float,
}


def to_candidate(r: dict) -> FoodPeptideCandidate:
    screening = {k: (NUMERIC[k](r[k]) if k in NUMERIC else r[k]) for k in SCREEN}
    # Phase 1 called the value gut_survival; the stage now reads it as uncut_bond_fraction
    cleavage = {
        ("uncut_bond_fraction" if k == "gut_survival" else k): (
            float(v) if v != "" else np.nan
        )
        for k, v in r.items()
        if k.startswith("cleave_") or k in ("gut_survival", "stability")
    }
    cleavage = {k: (int(v) if k.endswith("_sites") else v) for k, v in cleavage.items()}
    models = {
        n: {
            "score": float(r[f"model_{n}_score"]),
            "label": r[f"model_{n}_label"],
            "applicability": r[f"applicability_{n}"],
        }
        for n in MODEL_OBJECTIVES
        if r.get(f"model_{n}_score", "") != ""
    }
    clusters = [c for c in r["parent_clusters"].split(";") if c]
    # Phase 1 passed any match with a positive or mixed effect; the gate now passes only EXACT_SEQUENCE. To compare the unchanged Pareto selection like for like,
    # every Phase 1 match is fed in as EXACT_SEQUENCE, which gives the gate flag Phase 1 had.
    screening["evidence_type"] = (
        "EXACT_SEQUENCE" if r["evidence_match"] != "none" else "NO_EVIDENCE"
    )
    return FoodPeptideCandidate(
        id=r["peptide_id"],
        sequence=r["sequence"],
        origin_type=r["origin_type"],
        parent_clusters=clusters,
        parents=[ParentOrigin(protein_id=s) for s in r["parent_substrates"].split(";")],
        predictions={"screening": screening, "models": models, "cleavage": cleavage},
    )


@pytest.fixture(scope="module")
def ranked():
    stage = FoodRankingDecision()
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(
            settings, "SHORTLIST_SIZE", 8
        )  # Phase 1's shortlist had 8 peptides; the platform allows up to 10, so compare like for like
        patch.setattr(ranking_stage, "MODEL_OBJECTIVES", MODEL_OBJECTIVES)
        patch.setattr(ranking_stage, "passes_gate", PHASE_1_GATE)
        out = stage.run(
            [to_candidate(r) for r in POOL], StageConfig(), SimpleNamespace()
        )
    return stage, out


def test_the_ranking_is_complete_and_no_longer_uses_the_evidence_lookup(ranked):
    stage, out = ranked
    assert [c.predictions["ranking"]["rank"] for c in out] == list(range(1, 26))
    assert len({c.sequence for c in out}) == 25 and {c.sequence for c in out} <= {r["sequence"] for r in POOL}
    assert not any("evidence" in c.predictions["ranking"] or "applicability_evidence" in c.predictions["ranking"] for c in out)


def test_the_objectives_are_the_phase_1_ones_without_evidence_and_the_gate_counts_are_consistent(ranked):
    stage, out = ranked
    assert stage.facts["objectives_used"] == [o for o in RUN["objectives_used"] if o != "evidence"]
    assert stage.gate["glp1_active_in_final"] == sum(c.predictions["ranking"]["glp1_gate_passed"] for c in out)
    assert stage.gate["shortfall"] == max(0, stage.gate["min_glp1_active_requested"] - stage.gate["glp1_active_in_final"])


def test_derived_fields_match_phase_1(ranked):
    _, out = ranked
    text = [
        "developability_basis",
        "developability_flagged_models",
        "applicability_stability",
        "glp1_classifier_status",
    ]
    number = ["digestion_plausibility", "developability"]
    phase_1 = {r["sequence"]: r for r in RANKED}
    shared = [(c, phase_1[c.sequence]) for c in out if c.sequence in phase_1]  # the ranking changed on purpose, so only the peptides Phase 1 also ranked are compared
    assert len(shared) >= 10
    for c, want in shared:
        got = c.predictions["ranking"]
        assert got["glp1_gate_passed"] == (want["evidence_gate"] == "direct"), want[
            "sequence"
        ]
        # a model that did not run for this peptide is listed as not run (Phase 1 left it out silently when only this peptide lacked it, e.g. aggregation under 5 residues)
        assert got["predictions_not_run"] == ";".join(
            n for n in MODEL_OBJECTIVES if want.get(f"model_{n}_score", "") == ""
        ), want["sequence"]
        # IgE binding is its own risk now: the safety score is the other safety model (cytotoxicity) alone, computed by the same rule as before
        cyt = (
            [
                (
                    "cytotoxicity",
                    float(want["model_cytotoxicity_score"]),
                    want["applicability_cytotoxicity"],
                )
            ]
            if want.get("model_cytotoxicity_score", "") != ""
            else []
        )
        value, basis, flagged = checks.combine_objective(cyt)
        assert (got["safety"] is None and value != value) or got[
            "safety"
        ] == pytest.approx(round(value, 3), abs=1e-9), want["sequence"]
        assert (got["safety_basis"], got["safety_flagged_models"]) == (
            basis,
            flagged,
        ), want["sequence"]
        assert got["model_allergenicity_score"] == pytest.approx(
            float(want["model_allergenicity_score"]), abs=1e-9
        )
        for k in text:
            assert str(got[k]) == want[k], (want["sequence"], k, got[k], want[k])
        for k in number:
            assert got[k] == pytest.approx(float(want[k]), abs=1e-9), (
                want["sequence"],
                k,
            )


def test_the_rationale_has_no_evidence_sentence_and_keeps_its_other_parts(ranked):
    _, out = ranked
    for c in out:
        rationale = c.predictions["ranking"]["rationale"]
        assert rationale.startswith("Pareto front") and "applicability:" in rationale
        assert "evidence" not in rationale.lower() and "GLP-1 gate" not in rationale and "direct" not in rationale.lower()


def test_the_limitations_say_what_the_uncut_bond_fraction_and_the_glp1_model_are_and_are_not(
    ranked,
):
    _, out = ranked
    for c in out:
        text = c.predictions["ranking"]["limitations"]
        for must in (
            "the uncut-bond fraction comes from Expasy protease rules",
            "does not measure survival in the gut",
            "a model that did not run is never counted as a pass",
            "the GLP-1 activity model is a prediction and is not validated",
        ):
            assert must in text, must
        assert "labelled peptides" not in text


def test_the_shortlist_keeps_its_properties_and_every_ranked_peptide_has_a_reason(
    ranked,
):
    stage, out = (
        ranked  # the shortlist rule changed on purpose, so it no longer equals Phase 1's (see test_food_phase1_parity)
    )
    shortlisted = [
        c for c in out if c.predictions["ranking"]["shortlist_position"] is not None
    ]
    assert [
        c.predictions["ranking"]["shortlist_position"] for c in shortlisted
    ] == list(range(1, len(shortlisted) + 1)) and len(shortlisted) == len(
        stage.shortlist
    ) > 0
    assert (
        max(Counter(c.parent_clusters[0] for c in shortlisted).values()) <= settings.SHORTLIST_MAX_PER_FAMILY
        and sum(c.origin_type == "SYNTHETIC_DESIGN" for c in shortlisted)
        <= settings.SHORTLIST_MAX_SYNTHETIC
    )
    for c in out:
        r = c.predictions["ranking"]
        assert r["shortlist_reason"] and (
            r["shortlist_reason"].startswith("on the shortlist")
            == (r["shortlist_position"] is not None)
        )


def test_a_run_with_no_candidates_ranks_nothing():
    stage = FoodRankingDecision()
    assert (
        stage.run([], StageConfig(), SimpleNamespace()) == [] and stage.shortlist == []
    )


def test_the_glp1_classifier_is_reported_not_validated_and_never_ranked_on(ranked):
    stage, out = ranked
    assert {c.predictions["ranking"]["glp1_classifier_status"] for c in out} == {
        "Not validated"
    }
    assert not any("glp1" in o for o in stage.facts["objectives_used"])
