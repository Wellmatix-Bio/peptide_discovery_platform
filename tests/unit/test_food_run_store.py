"""The food run's entities: what moves out of a saved candidate into the run's entity files, and that it comes back exactly."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from food.b_digestion.proteases import list_proteases  # noqa: E402
from food.shared import run_store  # noqa: E402
from food.shared.candidate import FoodCandidate, ParentOrigin  # noqa: E402
from food.shared.entities import FoodRun, ProteinFamily, Reviewer  # noqa: E402
from food.shared.io import FoodBoundaryWriter, load_food_candidates_jsonl  # noqa: E402


def predictions(rank: int | None = None) -> dict:
    p = {
        "generation": {"template_sequence": "AAKG"},
        "screening": {"length": 3, "evidence_type": "SEQUENCE_SIMILARITY", "evidence_peptide": "AAKG", "evidence_similarity": 0.9, "evidence_applies_to": "CANDIDATE",
                      "nearest_positive": "AAKG", "template_evidence_type": "NO_EVIDENCE", "prior_art_alert": ""},
        "models": {"solubility": {"score": 0.94, "label": "predicted_soluble", "applicability": "limited", "detail": "d", "output": 0.94},
                   "bitterness": {"score": 0.8, "label": "predicted_not_bitter", "applicability": "in_domain", "detail": "d"}},
        "cleavage": {"cleave_pepsin_sites": 0, "uncut_bond_fraction": 0.8},
    }
    if rank:
        p["ranking"] = {"peptide_id": "PEP-1", "sequence": "AAK", "rank": rank, "pareto_front": 1, "n_fronts": 2, "cluster": 3, "rationale": "r", "limitations": "l",
                        "shortlist_position": 1, "shortlist_reason": "ok", "model_solubility_score": 0.94, "applicability_overall": "limited", "stability": None}
    return p


def candidate(cid="PEP-1", rank=1) -> FoodCandidate:
    return FoodCandidate(id=cid, sequence="AAK", origin_type="DIGESTION_DERIVED", parents=[ParentOrigin(protein_id="P1")], predictions=predictions(rank))


def test_a_candidates_stage_blocks_split_into_entities_and_the_rest():
    models, evidence, ranking = run_store.entities_of("PEP-1", predictions(1))
    assert {m.model for m in models} == {"solubility", "bitterness"} and evidence.evidence_type == "SEQUENCE_SIMILARITY" and ranking.rank == 1
    rest = run_store.stripped(predictions(1))
    assert set(rest) == {"generation", "screening", "cleavage"} and set(rest["screening"]) == {"length", "prior_art_alert"}


def test_saved_entities_put_the_stage_blocks_back_exactly(tmp_path):
    c = candidate()
    run_store.save_candidate_entities(str(tmp_path), [c])
    restored = {"PEP-1": run_store.stripped(c.predictions)}
    run_store.restore_entities(str(tmp_path), restored)
    assert restored["PEP-1"] == c.predictions


def test_a_later_stage_adds_to_the_entities_of_an_earlier_one_and_replaces_a_peptide_it_saves_again(tmp_path):
    run_store.save_candidate_entities(str(tmp_path), [candidate("PEP-1", rank=None), candidate("PEP-2", rank=None)])  # the screening stage: no ranking yet
    assert not (tmp_path / "ranking_results.jsonl").exists()
    run_store.save_candidate_entities(str(tmp_path), [candidate("PEP-2", rank=7)])  # the ranking stage keeps one of them
    ranking = [json.loads(x) for x in (tmp_path / "ranking_results.jsonl").read_text().splitlines()]
    models = [json.loads(x) for x in (tmp_path / "model_predictions.jsonl").read_text().splitlines()]
    assert [r["rank"] for r in ranking] == [7] and len(models) == 4  # the two peptides' predictions, one per model, none twice


def test_restoring_keeps_a_block_the_candidate_already_carries(tmp_path):
    run_store.save_candidate_entities(str(tmp_path), [candidate()])
    old_run = {"PEP-1": {"models": {"solubility": {"score": 0.1}}, "ranking": {"rank": 9}, "screening": {"evidence_type": "OLD"}}}  # saved before the entity files existed
    run_store.restore_entities(str(tmp_path), old_run)
    assert old_run["PEP-1"]["models"]["solubility"] == {"score": 0.1} and old_run["PEP-1"]["ranking"] == {"rank": 9} and old_run["PEP-1"]["screening"]["evidence_type"] == "OLD"
    assert "bitterness" in old_run["PEP-1"]["models"]  # what it lacked is filled in


def test_the_food_writer_saves_candidates_without_the_entity_blocks_and_the_loader_restores_them(tmp_path):
    c = candidate()
    FoodBoundaryWriter(str(tmp_path)).write("s05_food_screening", [c], run_id="r1")
    saved = json.loads((tmp_path / "candidates" / "s05_food_screening.jsonl").read_text(encoding="utf-8"))
    assert "models" not in saved["predictions"] and "ranking" not in saved["predictions"] and "evidence_type" not in saved["predictions"]["screening"]
    (back,) = load_food_candidates_jsonl(str(tmp_path / "candidates" / "s05_food_screening.jsonl"))
    assert back.predictions == c.predictions and back.parents[0].protein_id == "P1"


def test_the_run_the_proteases_and_the_protein_families_are_saved_as_entities(tmp_path):
    run_store.write_run(str(tmp_path), FoodRun(run_id="r1", seed=42, fasta_path="f.fasta", status="success", n_final=6))
    assert json.loads((tmp_path / "run.json").read_text())["n_final"] == 6
    run_store.write_proteases(str(tmp_path), list_proteases())
    proteases = json.loads((tmp_path / "proteases.json").read_text())
    assert {p["name"] for p in proteases} >= {"pepsin", "trypsin", "chymotrypsin"} and all(p["rules"] for p in proteases)
    run_store.write_protein_families(str(tmp_path), [ProteinFamily(protein_id="P1:1-9", cluster="family:Whey: X", source="family", protein_family="X")], ["note"])
    assert json.loads((tmp_path / "protein_clusters.json").read_text()) == {"notes": ["note"], "clusters": {"P1:1-9": {"cluster": "family:Whey: X", "source": "family", "protein_family": "X"}}}


def test_a_reviewer_is_a_name():
    assert Reviewer(name="Hazara").name == "Hazara"
