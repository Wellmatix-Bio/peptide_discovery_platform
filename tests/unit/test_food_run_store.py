"""The food run's entities: what moves out of a saved candidate into the run's entity files, and that it comes back exactly."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from food.b_digestion.proteases import list_proteases  # noqa: E402
from food.shared import run_store  # noqa: E402
from food.shared.candidate import FoodPeptideCandidate, ParentOrigin  # noqa: E402
from food.shared.entities import FoodRun, Protein, ProteinQCIssue, Reviewer  # noqa: E402
from food.shared.io import FoodBoundaryWriter, load_food_candidates_jsonl, load_ranked_candidates  # noqa: E402


def predictions(rank: int | None = None) -> dict:
    p = {
        "generation": {"template_sequence": "AAKG"},
        "screening": {
            "length": 3,
            "evidence_type": "SEQUENCE_SIMILARITY",
            "evidence_peptide": "AAKG",
            "evidence_similarity": 0.9,
            "evidence_applies_to": "CANDIDATE",
            "nearest_positive": "AAKG",
            "template_evidence_type": "NO_EVIDENCE",
            "prior_art_alert": "",
        },
        "models": {
            "solubility": {
                "score": 0.94,
                "label": "predicted_soluble",
                "applicability": "limited",
                "detail": "d",
                "output": 0.94,
            },
            "bitterness": {
                "score": 0.8,
                "label": "predicted_not_bitter",
                "applicability": "in_domain",
                "detail": "d",
            },
        },
        "cleavage": {"cleave_pepsin_sites": 0, "uncut_bond_fraction": 0.8},
    }
    if rank:
        p["ranking"] = {
            "peptide_id": "PEP-000000000001",
            "sequence": "AAK",
            "rank": rank,
            "pareto_front": 1,
            "n_fronts": 2,
            "cluster": 3,
            "rationale": "r",
            "limitations": "l",
            "shortlist_position": 1,
            "shortlist_reason": "ok",
            "model_solubility_score": 0.94,
            "applicability_overall": "limited",
            "stability": None,
        }
    return p


def candidate(cid="PEP-000000000001", rank=1) -> FoodPeptideCandidate:
    return FoodPeptideCandidate(
        id=cid,
        sequence="AAK",
        origin_type="DIGESTION_DERIVED",
        parents=[ParentOrigin(protein_id="P1")],
        predictions=predictions(rank),
    )


def test_a_candidates_stage_blocks_split_into_entities_and_the_rest():
    models, evidence = run_store.entities_of("PEP-000000000001", predictions(1))
    assert {m.model for m in models} == {"solubility", "bitterness"} and evidence.evidence_type == "SEQUENCE_SIMILARITY"
    rest = run_store.stripped(predictions(1))
    assert set(rest) == {"generation", "screening", "cleavage", "ranking"} and rest["ranking"]["rank"] == 1 and set(  # the ranking stays on the peptide
        rest["screening"]
    ) == {"length", "prior_art_alert"}


def test_saved_entities_put_the_stage_blocks_back_exactly(tmp_path):
    c = candidate()
    run_store.save_candidate_entities(str(tmp_path), [c])
    restored = {"PEP-000000000001": run_store.stripped(c.predictions)}
    run_store.restore_entities(str(tmp_path), restored)
    assert restored["PEP-000000000001"] == c.predictions


def test_a_later_stage_adds_to_the_entities_of_an_earlier_one_and_replaces_a_peptide_it_saves_again(
    tmp_path,
):
    run_store.save_candidate_entities(
        str(tmp_path), [candidate("PEP-000000000001", rank=None), candidate("PEP-000000000002", rank=None)]
    )  # the screening stage
    run_store.save_candidate_entities(
        str(tmp_path), [candidate("PEP-000000000002", rank=7)]
    )  # the ranking stage keeps one of them
    assert not (tmp_path / "ranking_results.jsonl").exists()  # the ranking is saved on the peptide, not as an entity
    models = [
        json.loads(x)
        for x in (tmp_path / "model_predictions.jsonl").read_text().splitlines()
    ]
    assert len(models) == 4  # the two peptides' predictions, one per model, none twice


def test_restoring_keeps_a_block_the_candidate_already_carries(tmp_path):
    run_store.save_candidate_entities(str(tmp_path), [candidate()])
    old_run = {
        "PEP-000000000001": {
            "models": {"solubility": {"score": 0.1}},
            "ranking": {"rank": 9},
            "screening": {"evidence_type": "OLD"},
        }
    }  # saved before the entity files existed
    run_store.restore_entities(str(tmp_path), old_run)
    assert (
        old_run["PEP-000000000001"]["models"]["solubility"] == {"score": 0.1}
        and old_run["PEP-000000000001"]["ranking"] == {"rank": 9}
        and old_run["PEP-000000000001"]["screening"]["evidence_type"] == "OLD"
    )
    assert "bitterness" in old_run["PEP-000000000001"]["models"]  # what it lacked is filled in


def test_the_food_writer_saves_candidates_without_the_entity_blocks_and_the_loader_restores_them(
    tmp_path,
):
    c = candidate()
    FoodBoundaryWriter(str(tmp_path)).write("s05_food_screening", [c], run_id="r1")
    saved = json.loads(
        (tmp_path / "candidates" / "food_screening_stage.jsonl").read_text(
            encoding="utf-8"
        )
    )
    assert "models" not in saved["predictions"] and "evidence_type" not in saved["predictions"]["screening"]
    assert not (tmp_path / "candidates" / "s05_food_screening.jsonl").exists()
    (back,) = load_food_candidates_jsonl(
        str(tmp_path / "candidates" / "food_screening_stage.jsonl")
    )
    assert back.predictions == c.predictions and back.parents[0].protein_id == "P1"


def test_the_ranked_peptides_are_one_line_each_and_their_origins_one_line_each_and_reload_whole(tmp_path):
    c = candidate("PEP-000000000001", rank=3)
    c.parents.append(c.parents[0].model_copy(update={"pathway": "other"}))
    FoodBoundaryWriter(str(tmp_path)).write("s07_food_ranking_decision", [c], run_id="r1")
    (line,) = (tmp_path / "peptides.jsonl").read_text(encoding="utf-8").splitlines()
    saved = json.loads(line)
    assert "parents" not in saved and saved["predictions"]["ranking"]["rank"] == 3 and "models" not in saved["predictions"]
    origins = [json.loads(x) for x in (tmp_path / "peptide_origins.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [(o["peptide_id"], o["protein_id"], o["pathway"]) for o in origins] == [("PEP-000000000001", "P1", c.parents[0].pathway), ("PEP-000000000001", "P1", "other")]
    assert not (tmp_path / "candidates" / "s07_food_ranking_decision.jsonl").exists() and not (tmp_path / "ranking_results.jsonl").exists()
    (back,) = load_ranked_candidates(str(tmp_path))
    assert back.predictions == c.predictions and [p.pathway for p in back.parents] == [c.parents[0].pathway, "other"]


def test_the_run_the_proteases_and_the_protein_families_are_saved_as_entities(tmp_path):
    run_store.write_run(
        str(tmp_path),
        FoodRun(
            run_id="r1", seed=42, fasta_path="f.fasta", status="success", n_final=6
        ),
    )
    assert json.loads((tmp_path / "run.json").read_text())["n_final"] == 6
    run_store.write_proteases(str(tmp_path), list_proteases())
    proteases = json.loads((tmp_path / "proteases.json").read_text())
    assert {p["name"] for p in proteases} >= {
        "pepsin",
        "trypsin",
        "chymotrypsin",
    } and all(p["rules"] for p in proteases)


def test_proteins_and_their_qc_issues_are_saved_one_per_line_and_read_back_whole(tmp_path):
    protein = Protein(protein_id="PRT-0001", sequence="AAKGG", sequence_checksum="x", ingested_at="2026-12-08T00:00:00+00:00", food_source="Whey", precursor_start=1, precursor_end=5,
                      allergen_flag=False, price_per_g={"value": 2, "currency": "EUR"})
    run_store.write_proteins(str(tmp_path), [protein, protein.model_copy(update={"protein_id": "PRT-0002", "cluster": "family:Whey: X", "cluster_source": "family"})])
    assert len((tmp_path / "proteins.jsonl").read_text().splitlines()) == 2
    first, second = run_store.read_proteins(str(tmp_path))
    assert first == protein and first.allergen_flag is False and first.protein_family is None  # null is not false
    assert (second.protein_id, second.cluster, second.cluster_source) == ("PRT-0002", "family:Whey: X", "family")
    issue = ProteinQCIssue(record=3, severity="error", code="NONSTANDARD_RESIDUES", message="m", header="MY3")
    run_store.write_protein_qc_issues(str(tmp_path), [issue])
    assert run_store.read_protein_qc_issues(str(tmp_path)) == [issue]
    assert run_store.read_proteins(str(tmp_path / "none")) == [] and run_store.read_protein_qc_issues(str(tmp_path / "none")) == []


def test_a_reviewer_is_a_name():
    assert Reviewer(name="Hazara").name == "Hazara"
