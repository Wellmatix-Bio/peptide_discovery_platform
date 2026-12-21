"""The hydrolysate pipeline through the food worker: proteins x conditions, the cheap filters, the simulation, the endpoints (fake models) and the ranking."""

from __future__ import annotations

import gzip
import json
import random

import pytest

from backend.worker_food import worker
from food.b_digestion.hydrolysate.condition import HydrolysisCondition
from food.c_discovery.hydrolysate import endpoints, settings
from food.c_discovery.hydrolysate.ranking import OBJECTIVES
from food.shared.hydrolysate_store import read_composition, read_results, top_fragments
from food.pipeline.run_config import FoodRunConfig

INTESTINAL = HydrolysisCondition(pathway="intestinal", stages=[dict(ph=7.5, temperature_c=37, time_min=120)], enzyme_ratio_pct=1, protein_concentration_g_per_l=50)
GASTRIC = HydrolysisCondition(
    pathway="gastric_to_intestinal", stages=[dict(ph=2, temperature_c=37, time_min=60), dict(ph=7.5, temperature_c=37, time_min=120)], enzyme_ratio_pct=1, protein_concentration_g_per_l=50
)


def protein_fasta(n: int) -> str:
    rng = random.Random(7)
    residues = "AAGGSSTTVVLLIIPPEEDDNNQQFFYYHHMMCWKKKRRR"
    return "".join(f">P{i} protein {i}\n{''.join(rng.choice(residues) for _ in range(rng.randint(60, 120)))}\n" for i in range(n))


class FakeAdapter:
    """A model that is not loaded: a deterministic output that depends on the peptide's length."""

    def __init__(self, extractor):
        pass

    def predict(self, seqs):
        return {s: {"output": (len(s) % 10) / 10, "score": 0.5, "label": "x", "applicability": "in_domain", "detail": ""} for s in seqs}


@pytest.fixture
def fake_models(monkeypatch):
    for cls in [e.adapter for e in endpoints.ENDPOINTS.values()] + [endpoints.GLP1_ADAPTER]:
        monkeypatch.setattr(endpoints.adapters, cls, FakeAdapter)


def write_config(tmp_path, fasta, **over):
    run_dir = tmp_path / "runs" / "h1"
    run_dir.mkdir(parents=True)
    (run_dir / "proteins.fasta").write_text(fasta)
    config = FoodRunConfig(run_id="h1", artifacts_dir=str(tmp_path), model_store="model_store", stages={}, fasta_path=str(run_dir / "proteins.fasta"), food_source="Whey", **over)
    path = run_dir / "config.json"
    path.write_text(config.model_dump_json())
    return run_dir, str(path)


def rows(path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_the_funnel_runs_every_stage_and_saves_the_ranked_hydrolysates(tmp_path, monkeypatch, fake_models):
    monkeypatch.setattr(settings, "POOL_SIZE", 6)
    monkeypatch.setattr(settings, "FINAL_SIZE", 3)
    run_dir, config_path = write_config(tmp_path, protein_fasta(5), workspace="hydrolysate", conditions=[INTESTINAL, GASTRIC])
    result = worker.run_job(config_path)

    assert json.loads((run_dir / "results.json").read_text())["status"] == "success"
    run = json.loads((run_dir / "run.json").read_text())
    assert run["workspace"] == "hydrolysate" and run["status"] == "success" and run["n_final"] == len(result) == 3

    final = read_results(str(run_dir))
    assert [r["ranking"]["rank"] for r in final] == [1, 2, 3]
    assert {r["condition"]["pathway"] for r in final} <= {"intestinal", "gastric_to_intestinal"}
    ids = {"intestinal": INTESTINAL.id, "gastric_to_intestinal": GASTRIC.id}
    assert all(r["id"] == f"{r['protein']['protein_id']}@{ids[r['condition']['pathway']]}" for r in final)
    assert set(final[0]["endpoints"]["summaries"]) == set(endpoints.ENDPOINTS) and "glp1_activity" in final[0]["endpoints"]
    assert set(final[0]["ranking"]["objectives"]) == set(OBJECTIVES)

    stored = rows(run_dir / "hydrolysates.jsonl")  # each fact once: no sequence, condition or objectives repeated in a result row
    assert set(stored[0]) == {"id", "cheap_filters", "endpoints", "ranking"} and "objectives" not in stored[0]["ranking"]
    assert not any((run_dir / n).exists() for n in ("candidates", "conditions.json", "candidates_final.json"))

    compositions = [json.loads(line) for line in gzip.decompress((run_dir / "hydrolysate_compositions.jsonl.gz").read_bytes()).decode().splitlines()]
    assert [c["id"] for c in compositions] == [r["id"] for r in final]
    assert all(c["copies"] and len(c["stage_dh"]) >= 1 for c in compositions)
    assert read_composition(str(run_dir), final[0]["id"])["copies"] == compositions[0]["copies"] and read_composition(str(run_dir), "nope@C-0") is None
    assert top_fragments(compositions[0], 3)[0]["mass_fraction"] >= top_fragments(compositions[0], 3)[1]["mass_fraction"]
    assert not (run_dir / "provenance_check.json").exists() and not (run_dir / "ranking_report.json").exists()  # those belong to the purified peptides


def test_the_same_protein_under_two_conditions_is_two_candidates_not_near_duplicates(tmp_path, monkeypatch, fake_models):
    monkeypatch.setattr(settings, "POOL_SIZE", 10)
    monkeypatch.setattr(settings, "FINAL_SIZE", 10)
    run_dir, config_path = write_config(tmp_path, protein_fasta(1), workspace="hydrolysate", conditions=[INTESTINAL, GASTRIC])
    worker.run_job(config_path)
    final = read_results(str(run_dir))
    assert sorted(r["condition"]["pathway"] for r in final) == ["gastric_to_intestinal", "intestinal"] and len({r["protein"]["protein_id"] for r in final}) == 1


def test_a_candidate_dropped_by_a_filter_says_which(tmp_path, monkeypatch, fake_models):
    run_dir, config_path = write_config(tmp_path, ">BIG\n" + "A" * 80 + "\n" + protein_fasta(3), workspace="hydrolysate", conditions=[INTESTINAL])  # 80 alanines: no site, one large fragment
    worker.run_job(config_path)
    audit = [json.loads(line) for line in (run_dir / "audit_log.jsonl").read_text().splitlines()]
    reasons = next(a for a in audit if a.get("stage") == "hydrolysate_cheap_filters" and "rejection_reasons" in a)["rejection_reasons"]
    assert reasons.get("large_fragment_rule") == 1


def test_the_config_of_a_run_needs_conditions_exactly_when_it_is_a_hydrolysate_run(tmp_path):
    common = dict(run_id="x", artifacts_dir=str(tmp_path), model_store="m", stages={}, fasta_path="f")
    with pytest.raises(ValueError, match="needs hydrolysis conditions"):
        FoodRunConfig(workspace="hydrolysate", **common)
    with pytest.raises(ValueError, match="takes none"):
        FoodRunConfig(workspace="purified_peptide", conditions=[INTESTINAL], **common)
    with pytest.raises(ValueError, match="twice"):
        FoodRunConfig(workspace="hydrolysate", conditions=[INTESTINAL, INTESTINAL], **common)
    assert FoodRunConfig(**common).conditions == []


def test_the_api_reads_a_finished_hydrolysate_run_and_the_purified_results_route_refuses_it(tmp_path, monkeypatch, fake_models):
    from fastapi.testclient import TestClient

    from backend.api_e2e import api

    monkeypatch.setattr(settings, "POOL_SIZE", 6)
    monkeypatch.setattr(settings, "FINAL_SIZE", 3)
    run_dir, config_path = write_config(tmp_path, protein_fasta(5), workspace="hydrolysate", conditions=[INTESTINAL, GASTRIC])
    worker.run_job(config_path)
    monkeypatch.setattr(api, "_food_run_dir", lambda job_id: (job_id, str(run_dir)))
    monkeypatch.setattr(api, "_run_id_from_job_id", lambda name: "h1")
    client = TestClient(api.app)

    body = client.get("/api/v1/jobs/food/h1/hydrolysates").json()
    assert body["status"] == "success" and body["n_final"] == 3 and [h["rank"] for h in body["hydrolysates"]] == [1, 2, 3]
    first = body["hydrolysates"][0]
    assert first["id"] == f"{first['protein']['protein_id']}@{first['condition_id']}" and "sequence" not in first["protein"]

    composition = client.get(f"/api/v1/jobs/food/h1/hydrolysates/{first['id']}/composition?limit=5").json()
    assert composition["degree_of_hydrolysis"] == composition["stage_dh"][-1] and len(composition["fragments"]) == 5 and composition["n_bonds"] > 0
    assert client.get("/api/v1/jobs/food/h1/hydrolysates/nope@C-0/composition").status_code == 404
    assert client.get("/api/v1/jobs/food/h1/results").status_code == 409


def test_the_dossier_pdf_has_one_page_per_hydrolysate_best_first_and_never_more_than_the_top_n(tmp_path, monkeypatch, fake_models):
    import io

    from fastapi.testclient import TestClient
    from pypdf import PdfReader

    from backend.api_e2e import api
    from food.shared import hydrolysate_dossier

    monkeypatch.setattr(settings, "POOL_SIZE", 6)
    monkeypatch.setattr(settings, "FINAL_SIZE", 3)
    run_dir, config_path = write_config(tmp_path, protein_fasta(5), workspace="hydrolysate", conditions=[INTESTINAL, GASTRIC])
    worker.run_job(config_path)
    monkeypatch.setattr(api, "_food_run_dir", lambda job_id: (job_id, str(run_dir)))
    monkeypatch.setattr(api, "_run_id_from_job_id", lambda name: "h1")
    client = TestClient(api.app)

    response = client.get("/api/v1/jobs/food/h1/hydrolysate-dossiers.pdf")
    assert response.status_code == 200 and response.headers["content-type"] == "application/pdf" and "hydrolysate_dossiers_h1.pdf" in response.headers["content-disposition"]
    pages = [page.extract_text() for page in PdfReader(io.BytesIO(response.content)).pages]
    final = read_results(str(run_dir))
    assert len(pages) == 3
    for page, h in zip(pages, final):  # best first, each page its own hydrolysate, saying that it is a prediction
        assert h["id"] in page and f"Rank {h['ranking']['rank']} of 3" in page and "Nothing on this page was measured" in page and "Predicted endpoints" in page and "GLP-1" in page
    monkeypatch.setattr(hydrolysate_dossier, "TOP_N", 2)
    assert len(PdfReader(io.BytesIO(client.get("/api/v1/jobs/food/h1/hydrolysate-dossiers.pdf").content)).pages) == 2


def test_a_local_food_run_reports_each_stage_with_its_step(tmp_path, monkeypatch, fake_models):
    import runner as runner_module

    monkeypatch.setattr(settings, "POOL_SIZE", 6)
    monkeypatch.setattr(settings, "FINAL_SIZE", 3)
    monkeypatch.setattr(runner_module, "DEV_MODE", True)  # a local run: only a pipeline that asks writes progress
    seen = []
    original = runner_module.PipelineRunner._update_progress

    def spy(self, stage, progress, step=None, steps=None):
        seen.append((stage, progress, step, steps))
        original(self, stage, progress, step, steps)

    monkeypatch.setattr(runner_module.PipelineRunner, "_update_progress", spy)
    run_dir, config_path = write_config(tmp_path, protein_fasta(5), workspace="hydrolysate", conditions=[INTESTINAL, GASTRIC])
    worker.run_job(config_path)
    assert seen == [
        ("hydrolysate_recipes", 0.0, 1, 5), ("hydrolysate_cheap_filters", 0.2, 2, 5), ("hydrolysate_simulation", 0.4, 3, 5), ("hydrolysate_endpoints", 0.6, 4, 5), ("hydrolysate_ranking", 0.8, 5, 5),
    ]
    assert json.loads((run_dir / "results.json").read_text())["stage"] == "finished"
