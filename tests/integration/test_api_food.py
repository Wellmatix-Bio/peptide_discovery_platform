"""POST /api/v1/jobs/food/create: DEV_MODE starts the food worker as a local process on the submitted FASTA."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.api_e2e import api
from food.pipeline.run_config import FoodRunConfig
from food.shared.entities import Protein, ProteinQCIssue
from food.shared.run_store import read_protein_qc_issues, read_ranked_peptides, write_protein_qc_issues, write_proteins, write_ranked_peptides

URL = "/api/v1/jobs/food/create"


def ranked_lines(run_dir) -> list[str]:
    """The run's ranked peptides as JSON lines, each with its parent origins put back."""
    return [json.dumps(c) for c in read_ranked_peptides(str(run_dir))]


def save_ranked(run_dir, rows: list[dict]) -> None:
    write_ranked_peptides(str(run_dir), rows)
FASTA = ">P1 whey beta-lactoglobulin\nVAGTWYSLAMAASDISLLDAQSAPLR\n>P2 casein\nFFVAPFPEVFGK\n>BAD1 bad\nAXB\n"


def make_protein(protein_id: str, sequence: str, **kw) -> Protein:
    return Protein(
        **{
            "protein_id": protein_id,
            "sequence": sequence,
            "sequence_checksum": "x",
            "ingested_at": "2026-12-08T00:00:00+00:00",
            "food_source": "Whey",
            "precursor_start": 1,
            "precursor_end": len(sequence),
            **kw,
        }
    )


@pytest.fixture
def local(monkeypatch, tmp_path):
    monkeypatch.setenv("VERTEX_ARTIFACTS_DIR", str(tmp_path))
    monkeypatch.setattr(api, "DEV_MODE", True)
    monkeypatch.setattr(
        api, "job_client", lambda: pytest.fail("local mode must never touch Vertex")
    )
    started = []

    class FakeProcess:
        code = None

        def poll(self):
            return self.code

    monkeypatch.setattr(
        api.subprocess,
        "Popen",
        lambda command, **kwargs: started.append((command, kwargs)) or FakeProcess(),
    )
    monkeypatch.setattr(api, "_local_processes", {})
    client = TestClient(api.app)
    client.started = started
    return client, tmp_path


def create(client, **over):
    body = {
        "request_id": "r1",
        "fasta": FASTA,
        "food_source": "Whey",
        "allergen_source": True,
        **over,
    }
    return client.post(URL, json=body)


def test_create_starts_the_food_worker_on_the_submitted_proteins(local):
    client, tmp_path = local
    response = create(client)
    assert response.status_code == 202, response.text
    body = response.json()
    run_id = body["job_id"].rsplit("/", 1)[-1]
    assert (
        body["job_id"].startswith("projects/local/locations/local/customJobs/")
        and body["accepted"] == 2
    )
    assert [(r["id"], r["code"]) for r in body["rejected"]] == [
        ("record 3", "NONSTANDARD_RESIDUES")
    ]  # reported, not dropped silently
    command, kwargs = client.started[0]
    assert command[1:] == [
        "-m",
        "backend.worker_food.worker",
        "--config",
        str(tmp_path / "runs" / run_id / "config.json"),
    ]
    assert kwargs["env"]["DEV_MODE"] == "true"


def test_the_config_the_api_writes_is_the_one_the_worker_reads(local):
    client, tmp_path = local
    run_id = create(client, allergen_source=None).json()["job_id"].rsplit("/", 1)[-1]
    run_dir = tmp_path / "runs" / run_id
    config = FoodRunConfig.model_validate_json((run_dir / "config.json").read_text())
    assert (config.run_id, config.food_source, config.allergen_source) == (
        run_id,
        "Whey",
        None,
    )  # not established stays None
    assert (
        run_dir / "proteins.fasta"
    ).read_text() == FASTA and config.fasta_path.endswith("proteins.fasta")


def test_the_worker_applies_the_run_food_source_and_allergen_status(local):
    from backend.worker_food.worker import load_run_proteins

    client, tmp_path = local
    run_id = create(client).json()["job_id"].rsplit("/", 1)[-1]
    config = FoodRunConfig.model_validate_json(
        (tmp_path / "runs" / run_id / "config.json").read_text()
    )
    proteins = load_run_proteins(config)
    assert [p.substrate_id for p in proteins] == ["PRT-0001", "PRT-0002"]
    assert {p.food_source for p in proteins} == {"Whey"} and {
        p.allergen_source for p in proteins
    } == {True}
    issues = read_protein_qc_issues(str(tmp_path / "runs" / run_id))
    assert [i.code for i in issues] == ["NONSTANDARD_RESIDUES"]


def test_a_fasta_with_no_usable_record_is_a_422_and_starts_nothing(local):
    client, _ = local
    response = create(client, fasta=">BAD1 bad\nAXB\n")
    assert (
        response.status_code == 422
        and response.json()["detail"]["rejected"][0]["code"] == "NONSTANDARD_RESIDUES"
    )
    assert (
        create(client, fasta="MKWVT\n").status_code == 422
    )  # not FASTA: no '>' header
    assert client.started == []


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"request_id": "r", "fasta": ">a\nAAAA\n"},
        {"request_id": "r", "fasta": ">a\nAAAA\n", "food_source": "x", "extra": 1},
    ],
)
def test_a_malformed_body_is_a_422(local, body):
    client, _ = local
    assert client.post(URL, json=body).status_code == 422


def test_status_follows_the_process_then_the_worker(local):
    client, tmp_path = local
    body = create(client).json()
    run_id = body["job_id"].rsplit("/", 1)[-1]
    status = client.get(f"/api/v1/jobs/food/{body['job_id']}/status").json()
    assert (status["vertex_state"], status["run_state"]) == (
        "JOB_STATE_RUNNING",
        "submitted",
    )
    (tmp_path / "runs" / run_id / "results.json").write_text(
        json.dumps({"status": "running", "stage": "s05_food_screening"})
    )
    status = client.get(f"/api/v1/jobs/food/{body['job_id']}/status").json()
    assert (status["run_state"], status["stage"]) == ("running", "s05_food_screening")


def test_the_stage_is_finished_once_the_worker_reports_success_whether_or_not_it_wrote_a_stage(
    local,
):
    client, tmp_path = local
    body = create(client).json()
    results = tmp_path / "runs" / body["job_id"].rsplit("/", 1)[-1] / "results.json"
    for written in (
        {"status": "success", "stage": None},
        {"status": "success"},
        {"status": "success", "stage": "finished"},
    ):  # a worker of any age
        results.write_text(json.dumps(written))
        status = client.get(f"/api/v1/jobs/food/{body['job_id']}/status").json()
        assert (status["status"], status["stage"], status["run_state"]) == (
            "success",
            "finished",
            "succeeded",
        )
    results.write_text(json.dumps({"status": "failed", "stage": None, "error": "x"}))
    assert (
        client.get(f"/api/v1/jobs/food/{body['job_id']}/status").json()["stage"]
        == "pending"
    )  # only a success is finished


def test_the_food_worker_writes_stage_finished_on_success():
    from pathlib import Path

    from backend.worker_food import worker

    assert '"stage": "finished"' in Path(worker.__file__).read_text(encoding="utf-8")


# --- the worker's run loop, with the runner faked ------------------------------------------------------------


def write_config(tmp_path, fasta):
    run_dir = tmp_path / "runs" / "w1"
    run_dir.mkdir(parents=True)
    (run_dir / "proteins.fasta").write_text(fasta)
    config = FoodRunConfig(
        run_id="w1",
        artifacts_dir=str(tmp_path),
        model_store="model_store",
        stages={},
        fasta_path=str(run_dir / "proteins.fasta"),
        food_source="Whey",
    )
    path = run_dir / "config.json"
    path.write_text(config.model_dump_json())
    return run_dir, str(path)


def test_the_worker_runs_the_stages_on_the_submitted_proteins_and_reports_success(
    tmp_path, monkeypatch
):
    from dataclasses import dataclass

    from backend.worker_food import worker
    from food.pipeline import runner as food_runner

    @dataclass(frozen=True)
    class Ctx:
        proteins: list | None = None

    runners = []

    class FakeRunner:
        def __init__(self, config, status_path=None):
            self.ctx = Ctx()
            self.candidate_stages = []
            runners.append(self)

        def run(self):
            return []

    monkeypatch.setattr(food_runner, "FoodPipelineRunner", FakeRunner)
    run_dir, config_path = write_config(tmp_path, FASTA)
    worker.run_job(config_path)
    assert json.loads((run_dir / "results.json").read_text())["status"] == "success"
    assert [p.substrate_id for p in runners[0].ctx.proteins] == ["PRT-0001", "PRT-0002"]
    assert [i.code for i in read_protein_qc_issues(str(run_dir))] == [
        "NONSTANDARD_RESIDUES"
    ]


def test_the_worker_fails_the_run_when_no_protein_is_usable(tmp_path):
    from backend.worker_food import worker

    run_dir, config_path = write_config(tmp_path, ">BAD1 bad\nAXB\n")
    with pytest.raises(ValueError, match="no usable protein"):
        worker.run_job(config_path)
    assert json.loads((run_dir / "results.json").read_text())["status"] == "failed"


# --- results ------------------------------------------------------------------------------------------------

FIXTURE_RUN = (
    Path(__file__).resolve().parents[1] / "fixtures" / "food" / "run"
)  # four real ranked peptides from a real-weights run: two designed and shortlisted, one digested and not shortlisted, one digested with an exact evidence match


@pytest.fixture
def finished(local):
    client, tmp_path = local
    body = create(client).json()
    run_dir = tmp_path / "runs" / body["job_id"].rsplit("/", 1)[-1]
    save_ranked(
        run_dir,
        [json.loads(line) for line in (FIXTURE_RUN / "s07_food_ranking_decision.jsonl").read_text(encoding="utf-8").splitlines()],
    )
    (run_dir / "results.json").write_text(
        json.dumps({"status": "success", "n_final": 4})
    )
    return client, run_dir, body["job_id"]


def results(client, job_id):
    return client.get(f"/api/v1/jobs/food/{job_id}/results")


def test_results_list_the_ranked_peptides_with_their_traceability_and_limits(finished):
    client, _, job_id = finished
    body = results(client, job_id).json()
    assert (
        body["status"] == "success"
        and body["pipeline"] == "food"
        and body["n_final"] == 4
    )
    assert [p["rank"] for p in body["peptides"]] == sorted(
        p["rank"] for p in body["peptides"]
    )
    first = body["peptides"][0]
    assert (
        first["parents"]
        and first["parents"][0]["protein_id"]
        and first["parent_clusters"]
    )
    assert (
        first["rationale"]
        and first["limitations"]
        and first["glp1_classifier_status"] == "Not validated"
    )
    assert (
        {"safety", "developability", "uncut_bond_fraction"} <= set(first["scores"])
        and "gut_survival" not in first["scores"]
        and "overall" in first["applicability"]
    )
    assert (
        set(first["models"]) >= {"allergenicity", "bitterness"}
        and first["cleavage"]["rules"]["pepsin"] == "pepsin_ph1.3"
    )
    assert (
        set(first["cleavage"]["cleavage_positions"])
        == {"pepsin", "trypsin", "chymotrypsin"}
        and "does not measure survival" in first["cleavage"]["statement"]
    )
    assert (
        first["evidence"]["evidence_type"] == "SEQUENCE_SIMILARITY"
        and first["evidence"]["evidence_applies_to"] == "CANDIDATE"
        and first["evidence"]["glp1_gate_passed"] is False
    )
    assert (
        first["evidence"]["template_evidence_applies_to"] == "TEMPLATE"
        and "glp1_gate" not in first["evidence"]
        and first["review"] is None
    )
    assert (
        first["digestion_product_type"] is None
        and body["peptides"][-1]["digestion_product_type"] == "FINAL_PRODUCT"
        and body["peptides"][-1]["evidence"]["glp1_gate_passed"] is True
    )


def test_the_shortlist_is_the_shortlisted_peptides_in_shortlist_order(finished):
    client, _, job_id = finished
    body = results(client, job_id).json()
    assert [p["shortlist_position"] for p in body["shortlist"]] == [1, 2, 3]
    assert all(
        p["shortlist_position"] is None
        for p in body["peptides"]
        if p not in body["shortlist"]
    )
    assert (
        body["review_gate"]["status"] == "AWAITING_REVIEW"
        and len(body["review_gate"]["pending"]) == 3
        and body["review_gate"]["approved"] == []
    )


def test_gate_controls_qc_and_cluster_sources_come_from_the_run_folder(finished):
    client, run_dir, job_id = finished
    (run_dir / "ranking_report.json").write_text(
        json.dumps(
            {
                "gate": {"selected": 3, "shortfall": 0},
                "facts": {"n_clusters": 2},
                "controls": [{"role": "positive_control", "sequence": "APDSGNFR"}],
            }
        )
    )
    write_proteins(
        str(run_dir),
        [
            make_protein("PRT-0001", "VAGTWYSLAMAASDISLLDAQSAPLR", cluster="protein:P1", cluster_source="protein_id"),
            make_protein("PRT-0002", "FFVAPFPEVFGK", cluster="protein:P2", cluster_source="protein_id"),
        ],
    )
    write_protein_qc_issues(
        str(run_dir),
        [ProteinQCIssue(record=3, severity="error", code="NONSTANDARD_RESIDUES", message="x", header="BAD1 bad")],
    )
    body = results(client, job_id).json()
    assert (
        body["gate"]["shortfall"] == 0
        and body["controls"][0]["role"] == "positive_control"
        and body["facts"] == {"n_clusters": 2}
    )
    assert body["clusters"] == {"proteins_per_source": {"protein_id": 2}}
    assert body["protein_qc"] == [
        {"record": 3, "protein_id": None, "severity": "error", "code": "NONSTANDARD_RESIDUES", "message": "x", "header": "BAD1 bad"}
    ]
    assert "library" not in body


def test_a_missing_number_in_a_run_file_becomes_null_not_invalid_json(finished):
    client, run_dir, job_id = finished
    rows = read_ranked_peptides(str(run_dir))
    rows[0]["predictions"]["ranking"]["evidence_similarity"] = float("nan")
    save_ranked(run_dir, rows)
    response = results(client, job_id)
    assert response.status_code == 200 and "NaN" not in response.text


def test_an_unfinished_run_has_an_empty_envelope_and_an_unknown_run_is_a_404(local):
    client, tmp_path = local
    body = create(client).json()
    assert (
        results(client, body["job_id"]).status_code == 404
    )  # the worker has written nothing yet
    run_dir = tmp_path / "runs" / body["job_id"].rsplit("/", 1)[-1]
    (run_dir / "results.json").write_text(
        json.dumps({"status": "running", "stage": "s05_food_screening"})
    )
    assert results(client, body["job_id"]).json()["peptides"] == []
    assert (
        results(client, "projects/local/locations/local/customJobs/1").status_code
        == 404
    )


def test_success_without_the_ranked_file_is_a_404(finished):
    client, run_dir, job_id = finished
    (run_dir / "peptides.jsonl").unlink()
    assert results(client, job_id).status_code == 404


def test_the_worker_saves_the_gate_facts_and_controls_the_route_returns(tmp_path):
    from backend.worker_food import worker

    class Stage:
        name = "s07_food_ranking_decision"
        gate, facts, controls = (
            {"shortfall": 0},
            {"n_clusters": 5},
            [{"role": "negative_control", "sequence": "GGGG"}],
        )

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    worker.write_ranking_report(
        type(
            "R",
            (),
            {"candidate_stages": [type("Other", (), {"name": "s06"})(), Stage()]},
        )(),
        str(run_dir),
    )
    saved = json.loads((run_dir / "ranking_report.json").read_text())
    assert {
        k: saved[k] for k in ("gate", "facts", "controls", "digestion_warnings")
    } == {
        "gate": {"shortfall": 0},
        "facts": {"n_clusters": 5},
        "controls": [{"role": "negative_control", "sequence": "GGGG"}],
        "digestion_warnings": [],
    }
    assert (
        saved["rules"]["max_per_cluster"] == 2
        and saved["rules"]["max_per_parent_family"] == 3
        and saved["rules"]["final_count"] == 25
        and "tie_break" in saved["rules"]
    )  # the settings the ranking ran under


# --- dossier and experiment sheet ----------------------------------------------------------------------------


def test_the_dossier_route_returns_json_html_and_a_404_for_a_peptide_that_was_not_ranked(
    finished,
):
    client, run_dir, job_id = finished
    (run_dir / "ranking_report.json").write_text(
        json.dumps(
            {
                "controls": [
                    {
                        "role": "positive_control",
                        "sequence": "APDSGNFR",
                        "study": "PMID40509480",
                        "assay": "STC-1",
                        "n_observations": "7",
                    }
                ]
            }
        )
    )
    ids = [
        json.loads(line)["id"]
        for line in ranked_lines(run_dir)
    ]
    base = f"/api/v1/jobs/food/{job_id}/dossiers"
    body = client.get(f"{base}/{ids[0]}").json()
    assert (
        body["peptide_id"] == ids[0]
        and body["rank"] == 1
        and body["controls"][0]["sequence"] == "APDSGNFR"
    )
    assert (
        body["evidence"]["candidate"]["applies_to"] == "CANDIDATE"
        and body["evidence"]["template"]["applies_to"] == "TEMPLATE"
        and body["safety_screening"]["ige_binding"]["status"] == "RUN"
    )
    assert (
        body["gut_stability"]["predicted_cleavage_positions"]
        and body["comparison_materials"]["parent_proteins"]
        and body["digestion"]["observation_status"] == "PREDICTED"
    )
    assert body["review"]["decision"] is None and all(
        v is None for v in body["assay_plan"]["set_by_biology_lead"].values()
    )
    page = client.get(f"{base}/{ids[0]}?format=html")
    assert (
        page.status_code == 200
        and page.headers["content-type"].startswith("text/html")
        and body["sequence"] in page.text
    )
    assert client.get(f"{base}/PEP-NOT-RANKED").status_code == 404
    assert client.get(f"{base}/{ids[0]}?format=docx").status_code == 422


def test_the_experiment_sheet_is_a_csv_of_the_shortlist_and_the_controls(finished):
    import csv
    import io

    client, run_dir, job_id = finished
    (run_dir / "ranking_report.json").write_text(
        json.dumps(
            {
                "controls": [
                    {
                        "role": "negative_control",
                        "sequence": "DLVDK",
                        "study": "PMID33396793",
                        "assay": "STC-1",
                        "n_observations": "2",
                        "note": "proposed by rule",
                    }
                ]
            }
        )
    )
    response = client.get(f"/api/v1/jobs/food/{job_id}/experiment-sheet")
    assert (
        response.status_code == 200
        and response.headers["content-type"].startswith("text/csv")
        and "attachment" in response.headers["content-disposition"]
    )
    rows = list(csv.DictReader(io.StringIO(response.text)))
    assert [r["row_type"] for r in rows] == ["candidate"] * 3 + [
        "negative_control"
    ] and [r["shortlist_position"] for r in rows[:3]] == ["1", "2", "3"]
    assert [r["evidence_type"] for r in rows[:3]] == [
        "SEQUENCE_SIMILARITY",
        "SEQUENCE_SIMILARITY",
        "EXACT_SEQUENCE",
    ] and rows[0]["predicted_ige_binding"]
    assert (
        rows[0]["concentration_range"] == ""
        and rows[0]["decision"] == ""
        and rows[3]["sequence"] == "DLVDK"
    )


def test_no_dossier_or_sheet_before_the_run_has_succeeded(local):
    client, tmp_path = local
    body = create(client).json()
    run_dir = tmp_path / "runs" / body["job_id"].rsplit("/", 1)[-1]
    (run_dir / "results.json").write_text(json.dumps({"status": "running"}))
    assert (
        client.get(f"/api/v1/jobs/food/{body['job_id']}/experiment-sheet").status_code
        == 404
    )
    assert (
        client.get(f"/api/v1/jobs/food/{body['job_id']}/dossiers/PEP-X").status_code
        == 404
    )


# --- provenance check ---------------------------------------------------------------------------------------


def test_the_worker_fails_the_run_when_a_peptide_is_not_where_it_says(
    tmp_path, monkeypatch
):
    from backend.worker_food import worker
    from food.pipeline import runner as food_runner
    from food.shared.candidate import FoodPeptideCandidate, ParentOrigin

    liar = FoodPeptideCandidate(
        id="PEP-000000000000",
        sequence="AAAAAA",
        origin_type="DIGESTION_DERIVED",
        parents=[
            ParentOrigin(
                protein_id="PRT-0001",
                start_in_product=1,
                end_in_product=6,
                start_in_precursor=1,
                end_in_precursor=6,
            )
        ],
        predictions={
            "screening": {},
            "models": {},
            "cleavage": {},
            "ranking": {"rank": 1},
        },
    )

    class FakeRunner:
        def __init__(self, config, status_path=None):
            from dataclasses import dataclass

            @dataclass(frozen=True)
            class Ctx:
                proteins: list | None = None

            self.ctx, self.candidate_stages = Ctx(), []

        def run(self):
            return [liar]

    monkeypatch.setattr(food_runner, "FoodPipelineRunner", FakeRunner)
    run_dir, config_path = write_config(tmp_path, FASTA)
    with pytest.raises(RuntimeError, match="provenance check failed"):
        worker.run_job(config_path)
    assert json.loads((run_dir / "results.json").read_text())["status"] == "failed"
    saved = json.loads((run_dir / "provenance_check.json").read_text())
    assert saved["checked"] == 1 and {i["check"] for i in saved["issues"]} >= {
        "id_matches_sequence",
        "sequence_at_parent_position",
    }


def test_the_results_report_the_provenance_check(finished):
    client, run_dir, job_id = finished
    (run_dir / "provenance_check.json").write_text(
        json.dumps({"checked": 3, "issues": []})
    )
    assert results(client, job_id).json()["provenance"] == {"checked": 3, "issues": []}


# --- PDF dossiers --------------------------------------------------------------------------------------------


def _pdf_pages(content: bytes) -> list[str]:
    import io

    from pypdf import PdfReader

    return [page.extract_text() for page in PdfReader(io.BytesIO(content)).pages]


def test_one_peptide_dossier_is_a_pdf_with_its_overview_shared_page_and_one_peptide_page(
    finished,
):
    client, run_dir, job_id = finished
    ids = [
        json.loads(line)["id"]
        for line in ranked_lines(run_dir)
    ]
    response = client.get(f"/api/v1/jobs/food/{job_id}/dossiers/{ids[0]}?format=pdf")
    assert (
        response.status_code == 200
        and response.headers["content-type"] == "application/pdf"
        and "attachment" in response.headers["content-disposition"]
    )
    overview, shared, how_made, page = _pdf_pages(response.content)
    assert (
        "How the list was made" in how_made
        and ids[0] in page
        and "AETYNPR" in page
        and "Decision (approve / hold / reject)" in page
        and "Not established" in shared
        and "set by the biology lead" in shared
    )
    assert "Shortlist for biological review" in overview and "1 peptide." in overview


def test_the_shortlist_pdf_has_one_page_per_shortlisted_peptide_in_shortlist_order(
    finished,
):
    client, _, job_id = finished
    response = client.get(f"/api/v1/jobs/food/{job_id}/shortlist-dossiers.pdf")
    assert (
        response.status_code == 200
        and response.headers["content-type"] == "application/pdf"
    )
    shortlist = results(client, job_id).json()["shortlist"]
    overview, shared, how_made, *pages = _pdf_pages(response.content)
    assert (
        len(pages) == len(shortlist) == 3
        and "3 peptides." in overview
        and "Shared information" in shared
        and "How the list was made" in how_made
    )
    assert (
        all(p["sequence"] in overview for p in shortlist)
        and len(_pdf_pages(response.content)) == 6
    )
    for page, peptide in zip(pages, shortlist):
        assert (
            peptide["id"] in page
            and f"Shortlist position {peptide['shortlist_position']}" in page
        )


def test_no_pdf_before_the_run_has_succeeded_and_none_for_a_run_without_a_shortlist(
    local, finished
):
    client, tmp_path = local
    body = create(client).json()
    run_dir = tmp_path / "runs" / body["job_id"].rsplit("/", 1)[-1]
    (run_dir / "results.json").write_text(json.dumps({"status": "running"}))
    assert (
        client.get(
            f"/api/v1/jobs/food/{body['job_id']}/shortlist-dossiers.pdf"
        ).status_code
        == 404
    )
    _, finished_dir, finished_id = finished
    rows = read_ranked_peptides(str(finished_dir))
    for row in rows:
        row["predictions"]["ranking"]["shortlist_position"] = None
    save_ranked(finished_dir, rows)
    assert (
        client.get(
            f"/api/v1/jobs/food/{finished_id}/shortlist-dossiers.pdf"
        ).status_code
        == 404
    )


# --- the biological approval gate -----------------------------------------------------------------------------


def _ranked_ids(run_dir):
    return {
        json.loads(line)["sequence"]: json.loads(line)["id"]
        for line in ranked_lines(run_dir)
    }


def _rank_table(client, job_id):
    return [
        (p["id"], p["rank"], p["shortlist_position"])
        for p in results(client, job_id).json()["peptides"]
    ]


def test_a_decision_is_saved_in_the_run_review_log_and_read_back_and_the_ranking_does_not_change(
    finished,
):
    import csv
    import io

    client, run_dir, job_id = finished
    ids, base = _ranked_ids(run_dir), f"/api/v1/jobs/food/{job_id}"
    before = _rank_table(client, job_id)
    saved = client.put(
        f"{base}/review/{ids['IPAVFK']}",
        json={
            "decision": "approve",
            "reason": "Exact match to a primary-assay peptide.",
            "reviewer": "Hazara",
        },
    )
    assert saved.status_code == 200
    record = saved.json()["record"]
    assert (
        record["peptide_id"],
        record["sequence"],
        record["decision"],
        record["reviewer"],
    ) == (ids["IPAVFK"], "IPAVFK", "approve", "Hazara") and record[
        "decided_at"
    ].endswith(
        "+00:00"
    )
    assert saved.json()["gate"]["status"] == "IN_REVIEW" and saved.json()["gate"][
        "approved"
    ] == [ids["IPAVFK"]]
    log = (
        (run_dir / "review" / "decisions.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    )
    assert (
        len(log) == 1
        and json.loads(log[0])["reason"] == "Exact match to a primary-assay peptide."
    )

    current = client.get(f"{base}/review").json()
    assert (
        [d["decision"] for d in current["decisions"]] == ["approve"]
        and len(current["history"]) == 1
        and current["gate"]["rule"].startswith("Ranks are computed before the review")
    )
    # the same decision shows everywhere, and the computed rank and shortlist are exactly what they were
    assert _rank_table(client, job_id) == before
    body = results(client, job_id).json()
    assert next(p for p in body["peptides"] if p["id"] == ids["IPAVFK"])["review"][
        "decision"
    ] == "approve" and body["review_gate"]["pending"] == [
        ids["AETYNPR"],
        ids["SQQPPFVQEQQPVL"],
    ]
    dossier = client.get(f"{base}/dossiers/{ids['IPAVFK']}").json()
    assert (
        dossier["review"]["decision"] == "approve"
        and dossier["review"]["reason"] == "Exact match to a primary-assay peptide."
        and dossier["rank"] == 24
    )
    assert dossier["status"].startswith("approved by the biology lead")
    rows = {
        r["sequence"]: r
        for r in csv.DictReader(
            io.StringIO(client.get(f"{base}/experiment-sheet").text)
        )
        if r["row_type"] == "candidate"
    }
    assert (
        rows["IPAVFK"]["decision"],
        rows["IPAVFK"]["reviewer"],
        rows["IPAVFK"]["comments"],
    ) == ("approve", "Hazara", "Exact match to a primary-assay peptide.") and rows[
        "AETYNPR"
    ][
        "decision"
    ] == ""
    overview = _pdf_pages(client.get(f"{base}/shortlist-dossiers.pdf").content)[0]
    assert "Approved" in overview and "Pending" in overview


def test_a_later_decision_replaces_the_current_one_and_the_history_keeps_both(finished):
    client, run_dir, job_id = finished
    ids, base = _ranked_ids(run_dir), f"/api/v1/jobs/food/{job_id}"
    client.put(
        f"{base}/review/{ids['AETYNPR']}",
        json={
            "decision": "hold",
            "reason": "Wait for the IgE follow-up.",
            "reviewer": "Hazara",
        },
    )
    client.put(
        f"{base}/review/{ids['AETYNPR']}",
        json={
            "decision": "reject",
            "reason": "IgE binding confirmed.",
            "reviewer": "Hazara",
        },
    )
    current = client.get(f"{base}/review").json()
    assert [(d["decision"], d["reason"]) for d in current["decisions"]] == [
        ("reject", "IgE binding confirmed.")
    ]
    assert (
        [h["decision"] for h in current["history"]] == ["hold", "reject"]
        and current["gate"]["rejected"] == [ids["AETYNPR"]]
        and current["gate"]["on_hold"] == []
    )


def test_the_gate_is_complete_when_every_shortlisted_peptide_has_a_decision_and_ignores_other_ranked_peptides(
    finished,
):
    client, run_dir, job_id = finished
    ids, base = _ranked_ids(run_dir), f"/api/v1/jobs/food/{job_id}"
    client.put(
        f"{base}/review/{ids['LKPTPEGD']}",
        json={"decision": "approve", "reviewer": "Hazara"},
    )  # ranked but not shortlisted
    assert client.get(f"{base}/review").json()["gate"]["status"] == "AWAITING_REVIEW"
    for sequence in ("AETYNPR", "SQQPPFVQEQQPVL", "IPAVFK"):
        client.put(
            f"{base}/review/{ids[sequence]}",
            json={"decision": "hold", "reason": "", "reviewer": "Hazara"},
        )
    gate = client.get(f"{base}/review").json()["gate"]
    assert (
        gate["status"] == "REVIEW_COMPLETE"
        and gate["pending"] == []
        and len(gate["on_hold"]) == 3
        and gate["approved"] == []
        and gate["shortlisted"] == 3
    )


@pytest.mark.parametrize(
    "body",
    [
        {"decision": "maybe", "reviewer": "H"},
        {"decision": "approve"},
        {"decision": "approve", "reviewer": ""},
        {"reviewer": "H"},
    ],
)
def test_a_malformed_decision_is_a_422_and_saves_nothing(finished, body):
    client, run_dir, job_id = finished
    ids = _ranked_ids(run_dir)
    response = client.put(
        f"/api/v1/jobs/food/{job_id}/review/{ids['IPAVFK']}", json=body
    )
    assert (
        response.status_code == 422
        and not (run_dir / "review" / "decisions.jsonl").exists()
    )


def test_a_decision_on_an_unknown_peptide_or_an_unfinished_run_is_a_404(
    local, finished
):
    client, _, job_id = finished
    assert (
        client.put(
            f"/api/v1/jobs/food/{job_id}/review/PEP-NOT-RANKED",
            json={"decision": "approve", "reviewer": "H"},
        ).status_code
        == 404
    )
    other, tmp_path = local
    body = create(other).json()
    run_dir = tmp_path / "runs" / body["job_id"].rsplit("/", 1)[-1]
    (run_dir / "results.json").write_text(json.dumps({"status": "running"}))
    assert (
        other.put(
            f"/api/v1/jobs/food/{body['job_id']}/review/PEP-X",
            json={"decision": "approve", "reviewer": "H"},
        ).status_code
        == 404
    )
    assert other.get(f"/api/v1/jobs/food/{body['job_id']}/review").status_code == 404


def test_a_run_that_saved_its_protein_facts_once_gives_the_same_results_as_one_that_saved_them_on_each_parent(
    finished,
):
    client, run_dir, job_id = finished
    facts = {}
    inline = read_ranked_peptides(str(run_dir))
    for c in inline:
        for p in c["parents"]:  # a protein always has both ends: free when nothing says otherwise
            p.setdefault("protein_n_terminus", "FREE")
            p.setdefault("protein_c_terminus", "FREE")
    save_ranked(run_dir, inline)
    before = results(client, job_id).json()
    lines = []
    for c in read_ranked_peptides(str(run_dir)):
        for p in c["parents"]:
            facts[p["protein_id"]] = {
                f: p.pop(f)
                for f in (
                    "protein_version",
                    "protein_checksum",
                    "food_source",
                    "allergen_source",
                    "protein_n_terminus",
                    "protein_c_terminus",
                )
                if f in p
            }
        lines.append(c)
    save_ranked(run_dir, lines)
    assert not any("protein_checksum" in p for p in lines[0]["parents"])
    write_proteins(
        str(run_dir),
        [
            make_protein(
                pid,
                "AAKGG",
                food_source=f["food_source"],
                sequence_version=f["protein_version"],
                sequence_checksum=f["protein_checksum"],
                allergen_flag=f["allergen_source"],
                n_terminus=f["protein_n_terminus"],
                c_terminus=f["protein_c_terminus"],
            )
            for pid, f in facts.items()
        ],
    )
    assert results(client, job_id).json()["peptides"] == before["peptides"]


def test_a_run_that_saved_its_entities_once_gives_the_same_results_as_one_that_saved_them_inside_each_candidate(
    finished,
):
    from food.shared import run_store

    client, run_dir, job_id = finished
    before = results(client, job_id).json()
    candidates = []
    for c in read_ranked_peptides(str(run_dir)):
        run_store.save_candidate_entities(
            str(run_dir),
            [type("C", (), {"id": c["id"], "predictions": c["predictions"]})],
        )
        c["predictions"] = run_store.stripped(c["predictions"])
        candidates.append(c)
    save_ranked(run_dir, candidates)
    assert all(
        "models" not in c["predictions"] and "ranking" in c["predictions"]
        for c in candidates
    )  # the model predictions are saved once, as entities; the ranking stays on the peptide
    assert results(client, job_id).json()["peptides"] == before["peptides"]
    dossier = client.get(
        f"/api/v1/jobs/food/{job_id}/dossiers/{before['peptides'][0]['id']}"
    )
    assert dossier.status_code == 200


def test_a_designed_peptides_parents_are_marked_as_its_templates_parents(finished):
    client, _, job_id = finished
    peptides = results(client, job_id).json()["peptides"]
    designed = [p for p in peptides if p["origin_type"] == "SYNTHETIC_DESIGN"]
    assert designed and all(
        p["parents_are_template"] and p["parents"] for p in designed
    )
    assert [p for p in peptides if p["origin_type"] != "SYNTHETIC_DESIGN"] and not any(
        p["parents_are_template"]
        for p in peptides
        if p["origin_type"] != "SYNTHETIC_DESIGN"
    )
    for p in (
        designed[0],
        next(p for p in peptides if p["origin_type"] != "SYNTHETIC_DESIGN"),
    ):
        dossier = client.get(f"/api/v1/jobs/food/{job_id}/dossiers/{p['id']}").json()
        assert (
            dossier["provenance"]["parents_are_template"] == p["parents_are_template"]
        )
        html = client.get(
            f"/api/v1/jobs/food/{job_id}/dossiers/{p['id']}", params={"format": "html"}
        )
        if html.status_code == 200 and "text/html" in html.headers.get(
            "content-type", ""
        ):
            assert ("(template parents)" in html.text) == p["parents_are_template"]


def test_each_peptide_carries_a_summary_of_its_parents(finished):
    client, run_dir, job_id = finished
    plain = results(client, job_id).json()["peptides"]
    assert all(
        p["parent_summary"]["n_origins"] == len(p["parents"])
        and p["parent_summary"]["n_clusters"] == 0
        for p in plain
    )  # no protein of this run has a cluster yet
    assert all(
        p["parent_summary"]["n_proteins_without_cluster"]
        == p["parent_summary"]["n_proteins"]
        for p in plain
    )
    proteins = sorted({x["protein_id"] for p in plain for x in p["parents"]})
    write_proteins(
        str(run_dir),
        [
            make_protein(pid, "AAKGG", cluster=f"family:{i % 2}", cluster_source="family")
            for i, pid in enumerate(proteins)
        ],
    )
    for p in results(client, job_id).json()["peptides"]:
        s = p["parent_summary"]
        assert (
            s["n_proteins"] == len({x["protein_id"] for x in p["parents"]})
            and s["n_proteins_without_cluster"] == 0
        )
        assert (
            sum(c["n_proteins"] for c in s["clusters"]) == s["n_proteins"]
            and s["n_clusters"] == len(s["clusters"]) <= 2
        )
        assert s["pathways"] == sorted({x["pathway"] for x in p["parents"]})


ASSAY = {
    "material": "Purified peptide",
    "endpoint": "Active GLP-1",
    "outcome": "Positive",
    "concentration": 10,
    "unit": "µM",
    "cell_model": "STC-1",
    "replicates": 3,
    "qc": "Pass",
    "is_test_data": False,
}


def test_an_assay_result_is_stored_in_assays_json_under_the_peptides_id_and_listed(
    finished,
):
    client, run_dir, job_id = finished
    ids = [
        json.loads(line)["id"]
        for line in ranked_lines(run_dir)
        if line.strip()
    ]
    ranks = [
        p["rank"]
        for p in client.get(f"/api/v1/jobs/food/{job_id}/results").json()["peptides"]
    ]
    assert (
        client.get(f"/api/v1/jobs/food/{job_id}/assay-results").json()["assay_results"]
        == []
    )  # nothing saved yet
    r = client.post(
        f"/api/v1/jobs/food/{job_id}/candidates/{ids[1]}/assay-results", json=ASSAY
    )
    assert (
        r.status_code == 201
        and r.json()["record"]["peptide_id"] == ids[1]
        and r.json()["record"]["id"].startswith("assay-")
        and r.json()["record"]["is_test_data"] is False
    )
    assert json.loads((run_dir / "assays.json").read_text(encoding="utf-8")) == {
        ids[1]: [r.json()["record"]]
    }
    assert not (
        run_dir / "candidates_final.json"
    ).exists()  # the candidate files are not touched
    client.post(
        f"/api/v1/jobs/food/{job_id}/candidates/{ids[0]}/assay-results",
        json={**ASSAY, "outcome": "Negative"},
    )
    every = client.get(f"/api/v1/jobs/food/{job_id}/assay-results").json()
    assert every["peptide_id"] is None and [
        x["peptide_id"] for x in every["assay_results"]
    ] == [ids[1], ids[0]]
    one = client.get(
        f"/api/v1/jobs/food/{job_id}/assay-results", params={"peptide_id": ids[1]}
    ).json()
    assert one["peptide_id"] == ids[1] and [
        x["outcome"] for x in one["assay_results"]
    ] == ["Positive"]
    assert [
        p["rank"]
        for p in client.get(f"/api/v1/jobs/food/{job_id}/results").json()["peptides"]
    ] == ranks  # a result never touches the ranking


def test_an_assay_result_for_an_unranked_peptide_or_an_unfinished_run_or_a_bad_body_is_refused(
    finished,
):
    client, run_dir, job_id = finished
    pid = json.loads(
        ranked_lines(run_dir)[0]
    )["id"]
    assert (
        client.post(
            f"/api/v1/jobs/food/{job_id}/candidates/PEP-NOPE/assay-results", json=ASSAY
        ).status_code
        == 404
    )
    for bad in (
        {**ASSAY, "unit": "mol"},
        {**ASSAY, "concentration": -1},
        {**ASSAY, "replicates": 0},
        {k: v for k, v in ASSAY.items() if k != "is_test_data"},
        {**ASSAY, "note": "x"},
    ):
        assert (
            client.post(
                f"/api/v1/jobs/food/{job_id}/candidates/{pid}/assay-results", json=bad
            ).status_code
            == 422
        )
    (run_dir / "results.json").write_text(json.dumps({"status": "running"}))
    assert (
        client.post(
            f"/api/v1/jobs/food/{job_id}/candidates/{pid}/assay-results", json=ASSAY
        ).status_code
        == 404
    )
    assert client.get(f"/api/v1/jobs/food/{job_id}/assay-results").status_code == 404
    assert not (run_dir / "assays.json").exists()


def test_the_digestion_route_digests_the_proteins_a_run_used(finished):
    client, run_dir, job_id = finished  # the run's two proteins were saved when it was accepted
    r = client.post(
        "/api/v1/food/digestion/run", json={"job_id": job_id, "proteases": ["trypsin"]}
    )
    assert (
        r.status_code == 200
        and r.json()["n_proteins"] == 2
        and r.json()["n_peptides"] > 0
        and {p for x in r.json()["peptides"] for p in x["parents"]}
        == {"PRT-0001", "PRT-0002"}
    )
    for both in (
        {"job_id": job_id, "fasta": ">a\nAAKGGR\n"},
        {"job_id": job_id, "library_proteins": ["P02754:17-178"]},
        {},
    ):
        assert (
            client.post("/api/v1/food/digestion/run", json=both).status_code == 422
        )  # exactly one input


def test_the_digestion_route_refuses_a_run_whose_proteins_are_not_there(finished):
    client, run_dir, job_id = finished
    (run_dir / "proteins.jsonl").unlink()
    assert (
        client.post("/api/v1/food/digestion/run", json={"job_id": job_id}).status_code
        == 404
    )  # no saved proteins
    assert (
        client.post(
            "/api/v1/food/digestion/run",
            json={"job_id": "projects/local/locations/local/customJobs/999"},
        ).status_code
        == 404
    )


def test_the_runs_proteins_are_listed_and_the_digestion_can_take_one_of_them(finished):
    client, run_dir, job_id = finished
    write_proteins(
        str(run_dir),
        [
            make_protein("PRT-0001", "VAGTWYSLAMAASDISLLDAQSAPLR", accession="P1", protein_family="X", cluster="family:Whey: X", cluster_source="family"),
            make_protein("PRT-0002", "FFVAPFPEVFGK", accession="P2", food_source="Casein", allergen_flag=False, supplier="Acme"),
        ],
    )
    listed = client.get(f"/api/v1/jobs/food/{job_id}/proteins").json()["proteins"]
    assert [(p["protein_id"], p["length"], p["food_source"]) for p in listed] == [
        ("PRT-0001", 26, "Whey"),
        ("PRT-0002", 12, "Casein"),
    ]
    assert (
        listed[0]["cluster"] == "family:Whey: X" and listed[1]["cluster"] is None
    )  # a cluster is shown only where the run has recorded one
    assert (listed[0]["accession"], listed[0]["protein_family"], listed[0]["cluster_source"]) == ("P1", "X", "family")
    assert (listed[1]["allergen_flag"], listed[1]["supplier"], listed[1]["lot_id"], listed[1]["price_per_g"]) == (False, "Acme", None, None)  # null is not false
    assert "sequence" not in listed[0] and listed[0]["sequence_checksum"] == "x" and listed[0]["precursor_end"] == 26
    one = client.post(
        "/api/v1/food/digestion/run",
        json={"job_id": job_id, "protein_ids": ["PRT-0002"], "proteases": ["trypsin"]},
    )
    assert (
        one.status_code == 200
        and one.json()["n_proteins"] == 1
        and {p for x in one.json()["peptides"] for p in x["parents"]} == {"PRT-0002"}
    )
    assert (
        client.post(
            "/api/v1/food/digestion/run", json={"job_id": job_id, "protein_ids": ["P9"]}
        ).status_code
        == 422
    )
    assert (
        client.post(
            "/api/v1/food/digestion/run",
            json={"fasta": ">a\nAAKGGR\n", "protein_ids": ["a"]},
        ).status_code
        == 422
    )
    (run_dir / "proteins.jsonl").unlink()
    assert client.get(f"/api/v1/jobs/food/{job_id}/proteins").status_code == 404


@pytest.fixture
def with_a_protein(finished):
    client, run_dir, job_id = finished
    ranked = [
        json.loads(line)
        for line in ranked_lines(run_dir)
        if line.strip()
    ]
    digested = next(c for c in ranked if c["origin_type"] == "DIGESTION_DERIVED")
    designed = next(c for c in ranked if c["origin_type"] == "SYNTHETIC_DESIGN")
    seq = digested["sequence"]
    write_proteins(
        str(run_dir),
        [
            make_protein(f"PX:1-{len(seq) + 8}", f"AAK{seq}GGRCC"),
            make_protein("PY:1-12", "FFVAPFPEVFGK", food_source="Casein"),
        ],
    )
    return client, job_id, digested, designed


def test_the_ingredient_assessment_gives_the_yield_the_route_and_the_properties_for_a_protein_of_the_run(
    with_a_protein,
):
    client, job_id, digested, _ = with_a_protein
    url = (
        f"/api/v1/jobs/food/{job_id}/candidates/{digested['id']}/ingredient-assessment"
    )
    r = client.post(
        url,
        json={
            "protein_id": f"PX:1-{len(digested['sequence']) + 8}",
            "available_mass_mg": 1000,
        },
    )
    assert r.status_code == 200
    a = r.json()
    assert (
        a["status"] == "ASSUMPTION"
        and a["sequence"] == digested["sequence"]
        and a["max_yield_mg"] == pytest.approx(a["yield_fraction"] * 1000)
        and (0 < a["yield_fraction"] < 1) == (a["release_verdict"] == "intact")
    )  # only an intact release yields
    assert (
        a["length"] == len(digested["sequence"])
        and a["production_route"]["pathway"]
        and a["release_verdict"] == a["production_route"]["verdict"]
        and isinstance(a["internal_cleavage_sites"], list)
    )
    assert {
        "monoisotopic_mass",
        "net_charge_ph7_4",
        "aromatic_fraction",
        "cysteine_count",
        "mz_plus1",
        "mz_plus2",
    } <= set(a)
    optional = client.post(
        url, json={"protein_id": a["protein_id"]}
    ).json()  # no mass, no settings
    assert (
        optional["max_yield_mg"] is None
        and optional["available_mass_mg"] is None
        and optional["yield_fraction"] == pytest.approx(a["yield_fraction"])
    )
    trypsin = client.post(
        url,
        json={
            "protein_id": a["protein_id"],
            "proteases": ["trypsin"],
            "max_missed_cleavages": 0,
        },
    )
    assert (
        trypsin.status_code == 200
        and trypsin.json()["production_route"]["pathway"] == "trypsin_only"
    )


def test_the_ingredient_assessment_gives_mass_balance_cost_and_the_three_ingredient_types_with_unknowns_left_null(
    with_a_protein,
):
    client, job_id, digested, _ = with_a_protein
    url = (
        f"/api/v1/jobs/food/{job_id}/candidates/{digested['id']}/ingredient-assessment"
    )
    pid = f"PX:1-{len(digested['sequence']) + 8}"
    bare = client.post(url, json={"protein_id": pid, "available_mass_mg": 1000}).json()
    assert (
        bare["mass_balance"]["released_peptide"] == {"value": None, "basis": None}
        and bare["cost"]["total"]["value"] is None
    )
    # the intact protein profile is switched off as well: only the purified peptide is considered
    assert [t["ingredient_type"] for t in bare["ingredient_types"]] == [
        "purified_peptide"
    ]
    given = {
        "release_efficiency": {"value": 0.8, "basis": "ASSUMED"},
        "protein_price_per_g": {"value": 2, "basis": "MEASURED"},
    }
    r = client.post(
        url, json={"protein_id": pid, "available_mass_mg": 1000, "production": given}
    ).json()
    assert (
        r["mass_balance"]["released_peptide"]["value"]
        == pytest.approx(r["max_yield_mg"] * 0.8)
        and r["mass_balance"]["released_peptide"]["basis"] == "ASSUMED"
    )
    assert (
        r["cost"]["protein"] == {"value": pytest.approx(2.0), "basis": "MEASURED"}
        and r["cost"]["total"]["value"] is None
    )
    assert (
        client.post(
            url,
            json={
                "protein_id": pid,
                "production": {"purity": {"value": 0, "basis": "ASSUMED"}},
            },
        ).status_code
        == 422
    )


def test_the_ingredient_assessment_refuses_what_has_no_enzymatic_route(with_a_protein):
    client, job_id, digested, designed = with_a_protein
    base = f"/api/v1/jobs/food/{job_id}/candidates"
    pid = f"PX:1-{len(digested['sequence']) + 8}"
    assert (
        client.post(
            f"{base}/{designed['id']}/ingredient-assessment", json={"protein_id": pid}
        ).status_code
        == 422
    )  # designed: in no protein as written
    assert (
        client.post(
            f"{base}/PEP-NOPE/ingredient-assessment", json={"protein_id": pid}
        ).status_code
        == 404
    )
    assert (
        client.post(
            f"{base}/{digested['id']}/ingredient-assessment",
            json={"protein_id": "P-NOPE"},
        ).status_code
        == 422
    )  # not a protein of the run
    assert (
        client.post(
            f"{base}/{digested['id']}/ingredient-assessment",
            json={"protein_id": "PY:1-12"},
        ).status_code
        == 422
    )  # does not contain the peptide
    for bad in (
        {},
        {"protein_id": pid, "available_mass_mg": -1},
        {"protein_id": pid, "pathways": ["pepsin_only"], "proteases": ["pepsin"]},
        {"protein_id": pid, "extra": 1},
    ):
        assert (
            client.post(
                f"{base}/{digested['id']}/ingredient-assessment", json=bad
            ).status_code
            == 422
        )


FORMULATION = {
    "material_type": "purified_peptide",
    "dose_mg": 1000,
    "purity": 0.9,
    "formulation_parameters": {
        "ph": 4,
        "temperature_c": 25,
        "tablet": {"total_mass_mg": 500, "max_loading_pct": 40},
        "capsule": {
            "capsule_volume_ml": 0.5,
            "bulk_density_mg_ml": 800,
            "loading_pct": 50,
        },
        "powder": {
            "filler_mg": 3000,
            "flavoring_mg": 1000,
            "sweetener_mg": 1000,
            "reconstitution_volume_ml": 250,
        },
        "beverage": {"volume_ml": 200},
    },
    "experimental_measurements": {
        "solubility_mg_per_ml": 10,
        "ph": 4,
        "temperature_c": 25,
    },
}


def formulation_url(job_id, pid):
    return f"/api/v1/jobs/food/{job_id}/candidates/{pid}/formulation-assessment"


def test_the_formulation_assessment_runs_every_calculation_the_inputs_allow(finished):
    client, run_dir, job_id = finished
    ranked = [
        json.loads(line)
        for line in ranked_lines(run_dir)
        if line.strip()
    ]
    r = client.post(formulation_url(job_id, ranked[0]["id"]), json=FORMULATION)
    assert r.status_code == 200 and r.json()["peptide_id"] == ranked[0]["id"]
    a = r.json()["assessment"]
    assert (
        set(a["status"].values()) == {"OK"}
        and a["ingredient"]["sequence"] == ranked[0]["sequence"]
    )
    assert (
        a["loading"]["feasibility"] == "EXCEEDS_MAXIMUM"
        and a["loading"]["loading_pct"] == 200
        and a["tablet"]["tablet_count"] == 5
        and a["capsule"]["capsule_count"] == 5
    )
    assert (
        a["powder"]["total_mass"] == 6000
        and a["beverage"]["concentration_pct_wv"] == pytest.approx(0.5)
        and a["beverage"]["solubility"]["feasibility"] == "Within measured limit"
    )
    assert a["charge"]["charge_state"] in ("POSITIVE", "NEGATIVE", "NEUTRAL") and set(
        a["charge"]["charge_at_report_phs"]
    ) == {
        "4",
        "7",
        "10",
    }  # JSON keys are text
    assert (
        isinstance(a["isoelectric_point"]["value"], (int, float, str))
        and a["oxidation"]["status"] == "OK"
        and a["deamidation"]["status"] == "OK"
    )


def test_with_no_inputs_only_the_sequence_based_calculations_run(finished):
    client, run_dir, job_id = finished
    pid = json.loads(
        ranked_lines(run_dir)[0]
    )["id"]
    a = client.post(formulation_url(job_id, pid), json={}).json()["assessment"]
    assert {k: v for k, v in a["status"].items() if v != "OK"} == {
        k: "MISSING_INPUT"
        for k in (
            "loading",
            "tablet",
            "capsule",
            "powder",
            "beverage",
            "powder_solubility",
            "charge",
        )
    }
    assert (
        a["charge"]["missing"] == ["ph"]
        and a["loading"]["missing"][0] == "material_type"
    )
    assert a["isoelectric_point"]["status"] == a["oxidation"]["status"] == a[
        "deamidation"
    ]["status"] == "OK" and a["ingredient"]["termini_assumed_free"] == [
        "n_terminus",
        "c_terminus",
    ]


def test_the_stored_solubility_prediction_answers_when_no_measurement_matches(finished):
    client, run_dir, job_id = finished
    ranked = [
        json.loads(line)
        for line in ranked_lines(run_dir)
        if line.strip()
    ]
    c = next(
        c for c in ranked if (c["predictions"].get("models") or {}).get("solubility")
    )
    label = c["predictions"]["models"]["solubility"]["label"]
    body = {
        **FORMULATION,
        "experimental_measurements": {
            "solubility_mg_per_ml": 10,
            "ph": 7,
            "temperature_c": 25,
        },
    }  # a different pH: it does not count
    beverage = client.post(formulation_url(job_id, c["id"]), json=body).json()[
        "assessment"
    ]["beverage"]["solubility"]
    assert (
        beverage["feasibility"]
        == (
            "Qualitatively favorable"
            if label == "predicted_soluble"
            else "Potential solubility limitation"
        )
        and beverage["evidence_type"] == "PREDICTED"
    )


def test_the_formulation_assessment_refuses_an_unknown_peptide_an_unfinished_run_and_bad_fields(
    finished,
):
    client, run_dir, job_id = finished
    ranked = [
        json.loads(line)
        for line in ranked_lines(run_dir)
        if line.strip()
    ]
    assert client.post(formulation_url(job_id, "PEP-NOPE"), json={}).status_code == 404
    for bad in (
        {"material_type": "powder"},
        {"n_terminus": "BIOTIN"},
        {"unknown": 1},
        {"formulation_parameters": {"tablet": {"mass": 1}}},
    ):
        assert (
            client.post(formulation_url(job_id, ranked[0]["id"]), json=bad).status_code
            == 422
        )
    designed = next(c for c in ranked if c["origin_type"] == "SYNTHETIC_DESIGN")
    assert (
        client.post(formulation_url(job_id, designed["id"]), json={}).status_code == 200
    )  # sequence-based calculations apply to a designed peptide too
    bad_number = client.post(
        formulation_url(job_id, ranked[0]["id"]),
        json={
            "material_type": "purified_peptide",
            "dose_mg": -5,
            "formulation_parameters": {
                "tablet": {"total_mass_mg": 500, "max_loading_pct": 40}
            },
        },
    )
    assert (
        bad_number.status_code == 200
        and bad_number.json()["assessment"]["loading"]["status"] == "INVALID_INPUT"
        and bad_number.json()["assessment"]["status"]["isoelectric_point"] == "OK"
    )  # a bad value marks only its section
    (run_dir / "results.json").write_text(json.dumps({"status": "running"}))
    assert (
        client.post(formulation_url(job_id, ranked[0]["id"]), json={}).status_code
        == 404
    )


def test_a_validation_decision_is_recorded_listed_and_checked_in_module_e(finished):
    client, run_dir, job_id = finished
    pid = json.loads(
        ranked_lines(run_dir)[0]
    )["id"]
    base = f"/api/v1/jobs/food/{job_id}/candidates/{pid}"
    result = {
        "material": "Purified peptide",
        "endpoint": "Active GLP-1",
        "outcome": "Positive",
        "concentration": 10,
        "unit": "nM",
        "cell_model": "STC-1",
        "replicates": 3,
        "qc": "Pass",
        "is_test_data": False,
    }
    rid = client.post(f"{base}/assay-results", json=result).json()["record"]["id"]
    approval = {
        "material": "Purified peptide",
        "decision": "Approved",
        "reviewer": "R",
        "assay_result_ids": [rid],
    }
    assert (
        client.post(
            f"{base}/validation-approvals",
            json={**approval, "assay_result_ids": ["assay-nope"]},
        ).status_code
        == 422
    )
    assert client.post(f"{base}/validation-approvals", json=approval).status_code == 201
    assert (
        client.post(
            f"{base}/validation-approvals",
            json={**approval, "decision": "Not approved"},
        ).status_code
        == 201
    )
    listed = client.get(
        f"/api/v1/jobs/food/{job_id}/validation-approvals", params={"peptide_id": pid}
    ).json()["validation_approvals"]
    assert [a["decision"] for a in listed] == ["Approved", "Not approved"]
    assert (
        client.post(
            f"/api/v1/jobs/food/{job_id}/candidates/NOPE/validation-approvals",
            json=approval,
        ).status_code
        == 404
    )


def test_experimental_assessments_fill_the_matrix_and_an_unknown_attribute_is_refused(
    finished,
):
    client, run_dir, job_id = finished
    pid = json.loads(
        ranked_lines(run_dir)[0]
    )["id"]
    url = f"/api/v1/jobs/food/{job_id}/candidates/{pid}/formulation-assessment"
    one = {
        "attribute": "shelf_life",
        "outcome": "Stable 6 months",
        "qc": "Pass",
        "is_test_data": False,
        "format": "Tablet",
    }
    rows = {
        r["attribute"]: r
        for r in client.post(url, json={"experimental_assessments": [one]}).json()[
            "assessment"
        ]["comparison_matrix"]["rows"]
    }
    assert (
        rows["Shelf life"]["cells"]["Tablet"] == "Stable 6 months"
        and rows["Shelf life"]["cells"]["Drink"] == "Unknown"
    )
    assert (
        client.post(
            url, json={"experimental_assessments": [{**one, "attribute": "taste"}]}
        ).status_code
        == 422
    )
    assert (
        client.post(
            url,
            json={
                "experimental_assessments": [
                    {k: v for k, v in one.items() if k != "is_test_data"}
                ]
            },
        ).status_code
        == 422
    )
