"""Archive reads preserve saved records, source files and native-store precedence."""

import json

from fastapi.testclient import TestClient

from backend.api_e2e import api


def test_archive_reads_and_new_store_precedence(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "DEV_MODE", False)
    monkeypatch.setenv("VERTEX_ARTIFACTS_DIR", str(tmp_path))
    run = tmp_path / "runs" / "12345"
    stage = run / "candidates" / "s07_food_ranking_decision.jsonl"
    stage.parent.mkdir(parents=True)
    row = {"id": "saved", "sequence": "QA", "origin_type": "ARCHIVED",
           "evidence_class": "ARCHIVED", "parents": [], "predictions": {}}
    stage.write_text(json.dumps(row))
    (run / "results.json").write_text('{"status":"success","n_final":1}')
    (run / "ranking_results.jsonl").write_text('{"peptide_id":"saved","rank":1,"shortlist_position":1}')
    record = {"id": "obs1", "peptide_id": "saved", "outcome": "as recorded", "extra": [1, 2]}
    (run / "assays.json").write_text(json.dumps({"saved": [record]}))
    client = TestClient(api.app, raise_server_exceptions=False)
    prefix = "/api/v1/jobs/food/projects/local/locations/local/customJobs/12345"

    def files():
        return {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in run.rglob("*") if p.is_file()}

    before = files()
    results = client.get(prefix + "/results").json()
    assert results["archive_format"] == "food-v1"
    assert [p["id"] for p in results["shortlist"]] == ["saved"]
    assert client.get(prefix + "/assay-data").json()["legacy_assay_results"] == [record]
    assert client.get(prefix + "/assay-results?peptide_id=absent").json()["assay_results"] == []
    assert client.get(prefix + "/review").status_code == 200
    assert client.put(prefix + "/review/saved", json={
        "decision": "hold", "reviewer": "QA", "reason": "archive",
    }).status_code == 409
    assert files() == before

    (run / "peptides.jsonl").write_text("")
    (run / "assay_data.json").write_text("{}")
    current = client.get(prefix + "/results").json()
    assert current["peptides"] == [] and "archive_format" not in current
    assert "legacy_assay_results" not in client.get(prefix + "/assay-data").json()
    (run / "peptides.jsonl").write_text("{")
    assert client.get(prefix + "/results").status_code == 500
