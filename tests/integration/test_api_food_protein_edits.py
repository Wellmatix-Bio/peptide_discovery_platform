"""POST /api/v1/jobs/food/create `protein_edits`: fields set on individual proteins before the run starts, and the saved record the proteins route returns."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from backend.api_e2e import api
from food.a_proteins.library import library
from food.shared.run_store import read_proteins

BASE = "/api/v1/jobs/food"
L = library()
WHEY = next(p for p in L.proteins if p.food_source == "Whey")
CASEIN = next(p for p in L.proteins if p.food_source == "Casein")
SEQ1, SEQ2 = "VAGTWYSLAMAASDISLLDAQSAPLR", "FFVAPFPEVFGK"
FASTA = f">P1 FS=Soy NAME=header\n{SEQ1}\n>P2 casein\n{SEQ2}\n"


@pytest.fixture
def local(monkeypatch, tmp_path):
    started = []
    monkeypatch.setenv("VERTEX_ARTIFACTS_DIR", str(tmp_path))
    monkeypatch.setattr(api, "DEV_MODE", True)
    monkeypatch.setattr(api, "job_client", lambda: pytest.fail("local mode must never touch Vertex"))
    monkeypatch.setattr(api.subprocess, "Popen", lambda command, **kwargs: started.append(command) or SimpleNamespace(poll=lambda: None, terminate=lambda: None))
    monkeypatch.setattr(api, "_local_processes", {})
    client = TestClient(api.app)
    client.started = started
    return client, tmp_path


def create(client, **over):
    return client.post(f"{BASE}/create", json={"request_id": "r1", "fasta": FASTA, "food_source": "Whey", **over})


def saved(tmp_path, response):
    return read_proteins(str(tmp_path / "runs" / response.json()["job_id"].rsplit("/", 1)[-1]))


def test_an_upload_edit_sets_fields_on_the_named_record_and_wins_over_the_header(local):
    client, tmp_path = local
    response = create(client, protein_edits=[{"record": 1, "accession": "Z1", "name": "mine", "food_source": "Pea", "kind": "chain", "precursor_start": 3, "precursor_end": 28,
                                              "n_terminus": "ACETYLATED", "supplier": "Acme", "lot_id": "L7", "price_per_g": 2.5, "available_mass_mg": {"value": 500, "unit": "mg"}}])
    assert response.status_code == 202, response.text
    first, second = saved(tmp_path, response)
    assert (first.accession, first.name, first.food_source, first.kind, first.precursor_start, first.precursor_end, first.n_terminus) == ("Z1", "mine", "Pea", "chain", 3, 28, "ACETYLATED")
    assert (first.supplier, first.lot_id, first.price_per_g, first.available_mass_mg) == ("Acme", "L7", 2.5, {"value": 500, "unit": "mg"})  # stored as given
    assert (second.accession, second.name, second.food_source, second.n_terminus, second.supplier, second.price_per_g) == ("P2", None, "Whey", "FREE", None, None)  # an unedited record keeps the header and the defaults


def test_without_an_edit_the_header_gives_the_food_source_and_the_ends_are_free(local):
    client, tmp_path = local
    first, second = saved(tmp_path, create(client))
    assert (first.food_source, first.name, second.food_source) == ("Soy", "header", "Whey")
    assert (first.n_terminus, first.c_terminus, first.precursor_start, first.precursor_end) == ("FREE", "FREE", 1, 26)


def test_an_edit_for_a_record_the_fasta_does_not_have_is_a_422_and_starts_nothing(local):
    client, tmp_path = local
    response = create(client, protein_edits=[{"record": 9, "name": "x"}])
    assert response.status_code == 422 and "record" in str(response.json()["detail"]) and not client.started and not (tmp_path / "runs").exists()


@pytest.mark.parametrize("edits", [
    [{"name": "x"}],  # names no protein
    [{"library_id": "P02754:17-178", "supplier": "x"}],  # a library id in upload mode
    [{"record": 1, "name": "a"}, {"record": 1, "name": "b"}],  # two edits for one protein
    [{"record": 0, "name": "a"}],  # records count from 1
    [{"record": 1, "unknown_field": "a"}],  # not a field of the record
])
def test_an_edit_that_does_not_fit_is_a_422_and_starts_nothing(local, edits):
    client, tmp_path = local
    response = create(client, protein_edits=edits)
    assert response.status_code == 422 and not client.started and not (tmp_path / "runs").exists()


def test_an_upload_needs_a_food_source_and_a_header_tag_or_an_edit_overrides_it_for_one_protein(local):
    client, tmp_path = local
    refused = client.post(f"{BASE}/create", json={"request_id": "r2", "fasta": FASTA})
    assert refused.status_code == 422 and "food_source is required with a fasta" in str(refused.json()["detail"]) and not client.started
    response = create(client, protein_edits=[{"record": 2, "food_source": "Casein"}])
    assert [p.food_source for p in saved(tmp_path, response)] == ["Soy", "Casein"]  # the header's FS= for record 1, the edit for record 2, the request's Whey for neither


def test_an_edit_survives_a_record_that_is_dropped_before_it(local):
    client, tmp_path = local
    response = create(client, fasta=f">BAD\nAAXGG\n>P1\n{SEQ1}\n", protein_edits=[{"record": 2, "name": "second record"}])
    assert response.status_code == 202 and response.json()["rejected"][0]["id"] == "record 1"
    (protein,) = saved(tmp_path, response)
    assert (protein.protein_id, protein.name) == ("PRT-0001", "second record")  # the edit names the record by its place in the FASTA, not by the id it got


def test_a_library_edit_sets_only_the_supplier_fields_and_names_the_protein_by_library_id(local):
    client, tmp_path = local
    response = client.post(f"{BASE}/create", json={"request_id": "lib-1", "library_proteins": [WHEY.substrate_id, CASEIN.substrate_id],
                                                   "protein_edits": [{"library_id": CASEIN.substrate_id, "supplier": "DairyCo", "lot_id": "L1", "price_per_g": {"value": 3}, "available_mass_mg": 750}]})
    assert response.status_code == 202, response.text
    whey, casein = saved(tmp_path, response)
    assert (whey.supplier, whey.price_per_g) == (None, None)
    assert (casein.supplier, casein.lot_id, casein.price_per_g, casein.available_mass_mg) == ("DairyCo", "L1", {"value": 3}, 750)
    assert (casein.accession, casein.food_source, casein.protein_family) == (CASEIN.accession, CASEIN.food_source, CASEIN.protein_family)  # the rest is the library's record


@pytest.mark.parametrize("edits, why", [
    ([{"library_id": "WHEY", "food_source": "Soy"}], "keeps the library's own food_source"),
    ([{"library_id": "WHEY", "name": "x"}], "keeps the library's own name"),
    ([{"record": 1, "supplier": "x"}], "needs `library_id`"),
    ([{"library_id": "NOT:1-9", "supplier": "x"}], "were not picked"),
])
def test_a_library_edit_that_does_not_fit_is_a_422_and_starts_nothing(local, edits, why):
    client, tmp_path = local
    for e in edits:
        if e.get("library_id") == "WHEY":
            e["library_id"] = WHEY.substrate_id
    response = client.post(f"{BASE}/create", json={"request_id": "lib-2", "library_proteins": [WHEY.substrate_id], "protein_edits": edits})
    assert response.status_code == 422 and why in str(response.json()["detail"]) and not client.started and not (tmp_path / "runs").exists()


def test_the_proteins_route_returns_the_saved_record_without_the_sequence(local):
    client, tmp_path = local
    response = client.post(f"{BASE}/create", json={"request_id": "lib-3", "library_proteins": [WHEY.substrate_id], "protein_edits": [{"library_id": WHEY.substrate_id, "supplier": "Acme"}]})
    listed = client.get(f"{BASE}/{response.json()['job_id']}/proteins").json()["proteins"]
    assert len(listed) == 1
    p = listed[0]
    assert "sequence" not in p and p["length"] == len(WHEY.sequence) and p["protein_id"] == "PRT-0001"
    assert (p["accession"], p["name"], p["food_source"], p["kind"]) == (WHEY.accession, WHEY.name, WHEY.food_source, WHEY.kind)
    assert (p["precursor_start"], p["precursor_end"], p["n_terminus"], p["c_terminus"]) == (WHEY.precursor_start, WHEY.precursor_end, WHEY.n_terminus, WHEY.c_terminus)
    assert (p["allergen_flag"], p["protein_family"], p["sequence_version"], p["uniprot_release"], p["organism"], p["taxon_id"], p["source_status"], p["reviewed"]) == (
        WHEY.allergen_source, WHEY.protein_family, WHEY.sequence_version, WHEY.uniprot_release, WHEY.organism, WHEY.taxon_id, WHEY.source_status, WHEY.reviewed)
    assert (p["cluster"], p["cluster_source"], p["supplier"], p["lot_id"], p["price_per_g"], p["available_mass_mg"]) == (None, None, "Acme", None, None, None)  # the worker clusters it later
    assert len(p["sequence_checksum"]) == 64 and p["ingested_at"]


def test_an_upload_that_is_not_in_the_library_lists_with_the_library_fields_empty(local):
    client, _ = local
    listed = client.get(f"{BASE}/{create(client).json()['job_id']}/proteins").json()["proteins"]
    assert [p["protein_id"] for p in listed] == ["PRT-0001", "PRT-0002"]
    assert all(p["allergen_flag"] is None and p["protein_family"] is None and p["organism"] is None and p["reviewed"] is None for p in listed)  # null, never false
