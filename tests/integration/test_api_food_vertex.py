"""POST /api/v1/jobs/food/create on the Vertex path (no DEV_MODE), the status and cancel routes, and the local cancel."""

from __future__ import annotations

import json
import time
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from google.api_core.exceptions import (
    DeadlineExceeded, FailedPrecondition, InvalidArgument, PermissionDenied,
    ServiceUnavailable, Unauthenticated, Unknown,
)

from backend.api_e2e import api
from food.pipeline.run_config import FOOD_REQUIRED_WEIGHT_FILES, FoodRunConfig

BASE = "/api/v1/jobs/food"
IMAGE = "us-central1-docker.pkg.dev/test/repo/worker-food:1"
JOB = "projects/123/locations/us-central1/customJobs/987654321"
FASTA = ">P1 whey beta-lactoglobulin\nVAGTWYSLAMAASDISLLDAQSAPLR\n>P2 casein\nFFVAPFPEVFGK\n>BAD1 bad\nAXB\n"
BODY = {"request_id": "req-1", "fasta": FASTA, "food_source": "Whey", "allergen_source": True}
CONDITION = {"pathway": "gastric_to_intestinal", "stages": [{"ph": 2, "temperature_c": 37, "time_min": 60}, {"ph": 7.5, "temperature_c": 37, "time_min": 120}], "enzyme_ratio_pct": 1, "protein_concentration_g_per_l": 50}


def with_workspace(body: dict, workspace: str) -> dict:
    """The request for a workspace: a hydrolysate request carries conditions, a purified-peptide request none."""
    return {**body, "workspace": workspace} | ({"conditions": [CONDITION]} if workspace == "hydrolysate" else {})


@pytest.fixture
def service(monkeypatch):
    settings = {
        "VERTEX_CLOUD_PROJECT": "123", "VERTEX_LOCATION": "us-central1", "VERTEX_ARTIFACTS_DIR": "gs://test/artifacts", "VERTEX_MODEL_STORE": "gs://test/models",
        "WORKER_FOOD_IMAGE_URI": IMAGE, "WORKER_SERVICE_ACCOUNT": "worker@test.iam.gserviceaccount.com", "MACHINE_TYPE": "g2-standard-4",
        "ACCELERATOR_TYPE": "NVIDIA_L4", "ACCELERATOR_COUNT": "1",
    }
    for key, value in settings.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(api, "DEV_MODE", False)  # the suite runs under DEV_MODE=true; these tests are the Vertex path
    objects, calls, created = {f"gs://test/models/{f}": "{}" for f in FOOD_REQUIRED_WEIGHT_FILES}, [], []
    job = SimpleNamespace(name=JOB, state=SimpleNamespace(name="JOB_STATE_RUNNING"), error=SimpleNamespace(message=""))

    def create(**kwargs):
        created.append(kwargs)
        return job

    listed = []  # what Vertex says already exists for the request
    sdk = SimpleNamespace(create_custom_job=create, get_custom_job=lambda **kw: job, cancel_custom_job=lambda **kw: calls.append(kw), list_custom_jobs=lambda request: listed, listed=listed)
    monkeypatch.setattr(api, "job_client", lambda: sdk)
    monkeypatch.setattr(api.storage, "write_text", lambda path, data: objects.__setitem__(path, data))
    monkeypatch.setattr(api.storage, "read_text", lambda path: objects[path])
    monkeypatch.setattr(api.storage, "exists", lambda path: path in objects)
    monkeypatch.setattr(api.storage, "read_text_versioned", lambda path: (objects[path], str(len(objects[path]))) if path in objects else (_ for _ in ()).throw(FileNotFoundError(path)))
    monkeypatch.setattr(api.storage, "write_text_if_version", lambda path, data, version: (str(len(objects[path])) if path in objects else None) == version and not objects.__setitem__(path, data))
    client = TestClient(api.app)
    client.created = created
    client.sdk = sdk
    return client, objects, calls, job


def test_create_submits_a_job_on_the_food_image_and_writes_the_fasta_and_config(service):
    client, objects, _, _ = service
    response = client.post(f"{BASE}/create", json=BODY)
    assert response.status_code == 202, response.text
    body = response.json()
    assert body["job_id"] == JOB and body["accepted"] == 2 and [r["code"] for r in body["rejected"]] == ["NONSTANDARD_RESIDUES"]
    assert body["result_path"] == "gs://test/artifacts/runs/987654321"
    spec = client.created[0]["custom_job"]
    pool = spec["job_spec"]["worker_pool_specs"][0]
    assert pool["container_spec"]["image_uri"] == IMAGE and pool["machine_spec"] == {"machine_type": "g2-standard-4", "accelerator_type": "NVIDIA_L4", "accelerator_count": 1}
    assert pool["container_spec"]["args"] == ["--config", "gs://test/artifacts/requests/food/req-1/config.json", "--wait-for-config", "120"]
    assert {e["name"]: e["value"] for e in pool["container_spec"]["env"]} == {"DEV_MODE": "false", "VERTEX_MODEL_STORE": "gs://test/models"}  # the worker loads weights from the bucket
    assert spec["labels"]["pipeline"] == "food"
    assert objects["gs://test/artifacts/runs/987654321/proteins.fasta"] == FASTA


def test_the_config_the_api_writes_is_the_one_the_worker_reads(service):
    client, objects, _, _ = service
    client.post(f"{BASE}/create", json=BODY)
    config = FoodRunConfig.model_validate_json(objects["gs://test/artifacts/runs/987654321/config.json"])
    assert (config.run_id, config.food_source, config.allergen_source, config.model_store) == ("987654321", "Whey", True, "gs://test/models")
    assert config.fasta_path == "gs://test/artifacts/runs/987654321/proteins.fasta"
    assert objects["gs://test/artifacts/requests/food/req-1/config.json"] == objects["gs://test/artifacts/runs/987654321/config.json"]


def test_a_retry_returns_the_first_job_without_submitting_another(service):
    client, _, _, _ = service
    first = client.post(f"{BASE}/create", json=BODY).json()
    second = client.post(f"{BASE}/create", json=BODY).json()
    assert second["job_id"] == first["job_id"] and len(client.created) == 1


def test_the_workspace_defaults_to_purified_peptide_and_is_stored_and_echoed(service):
    client, objects, _, _ = service
    for workspace in (None, "hydrolysate"):
        body = with_workspace({**BODY, "request_id": f"req-{workspace}"}, workspace) if workspace else {**BODY, "request_id": "req-None"}
        response = client.post(f"{BASE}/create", json=body)
        assert response.status_code == 202, response.text
        config = FoodRunConfig.model_validate_json(objects["gs://test/artifacts/runs/987654321/config.json"])
        assert response.json()["workspace"] == config.workspace == (workspace or "purified_peptide")


def test_a_retry_with_the_same_workspace_returns_the_first_job_without_submitting_another(service):
    client, _, _, _ = service
    body = with_workspace(BODY, "hydrolysate")
    first, second = client.post(f"{BASE}/create", json=body), client.post(f"{BASE}/create", json=body)
    assert first.status_code == second.status_code == 202 and second.json()["job_id"] == first.json()["job_id"] and len(client.created) == 1
    assert second.json()["workspace"] == "hydrolysate"


def test_the_default_and_an_explicit_purified_peptide_are_the_same_request(service):
    client, *_ = service
    first = client.post(f"{BASE}/create", json=BODY).json()
    second = client.post(f"{BASE}/create", json={**BODY, "workspace": "purified_peptide"}).json()
    assert second["job_id"] == first["job_id"] and len(client.created) == 1


@pytest.mark.parametrize("first,second", [("purified_peptide", "hydrolysate"), ("hydrolysate", "purified_peptide")])
def test_a_request_id_reused_for_another_workspace_is_refused_and_starts_no_second_job(service, first, second):
    client, objects, _, _ = service
    assert client.post(f"{BASE}/create", json=with_workspace(BODY, first)).status_code == 202
    response = client.post(f"{BASE}/create", json=with_workspace(BODY, second))
    assert response.status_code == 409 and "different request" in response.json()["detail"] and len(client.created) == 1
    assert json.loads(objects[FOLDER + "config.json"])["workspace"] == first  # the first run's config is not overwritten


def test_the_same_request_with_a_different_condition_is_another_request(service):
    client, *_ = service
    other = {**CONDITION, "enzyme_ratio_pct": 2}
    assert client.post(f"{BASE}/create", json=with_workspace(BODY, "hydrolysate")).status_code == 202
    response = client.post(f"{BASE}/create", json={**with_workspace(BODY, "hydrolysate"), "conditions": [other]})
    assert response.status_code == 409 and len(client.created) == 1


def test_the_conditions_are_stored_in_the_workers_config_and_their_ids_echoed(service):
    client, objects, _, _ = service
    response = client.post(f"{BASE}/create", json=with_workspace(BODY, "hydrolysate"))
    assert response.status_code == 202, response.text
    config = FoodRunConfig.model_validate_json(objects["gs://test/artifacts/runs/987654321/config.json"])
    assert [c.id for c in config.conditions] == response.json()["condition_ids"] and len(config.conditions) == 1
    assert client.post(f"{BASE}/create", json={**BODY, "request_id": "req-p"}).json()["condition_ids"] == []


def test_an_unknown_workspace_is_a_422_before_anything_is_submitted(service):
    client, objects, _, _ = service
    assert client.post(f"{BASE}/create", json={**BODY, "workspace": "cosmetic"}).status_code == 422
    assert client.created == [] and not any(k.startswith("gs://test/artifacts") for k in objects)


FOLDER = "gs://test/artifacts/requests/food/req-1/"


def _vertex_job(name, state):
    return SimpleNamespace(name=name, state=SimpleNamespace(name=state))


def test_the_workers_config_does_not_exist_until_the_job_is_made_and_the_claim_is_its_own_file(service):
    client, objects, _, _ = service
    seen = {}
    original = client.sdk.create_custom_job

    def create(**kwargs):
        seen["config"] = FOLDER + "config.json" in objects
        seen["claim"] = objects.get(FOLDER + "claim", "")
        return original(**kwargs)

    client.sdk.create_custom_job = create
    assert client.post(f"{BASE}/create", json=BODY).status_code == 202
    assert seen["config"] is False and seen["claim"].startswith("creating ")


def test_a_job_the_first_attempt_started_but_never_reported_is_adopted_not_duplicated(service):
    client, objects, _, _ = service
    lost = "projects/123/locations/us-central1/customJobs/789"
    client.sdk.listed.append(_vertex_job(lost, "JOB_STATE_PENDING"))
    response = client.post(f"{BASE}/create", json=BODY)
    assert response.status_code == 202 and response.json()["job_id"] == lost
    assert client.created == []
    assert json.loads(objects[FOLDER + "config.json"])["run_id"] == "789"


def test_a_finished_job_with_the_same_request_id_is_adopted_not_duplicated(service):
    client, objects, _, _ = service
    finished = "projects/123/locations/us-central1/customJobs/789"
    client.sdk.listed.append(_vertex_job(finished, "JOB_STATE_SUCCEEDED"))
    assert client.post(f"{BASE}/create", json=BODY).json()["job_id"] == finished
    assert client.created == []


def test_the_job_carries_an_exact_key_for_its_request_id(service):
    client, *_ = service
    client.post(f"{BASE}/create", json=BODY)
    assert client.created[0]["custom_job"]["labels"]["request-key"] == api._request_key("req-1")


def test_a_request_still_being_created_is_not_started_twice(service, monkeypatch):
    client, objects, _, _ = service
    objects[FOLDER + "claim"] = f"creating {int(time.time())}"
    monkeypatch.setattr(api, "CLAIM_WAIT_SECONDS", 0)
    monkeypatch.setattr(api.time, "sleep", lambda s: None)
    assert client.post(f"{BASE}/create", json=BODY).status_code == 409 and client.created == []


def test_a_second_request_gets_the_job_the_first_finishes_creating(service, monkeypatch):
    client, objects, _, _ = service
    objects[FOLDER + "claim"] = f"creating {int(time.time())}"
    monkeypatch.setattr(api.time, "sleep", lambda s: objects.__setitem__(FOLDER + "config.json", json.dumps({"run_id": "987654321"})))
    response = client.post(f"{BASE}/create", json=BODY)
    assert response.status_code == 202 and response.json()["job_id"] == JOB and client.created == []


def test_a_claim_however_old_never_lets_a_second_create_through(service, monkeypatch):
    client, objects, _, _ = service
    objects[FOLDER + "claim"] = "creating 1"
    monkeypatch.setattr(api.time, "sleep", lambda s: None)
    assert client.post(f"{BASE}/create", json=BODY).status_code == 409
    assert client.created == []


def test_a_failed_config_upload_keeps_the_job_and_a_retry_names_the_same_job(service, monkeypatch):
    client, objects, _, _ = service
    write = api.storage.write_text

    def broken(path, data):
        if "/runs/" in path:
            raise OSError("bucket unavailable")
        objects[path] = data

    monkeypatch.setattr(api.storage, "write_text", broken)
    assert client.post(f"{BASE}/create", json=BODY).status_code == 502
    assert objects[FOLDER + "claim"].startswith(f"job {JOB} ") and FOLDER + "config.json" not in objects
    monkeypatch.setattr(api.storage, "write_text", write)
    again = client.post(f"{BASE}/create", json=BODY)
    assert again.status_code == 202 and again.json()["job_id"] == JOB
    assert len(client.created) == 1


def test_a_create_that_timed_out_after_vertex_made_the_job_returns_that_job(service, monkeypatch):
    client, objects, _, _ = service
    made = "projects/123/locations/us-central1/customJobs/789"
    monkeypatch.setattr(api.time, "sleep", lambda s: None)

    def create(**kwargs):
        client.created.append(kwargs)
        client.sdk.listed.append(_vertex_job(made, "JOB_STATE_PENDING"))  # Vertex made it; the answer is lost
        raise DeadlineExceeded("no answer")

    client.sdk.create_custom_job = create
    response = client.post(f"{BASE}/create", json=BODY)
    assert response.status_code == 202 and response.json()["job_id"] == made and len(client.created) == 1


def test_a_create_that_did_not_answer_is_never_sent_again(service, monkeypatch):
    client, objects, _, _ = service
    monkeypatch.setattr(api.time, "sleep", lambda s: None)

    def create(**kwargs):
        client.created.append(kwargs)
        raise ServiceUnavailable("no answer")

    client.sdk.create_custom_job = create
    for _ in range(3):  # an empty list does not prove the create failed, however often it is asked and whatever the claim's age
        assert client.post(f"{BASE}/create", json=BODY).status_code == 409
        objects[FOLDER + "claim"] = "creating 1 " + objects[FOLDER + "claim"].split()[2]
    assert len(client.created) == 1 and client.created[0]["retry"] is None


@pytest.mark.parametrize("late", [False, True], ids=["visible", "late"])
def test_late_first_create_never_submits_a_second_job(service, monkeypatch, late):
    """The first create times out; a lookup taken before it lands is empty; it then lands. No second create may follow."""
    client, objects, _, _ = service
    accepted, in_flight = [], []

    def create(**kwargs):
        client.created.append(kwargs)
        job = _vertex_job(f"{kwargs['parent']}/customJobs/{700 + len(client.created)}", "JOB_STATE_PENDING")
        if len(client.created) == 1:
            (in_flight if late else accepted).append(job)
            raise DeadlineExceeded("first create outcome is unknown")
        accepted.append(job)
        return job

    def list_jobs(request):
        snapshot = list(accepted)
        if in_flight:
            accepted.append(in_flight.pop())
        return snapshot

    monkeypatch.setattr(api.time, "sleep", lambda s: None)
    client.sdk.create_custom_job = create
    client.sdk.list_custom_jobs = list_jobs
    response = client.post(f"{BASE}/create", json=BODY)
    assert response.status_code == 202, response.text
    assert len(client.created) == 1 and len(accepted) == 1
    assert response.json()["job_id"] == accepted[0].name and accepted[0].name.endswith("/701")


@pytest.fixture
def submission(service, monkeypatch):
    # These bookkeeping checks do not need the external input library.
    prepared = api.FoodInput(fasta="", proteins=[], issues=[], accepted=1, rejected=[], mode="upload")
    monkeypatch.setattr(api, "_prepare_food_input", lambda request: prepared)
    monkeypatch.setattr(api, "CLAIM_WAIT_SECONDS", 0)
    return service


def test_unknown_create_remains_reserved_until_the_original_job_is_visible(submission):
    client, _, _, job = submission

    def accepted_with_unknown_reply(**kwargs):
        client.created.append(kwargs)
        raise Unknown("provider accepted the job but its reply was lost")

    client.sdk.create_custom_job = accepted_with_unknown_reply
    assert client.post(f"{BASE}/create", json=BODY).status_code == 409
    assert client.post(f"{BASE}/create", json=BODY).status_code == 409
    client.sdk.listed.append(job)
    response = client.post(f"{BASE}/create", json=BODY)
    assert response.status_code == 202 and response.json()["job_id"] == job.name
    assert len(client.created) == 1 and client.created[0]["retry"] is None


def test_a_definite_food_refusal_lets_the_same_request_reserve_and_create_again(submission):
    client, objects, _, job = submission
    request = api.FoodCreateRequest.model_validate(BODY)
    fingerprint = api._fingerprint("food", request.model_dump(exclude={"request_id"}))
    objects[FOLDER + "claim"] = f"refused 1 {fingerprint}"
    response = client.post(f"{BASE}/create", json=BODY)
    assert response.status_code == 202 and response.json()["job_id"] == JOB
    assert len(client.created) == 1
    assert objects[FOLDER + "claim"].startswith("job ")


def test_legacy_rejection_can_only_recover_the_original_job(submission):
    client, objects, _, job = submission
    request = api.FoodCreateRequest.model_validate(BODY)
    fingerprint = api._fingerprint("food", request.model_dump(exclude={"request_id"}))
    objects[FOLDER + "claim"] = f"rejected 1 {fingerprint}"
    assert client.post(f"{BASE}/create", json=BODY).status_code == 409
    client.sdk.listed.append(job)
    response = client.post(f"{BASE}/create", json=BODY)
    assert response.status_code == 202 and response.json()["job_id"] == job.name
    assert client.created == []


@pytest.mark.parametrize("marker", ["refused", "rejected"])
@pytest.mark.parametrize("visible", [False, True])
def test_another_request_claim_during_lookup_is_not_overwritten(submission, marker, visible):
    client, objects, _, job = submission
    other = f"{marker} 1 other-fingerprint"

    def lookup(request):
        objects[FOLDER + "claim"] = other
        return [job] if visible else []

    client.sdk.list_custom_jobs = lookup
    assert client.post(f"{BASE}/create", json=BODY).status_code == 409
    assert client.created == []
    assert objects[FOLDER + "claim"] == other


@pytest.mark.parametrize("late_refusal", [False, True])
def test_a_late_create_result_cannot_replace_another_requests_claim(submission, late_refusal):
    client, objects, _, job = submission
    other = "creating 1 other-fingerprint"

    def create(**kwargs):
        objects[FOLDER + "claim"] = other
        if late_refusal:
            raise InvalidArgument("refused")
        return job

    client.sdk.create_custom_job = create
    response = client.post(f"{BASE}/create", json=BODY)
    assert response.status_code == (502 if late_refusal else 409)
    assert objects[FOLDER + "claim"] == other
    assert FOLDER + "config.json" not in objects


def test_a_refusal_without_a_fingerprint_cannot_authorize_a_new_job(submission):
    client, objects, *_ = submission
    objects[FOLDER + "claim"] = "refused 1"
    assert client.post(f"{BASE}/create", json=BODY).status_code == 409
    assert client.created == []


@pytest.mark.parametrize("refusal", [InvalidArgument, FailedPrecondition, PermissionDenied, Unauthenticated])
def test_a_definite_refusal_allows_a_new_attempt_on_client_retry(submission, refusal):
    client, objects, *_ = submission
    original_create = client.sdk.create_custom_job

    def create(**kwargs):
        client.created.append(kwargs)
        raise refusal("provider refused the job")

    client.sdk.create_custom_job = create
    assert client.post(f"{BASE}/create", json=BODY).status_code == 502 and len(client.created) == 1
    assert objects[FOLDER + "claim"].startswith("refused ")
    client.sdk.create_custom_job = original_create
    response = client.post(f"{BASE}/create", json=BODY)
    assert response.status_code == 202 and response.json()["job_id"] == JOB
    assert len(client.created) == 2


def test_a_retry_is_answered_before_any_setting_or_bucket_check(service, monkeypatch):
    client, *_ = service
    first = client.post(f"{BASE}/create", json=BODY).json()
    monkeypatch.delenv("WORKER_FOOD_IMAGE_URI")
    second = client.post(f"{BASE}/create", json=BODY)
    assert second.status_code == 202 and second.json()["job_id"] == first["job_id"]


def test_a_fasta_with_no_usable_record_is_refused_before_anything_is_submitted(service):
    client, objects, _, _ = service
    response = client.post(f"{BASE}/create", json={**BODY, "fasta": ">BAD1 bad\nAXB\n"})
    assert response.status_code == 422 and response.json()["detail"]["rejected"][0]["code"] == "NONSTANDARD_RESIDUES"
    assert client.post(f"{BASE}/create", json={**BODY, "fasta": "MKWVT\n"}).status_code == 422  # not FASTA
    assert client.created == [] and not any(k.startswith("gs://test/artifacts") for k in objects)


def test_create_refuses_when_the_bucket_lacks_a_model(service):
    client, objects, _, _ = service
    del objects["gs://test/models/bitterness_predictor_v1/classification_thresholds.json"]
    response = client.post(f"{BASE}/create", json=BODY)
    assert response.status_code == 503 and "bitterness_predictor_v1/classification_thresholds.json" in response.json()["detail"] and client.created == []


def test_create_refuses_the_placeholder_model_store(service, monkeypatch):
    client, _, _, _ = service
    monkeypatch.setenv("VERTEX_MODEL_STORE", "gs://TODO-bucket/model_store")
    assert client.post(f"{BASE}/create", json=BODY).status_code == 503 and client.created == []


def test_create_without_its_image_setting_or_a_gcs_artifact_folder_is_a_503(service, monkeypatch):
    client, _, _, _ = service
    monkeypatch.setenv("VERTEX_ARTIFACTS_DIR", "/local/artifacts")
    assert client.post(f"{BASE}/create", json=BODY).status_code == 503
    monkeypatch.setenv("VERTEX_ARTIFACTS_DIR", "gs://test/artifacts")
    monkeypatch.delenv("WORKER_FOOD_IMAGE_URI")
    assert client.post(f"{BASE}/create", json=BODY).status_code == 503


def test_a_config_upload_failure_cancels_the_job(service, monkeypatch):
    client, _, calls, _ = service

    def fail(path, data):
        raise OSError("bucket unreachable")

    monkeypatch.setattr(api.storage, "write_text", fail)
    response = client.post(f"{BASE}/create", json=BODY)
    assert response.status_code == 502 and calls and calls[0]["name"] == JOB


def test_healthz_reports_the_food_pipeline_on_its_own_image_setting(service, monkeypatch):
    client, _, _, _ = service
    assert client.get("/healthz").json()["pipelines"]["food"] == {"ready": True, "settings_missing": []}
    monkeypatch.delenv("WORKER_FOOD_IMAGE_URI")
    assert client.get("/healthz").json()["pipelines"]["food"] == {"ready": False, "settings_missing": ["WORKER_FOOD_IMAGE_URI"]}


def test_status_through_the_food_route_reconciles_the_worker_and_vertex(service):
    client, objects, _, job = service
    path = f"{BASE}/{JOB}/status"
    assert client.get(path).json()["run_state"] == "submitted"
    objects["gs://test/artifacts/runs/987654321/results.json"] = json.dumps({"status": "running", "stage": "food_screening"})
    assert (client.get(path).json()["run_state"], client.get(path).json()["stage"]) == ("running", "food_screening")
    objects["gs://test/artifacts/runs/987654321/results.json"] = json.dumps({"status": "success", "n_final": 25})
    job.state.name = "JOB_STATE_SUCCEEDED"
    assert client.get(path).json()["run_state"] == "succeeded"


def test_cancel_cancels_the_vertex_job_and_says_so_when_it_is_already_stopped(service):
    client, _, calls, job = service
    assert client.post(f"{BASE}/{JOB}/cancel").json() == {"job_id": JOB, "status": "cancelling"} and calls[0]["name"] == JOB
    job.state.name = "JOB_STATE_CANCELLED"
    assert client.post(f"{BASE}/{JOB}/cancel").json()["status"] == "cancelled"
    job.state.name = "JOB_STATE_FAILED"
    assert client.post(f"{BASE}/{JOB}/cancel").json()["status"] == "failed"


def test_a_malformed_job_id_is_a_422_on_the_food_routes(service):
    client, _, _, _ = service
    assert client.post(f"{BASE}/not-a-job/cancel").status_code == 422 and client.get(f"{BASE}/not-a-job/status").status_code == 422


# --- DEV_MODE: the job is a local process ------------------------------------------------------------------

@pytest.fixture
def local(monkeypatch, tmp_path):
    monkeypatch.setenv("VERTEX_ARTIFACTS_DIR", str(tmp_path))
    monkeypatch.setattr(api, "DEV_MODE", True)
    monkeypatch.setattr(api, "job_client", lambda: pytest.fail("local mode must never touch Vertex"))

    class FakeProcess:
        code = None

        def poll(self):
            return self.code

        def terminate(self):
            self.code = -15

    monkeypatch.setattr(api.subprocess, "Popen", lambda command, **kwargs: FakeProcess())
    monkeypatch.setattr(api, "_local_processes", {})
    monkeypatch.setattr(api, "_local_cancelled", set())
    return TestClient(api.app), tmp_path


def test_local_cancel_stops_the_process_and_the_status_then_reads_cancelled(local):
    client, tmp_path = local
    body = client.post(f"{BASE}/create", json=BODY).json()
    (tmp_path / "runs" / body["job_id"].rsplit("/", 1)[-1] / "results.json").write_text(json.dumps({"status": "running", "stage": "food_screening"}))
    assert client.get(f"{BASE}/{body['job_id']}/status").json()["run_state"] == "running"
    assert client.post(f"{BASE}/{body['job_id']}/cancel").json()["status"] == "cancelling"
    assert client.get(f"{BASE}/{body['job_id']}/status").json()["run_state"] == "cancelled"
    assert client.post(f"{BASE}/{body['job_id']}/cancel").json()["status"] == "failed"  # already stopped


def test_local_cancel_of_a_job_this_process_did_not_start_says_failed(local):
    client, _ = local
    assert client.post(f"{BASE}/projects/local/locations/local/customJobs/1/cancel").json()["status"] == "failed"
