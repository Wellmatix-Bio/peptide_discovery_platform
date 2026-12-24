"""POST /api/v1/food/hydrolysate/inverse-design: the hybrid inverse engine around the hydrolysis simulation."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from backend.api_e2e import api

URL = "/api/v1/food/hydrolysate/inverse-design"
SEQUENCE = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVV" * 3  # 210 residues
BODY = {"sequence": SEQUENCE, "pathway": "gastric_to_intestinal", "target_dh_pct": 15}


@pytest.fixture
def client():
    return TestClient(api.app)


def test_a_reachable_target_is_a_hit_with_conditions_for_each_stage_inside_the_bounds(client):
    response = client.post(URL, json=BODY)
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["status"] == "hit" and body["success"] is True and body["edits"] == [] and body["edited_sequence"] is None
    assert abs(body["predicted_dh_pct"] - 15) <= 1 and body["error_pp"] == pytest.approx(abs(body["predicted_dh_pct"] - 15))
    assert [s["enzymes"] for s in body["stages"]] == [["pepsin"], ["trypsin", "chymotrypsin"]]
    for stage, bounds in zip(body["stages"], body["bounds"]):
        for key in ("ph", "temperature_c", "time_min", "enzyme_ratio_pct"):
            assert bounds[key][0] <= stage[key] <= bounds[key][1], key
    assert body["forward_model_calls"] > 0 and len(body["notes"]) == len(api.INVERSE_NOTES)


def test_the_design_is_what_the_forward_simulation_predicts(client):
    from food.b_digestion.hydrolysate.condition import HydrolysisCondition
    from food.b_digestion.hydrolysate.simulation.engine import simulate_pathway

    body = client.post(URL, json=BODY).json()
    condition = HydrolysisCondition(
        pathway=body["pathway"],
        stages=[{"ph": s["ph"], "temperature_c": s["temperature_c"], "time_min": s["time_min"]} for s in body["stages"]],
        enzyme_ratio_pct=1,
        protein_concentration_g_per_l=1,
    )
    args = condition.engine_arguments()
    args["dose"] = [[s["enzyme_ratio_pct"] / 100 * args["substrate_concentration"]] * len(s["enzymes"]) for s in body["stages"]]  # the ratio differs per stage in a design
    assert 100 * simulate_pathway(body["pathway"], SEQUENCE, **args).degree_of_hydrolysis == pytest.approx(body["predicted_dh_pct"], abs=1e-4)


def test_the_same_request_gives_the_same_design(client):
    assert client.post(URL, json=BODY).json()["stages"] == client.post(URL, json=BODY).json()["stages"]


def test_a_target_the_conditions_cannot_reach_is_not_a_hit_and_swaps_are_used_only_then(client):
    no_swaps = client.post(URL, json={**BODY, "pathway": "pepsin_only", "target_dh_pct": 60}).json()
    assert no_swaps["success"] is False and no_swaps["status"] != "hit" and no_swaps["edits"] == []
    with_swaps = client.post(URL, json={**BODY, "pathway": "pepsin_only", "target_dh_pct": 60, "max_edits": 2}).json()
    assert 1 <= len(with_swaps["edits"]) <= 2 and with_swaps["status"] == "target_above_reachable"
    edited = with_swaps["edited_sequence"]
    assert len(edited) == len(SEQUENCE) and all(SEQUENCE[e["position"] - 1] == e["from_residue"] != e["to_residue"] == edited[e["position"] - 1] for e in with_swaps["edits"])
    assert with_swaps["predicted_dh_pct"] > no_swaps["predicted_dh_pct"] - 1e-9


def test_the_sequence_is_cleaned_and_swaps_are_not_tried_when_conditions_suffice(client):
    spaced = " ".join([SEQUENCE[:70].lower(), SEQUENCE[70:]])
    assert client.post(URL, json={**BODY, "sequence": spaced, "max_edits": 3}).json()["edits"] == []


@pytest.mark.parametrize(
    "over",
    [
        {"sequence": "AXB" * 20},  # a non-standard residue
        {"sequence": "A"},
        {"sequence": "A" * (api.INVERSE_MAX_RESIDUES + 1)},
        {"pathway": "papain"},
        {"target_dh_pct": 0},
        {"target_dh_pct": 100},
        {"max_edits": 6},
        {"max_edits": -1},
        {"seed": 0},  # the search library reads 0 as a random seed, which would make the design differ between identical requests
        {"target_dh_pct": 30, "bounds": "x"},  # a field the engine does not use (MW cutoff, mass fraction, cost) is refused, not ignored
    ],
)
def test_a_bad_request_is_a_422(client, over):
    assert client.post(URL, json={**BODY, **over}).status_code == 422


def test_a_target_above_the_ceiling_with_no_swaps_is_answered_with_the_ceiling_before_any_search(client):
    ceiling = client.post(URL, json=BODY).json()["ceiling_dh_pct"]
    above = client.post(URL, json={**BODY, "target_dh_pct": ceiling + 5}).json()
    assert above["status"] == "target_above_reachable" and above["success"] is False and above["edits"] == []
    assert above["ceiling_dh_pct"] == pytest.approx(ceiling) and above["predicted_dh_pct"] == pytest.approx(ceiling)
    assert above["forward_model_calls"] < 2600  # the ceiling search only: the target search was not run

