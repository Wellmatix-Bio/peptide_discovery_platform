"""Module E for hydrolysates and the Modules D and F that read it, on a finished hydrolysate run: measurements, peptide lists and what they add up to, recorded through the routes."""

from __future__ import annotations

import gzip
import json

import pytest
from fastapi.testclient import TestClient

from backend.api_e2e import api
from food.b_digestion.hydrolysate.condition import HydrolysisCondition

GASTRIC = HydrolysisCondition(
    pathway="gastric_to_intestinal", stages=[dict(ph=2, temperature_c=37, time_min=60), dict(ph=7.5, temperature_c=37, time_min=120)], enzyme_ratio_pct=1, protein_concentration_g_per_l=50
)
HID = f"PRT-0001@{GASTRIC.id}"
JOB = "projects/local/locations/local/customJobs/h1"
BASE = f"/api/v1/jobs/food/{JOB}"
ASSESS = BASE + "/hydrolysate-production-assessment"
MARKER = "AVQVK"
CONCENTRATIONS = (0.5, 1, 2, 5, 10, 20, 40)


@pytest.fixture
def client(tmp_path, monkeypatch):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "results.json").write_text(json.dumps({"status": "success"}))
    (run_dir / "config.json").write_text(json.dumps({"conditions": [GASTRIC.model_dump()]}))
    (run_dir / "hydrolysates.jsonl").write_text(json.dumps({"id": HID}) + "\n")
    composition = {"id": HID, "stage_dh": [0.02, 0.19], "bond_probabilities": [], "copies": {"AVQVK": 1.0, "LQSGK": 1.0}}
    (run_dir / "hydrolysate_compositions.jsonl.gz").write_bytes(gzip.compress((json.dumps(composition) + "\n").encode()))
    monkeypatch.setattr(api, "_food_run_dir", lambda job_id: (job_id, str(run_dir)))
    return TestClient(api.app)


def m(lot, type_, value, unit="fraction", **extra):
    return {"candidate_id": HID, "lot_id": lot, "type": type_, "value": value, "unit": unit, "method": "bench", "material_type": "hydrolysate", **extra}


def step(lot, type_, value, process_step, unit="fraction", **extra):
    return m(lot, type_, value, unit, process_step=process_step, **({"basis": "dry"} if type_ == "process_mass" else {}), **extra)


def lot_measurements(lot, scale=1.0):
    """One lot whose streams close: 1 g in, 0.72 g out, 0.2 g pellet, 0.08 g lost in drying."""
    return [
        m(lot, "degree_of_hydrolysis", 20 * scale, "percent"),
        step(lot, "process_recovery", 0.8 * scale, "solubilization"),
        step(lot, "process_recovery", 0.9, "drying"),
        step(lot, "process_mass", 1.0, "input", "g"),
        step(lot, "process_mass", 0.72 * scale, "ingredient", "g"),
        step(lot, "process_mass", 0.2 * scale, "solubilization", "g"),
        step(lot, "process_mass", 0.08 * scale, "drying", "g"),
        m(lot, "composition", 0.8, "mass_fraction", analyte="protein", basis="dry"),
        m(lot, "composition", 0.05, "mass_fraction", analyte="moisture", basis="as_is"),
        m(lot, "composition", 0.06, "mass_fraction", analyte="ash", basis="dry"),
        m(lot, "marker_content", 12.0, "mg/g", analyte=MARKER, basis="dry"),
    ]


def glp1_series(lot, ec=5.0, concentrations=CONCENTRATIONS, viability=95, replicates=1, response=None):
    """GLP-1 readings that follow a logistic curve with half the response at `ec` mg/mL."""
    response = response or (lambda c: 10 + 90 / (1 + ec / c))
    rows = [
        m(
            lot, "glp1_secretion", response(c) + 0.3 * r, "pg/mL", conditions={"concentration": c, "concentration_unit": "mg/mL"},
            assay={"cell_model": "STC-1", "glp1_form": "active", "viability_pct": viability(c) if callable(viability) else viability},
        )
        for c in concentrations
        for r in range(replicates)
    ]
    controls = [
        {"role": "vehicle", "name": "vehicle", "value": 10.0, "unit": "pg/mL"},
        {"role": "vehicle", "name": "vehicle", "value": 10.2, "unit": "pg/mL"},
        {"role": "positive", "name": "forskolin", "value": 120.0, "unit": "pg/mL"},
    ]
    return {"kind": "glp1_assay", "measurements": rows, "controls": controls}


def post(client, body, expect=201):
    r = client.post(f"{BASE}/candidates/{HID}/assay-data", json=body)
    assert r.status_code == expect, r.text
    return r


def record(client, lot, scale=1.0, ec=5.0, **extra):
    post(client, {"measurements": lot_measurements(lot, scale), "kind": "hydrolysis_run", **extra})
    post(client, {**glp1_series(lot, ec), **extra})


def plist(client, lot, peptides, expect=201, **extra):
    entries = [{"sequence": s, "raw_intensity": a * 1000, "relative_abundance_percent": a, "charge": 2} for s, a in peptides]
    body = {"candidate_id": HID, "lot_id": lot, "method": "LCMS-1", "entries": entries, **extra}
    r = client.post(f"{BASE}/candidates/{HID}/peptide-lists", json=body)
    assert r.status_code == expect, r.text
    return r


def assess(client, **over):
    body = {
        "candidate_id": HID, "lot_id": "L1", "potency_spec": "glp1_activity", "available_mass_mg": 1000, "protein_price_per_g": 10,
        "enzyme_prices_per_g": {"pepsin": 100, "trypsin": 200, "chymotrypsin": 300}, "serving_mass_g": 2, "dissolving_volume_ml": 250, **over,
    }
    return client.post(ASSESS, json=body)


def batches(client, **params):
    r = client.get(f"{BASE}/assay-data-summary", params={"candidate_id": HID, **params})
    assert r.status_code == 200, r.text
    return r.json()["batches"]


def derived(client, name, **params):
    r = client.get(f"{BASE}/derived-values", params={"candidate_id": HID, **params})
    assert r.status_code == 200, r.text
    return [d for d in r.json()["derived"] if d["name"] == name]


# ---- Module E: what is stored and what it adds up to ---------------------------------------------------------------------------------


def test_a_test_data_run_of_three_lots_gives_m_sd_between_cv_and_high_confidence_and_stays_apart_from_real_data(client):
    for lot, scale in (("L1", 1.0), ("L2", 1.02), ("L3", 0.98)):
        post(client, {"measurements": [m(lot, "degree_of_hydrolysis", 20 * scale, "percent")], "is_test_data": True})
    post(client, {"measurements": [m("R1", "degree_of_hydrolysis", 30, "percent")]})
    rows = [b for b in batches(client) if b["type"] == "degree_of_hydrolysis"]
    test, real = [b for b in rows if b["test_data"]][0], [b for b in rows if not b["test_data"]][0]
    assert test["lot_count"] == 3 and test["mean"] == pytest.approx(20) and test["sd_between"] == pytest.approx(0.4) and test["cv"] == pytest.approx(0.02) and test["confidence"] == "HIGH"
    assert test["status"] == "pending_qc"
    assert real["lot_count"] == 1 and real["mean"] == 30 and real["confidence"] == "LOW" and set(real["per_lot"]) == {"R1"}  # real output carries nothing of the test run
    assert not [b for b in batches(client, include_test_data=False) if b["test_data"]]


def test_confidence_follows_the_lot_count_and_the_cv_limit(client):
    levels = []
    for lot, value in (("L1", 20), ("L2", 20.2), ("L3", 19.8)):
        post(client, {"measurements": [m(lot, "degree_of_hydrolysis", value, "percent")]})
        levels.append(batches(client)[0]["confidence"])
    assert levels == ["LOW", "MEDIUM", "HIGH"]
    post(client, {"measurements": [m("L4", "degree_of_hydrolysis", 60, "percent")]})
    last = batches(client)[0]
    assert last["confidence"] == "LOW" and last["note"] == "repeat measurement" and last["status"] == "flagged" and last["cv"] > 0.25


def test_replicates_are_averaged_per_lot_first_and_the_lot_means_are_what_the_batch_uses(client):
    post(client, {"measurements": [m("L1", "degree_of_hydrolysis", v, "percent") for v in (10, 10, 10, 10)] + [m("L2", "degree_of_hydrolysis", 20, "percent")]})
    row = batches(client)[0]
    assert row["mean"] == pytest.approx(15) and row["total_n"] == 5 and row["per_lot"]["L1"] == {"mean": 10, "sd": 0, "n": 4}  # pooled replicates would give 12


def test_failed_and_replaced_rows_never_appear_and_both_stay_in_the_history(client):
    post(client, {"measurements": [m("L1", "degree_of_hydrolysis", 20, "percent"), m("L1", "degree_of_hydrolysis", 99, "percent", qc_status="failed")]})
    entries = client.get(f"{BASE}/assay-data", params={"peptide_id": HID}).json()["entries"]
    original = next(x for e in entries for x in e["experiment"]["measurements"] if x["value"] == 20)
    post(client, {"measurements": [m("L1", "degree_of_hydrolysis", 22, "percent", replaces=original["measurement_id"])]})
    row = batches(client)[0]
    assert row["total_n"] == 1 and row["mean"] == 22 and row["excluded_failed_count"] == 1 and len(row["measurement_ids"]) == 1
    history = client.get(f"{BASE}/assay-data", params={"peptide_id": HID}).json()["entries"]
    assert {x["value"] for e in history for x in e["experiment"]["measurements"]} == {20, 99, 22}


def test_a_digestion_state_entered_wrongly_can_be_corrected(client):
    post(client, {"measurements": [m("L1", "marker_content", 12, "mg/g", analyte=MARKER, basis="dry", conditions={"digestion_state": "before"})]})
    wrong = client.get(f"{BASE}/assay-data", params={"peptide_id": HID}).json()["entries"][0]["experiment"]["measurements"][0]["measurement_id"]
    post(client, {"measurements": [m("L1", "marker_content", 12, "mg/g", analyte=MARKER, basis="dry", conditions={"digestion_state": "after"}, replaces=wrong)]})
    (row,) = [b for b in batches(client) if b["type"] == "marker_content"]
    assert row["conditions"]["digestion_state"] == "after" and row["total_n"] == 1


def test_rows_with_different_conditions_basis_analyte_or_step_are_never_merged(client):
    post(client, {"measurements": [
        m("L1", "composition", 0.8, "mass_fraction", analyte="protein", basis="dry"), m("L1", "composition", 0.7, "mass_fraction", analyte="protein", basis="as_is"),
        m("L1", "composition", 0.06, "mass_fraction", analyte="ash", basis="dry"),
        step("L1", "process_recovery", 0.8, "solubilization"), step("L1", "process_recovery", 0.9, "drying"),
        m("L1", "stability", 90, "percent_remaining", conditions={"temperature_c": 25}), m("L1", "stability", 70, "percent_remaining", conditions={"temperature_c": 40}),
    ]})
    rows = batches(client)
    assert len([r for r in rows if r["type"] == "composition"]) == 3 and len([r for r in rows if r["type"] == "process_recovery"]) == 2 and len([r for r in rows if r["type"] == "stability"]) == 2


def test_a_missing_loss_stream_leaves_the_closure_null_not_100(client):
    post(client, {"measurements": [step("L1", "process_mass", 1.0, "input", "g"), step("L1", "process_mass", 0.7, "ingredient", "g"), step("L1", "process_mass", 0.2, "solubilization", "g")]})
    assert derived(client, "mass_balance_closure")[0]["per_lot"]["L1"] is None and assess(client).json()["mass_balance"]["closure_percent"]["value"] is None
    post(client, {"measurements": [step("L1", "process_mass", 0.1, "drying", "g")]})
    assert derived(client, "mass_balance_closure")[0]["per_lot"]["L1"] == pytest.approx(1.0)


def test_an_upload_whose_streams_exceed_the_input_is_refused_naming_the_lot(client):
    post(client, {"measurements": [step("L7", "process_mass", 1.0, "input", "g"), step("L7", "process_mass", 0.9, "ingredient", "g")]})
    r = post(client, {"measurements": [step("L7", "process_mass", 0.2, "solubilization", "g")]}, expect=422)
    assert "lot L7" in r.text and "exceeds the input" in r.text
    post(client, {"measurements": [step("L7", "process_mass", 0.14, "solubilization", "g")]})  # 1.04 g out of 1 g: within the 5 % tolerance


def test_removed_types_and_unfinished_records_are_refused_with_a_clear_error(client):
    purity = {"candidate_id": HID, "lot_id": "L1", "type": "purity", "value": 0.9, "unit": "mass_fraction", "method": "HPLC"}
    assert "purified-peptide measurement" in post(client, {"measurements": [purity]}, expect=422).text
    assert "purified-peptide measurement" in post(client, {"measurements": [{**purity, "type": "release_efficiency", "unit": "fraction"}]}, expect=422).text
    for bad in (
        m("L1", "process_recovery", 0.8),  # needs process_step
        step("L1", "process_recovery", 0.8, "input"),  # input is not a recovery step
        m("L1", "composition", 0.8, "mass_fraction", basis="dry"),  # needs analyte
        m("L1", "composition", 0.8, "mass_fraction", analyte="sugar", basis="dry"),
        m("L1", "composition", 0.8, "mass_fraction", analyte="protein"),  # needs basis
        m("L1", "marker_content", 5, "mg/g", analyte="AVQVB", basis="dry"),
        m("L1", "contaminant_level", 5, "ppm"),  # needs analyte
        {**m("L1", "degree_of_hydrolysis", 20, "percent"), "material_type": "peptide"},
    ):
        post(client, {"measurements": [bad]}, expect=422)
    implicit = {k: v for k, v in m("L1", "degree_of_hydrolysis", 20, "percent").items() if k != "material_type"}
    post(client, {"measurements": [implicit]})  # a hydrolysate-only type is a hydrolysate's without saying so


def test_a_measurement_without_operator_or_time_takes_the_experiments(client):
    post(client, {"operator": "Hazara", "measurements": [m("L1", "degree_of_hydrolysis", 20, "percent")]})
    stored = client.get(f"{BASE}/assay-data").json()["entries"][0]["experiment"]
    assert stored["measurements"][0]["operator"] == "Hazara" and stored["measurements"][0]["performed_at"] == stored["performed_at"]


def test_glp1_gives_an_ec50_from_five_concentrations_and_otherwise_the_minimum_effective_concentration(client):
    post(client, glp1_series("L1", ec=5.0))
    ec = derived(client, "effective_concentration")[0]
    assert ec["variant"] == "EC50" and ec["unit"] == "mg/mL" and ec["per_lot"]["L1"] == pytest.approx(5.0, rel=1e-3)
    assert ec["fits"]["L1"]["r_squared"] > 0.999 and ec["fits"]["L1"]["n_concentrations"] == 7
    flat = {1: 9.7, 5: 9.9, 25: 60.0}
    post(client, glp1_series("L2", concentrations=(1, 5, 25), replicates=3, response=lambda c: flat[c]))  # three concentrations: no curve
    mec = [d for d in derived(client, "effective_concentration") if d["variant"] == "minimum_effective_concentration"][0]
    assert mec["per_lot"]["L2"] == 25 and mec["fits"]["L2"]["alpha"] == 0.05 and mec["method"].startswith("lowest concentration significantly above the vehicle")


def test_the_effective_concentration_always_says_why_it_has_no_value(client):
    ec = lambda lot: assess(client, lot_id=lot).json()["potency"]["effective_concentration"]  # noqa: E731
    assert ec("L1")["measured"]["mean"] is None and ec("L1")["why_not"] == "no GLP-1 measurements"
    post(client, glp1_series("L9", concentrations=(1, 5, 25)))  # a lot with data, and a real/test split
    post(client, {**glp1_series("L1", concentrations=(1, 5, 25)), "is_test_data": True})
    why = ec("L1")["why_not"]
    assert why.startswith("no GLP-1 measurements for lot L1 in real data") and "lot L9 (real data)" in why and "lot L1 (TEST DATA)" in why  # where the rows are
    post(client, glp1_series("L2", concentrations=(0.1, 0.3, 1)))  # three concentrations, one reading each
    why = ec("L2")["why_not"]
    assert "needs >= 5 concentrations for an EC50 (have 3)" in why and "needs replicate readings per concentration for the minimum effective concentration (have 1)" in why
    post(client, glp1_series("L3", viability=60))
    assert "viability below threshold (80 %) at: 0.5, 1, 2, 5, 10, 20, 40 mg/mL" in ec("L3")["why_not"]
    post(client, {**glp1_series("L4"), "controls": []})
    assert ec("L4")["why_not"].startswith("controls missing or QC failed")
    flat = lambda c: 9.7  # noqa: E731
    post(client, glp1_series("L5", concentrations=(1, 5, 25), replicates=3, response=flat))
    assert "no concentration significantly above vehicle" in ec("L5")["why_not"] and "needs >= 5 concentrations for an EC50 (have 3)" in ec("L5")["why_not"]
    post(client, glp1_series("L6", ec=5.0, replicates=3))  # 7 concentrations, 3 replicates each, viable, controls given
    got = ec("L6")
    assert got["derivation"] == "EC50" and got["why_not"] is None and got["method"].startswith("4-parameter logistic") and len(got["source_ids"]) == 21
    post(client, glp1_series("L7", concentrations=(1, 5, 25), replicates=3, response=lambda c: {1: 9.7, 5: 9.9, 25: 60.0}[c]))
    got = ec("L7")
    assert got["derivation"] == "minimum_effective_concentration" and got["measured"]["mean"] == 25 and "Dunnett" in got["method"]


def test_a_series_without_enough_viable_concentrations_or_without_controls_gives_no_ec50(client):
    post(client, glp1_series("L3", viability=lambda c: 60 if c >= 10 else 95, replicates=3, response=lambda c: 9.7 if c < 5 else 60.0))  # four concentrations keep their cells
    rows = derived(client, "effective_concentration")
    assert [d["variant"] for d in rows] == ["minimum_effective_concentration"] and rows[0]["per_lot"]["L3"] == 5
    post(client, {**glp1_series("L4"), "controls": []})
    assert all(d["per_lot"].get("L4") is None for d in derived(client, "effective_concentration"))  # no controls: no value


def test_an_ec50_outside_the_tested_range_or_from_a_flat_series_is_not_accepted(client):
    post(client, glp1_series("L1", ec=500.0, replicates=3))  # the curve half-way point lies far beyond the 0.5 to 40 mg/mL tested
    got = assess(client, lot_id="L1").json()["potency"]["effective_concentration"]
    assert got["derivation"] == "minimum_effective_concentration" and got["measured"]["mean"] == 40  # only the top concentration reaches 1.5 x the vehicle (the readings rise from 10 to 16.7)
    post(client, glp1_series("L2", replicates=3, response=lambda c: 10.1))
    got = assess(client, lot_id="L2").json()["potency"]["effective_concentration"]
    assert got["measured"]["mean"] is None and "no response" in got["why_not"]


def test_the_minimum_effective_concentration_needs_one_and_a_half_times_the_vehicle(client):
    series = {1: 10.1, 5: 12.5, 25: 40.0}  # vehicle mean 10.1: 5 mg/mL is significant but only 1.24 x
    post(client, glp1_series("L1", concentrations=(1, 5, 25), replicates=3, response=lambda c: series[c]))
    assert derived(client, "effective_concentration")[0]["per_lot"]["L1"] == 25


def test_marker_retention_is_the_content_after_digestion_over_the_content_before(client):
    post(client, {"measurements": [
        m("L1", "marker_content", 12, "mg/g", analyte=MARKER, basis="dry", conditions={"digestion_state": "before"}),
        m("L1", "marker_content", 3, "mg/g", analyte=MARKER, basis="dry", conditions={"digestion_state": "after"}),
    ]})
    row = derived(client, "marker_retention")[0]
    assert row["variant"] == MARKER and row["per_lot"]["L1"] == pytest.approx(0.25) and row["label"] == "MEASURED" and len(row["source_ids"]["L1"]) == 2


def test_peptide_lists_stay_observed_and_lots_are_compared_by_cosine_similarity(client):
    plist(client, "L1", [("AVQVK", 50), ("LQSGK", 50)])
    plist(client, "L2", [("AVQVK", 50), ("LQSGK", 50)])
    plist(client, "L3", [("WWWWW", 100)])
    plist(client, "L4", [("AVQVK", 100)], is_test_data=True)
    real = [d for d in derived(client, "fingerprint_similarity", include_test_data=True) if not d["test_data"]][0]
    assert real["label"] == "OBSERVED" and real["lot_count"] == 3 and real["minimum"] == 0 and real["mean"] == pytest.approx(1 / 3) and real["confidence"] == "HIGH"
    assert len(client.get(f"{BASE}/peptide-lists", params={"lot_id": "L1"}).json()["peptide_lists"]) == 1
    summary = assess(client).json()["fingerprint"]
    assert [lot["lot_id"] for lot in summary["lots"]] == ["L1", "L2", "L3"] and summary["min_cosine"] == 0  # test data is left out


def test_bad_peptide_lists_are_refused(client):
    plist(client, "L1", [("AVQVK", 70), ("LQSGK", 60)], expect=422)  # more than 100 %
    plist(client, "L1", [("AVQVK", 50)], expect=422)  # less than 100 %
    plist(client, "L1", [("AVQVKB", 100)], expect=422)
    entry = {"sequence": "AVQVK", "raw_intensity": 1, "relative_abundance_percent": 100, "charge": 2}
    r = client.post(f"{BASE}/candidates/PRT-0001@C-0/peptide-lists", json={"candidate_id": HID, "lot_id": "L1", "method": "x", "entries": [entry]})
    assert r.status_code == 422


def test_measured_against_predicted_shows_both_and_flags_only_the_prediction_method(client):
    post(client, {"measurements": [m("L1", "degree_of_hydrolysis", 20, "percent")]})
    get = lambda: client.get(f"{BASE}/reconciliation", params={"candidate_id": HID}).json()  # noqa: E731
    r = get()["scalars"][0]
    assert [v["label"] for v in r["values"]] == ["MEASURED", "PREDICTED"] and r["used"] == "MEASURED" and r["error"] == pytest.approx(1.0)
    assert r["relative_error"] == pytest.approx(0.05) and r["gap_flag"] is False
    post(client, {"measurements": [m("L2", "degree_of_hydrolysis", 60, "percent")]})  # M = 40 against 19: 0.525
    far = get()["scalars"][0]
    assert far["relative_error"] == pytest.approx(abs(40 - 19) / 40) and far["gap_flag"] is True
    plist(client, "L1", [("AVQVK", 60), ("WWWWW", 40)])
    peptides = get()["peptides"][0]
    status = {p["sequence"]: p["status"] for p in peptides["peptides"]}
    assert status == {"AVQVK": "confirmed", "WWWWW": "unexpected", "LQSGK": "not_observed"} and peptides["explained_share"] == pytest.approx(0.6)
    assert client.get(f"{BASE}/reconciliation", params={"candidate_id": "PRT-0009@C-0"}).status_code == 404


# ---- Module D --------------------------------------------------------------------------------------------------------------------


def test_the_yield_chain_balance_composition_potency_and_cost_follow_the_measurements(client):
    record(client, "L1")
    body = assess(client).json()

    assert body["degree_of_hydrolysis"]["measured_percent"]["mean"] == 20 and body["degree_of_hydrolysis"]["predicted_percent"] == pytest.approx(19)
    assert body["degree_of_hydrolysis"]["predicted_basis"] == "PREDICTED"
    chain = body["yield_chain"]
    assert chain["fractionation"] == "not_applied" and chain["fractionation_recovery"]["mean"] == 1.0 and chain["fractionation_recovery"]["basis"] is None
    assert chain["overall_yield_g_per_g"]["value"] == pytest.approx(0.72) and chain["dry_ingredient_mg"]["value"] == pytest.approx(720)
    balance = body["mass_balance"]
    assert balance["closure_percent"]["value"] == pytest.approx(100) and balance["unaccounted_percent"]["value"] == pytest.approx(0)
    assert balance["input_g"]["mean"] == 1.0 and balance["retentate_g"]["basis"] is None
    assert body["composition"]["protein_content"]["mean"] == 0.8 and body["composition"]["added_salt"]["basis"] is None  # no measurement and no estimate: unknown
    assert body["potency"]["value"]["value"] == pytest.approx(200, rel=1e-3) and body["potency"]["effective_concentration"]["derivation"] == "EC50"
    assert body["serving"]["resulting_mg_per_ml"] == pytest.approx(8) and body["serving"]["effective_concentration_mg_per_ml"] == pytest.approx(5, rel=1e-3)
    assert "Indicative only" in body["serving"]["note"]
    cost = body["cost"]
    assert cost["scope"] == "materials cost only (protein + enzyme)" and cost["protein"]["value"] == pytest.approx(10)
    assert cost["enzyme_mass_g"]["value"] == pytest.approx(0.03) and cost["enzyme"]["value"] == pytest.approx(6) and cost["total"]["value"] == pytest.approx(16)
    assert cost["per_g_dry_ingredient"]["value"] == pytest.approx(16 / 0.72) and cost["per_effective_dose"]["value"] == pytest.approx(2 * 16 / 0.72)


def test_the_marker_content_is_the_one_before_digestion_and_the_cost_per_dose_needs_an_effective_concentration(client):
    post(client, {"measurements": [
        m("L1", "marker_content", 12, "mg/g", analyte=MARKER, basis="dry", conditions={"digestion_state": "before"}),
        m("L1", "marker_content", 3, "mg/g", analyte=MARKER, basis="dry", conditions={"digestion_state": "after"}),
    ]})
    record_lot = lot_measurements("L1")[:-1]  # the lot's other measurements, without its own marker row
    post(client, {"measurements": record_lot, "kind": "hydrolysis_run"})
    plist(client, "L1", [(MARKER, 60.0), ("LQSGK", 40.0)])
    body = assess(client, potency_spec="marker_peptide", marker_peptide=MARKER).json()
    assert body["potency"]["value"]["value"] == 12 and not [n for n in body["notes"] if n.startswith("marker_content")]
    assert body["cost"]["per_g_dry_ingredient"]["value"] is not None and body["cost"]["per_effective_dose"]["value"] is None  # no GLP-1 series: no effective concentration
    assert "cost per effective dose: no effective concentration" in body["notes"]


def test_what_is_not_measured_is_unknown_and_an_estimate_is_labelled_assumed(client):
    body = assess(client, added_salt_estimate=0.03).json()
    assert body["yield_chain"]["overall_yield_g_per_g"]["value"] is None and body["mass_balance"]["closure_percent"]["value"] is None
    assert body["cost"]["total"]["value"] == pytest.approx(16) and body["cost"]["per_g_dry_ingredient"]["value"] is None
    assert body["composition"]["added_salt"] == {"mean": 0.03, "sd": None, "n": 0, "conditions": None, "basis": "ASSUMED"} and body["composition"]["residual_enzyme"]["basis"] is None
    record(client, "L1")  # a measurement wins over the estimate
    post(client, {"measurements": [m("L1", "composition", 0.04, "mass_fraction", analyte="salt", basis="dry"), m("L1", "contaminant_level", 2000, "ppm", analyte="residual_enzyme")]})
    got = assess(client, added_salt_estimate=0.03, residual_enzyme_estimate=0.5).json()["composition"]
    assert got["added_salt"]["basis"] == "MEASURED" and got["residual_enzyme"]["mean"] == pytest.approx(0.002) and got["residual_enzyme"]["basis"] == "MEASURED"


def test_fractionation_is_applied_or_not_and_a_missing_value_is_never_read_as_skipped(client):
    post(client, {"measurements": [
        m("LF", "degree_of_hydrolysis", 20, "percent"), step("LF", "process_recovery", 0.8, "solubilization"), step("LF", "process_recovery", 0.9, "drying"),
        step("LF", "process_mass", 1.0, "input", "g"), step("LF", "process_mass", 0.432, "ingredient", "g"), step("LF", "process_mass", 0.2, "solubilization", "g"), step("LF", "process_mass", 0.05, "drying", "g"),
    ]})
    skipped = assess(client, lot_id="LF").json()["yield_chain"]  # not applied: counted as 1, and what rests on that is ASSUMED
    assert skipped["fractionation_status"] == "not applied (counted as 1)" and skipped["overall_yield_g_per_g"]["value"] == pytest.approx(0.72)
    assert skipped["soluble_hydrolysate_mg"]["basis"] == "MEASURED" and skipped["fraction_kept_mg"]["basis"] == "ASSUMED" and skipped["dry_ingredient_mg"]["basis"] == "ASSUMED" and skipped["overall_yield_g_per_g"]["basis"] == "ASSUMED"
    body = assess(client, lot_id="LF", fractionation_applied=True).json()  # applied with no value: not measured, the chain stays unknown
    chain = body["yield_chain"]
    assert chain["fractionation_status"] == "not measured" and chain["fractionation_recovery"]["mean"] is None and chain["overall_yield_g_per_g"]["value"] is None
    assert chain["fraction_kept_mg"]["value"] is None and chain["dry_ingredient_mg"]["value"] is None and body["mass_balance"]["closure_percent"]["value"] is None
    post(client, {"measurements": [step("LF", "process_recovery", 0.6, "fractionation"), step("LF", "process_mass", 0.3, "fractionation", "g")]})
    body = assess(client, lot_id="LF", fractionation_applied=True).json()
    chain = body["yield_chain"]
    assert chain["fractionation_status"] == "measured" and chain["overall_yield_g_per_g"]["value"] == pytest.approx(0.432) and body["mass_balance"]["closure_percent"]["value"] == pytest.approx(98.2)
    assert chain["fraction_kept_mg"]["basis"] == "MEASURED" and chain["dry_ingredient_mg"]["basis"] == "MEASURED"
    assert derived(client, "yield_chain", fractionation_applied=True)[0]["per_lot"]["LF"] == pytest.approx(0.432)
    again = assess(client, lot_id="LF").json()["yield_chain"]  # entered values are not used when the step is said not to be applied
    assert again["fractionation_status"] == "not applied (counted as 1)" and again["overall_yield_g_per_g"]["value"] == pytest.approx(0.72)


def test_the_marker_peptide_must_have_been_observed_in_the_lot(client):
    record(client, "L1")
    body = assess(client, potency_spec="marker_peptide", marker_peptide=MARKER).json()
    assert body["potency"]["marker_observed"] is False and body["potency"]["value"]["value"] is None and any("not observed" in n for n in body["notes"])
    plist(client, "L1", [(MARKER, 60), ("LQSGK", 40)])
    body = assess(client, potency_spec="marker_peptide", marker_peptide=MARKER).json()
    assert body["potency"]["marker_observed"] is True and body["potency"]["value"]["value"] == 12 and body["potency"]["unit"] == "mg/g"
    assert assess(client, potency_spec="marker_peptide").status_code == 422 and assess(client, marker_peptide=MARKER).status_code == 422  # the marker goes with its spec


def test_batch_variability_needs_three_independent_batches(client):
    record(client, "L1")
    assert assess(client).json()["batches"]["overall_yield_g_per_g"]["status"] == "not_reproducible_repeat_batches_needed"
    record(client, "L2", scale=1.02)
    two = assess(client).json()["batches"]
    assert two["overall_yield_g_per_g"]["status"] == "preliminary" and two["overall_yield_g_per_g"]["n_batches"] == 2
    record(client, "L3", scale=0.98)
    three = assess(client).json()["batches"]
    assert three["overall_yield_g_per_g"]["status"] == "reproducible" and three["overall_yield_g_per_g"]["cv"] < 0.25
    assert three["degree_of_hydrolysis_percent"]["mean"] == pytest.approx(20)
    record(client, "L4", scale=0.3, ec=25)  # one batch far off: the spread passes the limit
    assert assess(client).json()["batches"]["potency"]["status"] == "not_reproducible_cv_above_limit"


def test_bad_input_is_refused(client):
    assert assess(client, candidate_id="PRT-0009@C-0").status_code == 404
    assert assess(client, enzyme_prices_per_g={"papain": 5}).status_code == 422
    assert assess(client, experiment_id="EXP-none").status_code == 422
    assert client.get(f"{BASE}/assay-data-summary", params={"candidate_id": HID, "lot_id": "L1"}).status_code == 200


# ---- Module F for hydrolysates ----------------------------------------------------------------------------------------------------

FORMULATE = BASE + "/hydrolysate-formulation-assessment"


def formulate(client, **over):
    body = {"candidate_id": HID, "lot_id": "L1", "potency_spec": "glp1_activity", "serving_mass_g": 2, "dissolving_volume_ml": 250, **over}
    r = client.post(FORMULATE, json=body)
    assert r.status_code == 200, r.text
    return r.json()


def row(body, item, form):
    found = [r for r in body["rows"] if r["item"] == item and r["form"] == form]
    assert len(found) == 1, (item, form, len(found))
    return found[0]


def test_the_dose_is_the_main_constraint_and_a_tablet_serving_can_be_impractical(client):
    record(client, "L1")
    body = formulate(client, fill_mass_mg=500, max_units_per_serving=3)
    units = row(body, "units_per_serving", "tablet_capsule")
    assert units["value"] == pytest.approx(4) and units["source"] == "ASSUMED" and units["status"] == "flagged" and units["flag"] == "impractical: 4 units per serving, above the limit of 3"
    assert row(body, "fill_mass", "tablet_capsule")["source"] == "ASSUMED" and row(body, "serving_mass", "powder_sachet")["value"] == 2
    assert any("powder/sachet or ready-to-drink" in n for n in body["notes"]) and any("Ready-to-drink needs extra stability" in n for n in body["notes"])
    drink = row(body, "resulting_mg_per_ml", "ready_to_drink")
    assert drink["value"] == pytest.approx(8) and drink["source"] == "ASSUMED" and drink["derived"] is True and units["source"] == drink["source"]  # both rest on the user's serving
    assert not [r for r in body["rows"] if r["item"] == "units_per_serving" and r["form"] != "tablet_capsule"]
    margin = row(body, "dose_margin", "ready_to_drink")  # resulting 8 mg/mL over an effective concentration of 5 mg/mL
    assert margin["value"] == pytest.approx(1.6, rel=1e-3) and margin["source"] == "ASSUMED" and "Indicative only" in margin["note"]
    ok = formulate(client, fill_mass_mg=500, max_units_per_serving=4)
    assert row(ok, "units_per_serving", "tablet_capsule")["flag"] is None and row(ok, "units_per_serving", "tablet_capsule")["status"] == "assumed"
    unknown = formulate(client)  # no fill mass: unknown, with the reason
    assert row(unknown, "units_per_serving", "tablet_capsule")["source"] == "UNKNOWN" and row(unknown, "units_per_serving", "tablet_capsule")["reason"] == "fill_mass_mg not given"
    bare = formulate(client, serving_mass_g=None, dissolving_volume_ml=None)
    assert row(bare, "dose_margin", "ready_to_drink")["reason"].startswith("serving_mass_g not given; dissolving_volume_ml not given") and row(bare, "marker_per_serving", "powder_sachet")["source"] == "UNKNOWN"
    plist(client, "L1", [(MARKER, 60), ("LQSGK", 40)])
    per_serving = row(formulate(client, potency_spec="marker_peptide", marker_peptide=MARKER), "marker_per_serving", "powder_sachet")  # 12 mg/g of the marker x 2 g
    assert per_serving["value"] == pytest.approx(24) and per_serving["unit"] == "mg" and per_serving["source"] == "ASSUMED" and per_serving["basis"] == "dry"


def test_composition_and_potency_come_from_the_lot_the_degree_of_hydrolysis_is_context_and_purity_is_gone(client):
    record(client, "L1")
    body = formulate(client, added_salt_estimate=0.03)
    protein = row(body, "protein", "powder_sachet")
    assert protein["value"] == 0.8 and protein["source"] == "MEASURED" and protein["variant"] == "protein" and protein["basis"] == "dry" and row(body, "moisture", "powder_sachet")["basis"] == "as_is"
    salt = row(body, "salt", "powder_sachet")
    assert salt["source"] == "ASSUMED" and salt["value"] == 0.03 and salt["unit"] == "mass_fraction" and salt["basis"] == "dry" and row(body, "residual_enzyme", "powder_sachet")["source"] == "UNKNOWN"
    assert row(body, "potency", "tablet_capsule")["value"] == pytest.approx(200, rel=1e-3) and row(body, "potency", "tablet_capsule")["variant"] == "glp1_activity"
    ec = row(body, "effective_concentration", "powder_sachet")
    assert ec["variant"] == "EC50" and ec["source"] == "MEASURED" and ec["derived"] is True and ec["value"] == pytest.approx(5, rel=1e-3)
    bitter = row(body, "bitterness", "ready_to_drink")
    assert bitter["emphasis"] == "high" and bitter["source"] == "UNKNOWN" and bitter["status"] == "not_started" and bitter["test_needed"].startswith("bitterness (panel_score)")  # a measured DH is not a measured bitterness
    assert not [r for r in body["rows"] if r["item"] in ("degree_of_hydrolysis", "purity")]
    assert "higher degree of hydrolysis tends to increase bitterness" in body["context"]["bitterness"] and "measured 20 %" in body["context"]["bitterness"] and "predicted 19 %" in body["context"]["bitterness"]


def test_every_attribute_has_a_row_and_an_unmeasured_one_says_which_test_is_needed(client):
    body = formulate(client, tests_needed={"odor": "sniff test"})
    items = lambda form: {r["item"] for r in body["rows"] if r["form"] == form}  # noqa: E731
    everywhere = {"stability", "hygroscopicity", "water_activity", "odor", "content_uniformity", "microbial_count", "contaminant_level"}
    assert everywhere <= items("powder_sachet") and everywhere <= items("tablet_capsule") and everywhere <= items("ready_to_drink")
    assert {"powder_flow", "dissolution_time", "marker_survival", "digestion_fingerprint_shift"} <= items("tablet_capsule") and {"solubility", "turbidity", "bitterness"} <= items("ready_to_drink")
    for r in body["rows"]:
        if r["source"] == "UNKNOWN" and r["item"] not in ("serving_mass", "fill_mass", "units_per_serving", "resulting_mg_per_ml", "dose_margin", "marker_per_serving", "effective_concentration", "potency", "salt", "residual_enzyme"):
            assert r["confidence"] == "NONE" and r["status"] == "not_started" and r["test_needed"], r["item"]
    assert row(body, "odor", "powder_sachet")["test_needed"] == "sniff test" and "(unitless, 0 to 1)" in row(body, "water_activity", "powder_sachet")["test_needed"]
    assert "(mg/mL) at the drink's pH" in row(body, "solubility", "ready_to_drink")["test_needed"] and "(NTU)" in row(body, "turbidity", "ready_to_drink")["test_needed"]
    post(client, {"measurements": [m("L1", "water_activity", 0.4, "unitless"), m("L1", "turbidity", 3.0, "NTU", conditions={"ph": 3.5}), m("L1", "powder_flow", 35, "degrees")]})
    body = formulate(client)
    assert row(body, "water_activity", "tablet_capsule")["value"] == 0.4 and row(body, "turbidity", "powder_sachet")["conditions"]["ph"] == 3.5 and row(body, "powder_flow", "tablet_capsule")["value"] == 35
    post(client, {"measurements": [m("L1", "water_activity", 1.4, "unitless")]}, expect=422)
    post(client, {"measurements": [m("L1", "powder_flow", 95, "degrees")]}, expect=422)


def test_confidence_follows_the_lot_count_of_module_d(client):
    for lot, scale in (("L1", 1.0), ("L2", 1.02), ("L3", 0.98)):
        post(client, {"measurements": [m(lot, "water_activity", 0.4 * scale, "unitless")]})
        assert row(formulate(client), "water_activity", "powder_sachet")["confidence"] == {"L1": "LOW", "L2": "MEDIUM", "L3": "HIGH"}[lot]
    post(client, {"measurements": [m("L4", "water_activity", 0.9, "unitless")]})
    four = row(formulate(client), "water_activity", "powder_sachet")  # four lots that do not agree: LOW, flagged, asks for a repeat (Module E's rule)
    assert (four["confidence"], four["status"], four["test_needed"], four["n_lots"]) == ("LOW", "flagged", "repeat the measurement", 4)


def test_a_rows_own_replicates_do_not_flag_it_only_the_spread_between_lots_does(client):
    for lot in ("L1", "L2", "L3"):
        post(client, {"measurements": [m(lot, "turbidity", v, "NTU", product_form="ready_to_drink", qc_status="passed") for v in (7.0, 10.0, 13.0)]})  # replicates scatter by 0.3, the lots do not
    turbidity = row(formulate(client), "turbidity", "ready_to_drink")
    assert turbidity["spread"] > 0.25 and (turbidity["confidence"], turbidity["status"], turbidity["test_needed"]) == ("HIGH", "measured", None)


def test_marker_survival_and_the_fingerprint_shift_after_simulated_digestion_are_derived(client):
    unmeasured = formulate(client)
    assert row(unmeasured, "digestion_fingerprint_shift", "tablet_capsule")["source"] == "UNKNOWN" and row(unmeasured, "marker_survival", "tablet_capsule")["source"] == "UNKNOWN"
    plist(client, "L1", [("AVQVK", 50), ("LQSGK", 50)], digestion_state="before")
    plist(client, "L1", [("AVQVK", 50), ("WWWWW", 50)], digestion_state="after")
    shift = row(formulate(client), "digestion_fingerprint_shift", "tablet_capsule")
    assert shift["source"] == "MEASURED" and shift["derived"] is True and shift["value"] == pytest.approx(0.5) and shift["unit"] == "cosine"
    post(client, {"measurements": [
        m("L1", "marker_content", 12, "mg/g", analyte=MARKER, basis="dry", conditions={"digestion_state": "before"}),
        m("L1", "marker_content", 6, "mg/g", analyte=MARKER, basis="dry", conditions={"digestion_state": "after"}),
    ]})
    survival = row(formulate(client, potency_spec="marker_peptide", marker_peptide=MARKER), "marker_survival", "tablet_capsule")
    assert survival["source"] == "MEASURED" and survival["derived"] is True and survival["value"] == pytest.approx(0.5) and survival["variant"] == MARKER
    lots = assess(client).json()["fingerprint"]["lots"]
    assert [lot["lot_id"] for lot in lots] == ["L1"] and lots[0]["n_runs"] == 1  # Module D's batch fingerprint takes the list before digestion only


def test_hydrolysate_formulation_refuses_bad_input(client):
    assert client.post(FORMULATE, json={"candidate_id": "PRT-0009@C-0", "lot_id": "L1", "potency_spec": "glp1_activity"}).status_code == 404
    assert client.post(FORMULATE, json={"candidate_id": HID, "lot_id": "L1", "potency_spec": "marker_peptide"}).status_code == 422
    assert client.post(FORMULATE, json={"candidate_id": HID, "lot_id": "L1", "potency_spec": "glp1_activity", "tests_needed": {"hygroscopicity": "x"}}).status_code == 422


# ---- one data set at a time, and the measured degree of hydrolysis against the predicted ------------------------------------------------


def test_real_and_test_data_are_never_mixed_in_a_view(client):
    post(client, {"measurements": lot_measurements("L1"), "is_test_data": True})
    real = assess(client).json()
    assert real["request"]["test_data"] is False and real["degree_of_hydrolysis"]["measured_percent"]["mean"] is None and real["yield_chain"]["overall_yield_g_per_g"]["value"] is None
    test = assess(client, test_data=True).json()
    assert test["request"]["test_data"] is True and test["degree_of_hydrolysis"]["measured_percent"]["mean"] == 20 and test["yield_chain"]["overall_yield_g_per_g"]["value"] == pytest.approx(0.72)
    assert formulate(client, added_salt_estimate=0.03)["test_data"] is False and row(formulate(client), "protein", "powder_sachet")["source"] == "UNKNOWN"
    badged = formulate(client, test_data=True)
    protein = row(badged, "protein", "powder_sachet")
    assert badged["test_data"] is True and protein["value"] == 0.8 and protein["is_test_data"] is True
    post(client, {"measurements": [m("R1", "composition", 0.7, "mass_fraction", analyte="protein", basis="dry")]})  # a real row of another lot does not leak into the test view
    assert row(formulate(client, test_data=True), "protein", "powder_sachet")["n_lots"] == 1


def test_the_measured_degree_of_hydrolysis_is_set_against_the_predicted_and_only_the_prediction_is_flagged(client):
    for measured, error, relative, flagged in ((12, -7, 7 / 12, True), (24, 5, 5 / 24, False)):  # the simulation predicts 19
        post(client, {"measurements": [m(f"D{measured}", "degree_of_hydrolysis", measured, "percent")]})
        dh = assess(client, lot_id=f"D{measured}").json()["degree_of_hydrolysis"]
        assert dh["measured_percent"]["mean"] == measured and dh["error_points"] == pytest.approx(error) and dh["relative_error"] == pytest.approx(relative)
        assert dh["gap_threshold"] == 0.25 and dh["gap_threshold_status"] == "default, review"
        assert (dh["prediction_flag"] == "prediction differs from measurement") is flagged
    assert assess(client, lot_id="none").json()["degree_of_hydrolysis"]["error_points"] is None


def test_the_cost_items_say_how_the_enzyme_mass_was_derived(client):
    cost = assess(client).json()["cost"]
    assert cost["enzymes"][0]["derivation"] == "0.01 g = enzyme-to-substrate ratio 1:100 x 1 g protein (from condition)"
    assert cost["scope"] == "materials cost only (protein + enzyme)" and cost["per_effective_dose"]["basis"] is None  # no ingredient yet
    assert "needs the substrate protein mass" in assess(client, available_mass_mg=None).json()["cost"]["enzymes"][0]["derivation"]
