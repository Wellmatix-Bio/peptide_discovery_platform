"""Module F: formulation arithmetic, solubility feasibility, charge, isoelectric point and sequence liabilities (src/food/f_formulation)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from Bio.SeqUtils.ProtParam import ProteinAnalysis

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from food.f_formulation import stage as f  # noqa: E402


def test_loading_of_200_in_500_is_40_percent_and_feasibility_follows_the_maximum():
    ok = f.ingredient_loading(f.PURIFIED_PEPTIDE, 200, 500, 50)
    assert (ok.loading_pct, ok.remaining_mass, ok.feasibility, ok.evidence_type) == (40, 300, f.FEASIBLE, f.CALCULATED)
    # MARK: HYDROLYSATE
    # assert f.ingredient_loading(f.HYDROLYSATE, 200, 500, 30).feasibility == f.EXCEEDS_MAXIMUM
    assert f.ingredient_loading(f.PURIFIED_PEPTIDE, 200, 500, 30).feasibility == f.EXCEEDS_MAXIMUM
    with pytest.raises(ValueError):
        f.ingredient_loading("powder", 200, 500, 50)
    with pytest.raises(ValueError):
        # MARK: HYDROLYSATE
        # f.ingredient_loading(f.HYDROLYSATE, 0, 500, 50)
        f.ingredient_loading(f.PURIFIED_PEPTIDE, 0, 500, 50)


def test_tablet_count_splits_the_dose_equally_over_the_fewest_tablets():
    t = f.tablet_count(1000, 500, 40)  # 200 mg per tablet at most
    assert (t.max_ingredient_per_tablet, t.tablet_count, t.ingredient_per_tablet) == (200, 5, 200)
    assert (t.actual_loading_pct, t.remaining_mass_per_tablet, t.total_serving_mass) == (40, 300, 2500)
    t = f.tablet_count(450, 500, 40)
    assert t.tablet_count == 3 and t.ingredient_per_tablet == pytest.approx(150) and t.actual_loading_pct == pytest.approx(30)
    assert f.tablet_count(50, 500, 40).tablet_count == 1


def test_capsule_count_from_volume_density_and_loading():
    c = f.capsule_count(1000, 0.5, 800, 50)  # 400 mg powder, 200 mg ingredient per capsule
    assert (c.max_powder_capacity, c.max_ingredient_capacity, c.capsule_count) == (400, 200, 5)
    assert (c.ingredient_per_capsule, c.excipient_per_capsule, c.powder_fill_per_capsule) == (200, 200, 400)
    c = f.capsule_count(300, 0.5, 800, 50)
    assert c.capsule_count == 2 and c.powder_fill_per_capsule == pytest.approx(300) and c.excipient_per_capsule == pytest.approx(150)


def test_measured_solubility_gives_margin_utilization_and_limits():
    m = f.MeasuredSolubility(mg_per_ml=10, ph=4, temperature_c=25)
    r = f.solubility_feasibility(1000, 200, 4, 25, m)  # 5 mg/mL needed
    assert (r.required_concentration, r.solubility_limit, r.margin, r.capacity_utilization) == (5, 10, 5, 0.5)
    assert (r.min_liquid_volume, r.max_soluble_mass, r.feasibility, r.evidence_type) == (100, 2000, f.WITHIN_MEASURED_LIMIT, f.MEASURED_PLUS_CALCULATED)
    assert f.solubility_feasibility(4000, 200, 4, 25, m).feasibility == f.EXCEEDS_MEASURED_LIMIT


def test_without_a_matching_measurement_the_prediction_or_unknown_answers():
    other = f.MeasuredSolubility(10, 7, 25)  # a different pH does not count
    r = f.solubility_feasibility(1000, 200, 4, 25, other)
    assert r.required_concentration == 5 and r.feasibility == f.UNKNOWN and r.solubility_limit == f.UNKNOWN and r.max_soluble_mass == f.UNKNOWN
    assert f.solubility_feasibility(1000, 200, 4, 25, other, predicted_soluble=True).feasibility == f.QUALITATIVELY_FAVORABLE
    assert f.solubility_feasibility(1000, 200, 4, 25, None, predicted_soluble=False).feasibility == f.POTENTIAL_LIMITATION
    assert f.solubility_feasibility(1000, 200, 4, 25).further_testing == f.SOLUBILITY_VERIFICATION


def test_beverage_concentration_and_percent_weight_per_volume():
    b = f.beverage_concentration(2500, 250, 4, 25)  # 10 mg/mL = 1 g per 100 mL
    assert b.required_concentration == 10 and b.concentration_pct_wv == pytest.approx(1.0) and b.solubility.feasibility == f.UNKNOWN
    b = f.beverage_concentration(2500, 250, 4, 25, f.MeasuredSolubility(20, 4, 25))
    assert b.solubility.min_liquid_volume == 125 and b.solubility.capacity_utilization == 0.5


def test_powder_composition_adds_up_to_the_total():
    p = f.powder_composition(5000, 3000, 1000, 1000, 250)
    assert (p.total_mass, p.ingredient_loading_pct, p.filler_pct, p.flavoring_pct, p.sweetener_pct) == (10000, 50, 30, 10, 10)
    assert p.total_excipient_mass == 5000 and p.reconstituted_concentration == 20
    with pytest.raises(ValueError):
        f.powder_composition(5000, -1, 0, 0, 250)


def test_solubility_prediction_reuses_the_module_c_adapter(monkeypatch):
    from food.c_discovery.screening import adapters

    class Fake:
        def __init__(self, fe):
            self.fe = fe

        def predict(self, seqs):
            return {s: {"label": "predicted_soluble"} for s in seqs}

    monkeypatch.setattr(adapters, "Solubility", Fake)
    assert f.predict_solubility(["GGR"], "fe") == {"GGR": {"label": "predicted_soluble"}}


def test_net_charge_matches_biopython_with_free_termini():
    for seq in ("VLSRYPSY", "DEDK", "GGR"):
        for ph in (4, 7.4, 10):
            assert f.net_charge_at_ph(seq, ph) == pytest.approx(ProteinAnalysis(seq).charge_at_pH(ph))


def test_blocked_termini_remove_their_charge_and_bad_modifications_are_refused():
    free = f.net_charge_at_ph("VLSRYPSY", 4)
    n_group = f.net_charge_at_ph("VLSRYPSY", 4) - f.net_charge_at_ph("VLSRYPSY", 4, n_terminus="ACETYLATED")
    assert n_group == pytest.approx(1.0, abs=0.01)
    assert f.net_charge_at_ph("VLSRYPSY", 4, c_terminus="AMIDATED") - free == pytest.approx(0.738, abs=0.01)  # the C-terminus is mostly ionised at pH 4
    assert f.net_charge_at_ph("EAK", 4, n_terminus="PYROGLUTAMATE") > f.net_charge_at_ph("EAK", 4, n_terminus="ACETYLATED")  # the cyclised Glu has no side-chain charge
    for bad in ({"n_terminus": "PYROGLUTAMATE"},):  # first residue is V, not Q or E
        with pytest.raises(ValueError, match=f.UNSUPPORTED_MODIFICATION):
            f.net_charge_at_ph("VLSR", 4, **bad)
    assert f.charge_profile("VLSR", 4, n_terminus="BIOTIN").modification_check == f.UNSUPPORTED_MODIFICATION
    assert f.isoelectric_point("VLSR", c_terminus="BIOTIN") == f.UNSUPPORTED_MODIFICATION


def test_charge_profile_reports_ph_4_7_10_the_state_and_the_whole_profile():
    p = f.charge_profile("GGR", 4)
    assert p.modification_check == "OK" and set(p.charge_at_report_phs) == {4, 7, 10} and set(p.profile) == set(range(15))
    assert p.charge_state == "POSITIVE" and p.charge_at_formulation_ph == pytest.approx(p.charge_at_report_phs[4])
    assert f.charge_profile("DDE", 10).charge_state == "NEGATIVE"


def test_isoelectric_point_is_where_the_charge_crosses_zero_and_undefined_without_a_crossing():
    seq = "VLSRYPSY"
    pi = f.isoelectric_point(seq)
    assert abs(f.net_charge_at_ph(seq, pi)) < 0.01 and pi == pytest.approx(ProteinAnalysis(seq).isoelectric_point(), abs=0.05)
    assert f.isoelectric_point("GGG", n_terminus="ACETYLATED", c_terminus="AMIDATED") == f.UNDEFINED  # no group ionises, so there is no crossing


def test_oxidation_scan_flags_m_c_w_y_h():
    r = f.oxidation_liabilities("AMKCWYHG")
    assert r.detected and r.positions == ("M2", "C4", "W5", "Y6", "H7") and r.flagged_count == 5 and r.flagged_fraction == 5 / 8
    assert (r.methionine_count, r.cysteine_count, r.actual_oxidation_rate) == (1, 1, f.UNKNOWN)
    assert not f.oxidation_liabilities("GGAK").detected


def test_deamidation_scan_separates_priority_motifs_from_general_alerts():
    r = f.deamidation_liabilities("ANGQNAN")
    assert r.positions == ("N2", "Q4", "N5", "N7") and r.priority_motifs == ("NG2",)
    assert (r.susceptible_count, r.priority_alert_count, r.actual_degradation_rate) == (4, 1, f.UNKNOWN)
    assert set(f.deamidation_liabilities("NSNTNHNG").priority_motifs) == {"NS1", "NT3", "NH5", "NG7"}
    assert not f.deamidation_liabilities("GGAK").detected


FULL = {
    "ingredient": {"id": "P1", "material_type": f.PURIFIED_PEPTIDE, "sequence": "VLSRYPSY", "purity": 0.95},
    "params": {"ph": 4, "temperature_c": 25, "tablet": {"total_mass_mg": 500, "max_loading_pct": 40},
              "capsule": {"capsule_volume_ml": 0.5, "bulk_density_mg_ml": 800, "loading_pct": 50},
              "powder": {"filler_mg": 3000, "flavoring_mg": 1000, "sweetener_mg": 1000, "reconstitution_volume_ml": 250},
              "beverage": {"volume_ml": 200}},
}


def assess(**overrides):
    args = {"ingredient_data": FULL["ingredient"], "dose_mg": 1000, "formulation_parameters": FULL["params"], **overrides}
    return f.assess_formulation(**args)


def test_assessment_with_every_input_runs_every_section():
    r = assess(screening_predictions={"solubility": {"label": "predicted_soluble"}, "bitterness": {"label": "predicted_bitter"}},
               experimental_measurements={"solubility_mg_per_ml": 10, "ph": 4, "temperature_c": 25}, experimental_assessments=[{"attribute": "shelf_life", "outcome": "ok", "qc": "Pass", "is_test_data": False}])
    assert set(r["status"].values()) == {"OK"}
    assert r["loading"]["feasibility"] == f.EXCEEDS_MAXIMUM and r["tablet"]["tablet_count"] == 5 and r["capsule"]["capsule_count"] == 5
    assert r["beverage"]["solubility"]["feasibility"] == f.WITHIN_MEASURED_LIMIT and r["beverage"]["concentration_pct_wv"] == pytest.approx(0.5)
    assert r["charge"]["charge_state"] == "POSITIVE" and r["isoelectric_point"]["value"] == pytest.approx(f.isoelectric_point("VLSRYPSY"))
    assert r["screening"]["bitterness"] == {"label": "predicted_bitter"} and r["screening"]["aggregation"] == f.UNKNOWN and r["experimental_assessments"] == [{"attribute": "shelf_life", "outcome": "ok", "qc": "Pass", "is_test_data": False}]


def test_missing_optional_inputs_fall_back_to_the_prediction_or_unknown():
    r = assess(screening_predictions={"solubility": {"label": "predicted_insoluble"}})
    assert r["beverage"]["solubility"]["feasibility"] == f.POTENTIAL_LIMITATION and r["powder_solubility"]["feasibility"] == f.POTENTIAL_LIMITATION
    r = assess()
    assert r["beverage"]["solubility"]["feasibility"] == f.UNKNOWN and r["experimental_measurements"] == f.UNKNOWN and r["experimental_assessments"] == f.UNKNOWN
    assert r["ingredient"]["termini_assumed_free"] == ["n_terminus", "c_terminus"]


def test_a_missing_required_input_stops_only_the_calculations_that_need_it():
    params = {**FULL["params"]}
    del params["tablet"], params["ph"]
    # MARK: HYDROLYSATE
    # r = assess(formulation_parameters=params, ingredient_data={"material_type": f.HYDROLYSATE})
    r = assess(formulation_parameters=params, ingredient_data={"material_type": f.PURIFIED_PEPTIDE})
    assert r["tablet"] == {"status": "MISSING_INPUT", "missing": ["tablet.total_mass_mg", "tablet.max_loading_pct"]}
    assert r["charge"]["missing"] == ["sequence", "ph"] and r["oxidation"]["status"] == "MISSING_INPUT" and r["beverage"]["missing"] == ["ph"]
    assert r["capsule"]["status"] == "OK" and r["powder"]["status"] == "OK"
    assert assess(dose_mg=None)["capsule"]["missing"] == ["dose_mg"]


def test_a_bad_value_marks_only_its_own_section_invalid():
    r = assess(ingredient_data={**FULL["ingredient"], "material_type": "powder", "n_terminus": "BIOTIN"})
    assert r["loading"]["status"] == "INVALID_INPUT" and r["tablet"]["status"] == "OK"
    assert r["charge"]["modification_check"] == f.UNSUPPORTED_MODIFICATION and r["charge"]["charge_state"] is None and r["isoelectric_point"]["value"] == f.UNSUPPORTED_MODIFICATION


def test_delivery_is_ingredient_dose_times_purity_for_a_purified_peptide():
    from food.f_formulation.stage import assess_formulation, peptide_delivery, purity_content_pct

    d = peptide_delivery(1000.0, 4.0, "MEASURED")
    assert (d.ingredient_dose_mg, d.target_peptide_dose_mg, d.ingredient_mg_per_mg_peptide, d.basis) == (1000.0, 40.0, 25.0, "MEASURED")
    assert peptide_delivery(1000.0, 0.0, "ASSUMED").ingredient_mg_per_mg_peptide is None
    with pytest.raises(ValueError):
        peptide_delivery(1000.0, 120.0, "MEASURED")
    with pytest.raises(ValueError):
        purity_content_pct(80)  # a fraction, not a percent
    # MARK: HYDROLYSATE
    # h = assess_formulation({"material_type": "hydrolysate", "sequence": "GGR", "calculated_peptide_content": {"pct": 2.0, "basis": "ASSUMED"}}, 500.0, {})
    # assert h["peptide_delivery"]["target_peptide_dose_mg"] == 10.0 and h["peptide_delivery"]["basis"] == "ASSUMED"
    p = assess_formulation({"material_type": "purified_peptide", "sequence": "GGR", "purity": 0.8}, 200.0, {})["peptide_delivery"]
    assert (p["ingredient_dose_mg"], p["target_peptide_dose_mg"], p["peptide_content_pct"], p["basis"]) == (200.0, pytest.approx(160.0), pytest.approx(80.0), "ENTERED")
    assert assess_formulation({"material_type": "purified_peptide", "sequence": "GGR"}, 200.0, {})["peptide_delivery"]["missing"] == ["purity"]
    assert assess_formulation({"material_type": "purified_peptide", "sequence": "GGR", "purity": 80}, 200.0, {})["peptide_delivery"]["status"] == "INVALID_INPUT"


def test_sequence_based_results_say_what_they_describe():
    from food.f_formulation.stage import assess_formulation

    soluble = {"solubility": {"label": "predicted_soluble"}}
    params = {"ph": 7, "temperature_c": 25, "beverage": {"volume_ml": 250}}
    pure = assess_formulation({"material_type": "purified_peptide", "sequence": "GGR"}, 500.0, params, soluble)
    # MARK: HYDROLYSATE
    # mix = assess_formulation({"material_type": "hydrolysate", "sequence": "GGR"}, 500.0, params, soluble)
    # assert all(pure[k]["applies_to"] == "ingredient" and mix[k]["applies_to"] == "target_peptide_only" for k in ("charge", "isoelectric_point", "oxidation", "deamidation"))
    # assert pure["screening_applies_to"] == "ingredient" and mix["screening_applies_to"] == "target_peptide_only"
    # assert pure["beverage"]["solubility"]["feasibility"] == "Qualitatively favorable" and mix["beverage"]["solubility"]["feasibility"] == "UNKNOWN"  # the model scores one peptide, not the mixture
    assert all(pure[k]["applies_to"] == "ingredient" for k in ("charge", "isoelectric_point", "oxidation", "deamidation"))
    assert pure["screening_applies_to"] == "ingredient" and pure["beverage"]["solubility"]["feasibility"] == "Qualitatively favorable"


def test_the_comparison_matrix_reads_the_assessment_without_new_calculations():
    from food.f_formulation.stage import assess_formulation

    params = {"ph": 7, "temperature_c": 25, "tablet": {"total_mass_mg": 1000, "max_loading_pct": 50}, "capsule": {"capsule_volume_ml": 0.5, "bulk_density_mg_ml": 800, "loading_pct": 50},
              "powder": {"filler_mg": 100, "flavoring_mg": 0, "sweetener_mg": 0, "reconstitution_volume_ml": 100}, "beverage": {"volume_ml": 250}}
    screening = {"bitterness": {"label": "predicted_bitter"}, "solubility": {"label": "predicted_soluble"}}
    m = assess_formulation({"material_type": "purified_peptide", "sequence": "GGRM", "purity": 1}, 400.0, params, screening, {"solubility_mg_per_ml": 5, "ph": 7, "temperature_c": 25})["comparison_matrix"]
    rows = {r["attribute"]: r for r in m["rows"]}
    assert m["columns"] == ["Tablet", "Capsule", "Powder", "Drink"] and [r["attribute"] for r in m["rows"]] == [
        "Ingredient loading", "Solubility", "Bitterness", "Aggregation", "Oxidation", "Deamidation", "Thermal stability", "Excipient compatibility", "Shelf life",
        "Moisture stability", "pH stability", "Processing compatibility"]
    assert rows["Ingredient loading"]["cells"]["Tablet"] == "1 tablet per serving" and rows["Ingredient loading"]["evidence"]["Tablet"] == "Calculated"
    assert rows["Solubility"]["cells"] == {"Tablet": "Dissolution test required", "Capsule": "Dissolution test required", "Powder": "Within measured limit", "Drink": "Within measured limit"}
    assert rows["Solubility"]["evidence"] == {"Tablet": "Test required", "Capsule": "Test required", "Powder": "Measured", "Drink": "Measured"}
    assert rows["Bitterness"]["cells"]["Tablet"] == "Potential limitation" and rows["Bitterness"]["evidence"]["Drink"] == "Predicted"
    assert rows["Oxidation"]["cells"]["Drink"] == "Residue alerts" and rows["Oxidation"]["evidence"]["Drink"] == "Sequence screen"
    assert all(rows[k]["cells"]["Tablet"] == "Unknown" and set(rows[k]["evidence"].values()) == {"Test required"} for k in ("Thermal stability", "Excipient compatibility", "Shelf life", "Moisture stability", "pH stability", "Processing compatibility", "Aggregation"))
    # MARK: HYDROLYSATE
    # h = assess_formulation({"material_type": "hydrolysate", "sequence": "GGRM"}, 400.0, params, screening)["comparison_matrix"]["rows"]
    # h = {r["attribute"]: r for r in h}
    # assert h["Bitterness"]["cells"]["Tablet"] == "Target peptide: Potential limitation" and h["Bitterness"]["evidence"]["Tablet"] == "Predicted (target peptide only)" and h["Solubility"]["evidence"]["Tablet"] == "Test required"


def test_the_tablet_cell_is_the_tablet_count_not_the_loading_check():
    from food.f_formulation.stage import assess_formulation

    params = {"tablet": {"total_mass_mg": 500, "max_loading_pct": 60}}  # 300 mg per tablet at most: 600 mg needs 2
    rows = {r["attribute"]: r for r in assess_formulation({"material_type": "purified_peptide", "sequence": "GGR"}, 600.0, params)["comparison_matrix"]["rows"]}
    assert rows["Ingredient loading"]["cells"]["Tablet"] == "2 tablets per serving"


def test_the_matrix_uses_deamidation_aggregation_and_only_usable_experimental_assessments():
    from food.f_formulation.stage import assess_formulation

    exp = lambda attribute, outcome, fmt=None, qc="Pass", test=False: {"attribute": attribute, "outcome": outcome, "qc": qc, "is_test_data": test, **({"format": fmt} if fmt else {})}  # noqa: E731
    given = [exp("shelf_life", "Stable 6 months"), exp("shelf_life", "Stable 3 months", "Drink"), exp("ph_stability", "x", qc="Pending"), exp("moisture_stability", "y", test=True),
             exp("thermal_stability", "z", qc="Fail")]
    m = assess_formulation({"material_type": "purified_peptide", "sequence": "GNNG"}, 100.0, {}, {"aggregation": {"label": "predicted_aggregation_prone"}}, None,
                           given)["comparison_matrix"]
    rows = {r["attribute"]: r for r in m["rows"]}
    assert rows["Shelf life"]["cells"] == {"Tablet": "Stable 6 months", "Capsule": "Stable 6 months", "Powder": "Stable 6 months", "Drink": "Stable 3 months"} and rows["Shelf life"]["evidence"] == {"Tablet": "Measured", "Capsule": "Measured", "Powder": "Measured", "Drink": "Measured"}
    assert all(rows[k]["cells"]["Tablet"] == "Unknown" and set(rows[k]["evidence"].values()) == {"Test required"} for k in ("pH stability", "Moisture stability", "Thermal stability"))  # pending, test and failed are not used
    assert rows["Shelf life"]["evidence"] == {"Tablet": "Measured", "Capsule": "Measured", "Powder": "Measured", "Drink": "Measured"}
    only = assess_formulation({"material_type": "purified_peptide", "sequence": "GGR"}, 100.0, {}, None, None, [exp("shelf_life", "Stable", "Tablet")])["comparison_matrix"]["rows"]
    assert {r["attribute"]: r for r in only}["Shelf life"]["evidence"] == {"Tablet": "Measured", "Capsule": "Test required", "Powder": "Test required", "Drink": "Test required"}  # a tablet result says nothing of a drink
    assert rows["Deamidation"]["cells"]["Tablet"] == "Priority alerts" and rows["Aggregation"]["cells"]["Tablet"] == "Potential limitation" and rows["Aggregation"]["evidence"]["Tablet"] == "Predicted"
