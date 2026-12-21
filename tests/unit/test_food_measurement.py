"""The Measurement model: the six fields a person types, the defaults of the rest, the unit and range of each type, and what a GLP-1 measurement must carry."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from food.shared.module_entities import UNITS, Measurement, MeasurementType  # noqa: E402

BASE = {"candidate_id": "PEP-001", "lot_id": "LOT-001", "type": "purity", "value": 0.91, "unit": "mass_fraction", "method": "HPLC"}
GLP1 = {"type": "glp1_secretion", "unit": "pg/mL", "value": 40, "conditions": {"concentration": 10, "concentration_unit": "uM"}, "assay": {"cell_model": "STC-1", "glp1_form": "active"}}


def make(**kw):
    return Measurement(**{**BASE, **kw})


def test_six_fields_are_enough_and_the_rest_take_their_defaults():
    m = make()
    assert m.measurement_id.startswith("M-") and m.recorded_at.tzinfo and m.type is MeasurementType.purity
    assert (m.operator, m.performed_at, m.qc_status, m.material_type, m.n_terminus, m.c_terminus, m.version_hash) == (None, None, "pending", "peptide", "free", "free", None)  # operator and time are the experiment's unless given
    assert m.conditions.concentration is None and m.assay is m.replaces is m.uncertainty is None and make().measurement_id != m.measurement_id


@pytest.mark.parametrize("field", list(BASE))
def test_each_of_the_six_fields_is_required(field):
    with pytest.raises(ValidationError):
        Measurement(**{k: v for k, v in BASE.items() if k != field})


@pytest.mark.parametrize("kw", [{"material_type": "protein"}, {"n_terminus": "amide"}, {"c_terminus": "acetyl"}, {"qc_status": "ok"}, {"replicate_kind": "other"}, {"n_replicates": 0},
                                {"uncertainty": -1}, {"type": "colour"}, {"value": float("nan")}, {"surprise": 1}, {"conditions": {"ph": 15}}, {"conditions": {"concentration_unit": "pM"}}])
def test_values_outside_the_model_are_rejected(kw):
    with pytest.raises(ValidationError):
        make(**kw)


@pytest.mark.parametrize("type_,value", [("release_efficiency", 0), ("purification_recovery", 1), ("digestion_survival", 0.5), ("fingerprint_similarity", 1), ("purity", 1), ("observed_mass", 1200.5),
                                         ("contaminant_level", 0), ("solubility", 0), ("stability", 100), ("dissolution_time", 12), ("bitterness", 3.5), ("content_uniformity", 98), ("microbial_count", 10)])
def test_each_type_accepts_its_unit_and_a_value_in_range(type_, value):
    assert make(type=type_, unit=UNITS[MeasurementType(type_)][0], value=value).type.value == type_


@pytest.mark.parametrize("type_,unit,value", [("release_efficiency", "fraction", 1.1), ("purification_recovery", "fraction", -0.1), ("digestion_survival", "percent", 0.5), ("purity", "mass_fraction", 0),
                                              ("purity", "mass_fraction", 1.01), ("observed_mass", "Da", 0), ("fingerprint_similarity", "fraction", 2), ("contaminant_level", "ppm", -1),
                                              ("solubility", "g/L", 1), ("stability", "percent_remaining", 101), ("dissolution_time", "minutes", -1), ("cell_viability", "percent", 100.5)])
def test_a_wrong_unit_or_a_value_out_of_range_is_rejected(type_, unit, value):
    with pytest.raises(ValidationError):
        make(type=type_, unit=unit, value=value, assay={})


def test_a_glp1_measurement_needs_concentration_cell_model_and_endpoint():
    assert make(**GLP1).assay.glp1_form == "active"
    for field in ("cell_model", "glp1_form"):
        with pytest.raises(ValidationError):
            make(**{**GLP1, "assay": {k: v for k, v in GLP1["assay"].items() if k != field}})
    with pytest.raises(ValidationError):
        make(**{**GLP1, "conditions": {}})
    with pytest.raises(ValidationError):
        make(**{k: v for k, v in GLP1.items() if k != "assay"})


def test_glp1_has_no_upper_bound_and_viability_needs_an_assay_and_stops_at_100():
    assert make(**{**GLP1, "value": 5000})
    assert make(type="cell_viability", unit="percent", value=95, assay={}).value == 95
    with pytest.raises(ValidationError):
        make(type="cell_viability", unit="percent", value=95)


def test_the_hash_covers_the_content_and_not_itself():
    m = make(measurement_id="M-1")
    h = m.content_hash()
    m.version_hash = h
    assert m.content_hash() == h and make(measurement_id="M-1", value=0.5).content_hash() != h


def test_a_measurement_cannot_replace_itself():
    assert make(measurement_id="M-1", replaces="M-0").replaces == "M-0"
    with pytest.raises(ValidationError):
        make(measurement_id="M-1", replaces="M-1")
