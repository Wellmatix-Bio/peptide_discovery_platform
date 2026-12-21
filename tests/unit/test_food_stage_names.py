"""The food stages carry plain names; a run made before they lost their sNN prefix is still read."""

import re

from food.pipeline.registry import FOOD_CANDIDATE_STAGE_CLASSES, HYDROLYSATE_CANDIDATE_STAGE_CLASSES
from food.shared.dossier import STAGE_LABEL, stage_rows


def test_no_food_stage_has_an_sNN_name():
    names = [cls.name for cls in (*FOOD_CANDIDATE_STAGE_CLASSES, *HYDROLYSATE_CANDIDATE_STAGE_CLASSES)]
    assert names and not [n for n in (*names, *STAGE_LABEL) if re.match(r"s\d\d_", n)]


def test_the_audit_log_of_an_older_run_is_read_under_the_plain_names():
    audit = [{"kind": "candidate_stage", "stage": "s03_food_digestion", "n_in": 10, "n_out": 8}, {"kind": "candidate_stage", "stage": "food_screening", "n_in": 8, "n_out": 5}]
    rows = stage_rows(audit)
    assert [r["stage"] for r in rows] == ["food_digestion", "food_screening"] and rows[0]["label"] == STAGE_LABEL["food_digestion"] and rows[1]["label"] == STAGE_LABEL["food_screening"]
