"""The hydrolysis condition and the ordering of hydrolysate candidates (src/food/b_digestion/hydrolysate/condition.py, src/food/c_discovery/hydrolysate/ranking.py)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from food.b_digestion.hydrolysate.condition import HydrolysisCondition  # noqa: E402
from food.c_discovery.hydrolysate.ranking import OBJECTIVES, endpoint_objectives, order_and_select  # noqa: E402
from food.c_discovery.ranking.ranking import diverse_shortlist, dominator_counts  # noqa: E402


def condition(**over):
    base = dict(pathway="gastric_to_intestinal", stages=[dict(ph=2, temperature_c=37, time_min=60), dict(ph=7.5, temperature_c=37, time_min=120)], enzyme_ratio_pct=1, protein_concentration_g_per_l=50)
    return HydrolysisCondition(**{**base, **over})


def test_the_engine_gets_the_dashboards_units_as_the_engine_wants_them():
    args = condition().engine_arguments()
    assert args["temperature"] == [37, 37] and args["ph"] == [2, 7.5] and args["time"] == [60, 120]
    assert args["substrate_concentration"] == 50_000  # g/L to mg/L
    assert args["dose"] == [[500], [500, 500]]  # 1 % w/w of 50 g/L, for each enzyme of each stage: pepsin; trypsin and chymotrypsin


def test_the_id_names_the_physical_conditions_only():
    assert condition().id == condition().id == condition(termination="Heat inactivation").id
    assert condition().id != condition(enzyme_ratio_pct=2).id
    assert condition().id != condition(stages=[dict(ph=2, temperature_c=37, time_min=60), dict(ph=7.5, temperature_c=40, time_min=120)]).id


@pytest.mark.parametrize(
    "over",
    [dict(pathway="pepsin_only"), dict(stages=[dict(ph=2, temperature_c=37, time_min=60)]), dict(pathway="papain"), dict(enzyme_ratio_pct=-1), dict(protein_concentration_g_per_l=0),
     dict(stages=[dict(ph=15, temperature_c=37, time_min=60)] * 2), dict(stages=[dict(ph=2, temperature_c=-300, time_min=60)] * 2), dict(extra="x")],
)
def test_a_bad_condition_is_refused(over):
    with pytest.raises(ValidationError):
        condition(**over)


def test_a_condition_survives_a_json_round_trip_with_the_same_id():
    c = condition()
    assert HydrolysisCondition.model_validate_json(c.model_dump_json()).id == c.id  # the id is not a field, so it is not in the saved config


def test_one_group_is_the_purified_peptide_selection():
    seqs = ["ACDEFGHIKLMNPQRSTVWY" * 2, "ACDEFGHIKLMNPQRSTVWY" * 2 + "A", "WYWYWYWYWYWYWYWYWYWY", "KKKKRRRRKKKKRRRRKKKK"]
    X = np.array([[3.0, 1.0], [2.0, 1.0], [1.0, 3.0], [1.0, 1.0]])
    chosen, dominators, _ = order_and_select(seqs, ["g"] * 4, X, 4)
    order = np.lexsort((-X[:, 0], dominator_counts(X)))
    assert chosen == diverse_shortlist(seqs, order, 4) and list(dominators) == list(dominator_counts(X))
    assert 1 not in chosen  # a near-duplicate of the better candidate 0


def test_the_same_protein_in_another_group_is_not_a_duplicate():
    seqs = ["ACDEFGHIKLMNPQRSTVWY" * 2] * 3
    X = np.array([[3.0], [2.0], [1.0]])
    assert order_and_select(seqs, ["a", "a", "b"], X, 3)[0] == [0, 2]


def endpoints(**over):
    summary = lambda fraction, worst=None: {"mass_fraction_pct": fraction, "alert": None if worst is None else worst >= 50, "worst_case": None if worst is None else {"probability_pct": worst}}  # noqa: E731
    base = {
        "summaries": {"aggregation": summary(10), "toxicity": summary(20, 70), "solubility": summary(60), "allergenicity": summary(None, 90), "bitterness": summary(5)},
        "glp1_activity": {"positive_fraction_pct": 55, "positive_yield_umol_per_g": 300},
        "parent_allergen_source": False,
    }
    return {**base, **over}


def test_the_objectives_are_oriented_so_that_higher_is_better():
    assert endpoint_objectives(endpoints()) == pytest.approx([55, 300, 90, 80, 30, 60, 10, 1, 95])  # 9 objectives, the worst cases as 100 - the model's output
    assert len(endpoint_objectives(endpoints())) == len(OBJECTIVES)


def test_the_worst_case_is_a_score_that_separates_candidates_a_flag_would_not():
    a, b = endpoints(), endpoints()
    a["summaries"]["toxicity"] = {"mass_fraction_pct": 20, "alert": True, "worst_case": {"probability_pct": 55}}
    b["summaries"]["toxicity"] = {"mass_fraction_pct": 20, "alert": True, "worst_case": {"probability_pct": 99}}  # both are flagged
    assert endpoint_objectives(a)[4] == pytest.approx(45) and endpoint_objectives(b)[4] == pytest.approx(1)


def test_nothing_scored_and_a_parent_that_is_or_may_be_an_allergen_source_count_against_the_candidate():
    e = endpoints(parent_allergen_source=None)
    e["summaries"]["toxicity"] = {"mass_fraction_pct": 0, "alert": None, "worst_case": None}
    assert endpoint_objectives(e)[4] == 0 and endpoint_objectives(e)[7] == 0
    assert endpoint_objectives(endpoints(parent_allergen_source=True))[7] == 0
