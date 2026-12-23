"""A screening model's ranking score is its own output or one minus it, as the dossier says, and the dossier reports the model's own output, never one minus it; checked on the finished-run fixture."""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from food.shared.dossier import MODEL_OUTPUT_MEANING, MODEL_SCORE_MEANING, build_dossier  # noqa: E402
from food.shared.run_store import read_ranked_peptides, restore_entities  # noqa: E402

RUN = Path(__file__).resolve().parents[1] / "fixtures" / "food" / "finished_run"
#: Where each model's detail text states its probability.
DETAIL_PROBABILITY = {
    "allergenicity": r"p_allergen=",
    "cytotoxicity": r"P\(cytotoxic\)=",
    "solubility": r"P\(soluble in ultrapure water\)=",
    "aggregation": r"P\(aggregation-prone\)=",
    "synthesis_feasibility": r"P\(synthesis feasible\)=",
    "bitterness": r"P\(bitter\)=",
}
#: The label a model gives when it predicts the unfavourable outcome.
BAD_OUTCOME = {"allergenicity": "predicted_IgE_binding", "cytotoxicity": "predicted_cytotoxic", "aggregation": "predicted_aggregation_prone", "bitterness": "predicted_bitter"}


def candidates() -> list[dict]:
    rows = read_ranked_peptides(str(RUN))
    restore_entities(str(RUN), {c["id"]: c["predictions"] for c in rows})
    return rows


def detail_probability(name: str, detail: str) -> float:
    return float(re.search(DETAIL_PROBABILITY[name] + r"([0-9.]+)", detail).group(1))


def test_the_models_with_a_stated_orientation_are_the_ones_the_detail_texts_cover():
    assert set(MODEL_SCORE_MEANING) == set(MODEL_OUTPUT_MEANING) == set(DETAIL_PROBABILITY)


def test_every_score_is_what_the_dossier_says_it_is_and_a_higher_score_is_the_favourable_outcome():
    rows = candidates()
    checked = 0
    for c in rows:
        dossier = build_dossier(c, [])
        for name, (form, meaning) in MODEL_SCORE_MEANING.items():
            m = c["predictions"]["models"][name]
            p = detail_probability(name, m["detail"])
            assert m["score"] == pytest.approx(1 - p if form == "inverse" else p, abs=0.006), (c["sequence"], name, m["score"], p)
            assert dossier.screening["score_meaning"][name] == meaning
            checked += 1
    assert checked == len(rows) * len(MODEL_SCORE_MEANING)
    for c in rows:  # for an inverse model a high probability of the bad outcome gives a low score, and the label names that outcome
        for name, outcome in BAD_OUTCOME.items():
            m = c["predictions"]["models"][name]
            assert (m["label"] == outcome) == (m["score"] <= 0.5), (c["sequence"], name, m["score"], m["label"])


def test_every_model_is_reported_as_its_own_output_for_what_it_predicts_never_as_one_minus_it():
    for c in candidates():
        outputs = build_dossier(c, []).screening["model_outputs"]
        for name, (form, predicts, higher) in MODEL_OUTPUT_MEANING.items():
            m = c["predictions"]["models"][name]
            o = outputs[name]
            assert o["output"] == pytest.approx(detail_probability(name, m["detail"]), abs=0.006), (c["sequence"], name, o["output"])
            assert (o["predicts"], o["higher_means"]) == (predicts, higher)
            if form == "inverse":
                assert o["output"] == pytest.approx(1 - m["score"], abs=0.006)
