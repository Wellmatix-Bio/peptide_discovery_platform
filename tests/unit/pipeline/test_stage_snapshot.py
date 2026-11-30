"""A stage writes its survivors to candidates/<stage>.jsonl unless it sets snapshot = False."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))

from pipeline.base import CandidateStage
from food.pipeline.stages.digestion import FoodDigestion
from food.pipeline.stages.generation import FoodGeneration
from food.pipeline.stages.gut_stability import FoodGutStability
from food.pipeline.stages.ranking import FoodRankingDecision
from food.pipeline.stages.screening import FoodScreening


def test_snapshots_are_on_by_default_and_off_only_for_the_quick_food_stages():
    assert CandidateStage.snapshot is True
    assert [s.snapshot for s in (FoodDigestion, FoodGeneration, FoodGutStability)] == [False] * 3
    assert [s.snapshot for s in (FoodScreening, FoodRankingDecision)] == [True] * 2
