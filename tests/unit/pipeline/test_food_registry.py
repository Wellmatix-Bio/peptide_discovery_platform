"""The food stage registry: same contract as `registry.build_stages`."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))

from pipeline.base import CandidateStage, SetupStage  # noqa: E402
from food.b_digestion.hydrolysate.condition import HydrolysisCondition  # noqa: E402
from food.pipeline import registry  # noqa: E402
from food.pipeline.run_config import FoodRunConfig  # noqa: E402
from schemas.run_config import RunConfig, StageConfig  # noqa: E402


def config(**stages) -> RunConfig:
    return RunConfig(seed_candidates_path="x", artifacts_dir="x", model_store="x", stages={k: StageConfig(**v) for k, v in stages.items()})


class FakeSetup(SetupStage):
    name = "fake_setup"

    def run(self, config, ctx):
        return {}


class FakeCandidate(CandidateStage):
    name = "fake_candidate"

    def run(self, candidates, config, ctx):
        return candidates


@pytest.fixture
def fakes(monkeypatch):
    monkeypatch.setattr(registry, "FOOD_SETUP_STAGE_CLASSES", [FakeSetup])
    monkeypatch.setattr(registry, "FOOD_CANDIDATE_STAGE_CLASSES", [FakeCandidate])


def test_the_registered_food_stages_are_built_in_order():
    setup, candidate = registry.build_food_stages(config())
    assert setup == []
    assert [s.name for s in candidate] == ["food_digestion", "food_screening", "food_gut_stability", "food_ranking_decision"]  # designed peptides (food_generation) are commented out of the registry


def test_each_workspace_has_its_own_stages():
    registry.require_configured_workspace("purified_peptide")
    registry.require_configured_workspace("hydrolysate")
    with pytest.raises(ValueError, match="no food pipeline is configured for workspace 'cosmetic'"):
        registry.require_configured_workspace("cosmetic")
    _, purified = registry.build_food_stages(config())
    assert [s.name for s in purified][0] == "food_digestion"
    condition = HydrolysisCondition(pathway="pepsin_only", stages=[dict(ph=2, temperature_c=37, time_min=60)], enzyme_ratio_pct=1, protein_concentration_g_per_l=50)
    _, hydrolysate = registry.build_food_stages(FoodRunConfig(workspace="hydrolysate", conditions=[condition], run_id="r", artifacts_dir="x", model_store="x", stages={}, fasta_path="f"))
    assert [s.name for s in hydrolysate] == ["hydrolysate_recipes", "hydrolysate_cheap_filters", "hydrolysate_simulation", "hydrolysate_endpoints", "hydrolysate_ranking"]


def test_a_stage_missing_from_the_run_config_is_enabled(fakes):
    setup, candidate = registry.build_food_stages(config())
    assert [type(s) for s in setup] == [FakeSetup]
    assert [type(s) for s in candidate] == [FakeCandidate]


def test_a_disabled_stage_is_left_out(fakes):
    setup, candidate = registry.build_food_stages(config(fake_setup={"enabled": False}, fake_candidate={"enabled": False}))
    assert (setup, candidate) == ([], [])
