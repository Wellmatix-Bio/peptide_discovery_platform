"""Running food stages with the platform runner: the stage-builder hook, the empty start, and keeping food fields on reload."""

from __future__ import annotations

import inspect
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))

from common.io import BoundaryWriter  # noqa: E402
from food.shared.io import load_food_candidates_jsonl  # noqa: E402
from food.shared.module_entities import Protein  # noqa: E402
from food.shared.protein_facts import (
    load_protein_facts,
    restore_parent_facts,
)  # noqa: E402
from food.shared.run_store import write_proteins  # noqa: E402
from food.pipeline.runner import FoodPipelineRunner  # noqa: E402
from registry import build_stages  # noqa: E402
from runner import PipelineRunner  # noqa: E402
from food.shared.candidate import FoodPeptideCandidate, ParentOrigin  # noqa: E402
from schemas.run_config import RunConfig  # noqa: E402


def config(tmp_path, seed="") -> RunConfig:
    return RunConfig(
        seed_candidates_path=seed,
        artifacts_dir=str(tmp_path),
        model_store=str(tmp_path),
        stages={},
        run_id="t1",
    )


def food_candidate(**kw) -> FoodPeptideCandidate:
    base = {
        "id": "PEP-000000000001",
        "sequence": "AAK",
        "origin_type": "DIGESTION_DERIVED",
        "generation_method": "in_silico_digestion",
        "parents": [
            ParentOrigin(
                protein_id="P1:1-8",
                allergen_source=True,
                enzymes=["trypsin"],
                ph=7.5,
                start_in_product=1,
                end_in_product=3,
            )
        ],
        "mono_mass": 300.1,
    }
    return FoodPeptideCandidate(**{**base, **kw})


def run_proteins(**kw):
    return [
        Protein(
            **{
                "protein_id": "P1:1-8",
                "sequence": "AAKGGAAK",
                "sequence_checksum": "abc",
                "ingested_at": "2026-12-08T00:00:00+00:00",
                "food_source": "Whey",
                "precursor_start": 1,
                "precursor_end": 8,
                "sequence_version": "2",
                "allergen_flag": True,
                "n_terminus": "SEQ_START",
                **kw,
            }
        )
    ]


def test_the_default_stage_builder_is_the_one_the_other_pipelines_use():
    assert (
        inspect.signature(PipelineRunner.__init__).parameters["stage_builder"].default
        is build_stages
    )


def test_a_runner_uses_the_stage_builder_it_is_given(tmp_path):
    runner = PipelineRunner(
        config(tmp_path), stage_builder=lambda cfg: (["setup"], ["candidate"])
    )
    assert (runner.setup_stages, runner.candidate_stages) == (["setup"], ["candidate"])


def test_a_food_run_starts_with_no_candidates_and_needs_no_seed_file(tmp_path):
    assert FoodPipelineRunner(config(tmp_path))._load_entry_candidates() == []


def test_a_food_run_can_enter_from_a_stage_file(tmp_path):
    c = food_candidate()
    BoundaryWriter(str(tmp_path)).write("s03_food_digestion", [c], run_id="t1")
    write_proteins(str(tmp_path), run_proteins())
    seed = tmp_path / "candidates" / "s03_food_digestion.jsonl"
    (entry,) = FoodPipelineRunner(config(tmp_path, str(seed)))._load_entry_candidates()
    assert (
        entry.parents[0].protein_id == c.parents[0].protein_id
        and entry.parents[0].allergen_source is True
    )


def test_every_food_field_survives_a_save_and_reload(tmp_path):
    parent = ParentOrigin(
        protein_id="P1:1-8",
        allergen_source=True,
        food_source="Whey",
        protein_checksum="abc",
        protein_n_terminus="SEQ_START",
        protein_c_terminus="FREE",
        enzymes=["trypsin"],
        ph=7.5,
        start_in_product=1,
        end_in_product=3,
    )  # the facts the run's proteins put back
    c = food_candidate(
        parents=[parent],
        predictions={"x": 1},
        parent_clusters=["c1"],
        avg_mass=300.5,
        chemistry_notes="linear",
    )
    BoundaryWriter(str(tmp_path)).write("s03", [c], run_id="t1")
    write_proteins(str(tmp_path), run_proteins(sequence_version=None))
    (back,) = load_food_candidates_jsonl(str(tmp_path / "candidates" / "s03.jsonl"))
    assert back == c
    assert back.any_parent_allergen_source is True


def test_the_protein_facts_are_saved_once_per_run_and_not_on_each_parent(tmp_path):
    c = food_candidate()
    BoundaryWriter(str(tmp_path)).write("s03", [c], run_id="t1")
    saved = (tmp_path / "candidates" / "s03.jsonl").read_text(encoding="utf-8")
    assert '"allergen_source"' not in saved and '"protein_checksum"' not in saved
    (bare,) = load_food_candidates_jsonl(
        str(tmp_path / "candidates" / "s03.jsonl")
    )  # no proteins.jsonl: nothing to put back
    assert (
        bare.parents[0].allergen_source is None
        and bare.any_parent_allergen_source is None
    )
    write_proteins(str(tmp_path), run_proteins())
    assert load_protein_facts(str(tmp_path)) == {
        "P1:1-8": {
            "protein_version": "2",
            "protein_checksum": "abc",
            "food_source": "Whey",
            "allergen_source": True,
            "protein_n_terminus": "SEQ_START",
            "protein_c_terminus": "FREE",
        }
    }


def test_restoring_facts_on_saved_dicts_fills_missing_ones_and_keeps_existing_ones():
    facts = {"P1": {"food_source": "Whey", "allergen_source": True}}
    saved = [
        {
            "parents": [
                {"protein_id": "P1"},
                {"protein_id": "P1", "food_source": "Soy"},
                {"protein_id": "other"},
            ]
        },
        {"parents": []},
    ]
    restore_parent_facts(saved, facts)
    assert saved[0]["parents"] == [
        {"protein_id": "P1", "food_source": "Whey", "allergen_source": True},
        {"protein_id": "P1", "food_source": "Soy", "allergen_source": True},
        {"protein_id": "other"},
    ]


def test_a_missing_file_is_named(tmp_path):
    with pytest.raises(FileNotFoundError, match="nope.jsonl"):
        load_food_candidates_jsonl(str(tmp_path / "nope.jsonl"))
