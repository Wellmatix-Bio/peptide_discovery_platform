"""A run's proteins reach the pipeline from the saved Protein entities, with the library's record and a cluster; a run started from its config alone ingests its FASTA first."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))

from backend.worker_food.worker import load_run_proteins  # noqa: E402
from food.a_proteins.ingest import ingest_library  # noqa: E402
from food.a_proteins.library import library  # noqa: E402
from food.pipeline.run_config import FoodRunConfig  # noqa: E402
from food.shared.run_store import read_protein_qc_issues, read_proteins, write_proteins  # noqa: E402

L = library()
NEW = "MKVLAAGIVGLLLAQPSAFAEQ" * 2  # not in the library


def config(tmp_path, **kw) -> FoodRunConfig:
    run_dir = tmp_path / "runs" / "t1"
    run_dir.mkdir(parents=True, exist_ok=True)
    return FoodRunConfig(fasta_path=str(run_dir / "proteins.fasta"), run_id="t1", artifacts_dir=str(tmp_path), model_store="", stages={}, **kw)


def test_saved_proteins_arrive_with_family_flag_release_and_a_family_cluster(tmp_path):
    chosen = L.resolve([L.proteins[0].substrate_id, L.proteins[300].substrate_id])
    cfg = config(tmp_path)
    write_proteins(str(tmp_path / "runs" / "t1"), ingest_library(chosen))
    proteins = load_run_proteins(cfg)
    assert [p.substrate_id for p in proteins] == ["PRT-0001", "PRT-0002"]
    for p, c in zip(proteins, chosen):
        assert (p.protein_family, p.allergen_source, p.version, p.uniprot_release, p.food_source) == (c.protein_family, c.allergen_source, c.sequence_version, c.uniprot_release, c.food_source)
        assert p.cluster == f"family:{c.food_source}: {c.protein_family}" and p.cluster_source == "family"


def test_the_clusters_are_saved_back_onto_the_proteins(tmp_path):
    chosen = L.resolve([L.proteins[0].substrate_id])
    write_proteins(str(tmp_path / "runs" / "t1"), ingest_library(chosen))
    load_run_proteins(config(tmp_path))
    (saved,) = read_proteins(str(tmp_path / "runs" / "t1"))
    assert (saved.cluster, saved.cluster_source) == (f"family:{chosen[0].food_source}: {chosen[0].protein_family}", "family")
    assert saved.sequence == chosen[0].sequence  # nothing else changed


def test_a_flag_the_library_gives_is_not_overridden_by_the_runs_allergen_status(tmp_path):
    flagged_false = next(p for p in L.proteins if p.allergen_source is False)
    write_proteins(str(tmp_path / "runs" / "t1"), ingest_library([flagged_false]))
    (p,) = load_run_proteins(config(tmp_path, allergen_source=True))
    assert p.allergen_source is False


def test_a_run_started_from_its_config_alone_ingests_its_fasta_first(tmp_path):
    known = L.proteins[0]
    cfg = config(tmp_path, food_source="Whey", allergen_source=True)
    Path(cfg.fasta_path).write_text(f">MY-1\n{known.sequence}\n>NEW1\n{NEW}\n>BAD\nAAXGG\n", encoding="utf-8")
    matched, unmatched = load_run_proteins(cfg)
    assert (matched.protein_family, matched.allergen_source, matched.version) == (known.protein_family, known.allergen_source, known.sequence_version)
    assert (unmatched.protein_family, unmatched.allergen_source, unmatched.version, unmatched.food_source) == (None, True, None, "Whey")  # the run's own status covers what the library does not
    assert unmatched.cluster_source in ("sequence", "protein_id") and matched.cluster_source == "family"
    run_dir = str(tmp_path / "runs" / "t1")
    assert [p.protein_id for p in read_proteins(run_dir)] == ["PRT-0001", "PRT-0002"]
    assert [(i.record, i.code) for i in read_protein_qc_issues(run_dir)] == [(3, "NONSTANDARD_RESIDUES")]
