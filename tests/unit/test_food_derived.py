"""What the saved peptides leave out because it can be worked out, and that it comes back exactly."""

from __future__ import annotations

import copy

import pytest

from food.b_digestion.purified_peptide.settings import DEFAULT_SETTINGS
from food.shared import run_store
from food.shared.derived import ORIGIN_DERIVED, PEPTIDE_DERIVED, restore_derived, without_derived
from food.shared.module_entities import Protein
from food.shared.io import FoodBoundaryWriter, load_ranked_candidates
from food.shared.candidate import FoodPeptideCandidate, ParentOrigin

STAGES = [{"stage": "gastric", "enzymes": ["pepsin_ph1.3"], "ph": 1.3}, {"stage": "intestinal", "enzymes": ["trypsin", "chymotrypsin_high"], "ph": 7.5}]
CUT = {"position_in_precursor": 36, "p1_residue": "F", "p1_prime_residue": "E", "cleaved_by": ["intestinal:chymotrypsin_high"]}


def saved_peptide() -> dict:
    """A ranked peptide as the run used to save it, in full: EMPPCGSSACR from the protein PRT-0001, residues 11 to 21 of a chain that starts at residue 27 of its UniProt entry."""
    return {
        "id": "PEP-E71BA4CDA492", "sequence": "EMPPCGSSACR", "origin_type": "DIGESTION_DERIVED", "evidence_class": "THEORETICAL", "material_class": "peptide",
        "generation_method": "in_silico_digestion", "chemistry_notes": "linear; free N- and C-termini; no modifications", "lcms_evidence": [],
        "parent_clusters": ["family:Pea: Legumin"], "mono_mass": 1136.44129, "avg_mass": 1137.31, "digestion_product_type": "FINAL_PRODUCT", "any_parent_allergen_source": False,
        "predictions": {"ranking": {"rank": 1}},
        "parents": [{
            "protein_id": "PRT-0001", "accession": "A0A9D5BG17", "start_in_product": 11, "end_in_product": 21, "start_in_precursor": 37, "end_in_precursor": 47,
            "pathway": "gastric_to_intestinal", "stage": "intestinal", "enzymes": ["trypsin", "chymotrypsin_high"], "ph": 7.5, "missed_cleavages_stage": 0, "missed_cleavages_final": 0,
            "n_term": "intestinal:chymotrypsin_high", "c_term": "intestinal:trypsin", "is_limit_product": True, "allergen_source": False, "digestion_product_type": "FINAL_PRODUCT",
            "digestion_detail": {"of": "peptide", "protein_id": "PRT-0001", "accession": "A0A9D5BG17", "start_in_precursor": 37, "end_in_precursor": 47, "pathway": "gastric_to_intestinal",
                                 "stages": STAGES, "n_side_cut": CUT, "c_side_cut": "protein terminus", "residue_before": "F", "residue_after": None, "cuts_inside_after_the_pathway": [],
                                 "product_type": "FINAL_PRODUCT"}}],
    }


@pytest.fixture
def run_dir(tmp_path):
    run_store.write_proteins(str(tmp_path), [Protein(protein_id="PRT-0001", sequence="A" * 104, sequence_checksum="x", ingested_at="2026-12-08T00:00:00+00:00", food_source="Pea", accession="A0A9D5BG17",
                                                   precursor_start=27, precursor_end=130, cluster="family:Pea: Legumin", cluster_source="family", allergen_flag=False)])
    return str(tmp_path)


def test_a_saved_peptide_leaves_out_what_can_be_worked_out_and_nothing_else():
    saved = without_derived(saved_peptide())
    assert not set(PEPTIDE_DERIVED) & set(saved) and set(saved) == set(saved_peptide()) - set(PEPTIDE_DERIVED)
    (origin,) = saved["parents"]
    assert not set(ORIGIN_DERIVED) & set(origin) and origin["allergen_source"] is False and origin["start_in_product"] == 11  # the protein facts are put back by another step
    assert set(origin["digestion_detail"]) == {"n_side_cut", "c_side_cut", "residue_before", "residue_after", "cuts_inside_after_the_pathway"}


def test_what_was_left_out_comes_back_exactly(run_dir):
    assert restore_derived([without_derived(saved_peptide())], run_dir) == [saved_peptide()]


def test_what_a_candidate_already_carries_is_kept(run_dir):
    older = saved_peptide()  # a run saved before the fields were left out
    older["parent_clusters"] = ["a cluster the proteins no longer name"]
    older["parents"][0]["start_in_precursor"] = 99
    assert restore_derived([copy.deepcopy(older)], run_dir) == [older]


def test_the_stages_of_a_route_come_from_the_settings_the_run_saved(run_dir):
    settings = DEFAULT_SETTINGS.to_dict()
    settings["pathways"] = [{"id": "gastric_to_intestinal", "stages": [{"name": "only", "enzymes": ["trypsin"], "ph": 8.0}]}]
    run_store.write_digestion_settings(run_dir, settings)
    (back,) = restore_derived([without_derived(saved_peptide())], run_dir)
    assert back["parents"][0]["digestion_detail"]["stages"] == [{"stage": "only", "enzymes": ["trypsin"], "ph": 8.0}]


def test_an_intermediate_product_and_an_unknown_allergen_flag_are_worked_out_too(run_dir):
    c = saved_peptide()
    c["parents"][0].update(is_limit_product=False, allergen_source=None)
    c["parents"][0]["digestion_detail"]["cuts_inside_after_the_pathway"] = [{"position_in_peptide": 3}]
    (back,) = restore_derived([without_derived(c)], run_dir)
    assert (back["digestion_product_type"], back["any_parent_allergen_source"], back["parents"][0]["digestion_detail"]["product_type"]) == ("INTERMEDIATE_PRODUCT", None, "INTERMEDIATE_PRODUCT")


def test_the_masses_are_worked_out_from_the_sequence(run_dir):
    (back,) = restore_derived([without_derived(saved_peptide())], run_dir)
    assert (back["mono_mass"], back["avg_mass"]) == (1136.44129, 1137.31)
    assert FoodPeptideCandidate(id="PEP-E71BA4CDA492", sequence="EMPPCGSSACR", origin_type="LITERATURE_KNOWN").mono_mass == 1136.44129


def test_a_ranked_peptide_is_written_without_them_and_reloads_whole(run_dir):
    c = FoodPeptideCandidate(
        id="PEP-E71BA4CDA492", sequence="EMPPCGSSACR", origin_type="DIGESTION_DERIVED", parent_clusters=["family:Pea: Legumin"], predictions={"ranking": {"rank": 1}},
        parents=[ParentOrigin(protein_id="PRT-0001", accession="A0A9D5BG17", start_in_product=11, end_in_product=21, start_in_precursor=37, end_in_precursor=47, pathway="gastric_to_intestinal",
                              stage="intestinal", is_limit_product=True)])
    FoodBoundaryWriter(run_dir).write("food_ranking_decision", [c], run_id="r1")
    saved = (run_store.read_ranked_peptides(run_dir))[0]
    assert not set(PEPTIDE_DERIVED) & set(saved) and not set(ORIGIN_DERIVED) & set(saved["parents"][0])
    (back,) = load_ranked_candidates(run_dir)
    assert back.parent_clusters == ["family:Pea: Legumin"] and back.mono_mass == c.mono_mass and back.digestion_product_type == "FINAL_PRODUCT"
    assert (back.parents[0].accession, back.parents[0].start_in_precursor, back.parents[0].end_in_precursor) == ("A0A9D5BG17", 37, 47)
    assert back.any_parent_allergen_source is False  # from the run's protein record


def test_the_digestion_settings_are_saved_as_one_document_and_read_back(tmp_path):
    assert run_store.read_digestion_settings(str(tmp_path)) is None
    run_store.write_digestion_settings(str(tmp_path), DEFAULT_SETTINGS.to_dict())
    assert run_store.read_digestion_settings(str(tmp_path)) == DEFAULT_SETTINGS.to_dict()
