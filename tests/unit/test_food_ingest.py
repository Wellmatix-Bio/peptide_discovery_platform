"""Module A ingestion: what an upload or a library pick becomes, and what is dropped, left out or filled in."""

from __future__ import annotations

import hashlib

import pytest

from food.a_proteins.ingest import LIBRARY_EDITABLE, ingest_library, ingest_upload
from food.a_proteins.library import library

L = library()
NOW = "2026-12-08T09:00:00+00:00"
NEW = "MKVLAAGIVGLLLAQPSAFAEQ" * 2  # not in the library
KNOWN = L.by_id["A0A023GQG9:22-749"]


def upload(text: str, **kw):
    return ingest_upload(text, L, food_source=kw.pop("food_source", "Whey"), now=NOW, **kw)


def test_each_kept_record_becomes_a_protein_numbered_in_input_order():
    proteins, issues = upload(f">MY1\n{NEW}\n>MY2\nAAKGGAAKCC\n")
    assert issues == [] and [p.protein_id for p in proteins] == ["PRT-0001", "PRT-0002"]
    p = proteins[0]
    assert (p.sequence, p.accession, p.food_source, p.ingested_at) == (NEW, "MY1", "Whey", NOW)
    assert p.sequence_checksum == hashlib.sha256(NEW.encode()).hexdigest()
    assert (p.precursor_start, p.precursor_end, p.n_terminus, p.c_terminus) == (1, len(NEW), "FREE", "FREE")
    assert (p.supplier, p.lot_id, p.price_per_g, p.available_mass_mg, p.cluster, p.cluster_source) == (None,) * 6


def test_a_record_with_no_sequence_a_nonstandard_residue_or_a_range_that_does_not_fit_is_dropped():
    proteins, issues = upload(f">E\n>X\nAAXGG\n>R:1-9\nAAKGG\n>OK\n{NEW}\n")
    assert [p.accession for p in proteins] == ["OK"] and proteins[0].protein_id == "PRT-0001"
    assert [(i.record, i.code, i.severity, i.protein_id, i.header) for i in issues] == [
        (1, "EMPTY_SEQUENCE", "error", None, "E"),
        (2, "NONSTANDARD_RESIDUES", "error", None, "X"),
        (3, "RANGE_LENGTH_MISMATCH", "error", None, "R:1-9"),
    ]


def test_a_later_record_with_a_sequence_already_seen_is_left_out_with_a_warning_naming_the_kept_one():
    proteins, issues = upload(f">A\n{NEW}\n>B\n{NEW}\n>C\nAAKGGAAKCC\n")
    assert [p.accession for p in proteins] == ["A", "C"] and [p.protein_id for p in proteins] == ["PRT-0001", "PRT-0002"]
    (issue,) = issues
    assert (issue.record, issue.code, issue.severity, issue.protein_id) == (2, "DUPLICATE_SEQUENCE", "warning", None) and "PRT-0001" in issue.message


def test_an_exact_library_match_fills_what_the_upload_cannot_know():
    (p,), issues = upload(f">MY-WHEY-1\n{KNOWN.sequence}\n")
    assert issues == [] and p.accession == "MY-WHEY-1" and p.food_source == "Whey"  # the user's, not the library's Wheat
    assert (p.allergen_flag, p.protein_family, p.sequence_version, p.uniprot_release) == (KNOWN.allergen_source, KNOWN.protein_family, KNOWN.sequence_version, KNOWN.uniprot_release)
    assert (p.organism, p.taxon_id, p.source_status, p.reviewed) == (KNOWN.organism, 4565, "source_species_match", False)
    assert (p.precursor_start, p.precursor_end) == (22, 749) and (p.n_terminus, p.c_terminus) == ("SIGNAL_CLEAVED", "SEQ_END") and p.name == KNOWN.name


def test_a_protein_that_is_not_in_the_library_is_kept_with_those_fields_empty_and_no_issue():
    (p,), issues = upload(f">NEW1\n{NEW}\n")
    assert issues == []
    assert (p.allergen_flag, p.protein_family, p.sequence_version, p.uniprot_release, p.organism, p.taxon_id, p.source_status, p.reviewed) == (None,) * 8


def test_the_same_accession_with_another_sequence_gets_no_library_data_and_no_issue():
    (p,), issues = upload(f">{KNOWN.accession}\n{KNOWN.sequence[:-1]}\n")
    assert issues == [] and p.allergen_flag is None and p.protein_family is None


def test_the_request_level_allergen_status_covers_only_what_the_library_does_not():
    proteins, _ = upload(f">K\n{KNOWN.sequence}\n>N\n{NEW}\n", allergen_source=False)
    assert [p.allergen_flag for p in proteins] == [KNOWN.allergen_source, False]
    assert [p.allergen_flag for p in upload(f">N\n{NEW}\n")[0]] == [None]


def test_the_header_gives_the_range_the_tags_and_the_ends():
    (p,), _ = upload(f">X9:10-{9 + len(NEW)} NAME=beta KIND=chain FS=Soy NTERM=PROPEP_CLEAVED CTERM=SEQ_END\n{NEW}\n")
    assert (p.accession, p.precursor_start, p.precursor_end, p.name, p.kind, p.food_source, p.n_terminus, p.c_terminus) == ("X9", 10, 9 + len(NEW), "beta", "chain", "Soy", "PROPEP_CLEAVED", "SEQ_END")


def test_an_upload_needs_a_food_source_from_the_header_the_request_or_an_edit():
    with pytest.raises(ValueError, match="records 1, 3 have no food source"):
        ingest_upload(f">A\n{NEW}\n>B FS=Soy\nAAKGGAAKCC\n>C\nKKGGAACC\n", L, now=NOW)
    (p, q), _ = ingest_upload(f">A\n{NEW}\n>B FS=Soy\nAAKGGAAKCC\n", L, now=NOW, edits={1: {"food_source": "Pea"}})
    assert (p.food_source, q.food_source) == ("Pea", "Soy")


def test_an_edit_wins_over_the_header_and_the_library_and_sets_the_supplier_fields():
    edits = {1: {"accession": "Z1", "name": "mine", "n_terminus": "ACETYLATED", "precursor_start": 5, "precursor_end": 99, "supplier": "Acme", "lot_id": "L7", "price_per_g": {"value": 3}, "available_mass_mg": 500}}
    (p,), _ = upload(f">K NAME=header\n{KNOWN.sequence}\n", edits=edits)
    assert (p.accession, p.name, p.n_terminus, p.precursor_start, p.precursor_end) == ("Z1", "mine", "ACETYLATED", 5, 99)
    assert (p.supplier, p.lot_id, p.price_per_g, p.available_mass_mg) == ("Acme", "L7", {"value": 3}, 500)
    assert p.protein_family == KNOWN.protein_family  # what an edit does not set stays


def test_an_edit_that_names_a_record_the_upload_does_not_have_is_refused():
    with pytest.raises(ValueError, match="edits name records 3 but the upload has 1"):
        upload(f">A\n{NEW}\n", edits={3: {"name": "x"}})


def test_text_that_is_not_fasta_is_refused():
    for text, why in (("AAKGG\n", "before the first"), ("\n\n", "no FASTA records")):
        with pytest.raises(ValueError, match=why):
            upload(text)


def test_picked_library_proteins_become_proteins_with_the_librarys_own_record():
    a, b = L.resolve([KNOWN.substrate_id, L.proteins[1].substrate_id])
    first, second = ingest_library([a, b], now=NOW)
    assert (first.protein_id, second.protein_id) == ("PRT-0001", "PRT-0002")
    assert (first.accession, first.food_source, first.precursor_start, first.precursor_end, first.allergen_flag, first.protein_family, first.reviewed) == (
        "A0A023GQG9", "Wheat", 22, 749, KNOWN.allergen_source, KNOWN.protein_family, False)
    assert first.sequence_checksum == hashlib.sha256(KNOWN.sequence.encode()).hexdigest()


def test_a_picked_library_protein_takes_only_the_supplier_fields_from_an_edit():
    assert LIBRARY_EDITABLE == ("supplier", "lot_id", "price_per_g", "available_mass_mg")
    (p,) = ingest_library([KNOWN], edits={KNOWN.substrate_id: {"supplier": "Acme", "food_source": "Soy", "name": "x"}}, now=NOW)
    assert (p.supplier, p.food_source, p.name) == ("Acme", "Wheat", KNOWN.name)
    with pytest.raises(ValueError, match="were not picked: NOPE"):
        ingest_library([KNOWN], edits={"NOPE": {"supplier": "x"}}, now=NOW)
