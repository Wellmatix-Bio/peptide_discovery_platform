"""FASTA reading with QC, the reader of the digestion route and of the library."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))

from food.a_proteins.fasta import read_fasta  # noqa: E402


def write(tmp_path, fasta: str):
    f = tmp_path / "s.fasta"
    f.write_text(fasta, encoding="utf-8")
    return f


def test_fasta_with_bad_records_reports_each_one_and_drops_none_silently(tmp_path):
    f = write(tmp_path, ">good\nAAKGG\n>bad\nAAXGG\n>good\nAAKGG\n>empty\n")
    subs, issues = read_fasta(f)
    assert [s.accession for s in subs] == ["good"]
    assert [(i.substrate_id, i.code) for i in issues] == [("bad:1-5", "NONSTANDARD_RESIDUES"), ("good:1-5", "DUPLICATE_ID"), ("empty:1-0", "EMPTY_SEQUENCE")]


def test_two_records_with_the_same_sequence_each_get_a_duplicate_sequence_warning_and_both_are_kept(tmp_path):
    f = write(tmp_path, ">P1\nAAKGG\n>P2\nAAKGG\n>P3\nAAKGC\n")
    substrates, issues = read_fasta(f)
    assert len(substrates) == 3
    assert [(i.substrate_id, i.code, i.severity) for i in issues] == [("P1:1-5", "DUPLICATE_SEQUENCE", "warning"), ("P2:1-5", "DUPLICATE_SEQUENCE", "warning")]
