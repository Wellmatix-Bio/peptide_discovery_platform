"""The food protein library: known food proteins (whey, casein, soy, pea, wheat) with their source provenance, for the food pipeline.

Two uses:
- Library discovery: a customer picks library proteins and runs the pipeline without uploading anything.
- Library matching: an uploaded protein that is exactly a library protein gets the library's family, allergen-source flag, version, UniProt release and the rest of its record.
  An uploaded protein that is not in the library is never rejected for that, and nothing is reported about it: it keeps what the customer supplied.

A library protein is a digestion substrate: one mature chain of a UniProt protein, the unit the digestion stage cuts. The data is a copy of the Phase 1 protein library, with its
UniProt release recorded in `data/MANIFEST.json`. Standard library only, so the API can use it without the pipeline.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import tempfile
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from common import storage
from food.a_proteins.fasta import Substrate, read_fasta

BUNDLED_DATA = Path(__file__).resolve().parent / "data"
DATA = BUNDLED_DATA  # the copy that ships with the code


LIBRARY_FILES = ("digestion_substrates.fasta", "source_records.csv", "MANIFEST.json")
_downloaded: dict[str, Path] = {}


class LibraryFilesMissing(RuntimeError):
    """A library file is not in the folder FOOD_LIBRARY_DIR points to."""


def data_dir() -> Path:
    """The folder holding the three library files. FOOD_LIBRARY_DIR is a local folder (the setting under DEV_MODE) or a gs:// folder (the setting in the cloud, downloaded once per process);
    empty means the copy bundled with the code."""
    setting = os.environ.get("FOOD_LIBRARY_DIR", "").strip()
    if not setting:
        return BUNDLED_DATA
    if not storage.is_gcs_path(setting):
        return Path(setting)
    if setting not in _downloaded:
        target = Path(tempfile.mkdtemp(prefix="food_library_"))
        for name in LIBRARY_FILES:
            source = storage.join(setting, name)
            try:
                (target / name).write_text(storage.read_text(source), encoding="utf-8")
            except Exception as exc:  # a missing object, no permission or no network: say which file and where
                raise LibraryFilesMissing(f"food library file {name} could not be read from {source}: {type(exc).__name__}: {exc}") from exc
        _downloaded[setting] = target
    return _downloaded[setting]

class UnknownLibraryProteins(ValueError):
    def __init__(self, missing: list[str]):
        super().__init__(f"not in the library: {', '.join(missing[:10])}{' ...' if len(missing) > 10 else ''}")
        self.missing = missing


@dataclass(frozen=True)
class LibraryProtein:
    substrate_id: str
    accession: str
    name: str
    food_source: str
    kind: str
    length: int
    sequence: str
    header: str
    protein_family: str | None
    organism: str | None
    allergen_source: bool | None
    sequence_version: str | None
    uniprot_release: str | None
    retrieved_at: str | None
    n_terminus: str | None = None  # the chain's N-terminal end (a TERMINUS_MEANING code); None when the FASTA header has none
    c_terminus: str | None = None
    precursor_start: int = 1  # residue 1 of the chain in the UniProt entry
    precursor_end: int = 1
    taxon_id: int | None = None
    source_status: str | None = None
    reviewed: bool | None = None

    def info(self) -> dict:
        """The protein without its sequence, for listings."""
        return {k: v for k, v in self.__dict__.items() if k not in ("sequence", "header")}


def _flag(value: str | None) -> bool | None:
    return {"True": True, "False": False}.get(value or "")


class FoodLibrary:
    def __init__(self, folder: Path | None = None):
        data_dir = folder or globals()["data_dir"]()
        substrates, issues = read_fasta(data_dir / "digestion_substrates.fasta")
        if issues:
            raise ValueError(f"the library FASTA has QC issues: {issues[:3]}")
        with open(data_dir / "source_records.csv", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            self.record_columns = list(reader.fieldnames or [])
            self.records = {r["accession"]: r for r in reader}
        self.manifest = json.loads((data_dir / "MANIFEST.json").read_text(encoding="utf-8"))
        self._substrates = {s.substrate_id: s for s in substrates}
        self.proteins = [self._protein(s) for s in substrates]
        self.by_id = {p.substrate_id: p for p in self.proteins}
        self._by_sequence: dict[str, LibraryProtein] = {}
        for p in self.proteins:
            self._by_sequence.setdefault(hashlib.sha256(p.sequence.encode()).hexdigest(), p)

    def _protein(self, s: Substrate) -> LibraryProtein:
        r = self.records.get(s.accession, {})
        return LibraryProtein(
            substrate_id=s.substrate_id, accession=s.accession, name=r.get("protein_name") or s.name.replace("_", " "), food_source=s.food_source or r.get("food_source", ""),
            kind=s.kind, length=len(s.sequence), sequence=s.sequence, header=s.header, protein_family=r.get("protein_family") or None, organism=r.get("organism") or None,
            n_terminus=s.n_terminus or None, c_terminus=s.c_terminus or None, allergen_source=_flag(r.get("allergen_source_flag")), sequence_version=r.get("sequence_version") or None, uniprot_release=r.get("uniprot_release") or None,
            retrieved_at=r.get("retrieved_at") or None, precursor_start=s.precursor_start, precursor_end=s.precursor_end,
            taxon_id=int(r["taxon_id"]) if r.get("taxon_id") else None, source_status=r.get("source_status") or None, reviewed=_flag(r.get("reviewed")))

    # ------------------------------------------------------------------ discovery
    def summary(self) -> dict:
        families: dict[tuple[str, str], int] = {}
        for p in self.proteins:
            key = (p.food_source, p.protein_family or "unclassified")
            families[key] = families.get(key, 0) + 1
        by_source: dict[str, int] = {}
        for p in self.proteins:
            by_source[p.food_source] = by_source.get(p.food_source, 0) + 1
        flags = {"allergen_source": sum(p.allergen_source is True for p in self.proteins), "not_flagged": sum(p.allergen_source is False for p in self.proteins),
                 "not_recorded": sum(p.allergen_source is None for p in self.proteins)}
        return {"manifest": {k: self.manifest[k] for k in ("name", "uniprot_release", "retrieved_at", "note")}, "total": len(self.proteins), "by_food_source": by_source,
                "families": [{"food_source": s, "family": f, "count": n} for (s, f), n in sorted(families.items())], "allergen_source_flags": flags}

    def search(self, food_source: str | None = None, family: str | None = None, q: str | None = None, limit: int = 50, offset: int = 0) -> tuple[int, list[LibraryProtein]]:
        """(total matching, one page). `q` matches the accession, substrate id, protein name or family, ignoring case."""
        needle = (q or "").strip().lower()
        hits = [p for p in self.proteins
                if (not food_source or p.food_source.lower() == food_source.lower())
                and (not family or (p.protein_family or "").lower() == family.lower())
                and (not needle or needle in " ".join([p.accession, p.substrate_id, p.name, p.protein_family or ""]).lower())]
        return len(hits), hits[offset:offset + limit]

    def resolve(self, substrate_ids: list[str]) -> list[LibraryProtein]:
        """The proteins for these substrate ids, in the order given and without repeats; UnknownLibraryProteins when any is not in the library."""
        unique = list(dict.fromkeys(substrate_ids))
        missing = [i for i in unique if i not in self.by_id]
        if missing:
            raise UnknownLibraryProteins(missing)
        return [self.by_id[i] for i in unique]

    def substrates(self, proteins: list[LibraryProtein]) -> list[Substrate]:
        """The parsed FASTA records of these proteins, for the digestion engine."""
        return [self._substrates[p.substrate_id] for p in proteins]

    # ------------------------------------------------------------------ what a run is given
    def fasta_text(self, proteins: list[LibraryProtein]) -> str:
        return "".join(f">{p.header}\n{p.sequence}\n" for p in proteins)

    # ------------------------------------------------------------------ matching an upload
    def exact(self, sequence: str) -> LibraryProtein | None:
        """The library protein with exactly this sequence, or None."""
        return self._by_sequence.get(hashlib.sha256(sequence.encode()).hexdigest())


@lru_cache(maxsize=1)
def library() -> FoodLibrary:
    return FoodLibrary()
