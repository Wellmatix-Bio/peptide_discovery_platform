"""Module A: the proteins of a run, from an upload or from library picks, as `Protein` entities.

Upload: every FASTA record is checked; one with no sequence, a residue outside the 20 standard ones or a header range that does not fit its sequence is dropped, and so is a
later record with a sequence already seen. Each survivor gets the next `PRT-0001` id and is compared with the library by its sequence checksum: an exact match fills the fields the
upload cannot know (allergen flag, family, version, release, organism ...), no match leaves them empty and is never an issue. Standard library only, so the API can use it.
"""

from __future__ import annotations

import hashlib
from datetime import datetime, timezone

from food.a_proteins.fasta import STANDARD, _ID_RANGE, _KV
from food.a_proteins.library import FoodLibrary, LibraryProtein
from food.shared.module_entities import Protein, ProteinQCIssue

PROTEIN_ID = "PRT-{:04d}"
#: What a caller may set on one protein of an upload, and on one picked from the library (whose other fields are the library's).
UPLOAD_EDITABLE = (
    "accession",
    "name",
    "kind",
    "food_source",
    "precursor_start",
    "precursor_end",
    "n_terminus",
    "c_terminus",
    "supplier",
    "lot_id",
    "price_per_g",
    "available_mass_mg",
)
LIBRARY_EDITABLE = ("supplier", "lot_id", "price_per_g", "available_mass_mg")


def sequence_checksum(sequence: str) -> str:
    return hashlib.sha256(sequence.encode()).hexdigest()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _records(text: str) -> list[tuple[str, str]]:
    """(header without '>', sequence) of every record; ValueError when the text is not FASTA."""
    records: list[tuple[str, list[str]]] = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith(">"):
            records.append((line[1:], []))
        elif records:
            records[-1][1].append(line)
        else:
            raise ValueError(
                "sequence data before the first '>' header; not a FASTA file"
            )
    if not records:
        raise ValueError("no FASTA records found")
    return [
        (header, "".join(parts).upper().replace("*", "")) for header, parts in records
    ]


def _only(edit: dict | None, allowed: tuple[str, ...]) -> dict:
    return {k: v for k, v in (edit or {}).items() if k in allowed and v is not None}


def ingest_upload(
    text: str,
    library: FoodLibrary,
    *,
    food_source: str | None = None,
    allergen_source: bool | None = None,
    edits: dict[int, dict] | None = None,
    now: str | None = None,
) -> tuple[list[Protein], list[ProteinQCIssue]]:
    """(proteins, issues) of an upload. `edits` is {1-based record position: fields to set} (UPLOAD_EDITABLE); a field it sets wins over the header and the library.
    `food_source` and `allergen_source` cover the records whose header or library match says nothing. ValueError when the text is not FASTA or a surviving record has no food source.
    """
    now = now or _now()
    proteins: list[Protein] = []
    issues: list[ProteinQCIssue] = []
    seen: dict[str, str] = {}
    lacking: list[int] = []
    records = _records(text)
    unknown = sorted(k for k in (edits or {}) if k > len(records))
    if unknown:
        raise ValueError(
            f"edits name records {', '.join(map(str, unknown))} but the upload has {len(records)}"
        )
    for record, (header, sequence) in enumerate(records, 1):

        def drop(severity: str, code: str, message: str) -> None:
            issues.append(
                ProteinQCIssue(
                    record=record,
                    severity=severity,
                    code=code,
                    message=message,
                    header=header,
                )
            )

        token = header.split()[0] if header.split() else ""
        found = _ID_RANGE.match(token)
        accession, start, end = (
            (found.group(1), int(found.group(2)), int(found.group(3)))
            if found
            else (token or None, None, None)
        )
        bad = sorted(set(sequence) - STANDARD)
        if not sequence:
            drop("error", "EMPTY_SEQUENCE", "the record has no sequence; it is dropped")
        elif bad:
            drop(
                "error",
                "NONSTANDARD_RESIDUES",
                f"residues {bad} are not among the 20 standard amino acids; the record is dropped. Replace or remove them and upload again",
            )
        elif found and end - start + 1 != len(sequence):
            drop(
                "error",
                "RANGE_LENGTH_MISMATCH",
                f"the header range {start}-{end} implies {end - start + 1} residues but the sequence has {len(sequence)}; the record is dropped",
            )
        elif sequence_checksum(sequence) in seen:
            drop(
                "warning",
                "DUPLICATE_SEQUENCE",
                f"the same sequence as {seen[sequence_checksum(sequence)]}; this record is left out",
            )
        else:
            checksum = sequence_checksum(sequence)
            seen[checksum] = PROTEIN_ID.format(len(proteins) + 1)
            tags = dict(_KV.findall(header))
            hit = library.exact(sequence)
            edit = _only((edits or {}).get(record), UPLOAD_EDITABLE)
            source = edit.get("food_source") or tags.get("FS") or food_source
            if not source:
                lacking.append(record)
                continue
            flag = hit.allergen_source if hit else None
            proteins.append(
                Protein(
                    protein_id=seen[checksum],
                    sequence=sequence,
                    sequence_checksum=checksum,
                    ingested_at=now,
                    food_source=source,
                    accession=edit.get("accession") or accession,
                    name=edit.get("name")
                    or tags.get("NAME")
                    or (hit.name if hit else None),
                    kind=edit.get("kind")
                    or tags.get("KIND")
                    or (hit.kind if hit else None),
                    precursor_start=edit.get("precursor_start")
                    or start
                    or (hit.precursor_start if hit else 1),
                    precursor_end=edit.get("precursor_end")
                    or end
                    or (hit.precursor_end if hit else len(sequence)),
                    n_terminus=edit.get("n_terminus")
                    or tags.get("NTERM")
                    or (hit.n_terminus if hit else None)
                    or "FREE",
                    c_terminus=edit.get("c_terminus")
                    or tags.get("CTERM")
                    or (hit.c_terminus if hit else None)
                    or "FREE",
                    allergen_flag=flag if flag is not None else allergen_source,
                    **_library_fields(hit),
                    **{
                        k: edit[k]
                        for k in (
                            "supplier",
                            "lot_id",
                            "price_per_g",
                            "available_mass_mg",
                        )
                        if k in edit
                    },
                )
            )
    if lacking:
        raise ValueError(
            f"records {', '.join(map(str, lacking))} have no food source: give FS= in the header or a food_source for the upload"
        )
    return proteins, issues


def _library_fields(hit: LibraryProtein | None) -> dict:
    """What an exact library match adds; empty without one."""
    if hit is None:
        return {}
    return {
        "protein_family": hit.protein_family,
        "sequence_version": hit.sequence_version,
        "uniprot_release": hit.uniprot_release,
        "organism": hit.organism,
        "taxon_id": hit.taxon_id,
        "source_status": hit.source_status,
        "reviewed": hit.reviewed,
    }


def ingest_library(
    chosen: list[LibraryProtein],
    *,
    edits: dict[str, dict] | None = None,
    now: str | None = None,
) -> list[Protein]:
    """The picked library proteins as entities, in the order given. `edits` is {library id: fields to set} (LIBRARY_EDITABLE)."""
    now = now or _now()
    unknown = sorted(set(edits or {}) - {p.substrate_id for p in chosen})
    if unknown:
        raise ValueError(
            f"edits name library proteins that were not picked: {', '.join(unknown)}"
        )
    return [
        Protein(
            protein_id=PROTEIN_ID.format(n),
            sequence=p.sequence,
            sequence_checksum=sequence_checksum(p.sequence),
            ingested_at=now,
            accession=p.accession,
            name=p.name,
            kind=p.kind,
            food_source=p.food_source,
            precursor_start=p.precursor_start,
            precursor_end=p.precursor_end,
            n_terminus=p.n_terminus or "FREE",
            c_terminus=p.c_terminus or "FREE",
            allergen_flag=p.allergen_source,
            **_library_fields(p),
            **_only((edits or {}).get(p.substrate_id), LIBRARY_EDITABLE),
        )
        for n, p in enumerate(chosen, 1)
    ]
