"""Assay results of ranked peptides, kept in the run's `assays.json` and addressed by the peptide's id: {peptide id: [result, ...]}.

A result is an observation. It lives in its own file and is never merged into a candidate's predictions or evidence class: measured and predicted values stay apart.
"""
from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone

from common import storage
from food.shared.entities import AssayResult, AssayResultInput

ASSAYS_FILE = "assays.json"
RANKED_FILE = ("candidates", "s07_food_ranking_decision.jsonl")  # the run's ranked peptides: the ids a result may be recorded for
MAX_ATTEMPTS = 5


class UnknownPeptide(KeyError):
    """The run has no ranked peptide with this id."""


class ConcurrentUpdate(RuntimeError):
    """The assays file kept changing under us; nothing was written."""


def _ranked_ids(run_dir: str) -> set[str]:
    return {json.loads(line)["id"] for line in storage.read_text(storage.join(run_dir, *RANKED_FILE)).splitlines() if line.strip()}


def add_assay_result(run_dir: str, peptide_id: str, fields: AssayResultInput | dict) -> AssayResult:
    """Adds one result under the peptide's id in `assays.json`; raises FileNotFoundError without the run's ranked peptides, UnknownPeptide for another id, ConcurrentUpdate when it cannot write.

    The whole file is read, one list extended and the whole file written back, so two saves at the same moment could lose one. The write therefore only succeeds if the file is unchanged since it
    was read (a GCS generation check; a file-time check locally, which is enough for DEV_MODE; the first write must find no file), otherwise the read-change-write starts again, up to MAX_ATTEMPTS times, and then fails loudly.
    """
    data = fields.model_dump() if isinstance(fields, AssayResultInput) else AssayResultInput(**fields).model_dump()
    if peptide_id not in _ranked_ids(run_dir):
        raise UnknownPeptide(peptide_id)
    result = AssayResult(id="assay-" + uuid.uuid4().hex[:12], peptide_id=peptide_id, recorded_at=datetime.now(timezone.utc).isoformat(), **data)
    path = storage.join(run_dir, ASSAYS_FILE)
    for _ in range(MAX_ATTEMPTS):
        try:
            text, version = storage.read_text_versioned(path)
            assays = json.loads(text)
        except FileNotFoundError:
            assays, version = {}, None
        assays.setdefault(peptide_id, []).append(result.model_dump(mode="json"))
        if storage.write_text_if_version(path, json.dumps(assays, indent=2), version):
            return result
    raise ConcurrentUpdate(f"{ASSAYS_FILE} of this run changed {MAX_ATTEMPTS} times while the result was being saved")


def assay_results(run_dir: str, peptide_id: str | None = None) -> list[AssayResult]:
    """The stored results of the run, or of one peptide, grouped by peptide in the order each peptide first got a result and in the order saved within it; empty before any is saved."""
    path = storage.join(run_dir, ASSAYS_FILE)
    assays = json.loads(storage.read_text(path)) if storage.exists(path) else {}
    return [AssayResult(**r) for pid, results in assays.items() if peptide_id is None or pid == peptide_id for r in results]
