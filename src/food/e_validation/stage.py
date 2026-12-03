"""Assay results of ranked peptides, kept in the run's `assays.json` and addressed by the peptide's id: {peptide id: [result, ...]}.

A result is an observation. It lives in its own file and is never merged into a candidate's predictions or evidence class: measured and predicted values stay apart.
"""
from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone

from common import storage
from food.shared.entities import AssayResult, AssayResultInput, ValidationApproval, ValidationApprovalInput, replicate_counts

ASSAYS_FILE = "assays.json"
APPROVALS_FILE = "validation_approvals.json"  # {peptide id: [approval, ...]}, kept apart from the assay results
RANKED_FILE = ("candidates", "s07_food_ranking_decision.jsonl")  # the run's ranked peptides: the ids a result may be recorded for
MAX_ATTEMPTS = 5


class UnknownPeptide(KeyError):
    """The run has no ranked peptide with this id."""


class InvalidApproval(ValueError):
    """The decision rests on results that do not exist for this peptide and material, or that are test data or not QC Pass."""


class ConcurrentUpdate(RuntimeError):
    """The assays file kept changing under us; nothing was written."""


def _ranked_ids(run_dir: str) -> set[str]:
    return {json.loads(line)["id"] for line in storage.read_text(storage.join(run_dir, *RANKED_FILE)).splitlines() if line.strip()}


def add_assay_result(run_dir: str, peptide_id: str, fields: AssayResultInput | dict) -> AssayResult:
    """Adds one result under the peptide's id in `assays.json`; raises FileNotFoundError without the run's ranked peptides, UnknownPeptide for another id, ConcurrentUpdate when it cannot write.

    The whole file is read, one list extended and the whole file written back, so two saves at the same moment could lose one. The write therefore only succeeds if the file is unchanged since it
    was read (a GCS generation check; a file-time check locally, which is enough for DEV_MODE; the first write must find no file), otherwise the read-change-write starts again, up to MAX_ATTEMPTS times, and then fails loudly.
    """
    given = fields if isinstance(fields, AssayResultInput) else AssayResultInput(**fields)
    data = given.model_dump()
    if given.glp1:  # the replicate counts come from the raw measurements: technical replicates of one biological replicate are one observation
        data["biological_replicates"], data["technical_measurements"] = replicate_counts(given.glp1)
        data["replicates"] = data["biological_replicates"]
    if peptide_id not in _ranked_ids(run_dir):
        raise UnknownPeptide(peptide_id)
    result = AssayResult(id="assay-" + uuid.uuid4().hex[:12], peptide_id=peptide_id, recorded_at=datetime.now(timezone.utc).isoformat(), **data)
    return _append(run_dir, ASSAYS_FILE, peptide_id, result)


def _append(run_dir: str, filename: str, peptide_id: str, record):
    path = storage.join(run_dir, filename)
    for _ in range(MAX_ATTEMPTS):
        try:
            text, version = storage.read_text_versioned(path)
            records = json.loads(text)
        except FileNotFoundError:
            records, version = {}, None
        records.setdefault(peptide_id, []).append(record.model_dump(mode="json"))
        if storage.write_text_if_version(path, json.dumps(records, indent=2), version):
            return record
    raise ConcurrentUpdate(f"{filename} of this run changed {MAX_ATTEMPTS} times while the record was being saved")


def assay_results(run_dir: str, peptide_id: str | None = None) -> list[AssayResult]:
    """The stored results of the run, or of one peptide, grouped by peptide in the order each peptide first got a result and in the order saved within it; empty before any is saved."""
    path = storage.join(run_dir, ASSAYS_FILE)
    assays = json.loads(storage.read_text(path)) if storage.exists(path) else {}
    return [AssayResult(**r) for pid, results in assays.items() if peptide_id is None or pid == peptide_id for r in results]


def add_validation_approval(run_dir: str, peptide_id: str, fields: ValidationApprovalInput | dict) -> ValidationApproval:
    """Records a reviewer's decision under the peptide's id in `validation_approvals.json`. Raises UnknownPeptide, ConcurrentUpdate (as `add_assay_result`) and InvalidApproval when a cited result is
    not one of this peptide's results for the decision's material, is test data, or does not have QC Pass, or when the cited results name different batches: the decision belongs to that one preparation."""
    given = fields if isinstance(fields, ValidationApprovalInput) else ValidationApprovalInput(**fields)
    if peptide_id not in _ranked_ids(run_dir):
        raise UnknownPeptide(peptide_id)
    stored = {r.id: r for r in assay_results(run_dir, peptide_id)}
    for rid in given.assay_result_ids:
        r = stored.get(rid)
        if r is None or r.material != given.material:
            raise InvalidApproval(f"{rid} is not a result of {peptide_id} for {given.material}")
        if r.is_test_data or r.qc != "Pass":
            raise InvalidApproval(f"{rid} is test data or does not have QC Pass, so a decision cannot rest on it")
    batches = {stored[rid].material_batch_id for rid in given.assay_result_ids}
    if len(batches) > 1:
        raise InvalidApproval("the cited results are of different batches of the material; a decision belongs to one preparation")
    approval = ValidationApproval(id="approval-" + uuid.uuid4().hex[:12], peptide_id=peptide_id, material_batch_id=batches.pop(), recorded_at=datetime.now(timezone.utc).isoformat(), **given.model_dump())
    return _append(run_dir, APPROVALS_FILE, peptide_id, approval)


def validation_approvals(run_dir: str, peptide_id: str | None = None) -> list[ValidationApproval]:
    """The stored decisions of the run, or of one peptide, in the order saved; empty before any is saved."""
    path = storage.join(run_dir, APPROVALS_FILE)
    approvals = json.loads(storage.read_text(path)) if storage.exists(path) else {}
    return [ValidationApproval(**r) for pid, records in approvals.items() if peptide_id is None or pid == peptide_id for r in records]
