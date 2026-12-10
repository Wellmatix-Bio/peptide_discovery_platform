"""Experiments of ranked peptides, kept in the run's `assay_data.json` and addressed by the peptide's id: {peptide id: [experiment, ...]}.

A measurement is an observation. It lives in its own file and is never merged into a candidate's predictions or evidence class: measured and predicted values stay apart.
"""

from __future__ import annotations

import json
import statistics

from pydantic import BaseModel

from common import storage
from food.shared.run_store import PEPTIDES_FILE
from food.shared.module_entities import (
    AssayDataEntry,
    Conditions,
    Experiment,
    Measurement,
    MeasurementType,
    ProductForm,
)

ASSAY_DATA_FILE = "assay_data.json"  # {peptide id: [experiment, ...]}: each experiment with its measurements
MAX_ATTEMPTS = 5


class UnknownPeptide(KeyError):
    """The run has no ranked peptide with this id."""


class InvalidMeasurement(ValueError):
    """The experiment does not fit the stored records: a measurement of another peptide, an id already used, a `replaces` that points at nothing or at a different test, or a test-data flag that differs from the stored experiment."""


class ConcurrentUpdate(RuntimeError):
    """The assay data file kept changing under us; nothing was written."""


def _ranked_ids(run_dir: str) -> set[str]:
    return {
        json.loads(line)["id"]
        for line in storage.read_text(storage.join(run_dir, PEPTIDES_FILE)).splitlines()
        if line.strip()
    }  # the run's ranked peptides: the ids a result may be recorded for


def _modify(run_dir: str, filename: str, change):
    """Reads the whole file ({peptide id: [records]}), lets `change(records)` edit it and return a result, and writes it back only if it is unchanged since the read; retries up to MAX_ATTEMPTS."""
    path = storage.join(run_dir, filename)
    for _ in range(MAX_ATTEMPTS):
        try:
            text, version = storage.read_text_versioned(path)
            records = json.loads(text)
        except FileNotFoundError:
            records, version = {}, None
        result = change(records)
        if storage.write_text_if_version(path, json.dumps(records, indent=2), version):
            return result
    raise ConcurrentUpdate(
        f"{filename} of this run changed {MAX_ATTEMPTS} times while the record was being saved"
    )


# ---- the measurement model: experiments of measurements, and what they add up to ----------------------------------------------------------------------------------------------------


def _same_test(a: dict, b: dict) -> bool:
    """`replaces` may only point at a record of the same candidate, lot, type, conditions and product form."""
    return all(a[k] == b[k] for k in ("candidate_id", "lot_id", "type", "conditions", "product_form"))


def add_experiment(
    run_dir: str, peptide_id: str, fields: Experiment | dict
) -> Experiment:
    """Saves an experiment's measurements under the peptide's id in `assay_data.json`. An experiment id the peptide already has gets the new measurements and controls added to it (its test-data flag must match);
    any other id starts a new experiment. Every measurement must be for this peptide, have an id no stored measurement has, and, when it replaces one, replace a record of the same candidate, lot,
    type and conditions. Each saved measurement carries the hash of its content. Raises UnknownPeptide (the peptide is not ranked in the run), InvalidMeasurement, ConcurrentUpdate (the file kept changing; nothing written) and FileNotFoundError (the run has no ranked peptides).
    """
    given = fields if isinstance(fields, Experiment) else Experiment(**fields)
    if peptide_id not in _ranked_ids(run_dir):
        raise UnknownPeptide(peptide_id)
    for m in given.measurements:
        if m.candidate_id != peptide_id:
            raise InvalidMeasurement(
                f"{m.measurement_id} is a measurement of {m.candidate_id}, not of {peptide_id}"
            )
        m.version_hash = m.content_hash()

    def change(records: dict) -> Experiment:
        stored = {
            m["measurement_id"]: m
            for experiments in records.values()
            for e in experiments
            for m in e["measurements"]
        }
        for m in given.measurements:
            if m.measurement_id in stored:
                raise InvalidMeasurement(f"{m.measurement_id} already exists")
            dumped = m.model_dump(mode="json")
            if m.replaces:
                target = stored.get(m.replaces)
                if target is None or not _same_test(target, dumped):
                    raise InvalidMeasurement(
                        f"{m.measurement_id} replaces {m.replaces}, which is not a stored measurement of the same candidate, lot, type, conditions and product form"
                    )
            stored[m.measurement_id] = dumped
        experiments = records.setdefault(peptide_id, [])
        existing = next((e for e in experiments if e["id"] == given.id), None)
        if existing is None:
            experiments.append(given.model_dump(mode="json"))
            return given
        if existing["is_test_data"] != given.is_test_data:
            raise InvalidMeasurement(
                f"experiment {given.id} is stored with is_test_data={existing['is_test_data']}"
            )
        existing["measurements"] += [
            m.model_dump(mode="json") for m in given.measurements
        ]
        existing["controls"] += [c.model_dump(mode="json") for c in given.controls]
        return Experiment(**existing)

    return _modify(run_dir, ASSAY_DATA_FILE, change)


def assay_entries(run_dir: str, peptide_id: str | None = None) -> list[AssayDataEntry]:
    """The stored experiments of the run, or of one peptide, one entry per experiment, grouped by peptide in the order saved; empty before any is saved."""
    path = storage.join(run_dir, ASSAY_DATA_FILE)
    data = json.loads(storage.read_text(path)) if storage.exists(path) else {}
    return [
        AssayDataEntry(candidate_id=pid, experiment=Experiment(**e))
        for pid, experiments in data.items()
        if peptide_id is None or pid == peptide_id
        for e in experiments
    ]


class MeasurementSummary(BaseModel):
    """What the usable measurements of one candidate lot add up to for one type, unit and set of conditions. Real and test data are never added together."""

    type: MeasurementType
    unit: str
    conditions: Conditions
    product_form: ProductForm | None  # None: a property of the peptide itself, for every form
    is_test_data: bool
    mean: float
    sd: float | None  # sample standard deviation; None for a single measurement
    n: int
    n_pending: int  # of the n, those whose QC is still pending
    measurement_ids: list[str]  # the measurements behind the figures


def summarize(
    entries: list[AssayDataEntry],
    candidate_id: str,
    lot_id: str,
    include_test_data: bool = True,
) -> list[MeasurementSummary]:
    """The summary of one candidate lot. A measurement with QC failed is left out, and so is one that a measurement with QC not failed replaces; the rest are grouped by type, unit, conditions, product form and test-data flag."""
    pool = [
        (e.experiment.is_test_data, m)
        for e in entries
        if e.candidate_id == candidate_id
        for m in e.experiment.measurements
        if m.lot_id == lot_id
    ]
    replaced = {m.replaces for _, m in pool if m.replaces and m.qc_status != "failed"}
    groups: dict[tuple, list[Measurement]] = {}
    for test, m in pool:
        if (
            m.qc_status == "failed"
            or m.measurement_id in replaced
            or (test and not include_test_data)
        ):
            continue
        groups.setdefault(
            (m.type, m.unit, test, m.conditions.model_dump_json(), m.product_form or ""), []
        ).append(m)
    order = list(MeasurementType)
    rows = []
    for (type_, unit, test, _, form), ms in sorted(
        groups.items(),
        key=lambda kv: (order.index(kv[0][0]), kv[0][1], kv[0][2], kv[0][3], kv[0][4]),
    ):
        values = [m.value for m in ms]
        rows.append(
            MeasurementSummary(
                type=type_,
                unit=unit,
                conditions=ms[0].conditions,
                product_form=form or None,
                is_test_data=test,
                mean=statistics.fmean(values),
                sd=statistics.stdev(values) if len(values) > 1 else None,
                n=len(values),
                n_pending=sum(m.qc_status == "pending" for m in ms),
                measurement_ids=[m.measurement_id for m in ms],
            )
        )
    return rows
