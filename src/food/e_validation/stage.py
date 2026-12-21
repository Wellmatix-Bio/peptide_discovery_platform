"""Experiments of ranked peptides, kept in the run's `assay_data.json` and addressed by the peptide's id: {peptide id: [experiment, ...]}.
A hydrolysate run keeps, per hydrolysate id, its experiments and its peptide lists together: {hydrolysate id: {"experiments": [...], "peptide_lists": [...]}}.

A measurement is an observation. It lives in its own file and is never merged into a candidate's predictions or evidence class: measured and predicted values stay apart.
"""

from __future__ import annotations

import json
import statistics
from typing import Literal

from pydantic import BaseModel, Field

from common import storage
from food.e_validation import settings
from food.e_validation.peptide_list import PeptideList
from food.shared.hydrolysate_store import HYDROLYSATES_FILE, is_hydrolysate_run
from food.shared.run_store import PEPTIDES_FILE
from food.shared.module_entities import (
    HYDROLYSATE_ONLY,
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
    """The run's ranked peptides or, for a hydrolysate run, its final hydrolysates: the ids a result may be recorded for."""
    path = storage.join(run_dir, HYDROLYSATES_FILE if is_hydrolysate_run(run_dir) else PEPTIDES_FILE)
    return {json.loads(line)["id"] for line in storage.read_text(path).splitlines() if line.strip()}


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
    """`replaces` may only point at a record of the same candidate, lot and type. Conditions, basis, analyte, process step and product form may differ: a correction can fix them."""
    return all(a[k] == b[k] for k in ("candidate_id", "lot_id", "type"))


def _experiments(held) -> list:
    """The experiments of a candidate: its list in a purified run, the `experiments` of its record in a hydrolysate run."""
    return held["experiments"] if isinstance(held, dict) else held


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
    hydrolysate = is_hydrolysate_run(run_dir)
    for m in given.measurements:
        if m.candidate_id != peptide_id:
            raise InvalidMeasurement(
                f"{m.measurement_id} is a measurement of {m.candidate_id}, not of {peptide_id}"
            )
        _fit_material(m, hydrolysate)
        m.version_hash = m.content_hash()

    def change(records: dict) -> Experiment:
        stored = {
            m["measurement_id"]: m
            for held in records.values()
            for e in _experiments(held)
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
                        f"{m.measurement_id} replaces {m.replaces}, which is not a stored measurement of the same candidate, lot and type"
                    )
            stored[m.measurement_id] = dumped
        held = records.setdefault(peptide_id, {"experiments": [], "peptide_lists": []} if hydrolysate else [])
        experiments = _experiments(held)
        existing = next((e for e in experiments if e["id"] == given.id), None)
        if existing is None:
            experiments.append(given.model_dump(mode="json"))
            saved = given
        else:
            if existing["is_test_data"] != given.is_test_data:
                raise InvalidMeasurement(
                    f"experiment {given.id} is stored with is_test_data={existing['is_test_data']}"
                )
            existing["measurements"] += [
                m.model_dump(mode="json") for m in given.measurements
            ]
            existing["controls"] += [c.model_dump(mode="json") for c in given.controls]
            saved = Experiment(**existing)
        if hydrolysate:
            _check_mass_balance([AssayDataEntry(candidate_id=peptide_id, experiment=Experiment(**e)) for e in experiments], peptide_id, {m.lot_id for m in given.measurements if m.type == MeasurementType.process_mass})
        return saved

    return _modify(run_dir, ASSAY_DATA_FILE, change)


def _fit_material(m: Measurement, hydrolysate: bool) -> None:
    """A hydrolysate run takes hydrolysate measurements only, and a purified run takes no measurement that exists only for a hydrolysate lot; the hydrolysate rules are checked here for the types both runs share."""
    if hydrolysate:
        if "material_type" in m.model_fields_set and m.material_type != "hydrolysate":
            raise InvalidMeasurement(f"{m.measurement_id}: this run is of hydrolysates, material_type must be hydrolysate, not {m.material_type}")
        m.material_type = "hydrolysate"
        try:
            m.check_hydrolysate()
        except ValueError as exc:
            raise InvalidMeasurement(f"{m.measurement_id}: {exc}") from exc
    elif m.type in HYDROLYSATE_ONLY:
        raise InvalidMeasurement(f"{m.measurement_id}: {m.type.value} is a measurement of a hydrolysate lot; this run is of purified peptides")


def _check_mass_balance(entries: list[AssayDataEntry], candidate_id: str, lots: set[str]) -> None:
    """For each lot, on dry basis: the ingredient plus the mass discarded (pellet, retentate, drying loss) may not exceed the input by more than the tolerance. A lot without its input, or with a step measured under several sets of conditions, is not checked."""
    for lot in sorted(lots):
        for test in (False, True):
            rows = [s for s in summarize(entries, candidate_id, lot, include_test_data=True) if s.type == MeasurementType.process_mass and s.basis == "dry" and s.is_test_data == test]
            by_step: dict[str, list[float]] = {}
            for s in rows:
                by_step.setdefault(s.process_step, []).append(s.mean)
            if "input" not in by_step or any(len(v) != 1 for v in by_step.values()):
                continue
            out = {k: v[0] for k, v in by_step.items() if k != "input"}
            total, given = sum(out.values()), by_step["input"][0]
            if total > given * (1 + settings.MASS_BALANCE_TOLERANCE):
                parts = " + ".join(f"{k} {v:g} g" for k, v in out.items())
                raise InvalidMeasurement(
                    f"lot {lot} of {candidate_id}: process_mass of {parts} = {total:g} g exceeds the input {given:g} g by more than {settings.MASS_BALANCE_TOLERANCE:.0%} (dry basis, {'test' if test else 'real'} data)"
                )


def assay_entries(run_dir: str, peptide_id: str | None = None) -> list[AssayDataEntry]:
    """The stored experiments of the run, or of one peptide, one entry per experiment, grouped by peptide in the order saved; empty before any is saved."""
    path = storage.join(run_dir, ASSAY_DATA_FILE)
    data = json.loads(storage.read_text(path)) if storage.exists(path) else {}
    return [
        AssayDataEntry(candidate_id=pid, experiment=Experiment(**e))
        for pid, held in data.items()
        if peptide_id is None or pid == peptide_id
        for e in _experiments(held)
    ]


def add_peptide_list(run_dir: str, peptide_list: PeptideList) -> PeptideList:
    """Saves the peptide list under its hydrolysate, next to the hydrolysate's experiments, with the hash of its content. Raises UnknownPeptide (not a final hydrolysate of a hydrolysate run), InvalidMeasurement (an id already used), ConcurrentUpdate."""
    if not is_hydrolysate_run(run_dir) or peptide_list.candidate_id not in _ranked_ids(run_dir):
        raise UnknownPeptide(peptide_list.candidate_id)
    peptide_list.version_hash = peptide_list.content_hash()

    def change(records: dict) -> PeptideList:
        if any(p["id"] == peptide_list.id for held in records.values() if isinstance(held, dict) for p in held["peptide_lists"]):
            raise InvalidMeasurement(f"{peptide_list.id} already exists")
        held = records.setdefault(peptide_list.candidate_id, {"experiments": [], "peptide_lists": []})
        held["peptide_lists"].append(peptide_list.model_dump(mode="json"))
        return peptide_list

    return _modify(run_dir, ASSAY_DATA_FILE, change)


def read_peptide_lists(run_dir: str, candidate_id: str | None = None, lot_id: str | None = None) -> list[PeptideList]:
    path = storage.join(run_dir, ASSAY_DATA_FILE)
    data = json.loads(storage.read_text(path)) if storage.exists(path) else {}
    return [
        PeptideList(**p)
        for cid, held in data.items()
        if isinstance(held, dict) and candidate_id in (None, cid)
        for p in held["peptide_lists"]
        if lot_id in (None, p["lot_id"])
    ]


class MeasurementSummary(BaseModel):
    """What the usable measurements of one candidate lot add up to for one type, unit, set of conditions, basis, analyte, process step and product form. Real and test data are never added together."""

    type: MeasurementType
    unit: str
    conditions: Conditions
    product_form: ProductForm | None  # None: a property of the peptide itself, for every form
    basis: str | None = None  # dry or as_is: groups of different bases are never averaged
    analyte: str | None = None  # composition, marker_content, contaminant_level: groups of different analytes are never averaged
    process_step: str | None = None  # process_recovery, process_mass: groups of different steps are never averaged
    is_test_data: bool
    mean: float
    sd: float | None  # sample standard deviation; None for a single measurement
    n: int
    n_pending: int  # of the n, those whose QC is still pending
    measurement_ids: list[str]  # the measurements behind the figures


def _group_key(test: bool, m: Measurement) -> tuple:
    """Rows are replicates of one another only when every part of this key is the same."""
    return (m.type, m.unit, test, m.conditions.model_dump_json(), m.basis or "", m.analyte or "", m.process_step or "", m.product_form or "")


def _split_usable(pool: list[tuple[bool, Measurement]], include_test_data: bool) -> tuple[list[tuple[bool, Measurement]], dict[tuple, int]]:
    """The rows that count (not failed, not replaced by a row that is not failed, real or test as asked) and, by group, how many failed rows were dropped."""
    replaced = {m.replaces for _, m in pool if m.replaces and m.qc_status != "failed"}
    kept, failed = [], {}
    for test, m in pool:
        if test and not include_test_data:
            continue
        if m.qc_status == "failed":
            failed[_group_key(test, m)] = failed.get(_group_key(test, m), 0) + 1
        elif m.measurement_id not in replaced:
            kept.append((test, m))
    return kept, failed


def summarize(
    entries: list[AssayDataEntry],
    candidate_id: str,
    lot_id: str,
    include_test_data: bool = True,
) -> list[MeasurementSummary]:
    """The summary of one candidate lot (replicates to lot). A measurement with QC failed is left out, and so is one that a measurement with QC not failed replaces; the rest are grouped by type, unit, conditions, basis, analyte, process step, product form and test-data flag."""
    pool = [(e.experiment.is_test_data, m) for e in entries if e.candidate_id == candidate_id for m in e.experiment.measurements if m.lot_id == lot_id]
    kept, _ = _split_usable(pool, include_test_data)
    groups: dict[tuple, list[Measurement]] = {}
    for test, m in kept:
        groups.setdefault(_group_key(test, m), []).append(m)
    order = list(MeasurementType)
    rows = []
    for (type_, unit, test, _, basis, analyte, step, form), ms in sorted(groups.items(), key=lambda kv: (order.index(kv[0][0]), *kv[0][1:])):
        values = [m.value for m in ms]
        rows.append(
            MeasurementSummary(
                type=type_,
                unit=unit,
                conditions=ms[0].conditions,
                product_form=form or None,
                basis=basis or None,
                analyte=analyte or None,
                process_step=step or None,
                is_test_data=test,
                mean=statistics.fmean(values),
                sd=statistics.stdev(values) if len(values) > 1 else None,
                n=len(values),
                n_pending=sum(m.qc_status == "pending" for m in ms),
                measurement_ids=[m.measurement_id for m in ms],
            )
        )
    return rows


def summarize_set(entries: list[AssayDataEntry], candidate_id: str, lot_id: str, test_data: bool) -> list[MeasurementSummary]:
    """The summary of one candidate lot in one data set, real or TEST DATA; the other set is not read at all."""
    return [s for s in summarize(entries, candidate_id, lot_id, include_test_data=True) if s.is_test_data == test_data]


# ---- lots to batch: the aggregate of a hydrolysate -------------------------------------------------------------------------------------------------------------------------------------


class LotFigure(BaseModel):
    mean: float
    sd: float | None
    n: int


class BatchSummary(BaseModel):
    """One group of measurements of a hydrolysate across its lots: the lots' means (replicates to lot), then their mean M, the SD between lots and the CV. Real and test data are never in one row."""

    candidate_id: str
    type: MeasurementType
    unit: str
    conditions: Conditions
    basis: str | None
    analyte: str | None
    process_step: str | None
    product_form: ProductForm | None
    test_data: bool
    lot_count: int
    total_n: int
    mean: float = Field(description="M: the mean of the lot means.")
    sd_between: float | None = Field(description="SD of the lot means; None for one lot.")
    cv: float | None = Field(description="sd_between / M.")
    per_lot: dict[str, LotFigure]
    pending_count: int
    excluded_failed_count: int
    measurement_ids: list[str]
    confidence: Literal["UNKNOWN", "LOW", "MEDIUM", "HIGH"]
    status: Literal["measured", "pending_qc", "flagged"]
    note: str | None = None


REPEAT = "repeat measurement"


def lot_confidence(n_lots: int, cv: float | None, cv_limit: float | None = None) -> tuple[str, str | None]:
    """0 lots UNKNOWN, 1 LOW, 2 MEDIUM, 3 or more HIGH within the CV limit; above it (or with no CV) LOW and a note to repeat. Reproducible needs 3 or more independent lots."""
    limit = settings.CV_LIMIT if cv_limit is None else cv_limit
    if n_lots == 0:
        return "UNKNOWN", None
    if n_lots == 1:
        return "LOW", None
    if n_lots == 2:
        return "MEDIUM", None
    if cv is not None and cv <= limit:
        return "HIGH", None
    return "LOW", REPEAT


def summarize_batches(entries: list[AssayDataEntry], candidate_id: str, include_test_data: bool = True, cv_limit: float | None = None) -> list[BatchSummary]:
    """Step 1 filter (failed and replaced rows dropped, pending kept and counted), step 2 group, step 3 replicates to lot (mean, sample SD), step 4 lots to batch (M, SD between lot means, CV; lot means, not pooled replicates), step 5 confidence."""
    pool = [(e.experiment.is_test_data, m) for e in entries if e.candidate_id == candidate_id for m in e.experiment.measurements]
    kept, failed = _split_usable(pool, include_test_data)
    groups: dict[tuple, list[Measurement]] = {}
    for test, m in kept:
        groups.setdefault(_group_key(test, m), []).append(m)
    order = list(MeasurementType)
    rows = []
    for key, ms in sorted(groups.items(), key=lambda kv: (order.index(kv[0][0]), *kv[0][1:])):
        type_, unit, test, _, basis, analyte, step, form = key
        by_lot: dict[str, list[Measurement]] = {}
        for m in ms:
            by_lot.setdefault(m.lot_id, []).append(m)
        per_lot = {
            lot: LotFigure(mean=statistics.fmean(m.value for m in lot_ms), sd=statistics.stdev(m.value for m in lot_ms) if len(lot_ms) > 1 else None, n=len(lot_ms))
            for lot, lot_ms in sorted(by_lot.items())
        }
        means = [f.mean for f in per_lot.values()]
        mean = statistics.fmean(means)
        sd = statistics.stdev(means) if len(means) > 1 else None
        cv = None if sd is None or not mean else sd / abs(mean)
        confidence, note = lot_confidence(len(per_lot), cv, cv_limit)
        pending = sum(m.qc_status == "pending" for m in ms)
        rows.append(
            BatchSummary(
                candidate_id=candidate_id, type=type_, unit=unit, conditions=ms[0].conditions, basis=basis or None, analyte=analyte or None, process_step=step or None, product_form=form or None,
                test_data=test, lot_count=len(per_lot), total_n=len(ms), mean=mean, sd_between=sd, cv=cv, per_lot=per_lot, pending_count=pending, excluded_failed_count=failed.get(key, 0),
                measurement_ids=[m.measurement_id for m in ms], confidence=confidence, note=note, status="flagged" if note else "pending_qc" if pending == len(ms) else "measured",
            )
        )
    return rows
