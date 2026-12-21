"""Module D: what it takes to make one candidate peptide from one protein: the theoretical yield, the yield after the measured release, recovery and purity, and the cost."""

from __future__ import annotations

from math import prod

from food.a_proteins.fasta import Substrate
from food.a_proteins.protein import working as working_protein
from food.b_digestion.purified_peptide.engine import cumulative_cleavages
from food.b_digestion.purified_peptide.masses import avg_mass
from food.b_digestion.purified_peptide.settings import DEFAULT_SETTINGS, Settings, with_options
from food.d_production.schema import (
    INTACT,
    NEEDS_MISSED_CLEAVAGES,
    DESTROYED_LATER,
    NOT_RELEASED,
    ActualYield,
    Figure,
    InternalCut,
    MeasuredInput,
    ProductionCost,
    ProductionRequest,
    ProductionResult,
    ReleaseRoute,
    TheoreticalYield,
)
from food.e_validation.stage import MeasurementSummary, assay_entries, summarize
from food.shared.module_entities import AssayDataEntry, MeasurementType
from food.shared.run_store import read_proteins, read_ranked_peptides


def theoretical_yield(
    protein_sequence: str,
    peptide_sequence: str,
    available_protein_mass: float,
    copies: int | None = None,
) -> float:
    """Y_max = n x MW_peptide / MW_protein x available protein mass, in the unit of the mass given.

    n is `copies` when given (`assess_ingredient` passes the copies released intact), else the number of non-overlapping copies of the peptide in the protein; the yield is 0 when n is 0. Molecular weights are average masses of the
    free chain and peptide (`avg_mass`). Release is assumed complete: no losses, no missed cleavages, no further cuts. Pass 1 as the mass to get the fraction of the protein mass.
    """
    if available_protein_mass < 0:
        raise ValueError("available_protein_mass must be >= 0")
    if copies is None:
        copies = protein_sequence.count(peptide_sequence) if peptide_sequence else 0
    if not copies:
        return 0.0
    try:
        return (
            copies
            * avg_mass(peptide_sequence)
            / avg_mass(protein_sequence)
            * available_protein_mass
        )
    except KeyError as exc:
        raise ValueError(f"non-standard residue {exc} in the sequence") from exc


def _boundary(cuts: dict[int, list[str]], site: int, terminus: bool) -> tuple[str, ...]:
    return ("protein_terminus",) if terminus else tuple(sorted(cuts.get(site, ())))


def _internal(
    cuts: dict[int, list[str]], start: int, end: int, sequence: str
) -> tuple[InternalCut, ...]:
    return tuple(
        InternalCut(i - start + 1, sequence[i], tuple(sorted(cuts[i])))
        for i in sorted(cuts)
        if start <= i < end
    )


def release_routes(
    peptide: str, protein: Substrate, settings: Settings = DEFAULT_SETTINGS
) -> list[ReleaseRoute]:
    """One route per place the peptide sits in the protein and per digestion pathway of `settings` (single-enzyme and sequential).

    A route's stages run in order and cleavage is irreversible, so a bond cut at one stage stays cut. Raises ValueError when the protein does not contain the peptide.
    """
    seq = protein.sequence
    starts = (
        [i for i in range(len(seq) - len(peptide) + 1) if seq.startswith(peptide, i)]
        if peptide
        else []
    )
    if not starts:
        raise ValueError(f"{peptide} does not occur in {protein.substrate_id}")
    registry = settings.registry()
    routes: list[ReleaseRoute] = []
    for pathway in settings.pathways:
        by_stage = cumulative_cleavages(seq, pathway, registry)
        for start in starts:
            end = start + len(peptide) - 1  # 0-based, inclusive
            n_term, c_term = start == 0, end == len(seq) - 1
            released = next(
                (
                    k
                    for k, cuts in enumerate(by_stage)
                    if (n_term or start - 1 in cuts) and (c_term or end in cuts)
                ),
                None,
            )
            final = by_stage[-1]
            at_release = (
                _internal(by_stage[released], start, end, seq)
                if released is not None
                else ()
            )
            after = _internal(final, start, end, seq)
            if released is None:
                verdict = NOT_RELEASED
            elif at_release:
                verdict = NEEDS_MISSED_CLEAVAGES
            elif after:
                verdict = DESTROYED_LATER
            else:
                verdict = INTACT
            routes.append(
                ReleaseRoute(
                    peptide=peptide,
                    protein_id=protein.substrate_id,
                    start=start + 1,
                    end=end + 1,
                    pathway=pathway.id,
                    release_stage=(
                        None if released is None else pathway.stages[released].name
                    ),
                    n_boundary=_boundary(final, start - 1, n_term),
                    c_boundary=_boundary(final, end, c_term),
                    internal_cuts_at_release=at_release,
                    internal_cuts_final=after,
                    missed_cleavages_required=len(at_release),
                    verdict=verdict,
                )
            )
    return routes


class ProductionError(ValueError):
    """The candidate, protein, pathway or experiment of the request cannot be assessed."""


class UnknownCandidate(ProductionError):
    """The run has no ranked peptide with this id."""


_MEASURED_INPUTS = {
    "release_efficiency": MeasurementType.release_efficiency,
    "purification_recovery": MeasurementType.purification_recovery,
    "purity": MeasurementType.purity,
}


def _experiment_conditions(entries: list[AssayDataEntry], request: ProductionRequest) -> list:
    """The test conditions of the experiment's measurements of this candidate and lot."""
    found = [
        m.conditions
        for e in entries
        if e.experiment.id == request.experiment_id
        for m in e.experiment.measurements
        if m.candidate_id == request.candidate_id and m.lot_id == request.lot_id
    ]
    if not found:
        raise ProductionError(f"experiment {request.experiment_id} has no measurements of lot {request.lot_id} for {request.candidate_id}")
    return found


def _measured_input(name: str, summaries: list[MeasurementSummary], conditions: list | None, notes: list[str]) -> MeasuredInput:
    """The one group of measurements of this type to average: the group under the experiment's conditions, or the only group there is. Unknown, with a note, when there is none or no way to choose."""
    groups = [s for s in summaries if s.type == _MEASURED_INPUTS[name] and (conditions is None or s.conditions in conditions)]
    unknown = MeasuredInput(mean=None, sd=None, n=0, conditions=None, basis=None)
    if not groups:
        notes.append(f"{name}: no usable measurement" + (" under the conditions of the experiment" if conditions else ""))
        return unknown
    if len(groups) > 1:
        notes.append(f"{name}: measurements under {len(groups)} sets of test conditions; give experiment_id to choose one")
        return unknown
    g = groups[0]
    if not 0 <= g.mean <= 1 or (name == "purity" and g.mean == 0):
        notes.append(f"{name}: the mean {g.mean} is out of range")
        return unknown
    return MeasuredInput(mean=g.mean, sd=g.sd, n=g.n, conditions=g.conditions, basis="MEASURED")


def _figure(value: float | None, basis: str | None) -> Figure:
    return Figure(value=value, basis=basis if value is not None else None)


def _times(*factors: float | None) -> float | None:
    return None if any(f is None for f in factors) else float(prod(factors))


def _plus(*terms: float | None) -> float | None:
    return None if any(t is None for t in terms) else float(sum(terms))


def _over(numerator: float | None, denominator: float | None) -> float | None:
    return None if numerator is None or not denominator else numerator / denominator


def produce(run_dir: str, request: ProductionRequest) -> ProductionResult:
    """The theoretical yield, the actual yield and the cost of making the candidate from the protein, for one lot.

    A measurement made for a product form is not used. A figure is unknown (value and basis None) when an input it needs is unknown; it is MEASURED when it rests on a measured input, THEORETICAL for the theoretical yield, and has no basis when
    it rests on the request's numbers alone. Raises ProductionError for a candidate that is not ranked in the run or is a designed peptide, a protein that is not the run's or does not
    contain the peptide, a pathway Module B does not have, or an experiment without measurements for the lot.
    """
    candidate = next((c for c in read_ranked_peptides(run_dir) if c["id"] == request.candidate_id), None)
    if candidate is None:
        raise UnknownCandidate(f"{request.candidate_id} is not among the ranked peptides of this run")
    if candidate["origin_type"] == "SYNTHETIC_DESIGN":
        raise ProductionError("A designed peptide is not made by digesting a food protein")
    protein = next((working_protein(p) for p in read_proteins(run_dir) if p.protein_id == request.protein_id), None)
    if protein is None:
        raise ProductionError(f"{request.protein_id} is not a protein of this run")
    settings = with_options(DEFAULT_SETTINGS, pathways=[request.pathway], max_missed_cleavages=request.max_missed_cleavages)  # ValueError for a pathway Module B lacks
    peptide = candidate["sequence"]
    routes = release_routes(peptide, protein, settings)
    limit = request.max_missed_cleavages  # Module B keeps a peptide only while its internal cuts stay within the limit
    copies = sum(1 for r in routes if r.verdict != NOT_RELEASED and r.missed_cleavages_required <= limit and len(r.internal_cuts_final) <= limit)
    theoretical = _figure(theoretical_yield(protein.sequence, peptide, 1.0, copies), "THEORETICAL")

    notes: list[str] = []
    entries = assay_entries(run_dir, request.candidate_id)
    conditions = _experiment_conditions(entries, request) if request.experiment_id else None
    every = summarize(entries, request.candidate_id, request.lot_id, include_test_data=False)
    summaries = [s for s in every if s.product_form is None]  # yield, recovery and purity are not product-form properties
    left_out = [i for s in every if s.product_form is not None and s.type in _MEASURED_INPUTS.values() for i in s.measurement_ids]
    if left_out:
        notes.append(f"Measurements made for a product form are not used: {', '.join(left_out)}")
    inputs = {name: _measured_input(name, summaries, conditions, notes) for name in _MEASURED_INPUTS}

    released = _times(theoretical.value, inputs["release_efficiency"].mean)
    recovered = _times(released, inputs["purification_recovery"].mean)
    peptide_mg = _times(recovered, request.available_mass_mg)
    ingredient_mg = _over(peptide_mg, inputs["purity"].mean)
    protein_g = None if request.available_mass_mg is None else request.available_mass_mg / 1000
    enzyme_g = _times(protein_g, request.enzyme_to_substrate_ratio)
    protein_cost = _times(protein_g, request.protein_price_per_g)
    enzyme_cost = _times(enzyme_g, request.enzyme_price_per_g)
    total = _plus(protein_cost, enzyme_cost, request.processing_cost, request.purification_cost, request.drying_cost)
    ingredient_g = None if ingredient_mg is None else ingredient_mg / 1000
    return ProductionResult(
        request=request,
        **inputs,
        theoretical_yield=TheoreticalYield(intact_copies=copies, fraction=theoretical),
        actual_yield=ActualYield(
            released_fraction=_figure(released, "MEASURED"),
            recovered_fraction=_figure(recovered, "MEASURED"),
            peptide_mass_mg=_figure(peptide_mg, "MEASURED"),
            ingredient_mass_mg=_figure(ingredient_mg, "MEASURED"),
        ),
        cost=ProductionCost(
            protein=_figure(protein_cost, None),
            enzyme_mass_g=_figure(enzyme_g, None),
            enzyme=_figure(enzyme_cost, None),
            total=_figure(total, None),
            per_mg_peptide=_figure(_over(total, peptide_mg), "MEASURED"),
            per_g_ingredient=_figure(_over(total, ingredient_g), "MEASURED"),
        ),
        notes=notes,
    )
