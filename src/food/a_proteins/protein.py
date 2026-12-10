"""The food protein as the pipeline works on it: a `Substrate` plus the library facts of its stored `Protein` entity (food/shared/entities.py)."""

from __future__ import annotations

from dataclasses import dataclass

from food.shared.module_entities import Protein as ProteinEntity

from .fasta import Substrate


@dataclass
class Protein(Substrate):
    """A `Substrate` plus the facts a library match or the run adds; None means not recorded, never a default."""

    version: str | None = None  # UniProt sequence_version
    checksum: str | None = None  # sha256 of the sequence
    organism: str | None = None
    taxon_id: str | None = None
    protein_family: str | None = None
    allergen_source: bool | None = None  # True / False, None when not established
    retrieved_at: str | None = None
    uniprot_release: str | None = None
    cluster: str | None = None  # set by families.assign_clusters
    cluster_source: str | None = (
        None  # where `cluster` came from: family, sequence or protein_id (families.py)
    )


def working(entity: ProteinEntity) -> Protein:
    """The pipeline's form of a stored protein: its id is the substrate id."""
    return Protein(
        substrate_id=entity.protein_id,
        accession=entity.accession or "",
        precursor_start=entity.precursor_start,
        precursor_end=entity.precursor_end,
        sequence=entity.sequence,
        kind=entity.kind or "unknown",
        food_source=entity.food_source,
        name=entity.name or "",
        n_terminus=entity.n_terminus,
        c_terminus=entity.c_terminus,
        version=entity.sequence_version,
        checksum=entity.sequence_checksum,
        organism=entity.organism,
        taxon_id=None if entity.taxon_id is None else str(entity.taxon_id),
        protein_family=entity.protein_family,
        allergen_source=entity.allergen_flag,
        uniprot_release=entity.uniprot_release,
        cluster=entity.cluster,
        cluster_source=entity.cluster_source,
    )


def with_clusters(
    entities: list[ProteinEntity], clustered: list[Protein]
) -> list[ProteinEntity]:
    """The stored proteins with the cluster the worker assigned to each."""
    by_id = {p.substrate_id: p for p in clustered}
    return [
        e.model_copy(
            update={
                "cluster": by_id[e.protein_id].cluster,
                "cluster_source": by_id[e.protein_id].cluster_source,
            }
        )
        for e in entities
    ]
