"""What a run's saved peptides leave out because it can be worked out from other files, and how it is put back.

A saved peptide (`peptides.jsonl`, a stage snapshot) carries its own fields; the masses come from its sequence, the cluster list from its parents' proteins, an origin's accession and
UniProt positions from its protein, the product types from the cut sites, and the repeated part of an origin's `digestion_detail` from the origin and the run's digestion settings.
Needs no pipeline code, so the API can use it.
"""

from __future__ import annotations

from food.b_digestion.purified_peptide import masses
from food.b_digestion.purified_peptide.settings import DEFAULT_SETTINGS
from food.shared.candidate import any_allergen_source, origin_product_type, peptide_product_type
from food.shared.run_store import read_digestion_settings, read_proteins

PEPTIDE_DERIVED = ("parent_clusters", "mono_mass", "avg_mass", "digestion_product_type", "any_parent_allergen_source")
ORIGIN_DERIVED = ("accession", "start_in_precursor", "end_in_precursor", "digestion_product_type")
DETAIL_DERIVED = ("of", "protein_id", "accession", "start_in_precursor", "end_in_precursor", "pathway", "stages", "product_type")


def without_derived(candidate: dict) -> dict:
    """The candidate dict as it is saved: without what `restore_derived` can put back."""
    saved = {k: v for k, v in candidate.items() if k not in PEPTIDE_DERIVED}
    saved["parents"] = [_origin_saved(p) for p in candidate.get("parents") or []]
    return saved


def _origin_saved(origin: dict) -> dict:
    saved = {k: v for k, v in origin.items() if k not in ORIGIN_DERIVED}
    if saved.get("digestion_detail"):
        saved["digestion_detail"] = {k: v for k, v in saved["digestion_detail"].items() if k not in DETAIL_DERIVED}
    return saved


def restore_derived(candidates: list[dict], run_dir: str) -> list[dict]:
    """Puts back, in place, what `without_derived` left out; a value a candidate already carries is kept. Call it after the protein facts are restored: the allergen flag comes from them."""
    proteins = {p.protein_id: p for p in read_proteins(run_dir)}
    stages = {p["id"]: [{"stage": s["name"], "enzymes": s["enzymes"], "ph": s["ph"]} for s in p["stages"]] for p in (read_digestion_settings(run_dir) or DEFAULT_SETTINGS.to_dict())["pathways"]}
    for c in candidates:
        c.setdefault("mono_mass", round(masses.mono_mass(c["sequence"]), 5))
        c.setdefault("avg_mass", masses.avg_mass(c["sequence"]))
        parents = c.get("parents") or []
        for p in parents:
            _restore_origin(p, proteins.get(p["protein_id"]), stages)
        c.setdefault("parent_clusters", sorted({proteins[p["protein_id"]].cluster for p in parents if p["protein_id"] in proteins and proteins[p["protein_id"]].cluster}))
        c.setdefault("digestion_product_type", peptide_product_type(c["origin_type"], [p.get("is_limit_product") for p in parents]))
        c.setdefault("any_parent_allergen_source", any_allergen_source([p.get("allergen_source") for p in parents]))
    return candidates


def _restore_origin(origin: dict, protein, stages: dict[str, list[dict]]) -> None:
    start, end = origin.get("start_in_product"), origin.get("end_in_product")
    if protein is not None:
        origin.setdefault("accession", protein.accession or "")
        if start is not None:
            origin.setdefault("start_in_precursor", protein.precursor_start + start - 1)
        if end is not None:
            origin.setdefault("end_in_precursor", protein.precursor_start + end - 1)
    origin.setdefault("digestion_product_type", origin_product_type(origin.get("is_limit_product")))
    detail = origin.get("digestion_detail")
    if detail:
        detail.setdefault("of", "peptide")
        detail.setdefault("protein_id", origin["protein_id"])
        for field in ("accession", "start_in_precursor", "end_in_precursor"):
            if field in origin:
                detail.setdefault(field, origin[field])
        detail.setdefault("pathway", origin.get("pathway"))
        detail.setdefault("stages", stages.get(origin.get("pathway"), []))
        detail.setdefault("product_type", "INTERMEDIATE_PRODUCT" if detail.get("cuts_inside_after_the_pathway") else "FINAL_PRODUCT")
