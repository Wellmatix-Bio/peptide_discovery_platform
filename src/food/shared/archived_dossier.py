"""Presentation of saved pre-JSONL Food runs, corresponding to release 3ee3551."""

from __future__ import annotations

import csv
import html
import io

from pydantic import Field

from common import storage
from food.shared import dossier as current
from food.shared import run_store
from food.shared.dossier import (
    ASSAY_DESIGN_FIELDS, CUT_TO_MODEL_POOL, FoodDossier, _pick, _routes_html, _table, terminus_text,
)


def controls_for_run(run_dir: str, read_json) -> list[dict] | None:
    """An empty list is a historical report without controls; None selects the current schema."""
    if not run_store.uses_legacy_candidates(run_dir):
        return None
    path = storage.join(run_dir, "ranking_report.json")
    report = read_json(path, {})
    return report.get("controls") or []


class ArchivedFoodDossier(FoodDossier):
    """The evidence and controls that belonged to the archived report schema."""

    checks: dict = Field(default_factory=dict, exclude=True)
    evidence: dict
    controls: list[dict]


EVIDENCE_TYPE_MEANING = {
    "EXACT_SEQUENCE": "The sequence is the same as the evidence peptide.",
    "CONTAINS_REFERENCE": "The sequence contains the whole evidence peptide (4 residues or more).",
    "CONTAINED_IN_REFERENCE": "The sequence is a subsequence of the evidence peptide.",
    "SEQUENCE_SIMILARITY": "The alignment score reaches the similarity cut-off, with no exact or containment match.",
    "NO_EVIDENCE": "No evidence peptide qualifies. This means no data, not inactive.",
}


EVIDENCE_NOTE = "A sequence relationship, not proof of GLP-1 activity."


EVIDENCE_GATE_RULE = "The evidence gate passes only with an EXACT_SEQUENCE match to an evidence peptide whose reported effect is positive or mixed."


def _evidence_block(source: dict, prefix: str, applies_to: str) -> dict | None:
    """One evidence record: its type, what it applies to and where it comes from. `prefix` is "" for the candidate and "template_" for a designed peptide's template."""
    kind = source.get(f"{prefix}evidence_type")
    if kind is None:
        return None
    found = kind != "NO_EVIDENCE"
    def get(key):
        return (source.get(f"{prefix}{key}") or None) if found else None
    return {"applies_to": applies_to, "evidence_type": kind, "meaning": EVIDENCE_TYPE_MEANING.get(kind, ""), "note": EVIDENCE_NOTE,
            "evidence_peptide": get("evidence_peptide"), "reported_effect": get("evidence_direction"), "similarity": source.get(f"{prefix}evidence_similarity"),
            "source": {"study": get("evidence_study"), "assay": get("evidence_assay"), "evidence_tier": get("evidence_tier"), "food_derivation": get("evidence_food_derivation")},
            "alignment": source.get(f"{prefix}evidence_alignment") if found else None}


def _archive_comparisons(candidate: dict, screening: dict, controls: list[dict], materials: dict) -> dict:
    parents = candidate.get("parents") or []
    hydrolysates: dict[tuple, dict] = {}
    for p in parents:
        if p.get("pathway"):
            hydrolysates.setdefault((p.get("protein_id"), p["pathway"]), {"parent_protein": p.get("protein_id"), "food_source": p.get("food_source"), "pathway": p["pathway"],
                                                                         "stages": (p.get("digestion_detail") or {}).get("stages") or []})
    references = list(materials["reference_peptides"])
    if screening.get("evidence_peptide") and screening.get("evidence_type") != "NO_EVIDENCE":
        references.append({"role": f"closest evidence peptide ({screening.get('evidence_type')})", "sequence": screening["evidence_peptide"], "source": screening.get("evidence_study") or None})
    for label, key, sim_key in (("nearest positive peptide", "nearest_positive", "nearest_positive_sim"), ("nearest negative peptide", "nearest_negative", "nearest_negative_sim")):
        if screening.get(key):
            references.append({"role": label, "sequence": screening[key], "similarity": screening.get(sim_key)})
    references += [{"role": c.get("role"), "sequence": c.get("sequence"), "source": c.get("study") or None} for c in controls]
    return {"parent_proteins": materials["parent_proteins"], "hydrolysates": list(hydrolysates.values()), "reference_peptides": references,
            "note": "Hydrolysates are defined by the parent protein and the digestion pathway of this run. They are materials to prepare, not existing records."}


def build_dossier(candidate: dict, controls: list[dict], review: dict | None, run_summary: dict) -> ArchivedFoodDossier:
    common = current.build_dossier(candidate, review, run_summary, saved_only=True)
    predictions = candidate.get("predictions") or {}
    ranking, screening = predictions.get("ranking") or {}, predictions.get("screening") or {}
    both = {**screening, **ranking}
    designed = candidate["origin_type"] == "SYNTHETIC_DESIGN"
    evidence = {"candidate": _evidence_block(both, "", "CANDIDATE"), "template": _evidence_block(both, "template_", "TEMPLATE") if designed else None,
                "gate": {"passed": ranking.get("evidence_gate_passed"), "rule": EVIDENCE_GATE_RULE},
                "nearest_positive": _pick({"sequence": screening.get("nearest_positive"), "similarity": screening.get("nearest_positive_sim")}, ["sequence", "similarity"]) or None,
                "nearest_negative": _pick({"sequence": screening.get("nearest_negative"), "similarity": screening.get("nearest_negative_sim")}, ["sequence", "similarity"]) or None,
                "prior_art_alert": screening.get("prior_art_alert") or None, "digestion_support": screening.get("digestion_support"),
                "designed_peptide_rule": ("The designed sequence is looked up as itself. Its template's evidence is shown, never transferred to it." if designed else None)}
    data = common.model_dump(exclude={"checks"})
    data["comparison_materials"] = _archive_comparisons(candidate, screening, controls, common.comparison_materials)
    data["assay_plan"]["material_type"] = "purified peptide (not intact protein or hydrolysate)"
    return ArchivedFoodDossier(**data, evidence=evidence, controls=controls)


SHEET_COLUMNS = ["row_type", "shortlist_position", "rank", "peptide_id", "sequence", "length", "origin_type", "parent_proteins", "food_source", "parent_allergen_flag", "parent_n_terminus", "parent_c_terminus",
                 "predicted_ige_binding", "oxidation_risks", "evidence_type", "evidence_gate_passed", "evidence_peptide", "evidence_study", "template_evidence_type",
                 "applicability_overall", "predictions_not_run", "safety_flagged_models", "prior_art_alert",
                 *[f.split(" (")[0] for f in ASSAY_DESIGN_FIELDS], "status", "decision", "reviewer", "comments"]


def experiment_sheet_csv(candidates: list[dict], controls: list[dict], reviews: dict[str, dict]) -> str:
    rows = current.experiment_sheet(candidates, reviews)
    by_id = {candidate["id"]: candidate["predictions"] for candidate in candidates}
    for row in rows:
        predictions = by_id[row["peptide_id"]]
        ranking, screening = predictions["ranking"], predictions.get("screening") or {}
        del row["glp1_gate_passed"]
        row.update({
            "evidence_type": ranking.get("evidence_type") or screening.get("evidence_type") or "",
            "evidence_gate_passed": {True: "yes", False: "no"}.get(ranking.get("evidence_gate_passed"), ""),
            "evidence_peptide": ranking.get("evidence_peptide") or screening.get("evidence_peptide") or "", "evidence_study": screening.get("evidence_study", ""),
            "template_evidence_type": screening.get("template_evidence_type", ""),
            "prior_art_alert": screening.get("prior_art_alert", ""),
        })
    blank = dict.fromkeys(SHEET_COLUMNS, "")
    for control in controls:
        rows.append({**blank, "row_type": control["role"], "sequence": control["sequence"], "length": len(control["sequence"]), "origin_type": control.get("origin_type", ""),
                     "food_source": control.get("food_derivation", ""), "evidence_study": control.get("study", ""), "evidence_type": f"{control.get('n_observations', '')} observations",
                     "status": control.get("note", "")})
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=SHEET_COLUMNS, lineterminator="\r\n")
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue()


def _alignment_html(ev: dict) -> str:
    e = html.escape
    out = []
    for label, block in (("Candidate", ev.get("candidate")), ("Template (shown, not transferred)", ev.get("template"))):
        a = (block or {}).get("alignment")
        if a:
            identity = str(a["identical_positions"]) + " of " + str(a["aligned_columns"]) + " aligned positions (" + str(a["identity"]) + ")"
            out.append("<h3>" + e(label) + ": " + e(a["relationship"]) + "</h3><pre>" + "\n".join(e(a[k]) for k in ("aligned_candidate", "midline", "aligned_reference")) + "</pre>"
                       + _table([("Candidate length", a["candidate_length"]), ("Reference length", a["reference_length"]), ("Identity", identity), ("Candidate coverage", a["candidate_coverage"]),
                                 ("Reference coverage", a["reference_coverage"]), ("Aligned candidate residues", str(a["candidate_start"]) + "-" + str(a["candidate_end"])),
                                 ("Aligned reference residues", str(a["reference_start"]) + "-" + str(a["reference_end"])), ("Alignment score", a["alignment_score"])])
                       + '<p class="small">A sequence similarity is not experimentally confirmed GLP-1 activity.</p>')
    return "".join(out) or "<p>No alignment: no evidence peptide qualifies.</p>"


def dossier_html(d: ArchivedFoodDossier) -> str:
    """A readable page for the reviewer. Every value is escaped."""
    e = html.escape
    prov, ev, safety, gut, cmp_ = d.provenance, d.evidence, d.safety_screening, d.gut_stability, d.comparison_materials
    parents = "".join(f"<tr><td>{e(str(p.get('protein_id')))}</td><td>{e(str(p.get('food_source') or ''))}</td><td>{e(str(p.get('allergen_source')))}</td><td>{e(terminus_text(p.get('protein_n_terminus')))}</td><td>{e(terminus_text(p.get('protein_c_terminus')))}</td>"
                      f"<td>{e(str(p.get('start_in_product')))}-{e(str(p.get('end_in_product')))}</td><td>{e(str(p.get('pathway') or ''))}</td>"
                      f"<td>{e(', '.join(p.get('enzymes') or []) if isinstance(p.get('enzymes'), list) else str(p.get('enzymes') or ''))}</td><td>{e(str(p.get('ph')))}</td>"
                      f"<td>{e(str(p.get('digestion_product_type') or ''))}</td></tr>" for p in prov.get("parents", []))
    models = "".join(f"<tr><td>{e(n)}</td><td>{e(str(m.get('score')))}</td><td>{e(str(m.get('label')))}</td><td>{e(str(m.get('applicability')))}</td><td>{e(str(m.get('detail') or ''))}</td></tr>"
                     for n, m in d.screening.get("models", {}).items())
    controls = "".join(f"<tr><td>{e(c['role'])}</td><td>{e(c['sequence'])}</td><td>{e(str(c.get('study')))}</td><td>{e(str(c.get('assay')))}</td><td>{e(str(c.get('n_observations')))}</td></tr>" for c in d.controls)
    plan = "".join(f"<tr><th>{e(k)}</th><td>to be set by the biology lead</td></tr>" for k in d.assay_plan.get("set_by_biology_lead", {}))
    refs = "".join(f"<tr><td>{e(str(r.get('role')))}</td><td>{e(str(r.get('sequence')))}</td><td>{e(str(r.get('source') or r.get('similarity') or ''))}</td></tr>" for r in cmp_.get("reference_peptides", []))
    review = d.review
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><title>Dossier {e(d.sequence)}</title>
<style>body{{font:14px/1.5 system-ui,sans-serif;max-width:960px;margin:2rem auto;padding:0 1rem;color:#182638}}table{{border-collapse:collapse;width:100%;margin:.5rem 0 1.2rem}}
th,td{{border:1px solid #dce4ee;padding:6px 9px;text-align:left;vertical-align:top}}th{{background:#f2f6fa;white-space:nowrap}}.banner{{background:#fff3df;border-left:4px solid #a35a00;padding:.6rem 1rem}}
.small{{color:#627389;font-size:12px}}</style></head><body>
<h1>{e(d.sequence)} <span class="small">{e(d.peptide_id)}</span></h1>
<p class="banner">{e(d.status)}. Shortlist position {e(str(d.shortlist_position or 'none'))}, rank {e(str(d.rank))}. Origin {e(d.origin_type)}, {e(d.evidence_class.lower())}.</p>
<h2>Why it ranks here</h2><p>{e(d.summary)}</p>
<h2>Properties</h2>{_table(list(d.properties.items()))}
<h2>Digestion</h2>{_table([("Status", d.digestion.get("statement")), ("Product type", d.digestion.get("digestion_product_type")), ("Meaning", d.digestion.get("product_type_meaning"))])}
<h2>Where it comes from{" (template parents)" if prov.get("parents_are_template") else ""}</h2>{"<p>This peptide was designed: it does not occur in these proteins as written. They are the proteins of the template fragment it was edited from.</p>" if prov.get("parents_are_template") else ""}<table><tr><th>Protein</th><th>Food source</th><th>Allergen source</th><th>Protein N-terminus</th><th>Protein C-terminus</th><th>Position</th><th>Pathway</th><th>Enzymes</th><th>pH</th><th>Product type</th></tr>{parents}</table>
{_table([("Parent clusters", ", ".join(prov.get("parent_clusters", []))), ("Any parent an allergen source", prov.get("any_parent_allergen_source")), ("Generation method", prov.get("generation_method"))])}
{("<h3>Design</h3>" + _table(list(prov["design"].items()))) if prov.get("design") else ""}
<h2>Evidence</h2><p class="small">{e(ev.get("gate", {}).get("rule", ""))} Gate passed: {e(str(ev.get("gate", {}).get("passed")))}. {e(str(ev.get("designed_peptide_rule") or ""))}</p>
<h3>For the candidate</h3>{_table(list((ev.get("candidate") or {}).items()))}
{("<h3>For its template (shown, not transferred)</h3>" + _table(list(ev["template"].items()))) if ev.get("template") else ""}
{_table([("Nearest positive peptide", ev.get("nearest_positive")), ("Nearest negative peptide", ev.get("nearest_negative")), ("Prior-art alert", ev.get("prior_art_alert")), ("Digestion support", ev.get("digestion_support"))])}
<h2>Safety screening</h2><h3>Predicted IgE binding (its own risk)</h3>{_table(list(safety.get("ige_binding", {}).items()))}
{_table([("Parent allergen flag", safety.get("parent_allergen_flag")), ("Other safety models", safety.get("other_safety_models")), ("Safety score", safety.get("safety_score")),
         ("Sequence liabilities", [x["meaning"] for x in safety.get("sequence_liabilities", [])]), ("Oxidation risks", [x["meaning"] for x in safety.get("oxidation_risks", [])]),
         ("Models not run", ", ".join(safety.get("predictions_not_run", [])) or "none"), ("Models left out of the safety score", safety.get("models_left_out_of_the_safety_score")),
         ("Applicability limits", safety.get("applicability_limits")), ("Rule", safety.get("rule"))])}
<h2>Digestion detail</h2><p class="small">{e(str(d.digestion.get("routes_meaning") or ""))}</p>{_routes_html(d.digestion.get("routes") or [])}
<h2>Evidence alignment</h2>{_alignment_html(ev)}
<h2>Ranking</h2>{_table([(k, v) for k, v in d.ranking.items() if k != "objectives"])}{_table([(o["name"], o["value"]) for o in d.ranking.get("objectives") or []])}
<h2>Chemistry</h2>{_table(list(d.chemistry.items()))}
<h2>Screening models</h2><table><tr><th>Model</th><th>Ranking value (0-1; higher is the favourable outcome of that model; the model's own output is under "model outputs")</th><th>Label</th><th>Applicability</th><th>Detail</th></tr>{models}</table>
{_table([(k, v) for k, v in d.screening.items() if k not in ("models", "applicability", "predictions_not_run")])}
<h2>Predicted cleavage by gut proteases</h2>{_table([(k, v) for k, v in gut.items()])}
<h2>Comparison materials</h2>{_table([("Parent proteins", [f"{p.get('accession')} ({p.get('food_source')})" for p in cmp_.get("parent_proteins", [])]),
                                       ("Hydrolysates to prepare", [f"{h.get('parent_protein')} by {h.get('pathway')}" for h in cmp_.get("hydrolysates", [])]), ("Note", cmp_.get("note"))])}
<table><tr><th>Reference peptide</th><th>Sequence</th><th>Source or similarity</th></tr>{refs}</table>
<h2>Limitations</h2><p>{e(d.limitations)}</p>
<h2>Not established</h2><ul>{"".join(f"<li>{e(s)}</li>" for s in d.not_established)}</ul>
<h2>Reference controls (proposed by rule)</h2><table><tr><th>Role</th><th>Sequence</th><th>Study</th><th>Assay</th><th>Observations</th></tr>{controls}</table>
<h2>Assay plan</h2><p>Primary endpoint: {e(d.assay_plan.get("primary_endpoint", ""))}. Material: {e(d.assay_plan.get("material_type", ""))}.</p><table>{plan}</table>
<h2>Review</h2><table><tr><th>Decision</th><td>{e(str(review.get("decision") or "approve / hold / reject: not decided"))}</td></tr><tr><th>Reason</th><td>{e(str(review.get("reason") or ""))}</td></tr>
<tr><th>Reviewer</th><td>{e(str(review.get("reviewer") or ""))}</td></tr><tr><th>Decided at</th><td>{e(str(review.get("decided_at") or ""))}</td></tr></table>
</body></html>"""


STAGE_LABEL = {
    "s03_food_digestion": "Digested peptides, every protein and pathway",
    "s04_food_generation": "Designed peptides added",
    "s05_food_screening": "Hard rules, then the best of the pool sent to the models",
    "s06_food_gut_stability": "Predicted cleavage by gut proteases",
    "s07_food_ranking_decision": "Pareto ranking with the evidence gate and the caps",
}


REASON_LABEL = {"non_standard_residue": "a residue other than the 20 standard amino acids", "too_short": "shorter than the minimum length", "too_long": "longer than the maximum length",
                CUT_TO_MODEL_POOL: "not among the best of the pool on the three cheap objectives (cut before the slow models run, near-duplicates dropped)"}


def ranking_summary(report: dict, audit: list[dict], n_shortlisted: int | None = None) -> dict:
    summary = current.ranking_summary(report, audit, n_shortlisted, stage_labels=STAGE_LABEL, reason_labels=REASON_LABEL)
    summary.pop("glp1_gate")
    gate = report.get("gate") or {}
    summary["evidence_gate"] = {"exact_evidence_requested": gate.get("min_exact_evidence_requested"), "exact_evidence_in_final": gate.get("exact_evidence_in_final"), "shortfall": gate.get("shortfall"),
                          "dropped_for_the_gate": gate.get("dropped_for_evidence_gate"),
                          "rule": "Of the ranked peptides, the run asks for a minimum number with an exact sequence match to an evidence peptide with a positive or mixed effect. If fewer exist, "
                                  "the shortfall is reported and the list is not padded."}
    return summary
