"""Versioned text and tables for archived Food dossiers; both formats share the PDF page renderer."""

from __future__ import annotations

from food.shared.archived_dossier import ArchivedFoodDossier as FoodDossier
from food.shared import dossier_pdf as current
from food.shared.dossier_pdf import (
    APPLICABILITY,
    ASSAY,
    EVIDENCE_CLASS,
    ORIGIN,
    RANKING_TERMS,
    cytotoxicity_output,
    ige_label,
    ige_score,
    keep,
    limits_of,
    number,
    plain_text,
    properties_block,
    reasons,
    review_blocks,
    review_label,
    safety_blocks,
    sentence,
    shared_limits,
    words,
    yes_no,
)


def _pathway_labels(dossier: FoodDossier) -> dict[str, str]:
    """Use only pathway descriptions saved with this run."""
    labels = {}
    for record in [*dossier.digestion.get("routes", []), *dossier.comparison_materials.get("hydrolysates", [])]:
        steps = []
        for stage in record.get("stages") or []:
            name = stage["stage"]
            ph = f", pH {current.number(stage['ph'])}" if stage.get("ph") is not None else ""
            steps.append(f"{current.STAGE.get(name, name)} ({current.enzymes_text(stage.get('enzymes') or [])}{ph})")
        if steps:
            labels[record["pathway"]] = " then ".join(steps)
    return labels


ROLE = {"positive_control": "Positive control", "negative_control": "Negative control"}


EVIDENCE_TYPE = {"EXACT_SEQUENCE": "Exact sequence", "CONTAINS_REFERENCE": "Contains the evidence peptide", "CONTAINED_IN_REFERENCE": "Contained in the evidence peptide",
                 "SEQUENCE_SIMILARITY": "Sequence similarity", "NO_EVIDENCE": "No evidence"}


EVIDENCE_TYPE_SHORT = {"EXACT_SEQUENCE": "Exact sequence", "CONTAINS_REFERENCE": "Contains reference", "CONTAINED_IN_REFERENCE": "Contained in reference",
                       "SEQUENCE_SIMILARITY": "Sequence similarity", "NO_EVIDENCE": "No evidence"}


def comparison_blocks(d: FoodDossier) -> list:
    """The parent proteins, the hydrolysates they define and the reference peptides to compare with; the run's controls are on the shared page."""
    labels = _pathway_labels(d)
    cm = d.comparison_materials
    if not cm:
        return []
    accession = {p.get("protein_id"): p.get("accession") or p.get("protein_id") for p in cm.get("parent_proteins", [])}
    parents = [f"{p.get('accession') or p.get('protein_id')} ({p.get('food_source')})" if p.get("food_source") else str(p.get("accession") or p.get("protein_id"))
               for p in cm.get("parent_proteins", [])]
    hydrolysates = [f"{accession.get(h.get('parent_protein'), h.get('parent_protein'))}: {labels.get(h['pathway'], words(h['pathway']))}" for h in cm.get("hydrolysates", [])]
    def role_text(role: str) -> str:
        if role.startswith("closest evidence peptide (") and role.endswith(")"):
            kind = role[len("closest evidence peptide ("):-1]
            return f"Closest evidence peptide ({EVIDENCE_TYPE.get(kind, words(kind)).lower()})"
        return sentence(role)

    refs = [[role_text(r.get("role", "")), r.get("sequence"), r.get("source") if r.get("source") is not None else (number(r.get("similarity")) if r.get("similarity") is not None else "")]
            for r in cm.get("reference_peptides", []) if not str(r.get("role", "")).endswith("control")]
    short = lambda items, n: "; ".join(items[:n]) + (f" and {len(items) - n} more" if len(items) > n else "")  # noqa: E731
    blocks = [("title", "Compare with"),
              ("pairs", keep([("Parent proteins", short(parents, 3)), ("Parent hydrolysates to prepare (parent protein and digestion route; not existing records)", short(hydrolysates, 2))]))]
    if refs:
        blocks.append(("table", ["Reference peptide", "Sequence", "Source or similarity"], refs, [0.5, 0.25, 0.25]))
    return blocks


def evidence_blocks(d: FoodDossier) -> list:
    ev = d.evidence
    gate = ev.get("gate", {})
    sentence_gate = ("Evidence gate: passed (an exact sequence match to an evidence peptide with a positive or mixed reported effect)." if gate.get("passed") else
                     "Evidence gate: not passed (it needs an exact sequence match to an evidence peptide with a positive or mixed reported effect).")

    if gate.get("passed") is None:
        sentence_gate = "Evidence gate: not recorded."

    def describe(block: dict) -> str:
        if block["evidence_type"] == "NO_EVIDENCE":
            return "No evidence peptide qualifies (no data, not inactive)."
        return (f"{block.get('evidence_peptide')} (similarity {number(block.get('similarity'))}; reported effect "
                f"{words(block.get('reported_effect') or 'not recorded')})")

    def source(block: dict) -> str | None:
        src = block.get("source") or {}
        parts = [x for x in (src.get("study"), src.get("assay"), f"food origin: {words(src['food_derivation'])}" if src.get("food_derivation") else None) if x]
        return "; ".join(parts) or None

    out = [("title", "Evidence"), ("text", sentence_gate)]
    rows = []
    if ev.get("candidate"):
        c = ev["candidate"]
        rows += [(f"This peptide: {EVIDENCE_TYPE.get(c['evidence_type'], words(c['evidence_type'])).lower()}", describe(c)), ("Source of that evidence", source(c))]
    if ev.get("template"):
        t = ev["template"]
        rows += [(f"Its template (shown, not transferred): {EVIDENCE_TYPE.get(t['evidence_type'], words(t['evidence_type'])).lower()}",
                  describe(t) + (f"; {source(t)}" if source(t) else ""))]
    rows.append(("Prior-art note", ev.get("prior_art_alert")))
    out += [("pairs", keep(rows)), ("small", "An evidence type is a sequence relationship, not proof of GLP-1 activity.")]
    return out


def plain_dossier(d: FoodDossier, shared: list[str] | None = None) -> dict:
    """The page of one peptide: only what is specific to it, plus its review. `shared` are the limitations already on the shared page."""
    limits = [s for s in limits_of(d) if s not in (shared or [])]
    position = f"Shortlist position {d.shortlist_position}" if d.shortlist_position is not None else "Not on the shortlist"
    top = [d.sequence, f"{d.peptide_id}  |  {d.length} amino acids", sentence(d.status) + ".",
           f"{position}  |  Rank {d.rank}  |  {ORIGIN.get(d.origin_type, words(d.origin_type))}  |  {EVIDENCE_CLASS.get(d.evidence_class, words(d.evidence_class))}"]
    ranking = current.ranking_blocks(d, short_names=OBJECTIVE_SHORT, label=objective_name)
    compare = comparison_blocks(d)
    head = [("title", "Why it ranks here"), ("text", reasons(d.summary) or "Reason not recorded.")]
    labels = _pathway_labels(d)

    def pathway_label(pathway_id: str) -> str:
        return labels.get(pathway_id, words(pathway_id))

    left_body = [*properties_block(d), *current.origin_blocks(d, pathway_label), *current.digestion_blocks(d, pathway_label), *safety_blocks(d)]
    right_body = [
        *current.screening_blocks(d, classifier_role="it is not used for ranking"),
        *evidence_blocks(d), *alignment_blocks(d),
        *current.chemistry_blocks(d, empty_liabilities="none found" if "liabilities" in d.properties else "None recorded"), *current.gut_blocks(d),
    ]
    tail = ([("title", "Limitations specific to this peptide"), ("bullets", limits)] if limits else []) + review_blocks(d)
    # the ranking and the comparison blocks go to whichever column leaves the page the larger type (food_dossier_pdf.fit tries each)
    alternatives = [(head + left_body, [*ranking, *right_body, *compare, *tail]), (head + ranking + left_body, [*right_body, *compare, *tail]),
                    (head + left_body + compare, [*ranking, *right_body, *tail]), (head + ranking + left_body + compare, [*right_body, *tail])]
    left, right = alternatives[0]
    return {"top": top, "left": left, "right": right, "alternatives": alternatives}


def _rank_notes(summary: dict) -> list[str]:
    notes = [
        "Rank is the stored position in the ranked list. Review decisions leave it in place.",
        "Shortlist number is the stored position on the shortlist. A candidate's rank and shortlist number can differ.",
    ]
    counts = [(label, summary.get(key)) for key, label in
              (("ranked", "Ranked"), ("shortlisted", "shortlisted"), ("final_count_requested", "requested for the ranked list"))]
    saved = [f"{label}: {count}" for label, count in counts if count is not None]
    if saved:
        notes.append(". ".join(saved) + ".")
    return notes


OBJECTIVE_NAME = {"digestion_plausibility": "digestion plausibility (the digestion rules and the uncut-bond fraction)",
                  "coverage": "coverage (how fully the peptide is assessed; a check that did not run counts as zero)",
                  "developability_rule": "developability by the sequence rules (fewer liabilities scores higher)", "evidence": "evidence (from the lookup against labelled peptides)"}


OBJECTIVE_SHORT = {"digestion_plausibility": "digestion plausibility", "coverage": "coverage", "developability_rule": "developability rules", "evidence": "evidence"}


def objective_name(name: str) -> str:
    """An objective of the ranking in words. A model objective is the ranking value, so it is named by the favourable outcome (for example 'low predicted IgE binding')."""
    if name in OBJECTIVE_NAME:
        return OBJECTIVE_NAME[name]
    return RANKING_TERMS[name][0] if name in RANKING_TERMS else plain_text(name)


def alignment_blocks(d: FoodDossier) -> list:
    out = []
    for label, block in (("this peptide", d.evidence.get("candidate")), ("its template, shown not transferred", d.evidence.get("template"))):
        a = (block or {}).get("alignment")
        if not a:
            continue
        out += [("title", f"Alignment with the evidence peptide ({label})"), ("mono", [a["aligned_candidate"], a["midline"], a["aligned_reference"]]),
                ("small", f"Lengths {a['candidate_length']} and {a['reference_length']}; aligned residues "
                          f"{a['candidate_start']}-{a['candidate_end']} and {a['reference_start']}-{a['reference_end']}; identity {a['identical_positions']} of {a['aligned_columns']} "
                          f"({number(a['identity'] * 100, 1)}%); coverage {number(a['candidate_coverage'] * 100, 1)}% of the peptide and {number(a['reference_coverage'] * 100, 1)}% of the "
                          f"evidence peptide; {a['relationship']}.")]
    return out


def plain_ranking(dossiers: list[FoodDossier]) -> dict:
    """The page on how the run narrowed its candidates, from the run summary every dossier of the run carries."""
    s = dossiers[0].ranking_summary
    top = ["How the list was made", "From the whole pool of candidates to the ranked peptides and the shortlist", sentence(dossiers[0].status) + ".", ""]
    fmt = lambda n: "-" if n is None else f"{n:,}"  # noqa: E731
    rows = [[st["label"], fmt(st["n_in"]), fmt(st["n_out"]), "; ".join(f"{n:,} {why}" for why, n in st["removed"].items()) or "-"] for st in s.get("stages", [])]
    if s.get("shortlisted") is not None:
        rows.append(["Shortlist for biological review (its own rule, taken from the ranked list)", fmt(s.get("ranked")), fmt(s["shortlisted"]), "-"])
    hard, gate, caps, pareto, objs = s.get("hard_rules") or {}, s.get("evidence_gate") or {}, s.get("caps") or {}, s.get("pareto") or {}, s.get("objectives") or {}
    length = (f"shorter than {hard['min_length']} or longer than {hard['max_length']} amino acids" if hard.get("min_length") else "outside the allowed length")
    removed = "; ".join(f"{n:,} {why}" for why, n in (hard.get("removed") or {}).items()) or "none"
    by_origin = (": " + " and ".join(f"{n:,} {'designed' if k == 'SYNTHETIC_DESIGN' else 'digested'}" for k, n in s["model_stage_pool_by_origin"].items()) + ", each origin ordered on its own") if s.get("model_stage_pool_by_origin") else ""
    left = [("title", "From the pool to the ranked list"), ("table", ["Step", "In", "Out", "Removed, and why"], rows, [0.4, 0.1, 0.1, 0.4]) if rows else ("small", "Not recorded for this run."),
            ("title", "Hard exclusions"),
            ("text", f"Before any model runs, a peptide is removed if it has a residue other than the 20 standard amino acids or is {length}. Removed in this run: {removed}. "
                     f"After that, the best {fmt(s.get('model_stage_pool_size') or s.get('pool_sent_to_the_models'))} of the pool on three cheap objectives (near-duplicates dropped) go to the models{by_origin}."),
            ("title", "Evidence gate"),
            ("text", f"{gate.get('rule', '')} In this run: {fmt(gate.get('exact_evidence_requested'))} asked for, {fmt(gate.get('exact_evidence_in_final'))} with an exact sequence match in the ranked list, "
                     f"shortfall {fmt(gate.get('shortfall'))}; {len(gate.get('dropped_for_the_gate') or [])} peptide(s) were dropped and replaced to meet the gate.")]
    cap_list = ", ".join((caps.get("dropped_for_the_caps") or [])[:10])
    right = [("title", "Objectives"),
             ("bullets", [sentence(objective_name(o)) for o in objs.get("used") or []] or ["Not recorded for this run."]),
             ("small", objs.get("meaning", "") + (" Not used in this run because a pooled peptide lacks them: " + ", ".join(objective_name(o) for o in objs["not_used_because_a_pooled_peptide_lacks_them"]) + "."
                                                  if objs.get("not_used_because_a_pooled_peptide_lacks_them") else "")),
             ("title", "How peptides are picked"),
             ("text", pareto.get("selection_rule", "")),
             ("small", "Tie-break order (higher first), then sequence: " + (", ".join(objective_name(o) for o in pareto["tie_break"]) if pareto.get("tie_break") else "not recorded for this run")
                       + f". Weights: {pareto.get('weights', '')} Pareto fronts in the pool: {fmt(pareto.get('n_fronts'))}; sequence clusters: {fmt(pareto.get('n_sequence_clusters'))}."),
             ("title", "Cluster and parent-family caps"),
             ("text", f"At most {caps.get('max_per_sequence_cluster') or 'a set number of'} peptides from one sequence cluster and {caps.get('max_per_parent_family') or 'a set number of'} from one parent "
                      f"protein family. {caps.get('rule', '')} In this run {len(caps.get('dropped_for_the_caps') or [])} peptide(s) were dropped for a cap" + (f": {cap_list}." if cap_list else "."))]
    return {"top": top, "left": left, "right": right}


def plain_overview(dossiers: list[FoodDossier]) -> dict:
    """The first page: the shortlisted peptides in shortlist order, one line each, and how to read the peptide pages."""
    first = dossiers[0]
    theoretical = all(d.evidence_class == "THEORETICAL" for d in dossiers)
    n = len(dossiers)
    top = ["Shortlist for biological review", f"{n} peptide{'s' if n != 1 else ''}. After the shared information page, one page per peptide.", sentence(first.status) + ".",
           EVIDENCE_CLASS["THEORETICAL"] if theoretical else ""]
    rows = [[d.shortlist_position if d.shortlist_position is not None else "-", d.rank, d.sequence, d.length, {"SYNTHETIC_DESIGN": "Designed", "DIGESTION_DERIVED": "Digested"}.get(d.origin_type, words(d.origin_type)),
             EVIDENCE_TYPE_SHORT.get((d.evidence.get("candidate") or {}).get("evidence_type"), "-"),
             APPLICABILITY.get(d.screening.get("applicability_overall"), words(d.screening.get("applicability_overall", ""))), yes_no(d.provenance.get("any_parent_allergen_source")),
             ige_label(d), ige_score(d), cytotoxicity_output(d), number(d.gut_stability.get("uncut_bond_fraction"), 2), review_label(d)]
            for d in sorted(dossiers, key=lambda d: (d.shortlist_position is None, d.shortlist_position or 0, d.rank))]
    wide = [("title", "Overview"),
            ("table", ["Shortlist no.", "Rank", "Peptide", "Length", "Origin", "Evidence type", "Applicability", "Parent is an allergen source", "Predicted IgE binding", "IgE-binding score",
                       "Cytotoxicity output", "Uncut bonds", "Review"], rows, [0.06, 0.04, 0.13, 0.05, 0.06, 0.10, 0.07, 0.08, 0.10, 0.07, 0.08, 0.06, 0.10])]
    left = [("title", "Rank and shortlist number"), ("bullets", _rank_notes(first.ranking_summary)),
            ("title", "How to read the peptide pages"),
            ("bullets", ["Every model value runs from 0 to 1 and is the model's own output for what it predicts: a higher IgE-binding value means more likely to bind IgE, a higher cytotoxicity value "
                         "means more likely to be cytotoxic, and so on. Each page says what a higher value means for each model. Predicted IgE binding is its own risk.",
                         "Applicability is how well a peptide fits what a model was trained on: within range, limited or outside range. Read it before the scores.",
                         "Evidence type is a sequence relationship to a labelled evidence peptide: exact sequence, contains it, contained in it, or similar. It is never proof of GLP-1 activity, "
                         "and no evidence means no data, not inactive. Only an exact sequence match with a positive or mixed reported effect passes the evidence gate.",
                         "Uncut bonds: the rules for pepsin, trypsin and chymotrypsin say where each enzyme cuts a peptide chain. The score is the share of the peptide's internal bonds that no rule "
                         "cuts. It is a rule-based prediction and does not measure survival in the gut.",
                         "A designed variant is an edited copy of a digestion fragment. It is looked up as itself. Its template's evidence is shown separately and is not transferred to it.",
                         "The biology lead's decision does not change the computed rank."])]
    return {"top": top, "wide": wide, "left": left, "right": []}


READING_NOTES = [
    "Digestion detail: a cut is shown as the residue before it (with its position in the UniProt entry) | the residue after it, with the enzymes that cut there. Final means no enzyme of the "
    "route can cut inside the fragment; intermediate means one still could. These are rule predictions, not observed by LC-MS/MS.",
    "Alignment: the top line is the peptide and the bottom line the evidence peptide; | marks an identical position and + a similar one. Identity is identical aligned positions over aligned "
    "positions. Coverage is the aligned residues over the length of that sequence. A sequence similarity is not experimentally confirmed GLP-1 activity.",
]


def plain_shared(dossiers: list[FoodDossier]) -> dict:
    """The second page: what is the same for every peptide."""
    first = dossiers[0]
    controls = [[ROLE.get(c.get("role"), words(c.get("role", ""))), c.get("sequence"), c.get("study"), c.get("assay"), c.get("n_observations")] for c in first.controls]
    top = ["Shared information", "What applies to every peptide on the pages that follow", sentence(first.status) + ".", ""]
    left = [("title", "Reference controls (proposed by rule)"),
            ("table", ["Role", "Sequence", "Study", "Assay", "Observations"], controls, [0.19, 0.24, 0.23, 0.16, 0.18]) if controls else ("small", "None."),
            ("title", "Assay plan: set by the biology lead"),
            ("text", f"Primary endpoint: {first.assay_plan.get('primary_endpoint', '')}. Material: {first.assay_plan.get('material_type', '')}. "
                     "The same cells, one row per candidate, are in the experiment sheet (CSV)."),
            ("blank", [ASSAY.get(k.split(" (")[0], words(k)) for k in first.assay_plan.get("set_by_biology_lead", {})])]
    left += [("title", "How to read the digestion and alignment blocks"), ("bullets", READING_NOTES)]
    right = [("title", "Not established"), ("bullets", list(first.not_established)),
             ("title", "Limitations that apply to every peptide"), ("bullets", shared_limits(dossiers) or ["None recorded."])]
    return {"top": top, "left": left, "right": right}


def dossier_pdf(dossiers: list[FoodDossier]) -> bytes:
    shared = current.shared_limits(dossiers)
    pages = [plain_overview(dossiers), plain_shared(dossiers)]
    if dossiers and dossiers[0].ranking_summary:
        pages.append(plain_ranking(dossiers))
    pages.extend(plain_dossier(dossier, shared) for dossier in dossiers)
    return current.render_pages(pages)[0]
