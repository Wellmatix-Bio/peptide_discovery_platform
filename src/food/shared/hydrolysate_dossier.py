"""The PDF of the best hydrolysates of a hydrolysate run: one page per hydrolysate, in rank order. Everything on a page is a prediction of the simulation and the screening models, as the page says."""

from __future__ import annotations

from food.b_digestion.hydrolysate.simulation.engine import PATHWAYS
from food.shared.dossier_pdf import render_pages, words
from food.shared.hydrolysate_store import read_composition, read_results, top_fragments

TOP_N = 25
FRAGMENTS_SHOWN = 10
PHASE = {"pepsin": "stomach", "trypsin": "intestine", "chymotrypsin": "intestine"}
ENDPOINT = {"aggregation": "Aggregation-prone", "toxicity": "Cytotoxic", "solubility": "Soluble", "allergenicity": "IgE-binding", "bitterness": "Bitter"}
BANNER = "Predicted by the hydrolysis simulation and the screening models. Nothing on this page was measured."
LOWER_BOUND = "Every percentage is of all fragments by mass (GLP-1: of molecules), so a value is a lower bound where the models could not score a fragment."


def _pct(value, digits: int = 1) -> str:
    return "not scored" if value is None else f"{value:.{digits}f} %"


def _stage_lines(h: dict) -> list[tuple[str, str]]:
    c = h["condition"]
    lines = []
    for n, (enzymes, stage) in enumerate(zip(PATHWAYS[c["pathway"]], c["stages"]), 1):
        lines.append((f"Stage {n}: {PHASE[enzymes[0]]}", f"{' + '.join(enzymes)}; pH {stage['ph']:g}, {stage['temperature_c']:g} °C, {stage['time_min']:g} min"))
    return lines


def _page(h: dict, composition: dict | None, n: int) -> dict:
    p, c, e = h["protein"], h["condition"], h["endpoints"]
    glp1 = e["glp1_activity"]
    name = p.get("accession") or p["protein_id"]
    left = [
        ("title", "Protein"),
        ("pairs", [("Protein id", p["protein_id"]), ("Accession", p.get("accession") or "not recorded"), ("Name", p.get("name") or "not recorded"), ("Length", f"{p['length']} amino acids"),
                   ("Food source", p.get("food_source") or "not recorded"), ("Parent is a known allergen source", {True: "yes", False: "no", None: "not established"}[e.get("parent_allergen_source")])]),
        ("title", "Hydrolysis condition"),
        ("pairs", [("Condition id", h["condition_id"]), *_stage_lines(h), ("Enzyme to protein ratio", f"{c['enzyme_ratio_pct']:g} % w/w, for each enzyme"),
                   ("Protein concentration", f"{c['protein_concentration_g_per_l']:g} g/L")] + ([("Stopped by", c["termination"])] if c.get("termination") else [])),
    ]
    if composition:
        left += [("title", "Degree of hydrolysis"), ("pairs", [(f"After stage {k}", f"{100 * x:.1f} %") for k, x in enumerate(composition["stage_dh"], 1)]),
                 ("small", f"{len(composition['copies'])} distinct fragments from {len(composition['bond_probabilities'])} peptide bonds.")]
    rows = [[ENDPOINT.get(k, words(k)), s["call_meaning"], _pct(s["mass_fraction_pct"]) if s["mass_fraction_pct"] is not None else {True: "alert", False: "no alert", None: "not scored"}[s["alert"]], _pct(s["coverage"]["not_scored_pct"])]
            for k, s in e["summaries"].items()]
    right = [
        ("title", "Predicted endpoints"),
        ("table", ["Endpoint", "What counts", "Share of fragment mass", "Not scored"], rows, [0.2, 0.46, 0.2, 0.14]),
        ("title", "GLP-1 activity (model not validated)"),
        ("pairs", [("Peptide molecules predicted positive", _pct(glp1["positive_fraction_pct"])), ("Positive peptide per g of starting protein", f"{glp1['positive_yield_umol_per_g']:.1f} µmol/g"),
                   ("Yield rests on peptides in the model's range", _pct(glp1["yield_in_domain_pct"]))]),
        ("small", LOWER_BOUND),
    ]
    if composition:
        fragments = top_fragments(composition, FRAGMENTS_SHOWN)
        right += [("title", f"The {len(fragments)} fragments with the most mass"),
                  ("table", ["Fragment", "Length", "Mass (Da)", "Copies per protein", "Mass share"], [[f["sequence"], f["length"], f"{f['molecular_weight']:.1f}", f"{f['copies']:.3f}", f"{100 * f['mass_fraction']:.1f} %"] for f in fragments],
                   [0.38, 0.1, 0.16, 0.2, 0.16])]
    ranking = h["ranking"]
    top = [name, f"{h['id']}  |  Rank {ranking['rank']} of {n}  |  Pareto front {ranking['front']}", BANNER, f"{p.get('name') or 'Protein name not recorded'}  |  {p['length']} amino acids  |  Food source: {p.get('food_source') or 'not recorded'}"]
    return {"top": top, "left": left, "right": right}


def hydrolysate_dossier_pdf(run_dir: str) -> bytes:
    """The best TOP_N hydrolysates of the run, one page each, best first. Raises ValueError when the run has none."""
    best = sorted(read_results(run_dir), key=lambda h: h["ranking"]["rank"])[:TOP_N]
    if not best:
        raise ValueError("this run has no final hydrolysates")
    return render_pages([_page(h, read_composition(run_dir, h["id"]), len(best)) for h in best])[0]
