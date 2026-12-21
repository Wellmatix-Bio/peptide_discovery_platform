"""Hydrolysate-level endpoints: the platform's peptide predictors, aggregated over the peptides of a hydrolysate.

The predictors are the screening adapters (`food/c_discovery/screening/adapters.py`), so scores, labels and applicability match what the rest of the platform reports.
Per-peptide results are cached, so a peptide is never scored twice across scenarios. A peptide is positive for an endpoint when the model's own output is >= 0.5.

Aggregation per endpoint, weighted by the mass of the fragments (expected copies x molecular weight):

  Aggregation     mass fraction predicted aggregation-prone
  Cytotoxicity    mass fraction flagged cytotoxic, and the worst-case constituent (highest output) as an alert
  Solubility      mass fraction predicted soluble
  Allergenicity   alert if any constituent is predicted IgE-binding, and the parent-source alert; no fraction
  Bitterness      mass fraction predicted bitter
  GLP-1 activity  proportion of peptide MOLECULES predicted positive (composition); predicted positive peptide amount per gram of starting protein (production efficiency)

Common basis, so that hydrolysates can be compared with one another:
  - every mass fraction is a percentage of the mass of ALL fragments of the hydrolysate; a fragment that was not scored counts in the total and adds nothing to the numerator,
    so each value is a lower bound whose gap is the `not_scored_pct` of the coverage; compare hydrolysates at similar coverage;
  - the GLP-1 proportion is of all peptide molecules, and its yield is per gram of STARTING protein, over the same length window and the in-domain peptides only, whatever the hydrolysis conditions.
"""

from __future__ import annotations

from dataclasses import dataclass

from pydantic import BaseModel, Field

from food.b_digestion.hydrolysate.masses import molecular_weight
from food.c_discovery.screening import adapters


@dataclass(frozen=True)
class Endpoint:
    adapter: str  # the class in the screening adapters
    call: str  # what a positive output (>= 0.5) means
    fraction: bool  # reports the mass fraction that is positive
    alert: bool  # reports whether any constituent is positive, and the worst-case constituent


ENDPOINTS = {
    "aggregation": Endpoint("Aggregation", "predicted aggregation-prone", fraction=True, alert=False),
    "toxicity": Endpoint("Cytotoxicity", "predicted cytotoxic", fraction=True, alert=True),
    "solubility": Endpoint("Solubility", "predicted soluble", fraction=True, alert=False),
    "allergenicity": Endpoint("Allergenicity", "predicted IgE-binding", fraction=False, alert=True),
    "bitterness": Endpoint("Bitterness", "predicted bitter", fraction=True, alert=False),
}
GLP1_ADAPTER = "Glp1Activity"
GLP1_LENGTHS = (5, 40)  # the peptide lengths whose predicted activity counts toward the yield
POSITIVE = 0.5


def _positive(output: float) -> bool:
    return output >= POSITIVE


class Constituent(BaseModel):
    peptide: str
    probability_pct: float = Field(description="Model's own output for this peptide (%)")
    mass_pct: float = Field(description="Share of the hydrolysate's fragment mass (%)")


class Coverage(BaseModel):
    """Where the hydrolysate's abundance went, as % of all fragments (adds to 100); by mass for the endpoints, by molecules for GLP-1."""

    in_domain_pct: float = Field(description="Scored, and inside the model's training range")
    limited_pct: float = Field(description="Scored, but only limited evidence at this length")
    out_of_domain_pct: float = Field(description="Scored, but outside the training range")
    not_scored_pct: float = Field(description="Not scored: model rejected it, or ranked below the cut")


class EndpointSummary(BaseModel):
    endpoint: str
    call_meaning: str
    mass_fraction_pct: float | None = Field(description="Share of ALL fragment mass that carries the call (%); None for an endpoint that reports an alert only")
    alert: bool | None = Field(description="True if any scored constituent carries the call, False if none does, None if nothing was scored or the endpoint has no alert")
    worst_case: Constituent | None = Field(description="The scored constituent with the highest model output, for an endpoint with an alert")
    flagged_constituents: list[Constituent] = Field(description="Every constituent that carries the call, heaviest first, for an endpoint with an alert")
    coverage: Coverage


class Glp1Summary(BaseModel):
    """GLP-1 activity of a hydrolysate: its composition and its yield. Both are predictions from sequence, from a model that is not validated; "positive" is the model's call (output >= 0.5)."""

    positive_fraction_pct: float = Field(
        description="Proportion of peptide molecules predicted positive (%), of ALL peptides (an unscored one is not positive); for comparing the composition of hydrolysates"
    )
    positive_yield_umol_per_g: float = Field(
        description="Predicted positive peptide amount per gram of starting protein (umol/g), over the in-domain peptides of the length window; for comparing production efficiency across hydrolysis conditions"
    )
    yield_in_domain_pct: float | None = Field(
        description="Share of the windowed peptides' abundance that the yield rests on, i.e. scored inside the model's domain (%); None if no peptide is in the window"
    )
    coverage: Coverage = Field(description="Where the abundance went, by molecules")


class EndpointReport(BaseModel):
    """All hydrolysate-level endpoints for one hydrolysate."""

    summaries: dict[str, EndpointSummary]
    glp1_activity: Glp1Summary
    parent_allergen_source: bool | None = Field(
        description="Parent-source alert: True = parent is a known allergen source, False = known not to be, None = not established"
    )
    n_peptides_total: int
    max_peptides: int = Field(description="How many of the heaviest fragments (and, for GLP-1, the most abundant) were scored")


def _share_and_coverage(weights: dict[str, float], predictions: dict[str, dict]) -> tuple[dict[str, float], dict[str, dict], Coverage]:
    """Each peptide's share of the total weight, the peptides that were scored, and where the weight went."""
    total = sum(weights.values())
    if total <= 0:
        raise ValueError("a hydrolysate with no peptide abundance cannot be aggregated")
    share = {p: w / total for p, w in weights.items()}
    scored = {p: predictions[p] for p in share if p in predictions}
    by_status = {"in_domain": 0.0, "limited": 0.0, "out_of_domain": 0.0}
    for p, r in scored.items():
        by_status[r["applicability"]] += share[p]
    coverage = Coverage(
        in_domain_pct=100 * by_status["in_domain"],
        limited_pct=100 * by_status["limited"],
        out_of_domain_pct=100 * by_status["out_of_domain"],
        not_scored_pct=100 * (1 - sum(share[p] for p in scored)),
    )
    return share, scored, coverage


def aggregate_endpoint(endpoint: str, mass: dict[str, float], predictions: dict[str, dict]) -> EndpointSummary:
    """Aggregate one endpoint. `mass` is the mass of each fragment (expected copies x molecular weight, all fragments); `predictions` holds the adapter result of each fragment that was scored."""
    spec = ENDPOINTS[endpoint]
    share, scored, coverage = _share_and_coverage(mass, predictions)
    positive = sorted((p for p, r in scored.items() if _positive(r["output"])), key=lambda p: share[p], reverse=True)

    def constituent(p: str) -> Constituent:
        return Constituent(peptide=p, probability_pct=100 * scored[p]["output"], mass_pct=100 * share[p])

    worst = max(scored, key=lambda p: scored[p]["output"]) if scored and spec.alert else None
    return EndpointSummary(
        endpoint=endpoint,
        call_meaning=spec.call,
        mass_fraction_pct=100 * sum(share[p] for p in positive) if spec.fraction else None,
        alert=(bool(positive) if scored else None) if spec.alert else None,
        worst_case=constituent(worst) if worst else None,
        flagged_constituents=[constituent(p) for p in positive] if spec.alert else [],
        coverage=coverage,
    )


def aggregate_glp1_activity(abundance: dict[str, float], predictions: dict[str, dict], parent_mw: float, lengths: tuple[int, int] = GLP1_LENGTHS) -> Glp1Summary:
    """`abundance` is expected copies per parent molecule (all peptides); `predictions` the adapter result of each peptide that was scored; `parent_mw` the starting protein's molecular weight (g/mol).
    A peptide is positive when its output is >= 0.5. The fraction is the share of all peptide molecules that are positive. The yield is the copies of the positive peptides of `lengths`
    residues that are scored inside the model's domain, in umol per g of starting protein (copies are per parent molecule, so dividing by the parent's weight gives mol per gram)."""
    if parent_mw <= 0:
        raise ValueError("the parent molecular weight must be positive")
    share, scored, coverage = _share_and_coverage(abundance, predictions)
    lo, hi = lengths
    window = {p: c for p, c in abundance.items() if lo <= len(p) <= hi}
    usable = {p: predictions[p] for p in window if p in predictions and predictions[p]["applicability"] == "in_domain"}
    return Glp1Summary(
        positive_fraction_pct=100 * sum(share[p] for p, r in scored.items() if _positive(r["output"])),
        positive_yield_umol_per_g=1e6 * sum(window[p] for p, r in usable.items() if _positive(r["output"])) / parent_mw,
        yield_in_domain_pct=100 * sum(window[p] for p in usable) / sum(window.values()) if window else None,
        coverage=coverage,
    )


class EndpointPredictors:
    """The screening adapters of the endpoints, loaded on first use, with the per-peptide results cached."""

    def __init__(self, feature_extractor):
        self.feature_extractor = feature_extractor
        self._adapters: dict = {}
        names = (*ENDPOINTS, "glp1_activity")
        self._cache: dict[str, dict[str, dict]] = {e: {} for e in names}
        self._rejected: dict[str, set[str]] = {e: set() for e in names}  # peptides the model could not score

    def predict(self, endpoint: str, peptides: list[str]) -> dict[str, dict]:
        """Adapter results for the peptides the model could score (cached)."""
        todo = [p for p in peptides if p not in self._cache[endpoint] and p not in self._rejected[endpoint]]
        if todo:
            if endpoint not in self._adapters:
                self._adapters[endpoint] = getattr(adapters, GLP1_ADAPTER if endpoint == "glp1_activity" else ENDPOINTS[endpoint].adapter)(self.feature_extractor)
            results = self._adapters[endpoint].predict(todo)
            self._cache[endpoint].update(results)
            self._rejected[endpoint].update(set(todo) - results.keys())
        return {p: self._cache[endpoint][p] for p in peptides if p in self._cache[endpoint]}

    def assess(self, copies: dict[str, float], parent_mw: float, parent_allergen_source: bool | None = None, max_peptides: int = 300) -> EndpointReport:
        """Score the heaviest fragments for the endpoints and the most abundant for GLP-1, and aggregate every endpoint. The rest count as "not scored" in the coverage, which keeps long proteins affordable.
        For the GLP-1 yield the most abundant peptides of the length window are scored too, as the window can hold peptides that are not among the most abundant overall."""
        mass = {p: c * molecular_weight(p) for p, c in copies.items()}
        heaviest = sorted(mass, key=mass.get, reverse=True)[:max_peptides]
        abundant = sorted(copies, key=copies.get, reverse=True)[:max_peptides]
        lo, hi = GLP1_LENGTHS
        window = sorted((p for p in copies if lo <= len(p) <= hi), key=copies.get, reverse=True)[:max_peptides]
        glp1 = {**self.predict("glp1_activity", abundant), **self.predict("glp1_activity", window)}
        return EndpointReport(
            summaries={endpoint: aggregate_endpoint(endpoint, mass, self.predict(endpoint, heaviest)) for endpoint in ENDPOINTS},
            glp1_activity=aggregate_glp1_activity(copies, glp1, parent_mw),
            parent_allergen_source=parent_allergen_source,
            n_peptides_total=len(copies),
            max_peptides=max_peptides,
        )
