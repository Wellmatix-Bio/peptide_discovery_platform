# End-to-end Job API Specification

This specification covers **job creation, status checks, result reads and cancellation** for the three pipelines the API runs: **wound healing** (the default), **metabolic** (weight control) and **cosmetic** (skin beauty). Two further jobs have their own sections below: the [food-peptide pipeline](#food-peptide-pipeline) and the [immunomodulation studio](#immunomodulation-studio).
Machine-readable contract: `openapi.yaml`, OpenAPI 3.1.
Implementation: src/backend/api_e2e/api.py.
Stage and configuration validation: src/schemas/stage_configs.py
and src/schemas/e2e_config.py

All bodies use `application/json`.
No caller authentication is defined in the application routes; deployment-level
access controls are separate. The API uses Google Application Default Credentials.

## Create a job

`POST /api/v1/jobs/create`

Submits one Vertex AI Custom Job running the full pipeline. This endpoint does
not resume a previous run or submit separate stage groups.

### Request

| Field | Type | Required | Meaning |
|---|---|---|---|
| `request_id` | string | Yes | Nonempty identifier for this submission |
| `pipeline` | string | No | `wound_healing` (default), `metabolic` or `cosmetic`. Selects the stage set and the worker image; it must match the shape of `stages` (see [Metabolic pipeline](#metabolic-pipeline) and [Cosmetic pipeline](#cosmetic-pipeline)) |
| `stages` | object | Yes | Stage name mapped to its parameters |

Unknown top-level fields and unknown stage names are rejected. There is no
top-level `seed`, `run_id`, or `job_id` input. The pipeline seed comes from the brief stage's `seed`
(`s01_therapeutic_product_brief` or `s01_metabolic_therapeutic_product_brief`; default `42`).

### Choosing a pipeline

`pipeline` picks the stage set, the worker image and the brief. The brief stage inside `stages` must agree with it.

| | Wound healing | Metabolic | Cosmetic |
|---|---|---|---|
| `pipeline` | `wound_healing` (default; may be omitted) | `metabolic` | `cosmetic` |
| Brief stage (identifies the request shape) | `s01_therapeutic_product_brief` | `s01_metabolic_therapeutic_product_brief` | `s01_cosmetic_therapeutic_product_brief` |
| Brief fields | wound context, desired functions, pathogens, min/max length (6-50), dosing interval | `target_receptors` (GLP1R, GIPR, GCGR), min/max length (5-50) | primary and secondary function, target depth, application area, product pH, min/max length (6-20) |
| Stages that differ | `s04_candidate_generation`, `s05_physchem_screening`, `s06_functional_models`, `s08_safety_developability`, `s11_ranking` | `s04_metabolic_candidate_generation`, `s05_metabolic_physchem_screening`, `s06_metabolic_functional_screening`, `s08_metabolic_safety_developability`, `s11_metabolic_ranking` | `s04_cosmetic_candidate_generation`, `s05_cosmetic_physchem_screening`, `s06_cosmetic_functional_models`, `s08_cosmetic_safety_developability`, `s09_cosmetic_synthesis_cmc`, `s11_cosmetic_ranking` |
| Shared stages | `s07_structure_mechanism`, `s09_synthesis_cmc` | `s07_structure_mechanism`, `s09_synthesis_cmc` | `s07_structure_mechanism` |
| Worker image setting | `WORKER_IMAGE_URI` | `WORKER_METABOLIC_IMAGE_URI` | `WORKER_COSMETIC_IMAGE_URI` |
| Seed file setting | `SEED_CANDIDATES_FILE` | `SEED_CANDIDATES_FILE_METABOLIC` | `SEED_CANDIDATES_FILE_COSMETIC` |
| Vertex job display name | `ai-peptide-discovery-e2e-<request_id, first 12 characters>` | `ai-peptide-discovery-metabolic-<request_id, first 12 characters>` | `ai-peptide-discovery-cosmetic-<request_id, first 12 characters>` |
| Vertex job label `pipeline` | `wound-healing` | `metabolic` | `cosmetic` |
| Example | [`example_request.json`](src/backend/api_e2e/example_request.json) | below | below |

A request whose stage names belong to a different pipeline (for example a wound stage name under `"pipeline": "metabolic"`) returns 422.

### Wound-healing pipeline

`pipeline` omitted or `"wound_healing"`. Example:

```json
{
  "request_id": "request-001",
  "stages": {
    "s01_therapeutic_product_brief": {
      "seed": 42,
      "brief": {
        "wound_context": ["chronic", "infected"],
        "desired_functions": ["antimicrobial"],
        "pathogens": ["Staphylococcus_aureus"],
        "min_length": 6,
        "max_length": 30,
        "dosing_interval_hours": 48
      }
    },
    "s04_candidate_generation": {"n_peptides": 100},
    "s05_physchem_screening": {"ph": 7.4},
    "s11_ranking": {}
  }
}
```

The complete example is [`example_request.json`](src/backend/api_e2e/example_request.json).
Parameters go directly under each stage name. The API normalizes them into the
worker's internal `enabled`/`params` representation. The internal wrapped form
is also accepted, but flat parameter keys cannot be mixed with `params`.

#### Stage validation

| Stage | Default when omitted |
|---|---|
| `s01_therapeutic_product_brief` | Required; omission is rejected |
| `s04_candidate_generation` | Schema defaults |
| `s05_physchem_screening` | Schema defaults |
| `s06_functional_models` | Schema defaults |
| `s07_structure_mechanism` | Schema defaults |
| `s08_safety_developability` | Schema defaults |
| `s09_synthesis_cmc` | Schema defaults |
| `s11_ranking` | Always enabled with the built-in ranking policy |

Enabled stages use the exact model selected by `STAGE_PARAMS_MODELS`, including
nested validation and defaults. Unknown parameter keys are ignored according to
`BaseStageParams`. Disabled stages skip parameter validation. Add `"enabled": false`
inside a stage to disable it, except Stage 1 (required) and Stage 11 (forced enabled).

`BriefFields` requires wound context, desired functions, pathogens, min/max
length, and dosing interval hours. Length is 6-50 residues; dosing interval is
1-168 hours. The OpenAPI component schemas enumerate allowed vocabularies.
`antibiofilm` is not currently an accepted desired function. Extra brief fields
are ignored. Some validated brief fields are not retained by the narrower
runtime `Brief` model.

Stage 11 weights, modifiers, normalization, and input mappings live in code.
Send `"s11_ranking": {}` or omit it. The current normalizer discards supplied
Stage 11 settings and always uses an enabled stage with no parameters.

### Metabolic pipeline

`"pipeline": "metabolic"` runs the metabolism / weight-control branch on the same endpoint. `stages` must then
be the metabolic request: it is recognized by `s01_metabolic_therapeutic_product_brief`, and the wound-healing
stage names are rejected. A `pipeline` that disagrees with the shape of `stages` returns 422 and names the
value to use. The job runs on the image in `WORKER_METABOLIC_IMAGE_URI` and is labelled `pipeline: metabolic`.

| Stage | Default when omitted |
|---|---|
| `s01_metabolic_therapeutic_product_brief` | Required; omission is rejected |
| `s04_metabolic_candidate_generation` | Schema defaults |
| `s05_metabolic_physchem_screening` | Schema defaults |
| `s06_metabolic_functional_screening` | Schema defaults |
| `s07_structure_mechanism` | Schema defaults (shared with the wound pipeline; stays on) |
| `s08_metabolic_safety_developability` | Schema defaults |
| `s09_synthesis_cmc` | Schema defaults (shared with the wound pipeline; stays on) |
| `s11_metabolic_ranking` | Schema defaults |

The brief (`MetabolicBrief`) requires `min_length` and `max_length` (5-50) and `target_receptors` (GLP1R, GIPR
or GCGR, exact spelling; duplicates are dropped). Stage 8 takes `hemolysis_screening` (default `true`);
`false` skips hemolysis and Stage 11 drops it from the safety score. Stage 6 predicts each candidate's anti-inflammatory probability and rejects those below `anti_inflammatory_probability_min` (default `0.5`); Stage 11 also scores it. Stage 4 can override the length range and receptors,
and takes `n_peptides`, `route_a_ga_params`, `lam` and `tol`. The OpenAPI schemas list every stage's parameters.

```json
{
  "request_id": "request-002",
  "pipeline": "metabolic",
  "stages": {
    "s01_metabolic_therapeutic_product_brief": {
      "brief": {
        "target_receptors": ["GLP1R", "GIPR"],
        "min_length": 6,
        "max_length": 40
      }
    },
    "s04_metabolic_candidate_generation": {"n_peptides": 100},
    "s08_metabolic_safety_developability": {"hemolysis_screening": true, "hemolysis_probability_reject_max": 0.5}
  }
}
```

### Cosmetic pipeline

`"pipeline": "cosmetic"` runs the skin-beauty branch on the same endpoint. `stages` must then be the cosmetic request: it is recognized by `s01_cosmetic_therapeutic_product_brief`, and the wound-healing and metabolic stage names are rejected. A `pipeline` that disagrees with the shape of `stages` returns 422. The job runs on the image in `WORKER_COSMETIC_IMAGE_URI`, takes its seed peptides from `SEED_CANDIDATES_FILE_COSMETIC`, and is labelled `pipeline: cosmetic`.

The seed peptides are a server setting. A request cannot supply or change them.

| Stage | Default when omitted |
|---|---|
| `s01_cosmetic_therapeutic_product_brief` | Required; an empty `brief` is valid and takes every default |
| `s04_cosmetic_candidate_generation` | Schema defaults |
| `s05_cosmetic_physchem_screening` | Schema defaults |
| `s06_cosmetic_functional_models` | Schema defaults |
| `s07_structure_mechanism` | Schema defaults (shared with the other pipelines; stays on) |
| `s08_cosmetic_safety_developability` | Schema defaults |
| `s09_cosmetic_synthesis_cmc` | Schema defaults |
| `s11_cosmetic_ranking` | Schema defaults |

The brief (`CosmeticBrief`):

| Field | Type | Default | Constraint |
|---|---|---|---|
| `functions.primary` | `collagen_ecm`, `antioxidant` or `pigmentation` | `collagen_ecm` | |
| `functions.secondary` | up to 2 of the same values | `[]` | no repeats; must not include the primary |
| `target_depth` | `outer_layer`, `epidermis` or `dermis` | set from the primary function: `collagen_ecm` dermis, `antioxidant` and `pigmentation` epidermis | |
| `application.area` | `face`, `eye_area` or `body` | `face` | `eye_area` makes the safety level strict |
| `application.sensitive_skin` | boolean | `false` | `true` makes the safety level strict |
| `product.ph` | number | `5.5` | 4.0 to 7.5 |
| `peptide.min_length` | integer | `6` | 6 to 20; the floor is 6 residues |
| `peptide.max_length` | integer | `12` | 6 to 20; at least `min_length` |

Stage 4 `min_length` has the same floor of 6. Stage 8 takes `reject_skin_sensitizers` (default `true`): when `true`, a predicted sensitizer is rejected; when `false`, it is kept and flagged. Stage 11 penalises flagged sensitizers. The penetration filter is currently commented out, so `target_depth` does not remove any candidate; the rule result is recorded only.

```json
{
  "request_id": "request-003",
  "pipeline": "cosmetic",
  "stages": {
    "s01_cosmetic_therapeutic_product_brief": {
      "brief": {
        "functions": {"primary": "collagen_ecm", "secondary": ["antioxidant"]},
        "application": {"area": "eye_area"},
        "product": {"ph": 5.5},
        "peptide": {"min_length": 6, "max_length": 12}
      }
    },
    "s08_cosmetic_safety_developability": {"reject_skin_sensitizers": true}
  }
}
```

### Submission behaviour (all pipelines)

The worker starts when the request-path config appears, waiting at most 120 seconds
for a missing file. The API returns only after both writes complete. A config
publication failure returns 502 and triggers a best-effort attempt to stop the job.

Request IDs are not deduplicated. Use a unique `request_id` for each submission,
since reusing one shares the request-path config with earlier jobs.

### Response: 202 Accepted

```json
{
  "request_id": "request-001",
  "job_id": "projects/123/locations/us-central1/customJobs/456",
  "result_path": "gs://bucket/artifacts/runs/456"
}
```

| Field | Meaning |
|---|---|
| `request_id` | Echoed request identifier |
| `job_id` | Full Vertex resource name; pass unchanged to the status endpoint |
| `result_path` | Artifact directory for this job (the worker config is stored there as `config.json`) |

A 202 means submission and config publication succeeded, not that the pipeline
finished. The response has no separate `run_id` field.

A repeated `request_id` (a retry, or two calls at once) returns the first job instead of starting another; the existing job is looked up before the request is validated. Vertex is asked to create the job once per `request_id`: of two simultaneous first calls, one sends the create and the other waits up to 60 seconds for the job and returns it. If the create gets no answer, the call looks the job up (finished jobs included) for up to 60 seconds and, if it never appears, answers `409` without sending a second create, however long it has been; send the same `request_id` again to look again. Only a create Vertex refused (`502`) lets the same `request_id` be sent as a new create. A `request_id` reused for a different request, or matching more than one Vertex job, also answers `409` and needs a person to review it. The same applies to `POST /api/v1/jobs/immunomodulation/create`.

## Check job status

`GET /api/v1/jobs/{job_id}/status`

The required `job_id` is the full resource name, not only its numeric suffix:

```text
GET /api/v1/jobs/projects/123/locations/us-central1/customJobs/456/status
```

It must match `projects/<project>/locations/<region>/customJobs/<numeric_id>`.
The server uses a catch-all path parameter. Clients and proxies must preserve the
slash-separated resource path; some generated clients require custom path handling.

### Response: 200 OK

```json
{
  "job_id": "projects/123/locations/us-central1/customJobs/456",
  "status": "running",
  "stage": "s06_functional_models",
  "vertex_state": "JOB_STATE_RUNNING",
  "run_state": "running",
  "error": null
}
```

| Field | Meaning |
|---|---|
| `job_id` | Full Vertex job resource name |
| `status` | The worker's own last word, from its `results.json` (`"pending"` if not yet written): `running`, `success`, or `failed`. **It can be stale** — see `run_state` |
| `stage` | From `results.json`: the stage the worker was on at its last progress write, or `"pending"` if not yet written or null; `"finished"` once the worker reported `success` (its last write has no stage). Typed `string \| null` in the schema, but the handler always substitutes a value, so clients should not see null |
| `vertex_state` | Real Vertex `CustomJob.state` enum name, queried live (e.g. `JOB_STATE_RUNNING`, `JOB_STATE_SUCCEEDED`, `JOB_STATE_FAILED`) |
| `run_state` | `status` and `vertex_state` reconciled: `submitted`, `running`, `succeeded`, `failed`, `cancelled` or `abandoned`. **This is the field to show a user** |
| `error` | Vertex error message, or null |

### Why there are three fields and which to read

`status` is the worker's **self-report** and `vertex_state` is the **observed** job state. They
disagree whenever a worker dies without a final write: a container that is OOM-killed, pre-empted
or cancelled leaves `status` reading `"running"` — or `"pending"`, if it died before writing
anything — while `vertex_state` has already gone terminal. Both fields are individually honest and
neither answers "is this run over".

**`run_state` answers it.** The precedence:

1. A worker that wrote `success` or `failed` wins: a first-hand report about the run is more
   specific than the job's exit code.
2. Then Vertex's terminal states, because they are observed rather than self-reported.
   `cancelled` is kept distinct from `failed` — somebody chose to stop it.
3. A job Vertex finished with no successful result is **`abandoned`**: the container exited
   cleanly and produced nothing. Neither `pending` nor `succeeded` is true of it.
4. Otherwise the worker's `running`, or `submitted` when it has said nothing yet.

`status` and `stage` are unchanged and still mean exactly what they did, so a client reading them
keeps working. They are the worker's words; `run_state` is the answer.

## Read job results

`GET /api/v1/jobs/{job_id}/results`

Uses the same full-resource-name `job_id` as the status endpoint. Reads
`results.json` from the run directory; if the worker reported `success`, it also
reads `candidates_final.json`. Worker output files, not live Vertex state, are
the source of truth. A job that is still running or failed returns `status` and
`n_final` only, with an empty `candidates` list.

### Response: 200 OK

```json
{
  "job_id": "projects/123/locations/us-central1/customJobs/456",
  "run_id": "456",
  "status": "success",
  "n_final": 12,
  "ranked_candidates": 10,
  "insufficient_evidence_candidates": 2,
  "component_stats": {
    "wound_closure": {"count": 10, "mean": 0.62, "median": 0.60, "min": 0.31, "max": 0.94}
  },
  "candidates": [
    ...
  ]
}
```

| Field | Meaning |
|---|---|
| `run_id` | Numeric Vertex job ID |
| `n_final` | Final candidate count reported by the worker |
| `ranked_candidates` | Candidates whose ranking status is `ranked` |
| `insufficient_evidence_candidates` | Candidates in the final file that are not `ranked` |
| `component_stats` | Mean/median/min/max per ranking module, over ranked candidates' module `score` (after flag deductions); candidates without a score for a module are excluded |
| `candidates` | Typed summaries, see below |

Each entry of `candidates` is a flat
`CandidateResponse` projected from the candidate record (the full prediction
tree is not included; read `candidates_final.json` for it). Scalar fields are
`null` when the producing stage did not run or abstained.

**The shape depends on the pipeline.** The response carries `pipeline` (`wound_healing`, `metabolic` or `cosmetic`), taken from the job's stored config, and `candidates` has the matching shape. The table below is the wound-healing one. Metabolic candidates are described under [Metabolic candidate fields](#metabolic-candidate-fields) and cosmetic candidates under [Cosmetic candidate fields](#cosmetic-candidate-fields).

| Field | Source |
|---|---|
| `id` | Candidate `id`; `"?"` if the record has none |
| `sequence` | Top-level candidate `sequence` (not under `predictions`) |
| `final_score_rank` | `predictions.ranking.final_score_rank`, 1-based position by weighted `final_score`; `null` if not ranked |
| `pareto_rank` | `predictions.ranking.pareto_rank`, the Pareto front over the ranking modules' scores (after flag deductions): `1` is non-dominated, and candidates on the same front share a rank, so it is not a position. It does not affect the order of `final_score_rank`; `null` if not ranked |
| `final_score` | `predictions.ranking.final_score`; `null` if not ranked |
| `evidence_coverage` | `predictions.ranking.evidence_coverage` |
| `missing_modules` | `predictions.ranking.missing_modules` |
| `amp_probability` | `amp_probability` |
| `hemolytic_activity_phc50` | `hemolysis.phc50` |
| `molecular_weight` | `molecular_weight` (Daltons) |
| `net_charge` | `net_charge` |
| `instability_index` | `instability_index` |
| `deamidation_risk`, `oxidation_risk` | `<name>.risk_category`: `low`, `medium`, `high` |
| `solubility` | `solubility.score` |
| `aggregation_tendency` | `aggregation_tendency.score` |
| `anti_inflammatory_probability` | `anti_inflammatory_probability` |
| `angiogenic_activity` | `angiogenic_activity.angiogenic` |
| `proliferation_probability`, `migration_probability` | `proliferation_migration.proliferation` / `.migration`; default `0` (not null) when absent |
| `cytotoxicity_probability` | `cytotoxicity.score` |
| `cleavage_stability` | `cleavage_stability.score` |
| `log_mic_um` | `mic.log_mic_um`, keyed by `Escherichia coli`, `Staphylococcus aureus`, `Pseudomonas aeruginosa`; `{}` when absent |
| `pmbic` | `mbic.pmbic`, keyed by 13 pathogens (see `openapi.yaml`); `{}` when absent |
| `activated_pathways` | `mechanism.activated_pathways`: pathways whose v2 P(activator) is >= `pathway_engagement_min_probability` |
| `inhibited_pathways` | `mechanism.inhibited_pathways`: pathways whose v2 P(activator) is <= 1 - `pathway_engagement_min_probability` |

Pathogen keys here use spaces (`Staphylococcus aureus`), unlike the request's
brief vocabulary, which uses underscores (`Staphylococcus_aureus`). A key
outside the listed pathogens fails response validation.

### Metabolic candidate fields

For a `metabolic` job each entry of `candidates` is a `MetabolicCandidateResponse`. The top-level fields (`job_id`, `run_id`, `status`, `n_final`, `ranked_candidates`, `insufficient_evidence_candidates`, `component_stats`) are the same as above. Per-receptor fields are objects keyed by `GLP1R`, `GIPR` and `GCGR`; a value is `null` when it was not predicted.

| Field | Source |
|---|---|
| `id`, `sequence` | as for wound healing |
| `final_score_rank`, `pareto_rank`, `final_score`, `evidence_coverage`, `missing_modules` | `predictions.ranking.*`, as for wound healing |
| `pec50` | predicted potency per receptor, -log10(EC50 in M) |
| `ec50_nm` | the same potency as EC50 in nM, floored at the Stage 6 `ec50_floor_nm` |
| `binding_pkd` | predicted binding per receptor, pKd = 9 - log10(Kd in nM) |
| `agonism_probability` | agonism classifier, P(EC50 below 1 nM) per receptor; `null` when the classifier is not installed |
| `pec50_pkd_gap` | disagreement between the pEC50 and pKd models (geometric means over the target receptors); Route A candidates only, `null` for others |
| `metabolic_activity_score` | Stage 6 combined potency score in [0, 1] |
| `anti_inflammatory_probability` | `anti_inflammatory_probability` |
| `half_life_minutes` | `plasma_half_life.minutes` |
| `hemolytic_activity_phc50`, `p_hemolytic` | `hemolysis.phc50` and `hemolysis.p_hemolytic`; `null` when hemolysis screening is off |
| `cleavage_stability`, `solubility`, `aggregation_tendency`, `cytotoxicity_probability` | `<name>.score` |
| `molecular_weight`, `net_charge`, `instability_index`, `deamidation_risk`, `oxidation_risk` | as for wound healing |
| `activated_pathways`, `inhibited_pathways`, `undetermined_pathways` | `mechanism.*`, as for wound healing |

The wound-only fields (`amp_probability`, `log_mic_um`, `pmbic`, `angiogenic_activity`, `proliferation_probability`, `migration_probability`) are not in the metabolic shape.

### Cosmetic candidate fields

For a `cosmetic` job each entry of `candidates` is a `CosmeticCandidateResponse`. The top-level fields are the same as above, with these definitions for the counts:

- `ranked_candidates`: candidates with a `final_score`. Stage 11 scores every survivor, so this normally equals `n_final`.
- `insufficient_evidence_candidates`: candidates with at least one ranking component not screened.
- `component_stats`: mean, median, min and max of each ranking component's `score`, over the candidates that screened it, keyed by component name.

Each candidate has a `not_screened` list (the names of components not screened) and `component_scores`, one object per component with `score` and `screened`. A component that was not screened has a neutral score (0.5 by default), so it is not rewarded or penalised.

| Field | Source |
|---|---|
| `id`, `sequence` | as for wound healing |
| `final_score`, `final_score_rank`, `pareto_rank`, `evidence_coverage` | `predictions.ranking.final_score`, `.final_score_rank`, `.pareto_rank`, `.coverage` |
| `not_screened`, `component_scores` | `predictions.ranking.not_screened`, `.components` (each `score` and `screened`) |
| `primary_function` | `predictions.functional_verdict.primary_function` |
| `functional_scores` | `predictions.functional_scores`: per function, `score` and `pass`; the primary is always present, secondaries are recorded only |
| `antimicrobial_probability` | `predictions.antimicrobial.probability` |
| `molecular_weight`, `net_charge`, `hydrophobic_moment` | the Stage 5 properties of the same names; `molecular_weight` in Daltons, including modification shifts |
| `physchem_flags`, `physchem_flag_count` | `predictions.physchem_flags` (the flag names), `predictions.physchem_flag_count` |
| `aggregation_tendency`, `solubility` | `predictions.aggregation_tendency.score`, `predictions.solubility.score`; `null` when the model did not run (aggregation is skipped under 5 residues) |
| `irritation_tier`, `irritation_score` | `predictions.irritation.tier`, `.score`; `null` when irritation was not screened |
| `skin_sensitizer` | `predictions.skin_sensitization.sensitizer` (threshold 0.55, fixed) |
| `skin_sensitization_probability` | `predictions.skin_sensitization.p_sensitizer` |
| `hemolysis_probability` | `predictions.hemolysis.p_hemolytic` |
| `cytotoxicity` | `predictions.cytotoxicity.by_cell_type`: per cell type, `p_cytotoxic`, `requested` and `exact` |
| `half_life_log10_seconds` | `predictions.half_life.log10_seconds`; `null` outside the model's 5-50 residue range |
| `allergenicity_probability` | `predictions.allergenicity.p_allergen`; `null` under 50 residues |
| `cleavage_stability` | `predictions.cleavage_stability.score` |
| `safety_flags` | `predictions.safety_flags` |
| `synthesis_feasibility_probability`, `synthesis_flags` | `predictions.synthesis_feasibility.probability`, `.flags` |

<!-- REMINDER, do not delete: `penetration_passed` (`predictions.penetration.passed`) is left out of the cosmetic
     response for now, because the penetration filter is commented out in Stage 8 (no penetration model yet). Restore
     this row, and the Stage 8 reject, when a penetration model exists. See docs/TODO.md and docs/LIMITATIONS.md. -->

Fields for a stage that did not run, or that abstained, are `null`, as in the other pipelines. Half-life and allergenicity are `null` for sequences outside their model ranges, which is most cosmetic candidates.

## Cancel a job

`POST /api/v1/jobs/{job_id}/cancel`

Uses the same full-resource-name `job_id` as the status endpoint. Requests
cancellation of the Vertex Custom Job.

### Response: 200 OK

```json
{"job_id": "projects/123/locations/us-central1/customJobs/456", "status": "cancelling"}
```

| `status` | Meaning |
|---|---|
| `cancelling` | Cancellation was requested; the job may take time to stop |
| `cancelled` | The job was already cancelling or cancelled |
| `failed` | The job had already failed or expired |

Errors: `404` job not found, `422` invalid job resource name, `502` Google API
failure, `503` missing credentials or server settings.

### Errors

| HTTP status | Meaning |
|---|---|
| `404` | `results.json` missing, or the job succeeded but `candidates_final.json` is missing |
| `422` | Invalid job resource name |
| `503` | Missing server settings |

## Food-peptide pipeline

A separate job that takes food proteins, either as an uploaded FASTA or chosen from the food protein library, and returns ranked peptides for biology review. It uses the same status and cancel envelopes. Without `DEV_MODE` it runs as a Vertex AI Custom Job on `WORKER_FOOD_IMAGE_URI`; with `DEV_MODE` it runs as a local process on local weights.

| Method and path | Purpose |
|---|---|
| `GET /api/v1/food/digestion/settings` | The digestion rules (Expasy PeptideCutter, with pattern, pH range and what the protease benchmark says about each), the default pathways, the `proteases` a run can be limited to (name to single-enzyme pathway id) and the request limits |
| `POST /api/v1/food/digestion/run` | Run the digestion engine now on uploaded proteins (`fasta`), library proteins (`library_proteins`) or the proteins a food run used (`job_id`: the proteins saved with the run; `404` when the run or its proteins are not there), exactly one of the three; with `job_id`, `protein_ids` digests only those proteins of the run (`422` for an id the run does not have); returns the theoretical fragments with positions, pathways and masses, and a cleavage map. Same engine and settings as stage s03, so these are the fragments a run starts from. Synchronous, at most 50 proteins and 30,000 residues; a request can pick pathways (`pathways`) or proteases (`proteases`, any of `pepsin`, `trypsin`, `chymotrypsin`; not both) and the length and missed-cleavage limits but cannot supply rules. Chosen proteases run each alone, with the rule, stage and pH of its default pathway, and, when two or more are chosen, also together in digestion order (gastric stage, then intestinal stage); together uses the default pathway of the same stages when there is one (`trypsin_chymotrypsin`, `gastric_to_intestinal`), otherwise the protease names joined (`pepsin_trypsin`) |
| `POST /api/v1/food/hydrolysate/inverse-design` | Find process conditions for which the hydrolysis simulation predicts a target degree of hydrolysis (the "Target-driven search" of the hydrolysate dashboard). Body: `sequence` (one chain of the 20 standard amino acids, 2 to 1000 residues; spaces are removed, case is ignored), `pathway` (as in a hydrolysis condition), `target_dh_pct` (above 0, below 100), optional `max_edits` (0 to 5, default 0: single-residue swaps, tried only when the conditions alone cannot reach the target) and `seed` (1 or more, default 1: the search is deterministic for a seed). Any other field is a `422`: the engine's objective is the degree of hydrolysis, with the cheapest design kept inside its window, so a molecular-weight cutoff, a mass fraction or a cost limit is not accepted. Before the search it checks the verdict: it finds the ceiling (the most this protein and pathway reach within the condition bounds without swaps), and a target above it with `max_edits` 0 is answered at once as `target_above_reachable`, with the ceiling as the prediction and the conditions that reach it. Otherwise it runs the hybrid inverse engine (CMA-ES on the conditions, then greedy swaps) around the forward simulation, in the request; a protein of 1000 residues takes a fraction of a second without swaps and about 9 s per swap tried. `200`: `status` (`hit`: within 1 percentage point of the target; `target_above_reachable`; `not_converged`), `success`, `pathway`, `target_dh_pct`, `predicted_dh_pct` (the simulation's prediction, not a measurement), `ceiling_dh_pct` (the highest DH reached without swaps), `error_pp`, `verified_dh_pct` and `verification_diff_pp` (the design run forward again from the response's own values through the public simulation, and its difference from the prediction), `seed`, `objective`, `forward_model_version` (a short hash of the fitted constants and the Expasy site rules), `stages[]` (`enzymes`, `ph`, `temperature_c`, `time_min`, `enzyme_ratio_pct`: the ratio is chosen per stage), `edits[]` (`position` 1-based, `from_residue`, `to_residue`), `edited_sequence` (null without edits), `bounds[]` (the search box per stage: working placeholders, not laboratory limits), `forward_model_calls`, `seconds` and `notes[]`. |
| `GET /api/v1/food/library/summary` | What the library holds: release, proteins per food source and family, allergen-source flags |
| `GET /api/v1/food/library/proteins` | Browse the library: filters `food_source`, `family`, `q` (accession, name or family), `limit` (1 to 500), `offset`. No sequences are returned |
| `POST /api/v1/jobs/food/create` | Submit a FASTA (upload mode) or library proteins (library mode) |
| `GET /api/v1/jobs/food/{job_id}/status` | Same envelope as `/status`; `stage` names the stage that is running (`food_digestion`, `food_screening`, ... for purified peptides; `hydrolysate_recipes`, `hydrolysate_cheap_filters`, `hydrolysate_simulation`, `hydrolysate_endpoints`, `hydrolysate_ranking` for hydrolysates), `stage_label` says it in plain words, `step` and `steps` say which stage of how many, and `progress` is the share of the stages that have finished (0 to 1). A local run reports them too. The fields are null when the worker has not written them. |
| `POST /api/v1/jobs/food/{job_id}/cancel` | Stop the job: `cancelling`, `cancelled` or `failed` (already over) |
| `GET /api/v1/jobs/food/{job_id}/results` | Ranked peptides with provenance, scores, model results, applicability, cut sites, rationale and limitations; the shortlist, GLP-1 gate, protein QC, cluster sources and the provenance check. Empty until the job succeeds |
| `GET /api/v1/jobs/food/{job_id}/hydrolysates` | The final hydrolysates of a finished hydrolysate run, best first: protein, condition, cheap-filter scores, endpoint aggregation and ranking (objectives and Pareto front). Empty until the run succeeds; `409` for a purified-peptide run (and `/results` answers `409` for a hydrolysate run). |
| `GET /api/v1/jobs/food/{job_id}/hydrolysates/{hydrolysate_id}/composition?limit=50` | One final hydrolysate's simulated composition: the DH after each stage, the mean cleavage probability and the `limit` (1 to 1000) fragments with the most mass. `hydrolysate_id` is `<protein id>@<condition id>`; `404` when the run has no such hydrolysate. |
| `GET /api/v1/jobs/food/{job_id}/hydrolysate-dossiers.pdf` | One PDF of the best 25 hydrolysates of a finished hydrolysate run, best first, one landscape page each (the "Export" of the dashboard's Composition & ranking page). A page holds the protein (id, accession, name, length, food source, parent allergen source), the hydrolysis condition (each stage's enzymes, pH, temperature and time, enzyme ratio, protein concentration), the degree of hydrolysis after each stage, the predicted endpoints (aggregation, cytotoxicity, solubility, IgE binding, bitterness) with the share of the mass the models could not score, the GLP-1 summary (positive molecules, µmol per g of protein, the share of the yield inside the model's range) and the 10 fragments with the most mass. Every page says it is a prediction and nothing was measured. No cover page. `404` for an unknown or unfinished run, or a run without hydrolysates; `409` for a purified-peptide run. |
| `GET /api/v1/jobs/food/{job_id}/dossiers/{peptide_id}` | Review dossier of one ranked peptide as JSON, as a readable page with `?format=html`, or as a PDF download with `?format=pdf` (the overview page, the shared page and one page for the peptide) |
| `GET /api/v1/jobs/food/{job_id}/shortlist-dossiers.pdf` | One PDF download: an overview page of the shortlisted peptides, a page with what is shared by all peptides, then one A4 landscape page per shortlisted peptide, in shortlist order |
| `GET /api/v1/jobs/food/{job_id}/review` | The biological approval gate of a finished run: its status, the current decision on each reviewed peptide, and the full history of decisions |
| `PUT /api/v1/jobs/food/{job_id}/review/{peptide_id}` | Save the biology lead's decision (`approve`, `hold` or `reject`), the reason and the reviewer for one ranked peptide. It never changes the rank |
| `GET /api/v1/jobs/food/{job_id}/experiment-sheet` | CSV for the biology review: the shortlist in order. The assay-design cells, decision, reviewer and comments are empty |
| `POST /api/v1/jobs/food/{job_id}/production-assessment` | Module D for one ranked peptide of a finished run, made from one protein by one digestion pathway (body: `candidate_id`, `protein_id`, `pathway`, `max_missed_cleavages`, `lot_id`; optional `experiment_id`, `available_mass_mg`, `protein_price_per_g`, `enzyme_price_per_g`, `enzyme_to_substrate_ratio`, `processing_cost`, `purification_cost`, `drying_cost`). Returns the theoretical yield (always THEORETICAL), the actual yield after the lot's measured release efficiency, purification recovery and purity (averages of its real measurements, leaving out any made for a product form; `experiment_id` keeps those taken under that experiment's conditions, and several sets of conditions without it give null figures and a note), and the cost. A figure is null when an input it needs is missing. 404 unknown run or peptide; 422 designed peptide, unknown protein, pathway or experiment, or a non-positive number |
| `POST /api/v1/jobs/food/{job_id}/hydrolysate-production-assessment` | Module D for one lot of a final hydrolysate (`candidate_id` is `<protein id>@<condition id>`), on dry solids. Body: `candidate_id`, `lot_id`, `potency_spec` (`marker_peptide` or `glp1_activity`), `marker_peptide` (required with the first, refused with the second; it must be observed in the lot's peptide lists; its content is the one measured before digestion), optional `experiment_id`, `test_data` (default false: the real measurements; true: only the TEST DATA ones, which every figure then shows; the two are never mixed), `fractionation_applied` (default false: the step is not applied and counts as 1; true: its recovery and retentate mass must be measured, and the yield chain stays UNKNOWN until they are, since a missing value is never read as a skipped step), `available_mass_mg` (dry substrate protein), `protein_price_per_g`, `enzyme_prices_per_g` (by enzyme of the pathway: pepsin, trypsin, chymotrypsin), `added_salt_estimate` and `residual_enzyme_estimate` (ASSUMED, fractions of dry solids, used until measured), `serving_mass_g`, `dissolving_volume_ml`. Returns the measured DH beside the simulated one (`PREDICTED`), with the error (measured minus predicted, percentage points), the relative error (|measured - predicted| / measured) and `prediction_flag` "prediction differs from measurement" above the gap threshold (0.25, default, review), which concerns the prediction method only; the yield chain (`process_recovery` of solubilization x fractionation x drying, g ingredient per g protein) and the dry-basis mass balance (`process_mass` in g: input, ingredient, pellet, retentate, drying loss; closure = (ingredient + pellet + retentate + drying loss) / input, `null` while any stream is missing, never 100); the composition (`composition` protein, moisture, ash measured; salt measured or ASSUMED; residual enzyme is a `contaminant_level` of analyte `residual_enzyme` in ppm, or ASSUMED); the potency (`marker_content` mg/g of the chosen marker, or 1000 / effective concentration for GLP-1 activity) and the effective concentration Module E derives (EC50 by a 4-parameter logistic fit from 5 or more concentrations, accepted only when it lies inside the tested range and a concentration reaches 1.5 x the vehicle mean, else the minimum effective concentration from replicate readings, with the method, the source measurement ids and the fit quality; without a value `why_not` gives the specific reason: no GLP-1 measurements (and where they are), concentrations or replicates missing, viability, controls, no significant concentration); the serving (resulting mg/mL next to the effective concentration, indicative only); the cost, labelled materials only (protein + enzyme: mass, with how it was derived from the condition's enzyme-to-substrate ratio, and cost per enzyme, total, per g of dry ingredient, per effective dose = per g x serving mass, `null` while the lot has no effective concentration); the variability across batches (mean, SD and CV of yield, DH and potency over lots: fewer than 2 batches `not_reproducible_repeat_batches_needed`, 2 `preliminary`, 3 or more `reproducible` at CV 0.25 or less); and the OBSERVED peptide lists of each lot as made with the cosine similarity of each pair (minimum and mean). A figure is `null` when a measurement it needs is missing; test data and failed QC are left out. `404` for a hydrolysate that is not a final one of the run; `422` for an experiment without measurements of the lot or a price for an enzyme the pathway does not use. A figure worked out from others takes the weakest label of its inputs (MEASURED, ASSUMED, PREDICTED, UNKNOWN): with no fractionation applied, fraction kept, dry ingredient and the overall yield are ASSUMED. |
| `POST /api/v1/jobs/food/{job_id}/candidates/{peptide_id}/peptide-lists` | Record the peptides one LC-MS/MS run observed in a lot of a final hydrolysate (Module E): `candidate_id`, `lot_id`, `method`, `entries[]` (`sequence`, `raw_intensity`, `relative_abundance_percent`, `charge`, optional `mz`; the abundances add up to 100 within 1 point), `digestion_state` (`none` default, `before` or `after` the simulated digestion), optional `qc_status`, `is_test_data` and `notes`. Stored with the hydrolysate's experiments in `assay_data.json` as `{id: {experiments, peptide_lists}}`, labelled OBSERVED, with a `version_hash`. `404` for a hydrolysate that is not a final one of a hydrolysate run; `422` for another hydrolysate's body, a reused id, a non-standard residue, a peptide listed twice per charge or abundances that do not add up to 100. |
| `GET /api/v1/jobs/food/{job_id}/peptide-lists` | The saved peptide lists, optionally of one `candidate_id` and one `lot_id`. |
| Measurement types for hydrolysate lots | The assay-data route of a hydrolysate run takes `material_type` `hydrolysate` (set for you when a type exists only for hydrolysates): the shared `fingerprint_similarity`, `contaminant_level` (needs `analyte`), `solubility`, `stability`, `dissolution_time`, `bitterness`, `content_uniformity`, `microbial_count`, `glp1_secretion`, `cell_viability`, and `degree_of_hydrolysis` (percent), `process_recovery` (fraction; `process_step` solubilization, fractionation or drying), `process_mass` (g, `basis` required; `process_step` input, ingredient, or the mass discarded: solubilization = pellet, fractionation = retentate, drying = drying loss), `composition` (mass_fraction; `analyte` protein, moisture, ash or salt; `basis` dry or as_is), `marker_content` (mg/g; `analyte` is the marker peptide's sequence, a consistency marker and not the active constituent; `basis` required), `hygroscopicity` (percent_gain), `water_activity` (unitless), `turbidity` (NTU) and `powder_flow` (degrees, 0 to 90). The purified-peptide types (`release_efficiency`, `purification_recovery`, `purity`, `observed_mass`, `digestion_survival`) are refused for a hydrolysate run with a clear `422`, and the hydrolysate types for a purified run. A measurement may leave out `operator`, `performed_at` and `protocol_ref`: it takes the experiment's. `conditions.relative_humidity_pct` (0 to 100) and `assay.dpp4_inhibitor` are new; control `role` also takes `enzyme_blank` and `undigested_protein`; experiment `kind` also takes `hydrolysis_run` and `proximate`. Marker retention after digestion is derived from `marker_content` with `conditions.digestion_state` `before` and `after`. On upload, for each lot and test-data flag, the dry-basis ingredient plus pellet, retentate and drying loss may not exceed the input by more than 5 %, else `422` names the lot. Rows of different conditions, basis, analyte or process step are never merged. |
| `POST /api/v1/jobs/food/{job_id}/formulation-assessment` | Module F for one ranked peptide of a finished run: the formulation matrix of one lot; nothing is stored. Body: `candidate_id` and `lot_id` (required); `tests_needed` (optional text by item for the rows that have no measurement type: `dose_per_serving`, `process`, `reconstitution`, `precipitation`, `swallowability`, `odor`, `shelf_life`; they stay UNKNOWN). Returns `candidate_id`, `sequence`, `lot_id`, `forms` (`tablet_capsule`, `powder_sachet`, `ready_to_drink`), `rows[]` and `notes[]`. A row is one attribute in one form for one group of the lot's measurements (one type, unit, set of conditions and product form), or one UNKNOWN row where there are none: `attribute`, `item`, `measurement_type`, `form`, `value` (mean), `sd` (sample), `unit`, `n` (replicates), `n_pending`, `spread` (SD / mean), `predicted_value` (always null in this phase), `source` (`MEASURED` or `UNKNOWN`), `confidence`, `n_lots`, `conditions`, `product_form`, `is_test_data`, `source_ids`, `test_needed` and `status`. A measurement with no `product_form` counts for every form its item has; one with a `product_form` counts for that form only. Failed QC is left out; pending QC is counted and shown. A spread over 25% flags the row (`status` `flagged`, `confidence` `LOW`, `test_needed` `repeat the measurement`). `confidence`: `HIGH` when two or more lots of the candidate agree (the spread of their means is within 25%), `LOW` for one measurement with nothing to compare, otherwise `MEDIUM`; `NONE` with no data. `status`: `not_started`, `pending_qc` (every record pending), `measured` or `flagged`. Test data is included and marked. Nothing is computed across attributes or forms and there is no score. 404 unknown run or peptide; 422 unknown `tests_needed` key or an empty id |
| `POST /api/v1/jobs/food/{job_id}/hydrolysate-formulation-assessment` | Module F for one lot of a final hydrolysate (`candidate_id` `<protein id>@<condition id>` and `lot_id` as in Module D); nothing is stored. Body: `candidate_id`, `lot_id`, `potency_spec` and `marker_peptide` (as in Module D), `test_data` (default false: real measurements only; true: only the TEST DATA ones, badged; never mixed), optional `serving_mass_g`, `dissolving_volume_ml`, `fill_mass_mg` (ASSUMED capsule fill or tablet mass), `max_units_per_serving` (ASSUMED practical limit), `added_salt_estimate`, `residual_enzyme_estimate` and `tests_needed` (text for the items without a measurement type: process, reconstitution, precipitation, swallowability, odor, shelf_life). Returns the matrix `rows[]` (`attribute`, `item`, `form`, `value`, `sd`, `unit`, `n`, `n_lots`, `confidence`, `source` MEASURED, ASSUMED, PREDICTED or UNKNOWN (the weakest label of the inputs, also for a value worked out from others, which has `derived` true), `predicted_value`, `basis` (dry or as_is), `reason` (why a value is UNKNOWN), `note`, `owner` (free text, empty until assigned), `status`, `variant`, `emphasis`, `flag`, `test_needed`) and `notes`. Every attribute has a row for every product form, an unmeasured one UNKNOWN with confidence NONE, status `not_started` and `test_needed`: the measurement still to run with its unit and conditions. The dose is the main constraint: serving mass, effective concentration, marker per serving (marker content x serving mass), resulting mg/mL and the dose margin (resulting over effective, indicative only: a cell-assay concentration does not translate directly to the gut), each UNKNOWN with its `reason` when an input is missing; units per serving and resulting mg/mL are ASSUMED because they rest on the user's serving mass; the potency of Module D, and for tablet/capsule `units_per_serving` = serving mass / fill mass, flagged `impractical` above the assumed maximum (a note then points to powder/sachet and ready-to-drink; `resulting_mg_per_ml` is the drink's). Composition (`protein`, `moisture`, `ash`, `salt` rows of `composition`, and `residual_enzyme` from `contaminant_level`; ASSUMED estimates fill unmeasured salt and enzyme) replaces purity; `stability` is read for the product; digestion survival is `marker_survival` (`marker_content` after over before digestion, derived by Module E) and the cosine shift of the peptide lists before vs after simulated digestion; the effective concentration is Module E's derived value; content uniformity, `contaminant_level`, hygroscopicity, water activity, turbidity (at the drink's pH) and `powder_flow` are rows; bitterness is `emphasis` high and UNKNOWN unless measured, with the degree of hydrolysis as a `context` line under it (not a row). Confidence follows Module D: HIGH 3 or more lots within the spread limit (CV 0.25, the value of Module D's setting), MEDIUM 2 lots, LOW 1 lot or scattering replicates. The ready-to-drink note is always returned. `404` for a hydrolysate that is not a final one of the run. |
| `GET /api/v1/jobs/food/{job_id}/proteins` | The proteins a food run used, as saved when it was accepted: `proteins[]`, each the stored `Protein` record without its sequence. `protein_id` (`PRT-0001`, numbered in input order), `length`, `sequence_checksum`, `ingested_at`, `accession`, `name`, `kind`, `food_source`, `precursor_start`, `precursor_end`, `n_terminus` and `c_terminus` (`FREE` unless the header or the library says otherwise); from the library, on an exact sequence match only (otherwise `null`): `allergen_flag` (`null` is not `false`), `protein_family`, `sequence_version`, `uniprot_release`, `organism`, `taxon_id`, `source_status`, `reviewed`; `cluster` and `cluster_source` (`family`, `sequence` or `protein_id`), set by the worker once it has clustered the run; `supplier`, `lot_id`, `price_per_g` and `available_mass_mg`, empty until supplied. Available as soon as the run is accepted; `404` when the run or its proteins are not there |
| `POST /api/v1/jobs/food/{job_id}/candidates/{peptide_id}/assay-data` | Record the measurements of one experiment for a ranked peptide of a finished run (Module E, measurement model). Body: `measurements[]` (at least one) and, all optional, `id` (an experiment id the peptide already has gets the measurements added to it; its `is_test_data` must match), `kind`, `operator`, `performed_at`, `protocol_ref`, `controls[]` (`role` `vehicle`, `positive` or `negative`, `name`, `value`, `unit`), `is_test_data` (default `false`) and `notes`. A measurement needs `candidate_id` (this peptide), `lot_id`, `type`, `value`, `unit` and `method`; the server fills `measurement_id`, `recorded_at`, `performed_at`, `operator` (`unknown`), `qc_status` (`pending`), `material_type` (`peptide`), the terminus fields and `version_hash` (SHA-256 of the content). `type` is one of 15 (`release_efficiency`, `purification_recovery`, `purity`, `observed_mass`, `fingerprint_similarity`, `contaminant_level`, `solubility`, `stability`, `dissolution_time`, `digestion_survival`, `bitterness`, `content_uniformity`, `microbial_count`, `glp1_secretion`, `cell_viability`), each with its own unit and range. A measurement may also carry `product_form` (`tablet_capsule`, `powder_sachet` or `ready_to_drink`): the form the value was measured for; empty means a property of the peptide itself, which counts for every form. `glp1_secretion` also needs `conditions.concentration`, `assay.cell_model` and `assay.glp1_form` (`active` or `total`); `cell_viability` needs `assay`; no other type may carry `assay`. Stored under the peptide's id in the run's `assay_data.json`; never changes a peptide's rank, predictions or evidence class. Answers `201` with `experiment`. `404` for an unknown or unfinished run or a peptide that is not ranked in it; `422` for a measurement that breaks a rule, is of another peptide, reuses a `measurement_id` (ids are unique across the run), has a `replaces` that is not a stored measurement of the same candidate, lot and type (a correction may change the conditions, basis, analyte, process step and product form: the replaced row is left out of summaries and the new row is grouped by its own), or whose experiment is stored with another `is_test_data`; `409` when the file kept changing while saving |
| `GET /api/v1/jobs/food/{job_id}/assay-data` | The experiments stored for the run: `entries[]`, one per experiment of a peptide (`candidate_id`, `experiment`), grouped by peptide in the order saved (empty before any is saved). `?peptide_id=` limits it to one peptide |
| `GET /api/v1/jobs/food/{job_id}/assay-results` | The original observations of the archived assay-results contract, read from the run's `assays.json`: `job_id`, `peptide_id` (the filter, or null) and `assay_results[]`, the records as stored, grouped by peptide. `?peptide_id=` limits it to one peptide. Empty when the run has no `assays.json`. Read-only: new measurements go through the `assay-data` route. `404` for an unknown or unfinished run |
| `GET /api/v1/jobs/food/{job_id}/assay-data-summary` | What the usable measurements of one candidate add up to. Query: `candidate_id` (required), `lot_id`, `include_test_data` (default `true`), `experiment_id` (only that experiment's measurements). With `lot_id`, `rows[]`, one per `type`, `unit`, `conditions`, `basis`, `analyte`, `process_step`, `product_form` and `is_test_data`: `mean`, `sd` (sample standard deviation, null for one measurement), `n` and `n_pending`, `measurement_ids`. Without it (hydrolysate runs; `422` for a purified run), `batches[]` of the same groups across the lots: `per_lot` (mean, sd, n), `lot_count`, `total_n`, `mean` (M, the mean of the lot means, not of pooled replicates), `sd_between` (SD of the lot means), `cv`, `pending_count`, `excluded_failed_count`, `confidence` (0 lots UNKNOWN, 1 LOW, 2 MEDIUM, 3 or more HIGH at CV 0.25 or less, above it LOW with the note `repeat measurement`) and `status` (`measured`, `pending_qc`, `flagged`). A measurement with `qc_status` `failed` is left out, and so is one that a measurement whose own `qc_status` is not `failed` replaces; pending ones are kept and counted. Real and test data are separate rows. A type with no usable measurement has no row: it is unknown, not zero |
| `GET /api/v1/jobs/food/{job_id}/derived-values` | Values Module E works out for a hydrolysate (`candidate_id`, `include_test_data`; fractionation counts as done when a value for it was entered, otherwise the step counts as 1 and is shown as not applied): per lot, then across lots (M, SD between lots, CV, confidence) with `source_ids` and `method`. `yield_chain` (soluble x fractionation x drying recovery; a skipped fractionation counts as 1), `mass_balance_closure` (dry basis, `null` while a stream is missing), `marker_retention` (per marker), `effective_concentration` in mg/mL (a 4-parameter logistic EC50 from 5 or more concentrations with viability 80 % or more and a positive control above the vehicle, accepted only when it lies inside the tested range and a concentration reaches 1.5 x the vehicle mean; otherwise the lowest concentration significantly above the vehicle at alpha 0.05 by a one-sided Dunnett's test (all concentrations against the vehicle readings in one family) and at least 1.5 x the vehicle mean; the two are never averaged, and the fit quality is stored) and `fingerprint_similarity` (cosine of the lots' peptide-list profiles per digestion state: minimum and mean). The label is the weakest of the inputs (MEASURED or OBSERVED). `404` for a hydrolysate that is not a final one of a hydrolysate run. |
| `GET /api/v1/jobs/food/{job_id}/reconciliation` | Measured against predicted for a hydrolysate (`candidate_id`; real data, QC not failed). The degree of hydrolysis lists the MEASURED value (M across lots) and the PREDICTED one, the `error` (measured minus predicted), the `relative_error` (absolute error over measured; null when the measured value is 0) and `gap_flag` above 0.25, which flags the prediction method only. Each peptide list of a lot is compared with the simulated composition: `confirmed`, `not_observed` (predicted only) or `unexpected` (observed only), and the `explained_share` (observed abundance that was predicted over all observed). Precedence is measured, assumed, predicted, UNKNOWN; nothing here changes a rank, prediction or evidence class. `404` as above. |

**Two input modes; send exactly one.**

- **Upload:** `{"request_id": "...", "workspace": "purified_peptide", "fasta": ">id description (newline) SEQUENCE ...", "food_source": "Whey", "allergen_source": true, "protein_edits": [...]}`. `food_source` is required with a FASTA: it is the source of the records whose header carries no `FS=` and for which no edit sets one (a header `FS=` or an edit overrides it for that protein). `allergen_source` is `true`, `false` or `null` (not established; the default, never `false` unless sent). It applies to proteins the library does not match.
- **Library:** `{"request_id": "...", "workspace": "purified_peptide", "library_proteins": ["P02754:17-178", ...], "protein_edits": [...]}`, substrate ids from `GET /api/v1/food/library/proteins`. Do not send `food_source` or `allergen_source`: the library's own record is the protein's record. An unknown id is a `422` that names it.
- **Workspace:** `workspace` (`hydrolysate` or `purified_peptide`, default `purified_peptide`) names the dashboard making the request. It decides the pipeline the worker runs and is stored with the run (`run.json` and the run config) and echoed in the response. Any other value is a `422`. The same `request_id` with the same `workspace` returns the first job; with another `workspace` it is a different request and answers `409`.
- **Conditions:** `conditions` (1 to 20) is required with workspace `hydrolysate` and refused with `purified_peptide` (`422`). Each is `{"pathway": "gastric_to_intestinal", "stages": [{"ph": 2, "temperature_c": 37, "time_min": 60}, {"ph": 7.5, "temperature_c": 37, "time_min": 120}], "enzyme_ratio_pct": 1, "protein_concentration_g_per_l": 50, "termination": "Heat inactivation"}`: `pathway` is one of `pepsin_only`, `trypsin_only`, `chymotrypsin_only`, `intestinal` (trypsin and chymotrypsin together) and `gastric_to_intestinal` (pepsin, then trypsin and chymotrypsin); `stages` has one entry per stage of the pathway, in order; `enzyme_ratio_pct` (% w/w) is given to each enzyme; `termination` is recorded and not used. Units are °C, minutes, g/L and % w/w. Each protein under each condition is one candidate; the same condition twice is a `422`, and a change in any condition makes the request a different one (`409` for a reused `request_id`). A hydrolysate run: the cheap filters (`size_window_rule`, `large_fragment_rule`, `fragment_bitterness_rule`) drop recipes, the best 100 are simulated, the models score their fragments and every endpoint is aggregated (by mass; GLP-1 by molecules and per gram of starting protein), and the best 25 (Pareto, near-duplicate proteins of the same condition skipped) are the result, in the run folder, each fact once: the sequences in `proteins.jsonl`, the conditions in `config.json`, and per final hydrolysate its filter scores, endpoint reports and ranking in `hydrolysates.jsonl` (the objectives are worked out when read) and its simulated composition in `hydrolysate_compositions.jsonl.gz`. Read them with the `hydrolysates` routes; the results, review, assay-data and dossier routes of the food job read purified-peptide runs only.
- **Retry:** a repeated `request_id` with the same request returns the first job instead of starting another (`workspace` left out and `purified_peptide` are the same request; any other change, such as another `workspace` or other `conditions`, makes it another). The input is still checked first, so a FASTA with no usable record is a `422`; after that the job is looked up before any setting, bucket or model-weight check. Vertex is asked to create the job once per `request_id`: of two simultaneous first calls one sends the create and the other waits up to 60 seconds for the job and returns it. If the create gets no answer, the call looks the job up (finished jobs included) for up to 60 seconds and, if it never appears, answers `409` without sending a second create, however long it has been; send the same `request_id` again to look again. Only a create Vertex refused (`502`) lets the same `request_id` be sent as a new create. If the job is made but its config cannot be saved, the answer is `502` and the job is cancelled; the same request sent again returns that job's name. A `request_id` reused for a different request answers `409`, and so does one that matches more than one Vertex job, which needs a person to review it. With `DEV_MODE` each call starts a new local process, so nothing is deduplicated there.
- **Edits (`protein_edits`, optional):** fields to set on individual proteins before the run starts, at most one edit per protein. In upload mode an edit names its record by `record` (the 1-based position in the FASTA) and may set `accession`, `name`, `kind`, `food_source`, `precursor_start`, `precursor_end`, `n_terminus`, `c_terminus`, `supplier`, `lot_id`, `price_per_g` and `available_mass_mg`; in library mode it names the protein by `library_id` and may set only `supplier`, `lot_id`, `price_per_g` and `available_mass_mg`, because the rest is the library's record. A field an edit sets wins over the header and over the library; a field it leaves out is not changed. An edit with no protein to name, a second edit for one protein, a record the FASTA does not have, a library id that was not picked, or a field a library protein keeps from the library is a `422`.

**The library is optional.** Every upload record that survives the checks becomes a protein with its own id (`PRT-0001`, `PRT-0002`, ... in upload order) and is compared with the library by the SHA-256 of its sequence. An exact match fills the allergen flag, family, sequence version, UniProt release, organism, taxon, source status and reviewed flag, and the name, kind, chain range and chain ends where the upload gave none. A protein that is not in the library is **never rejected for that, and nothing is reported about it**: those fields stay empty and the run uses what the request supplied. The library is a copy of the Phase 1 protein library (524 mature-chain substrates of whey, casein, soy, pea and wheat proteins; UniProt release 2026_04, retrieved 2026-11-13), recorded in its manifest; its flags are the data foundation's by rule, not clinical findings. Three things drop a record, each reported in `rejected` as an error with the id `record N` (its position in the FASTA): no sequence (`EMPTY_SEQUENCE`), a residue outside the 20 standard amino acids (`NONSTANDARD_RESIDUES`), or a header range `start-end` that does not fit the sequence (`RANGE_LENGTH_MISMATCH`). A later record with a sequence already seen is left out with a `DUPLICATE_SEQUENCE` warning that names the protein kept. A FASTA with no usable record is a `422`. The header tags read are `FS=` (food source), `NAME=`, `KIND=`, `NTERM=` and `CTERM=`; the ends default to `FREE`. A repeat of the same `request_id` (a retry, or two calls at once) returns the first job, looked up before anything else is checked; Vertex is asked to create the job once per `request_id`: of two simultaneous first calls one sends the create and the other waits up to 60 seconds for the job, then gets `409`. A job Vertex made but never reported (a lost reply) is found by its `request-key` label (finished jobs included) and adopted. If the create gets no answer and the job does not show up within 60 seconds, the answer is `409` and no second create is sent, however long it has been; send the same `request_id` again to look again. Only a create Vertex refused (`502`) lets the same `request_id` be sent as a new create. A `request_id` reused for a different request (a different `workspace` included), or matching more than one Vertex job, also answers `409`. Response `202`: the usual `request_id`, `job_id`, `result_path`, plus `accepted`, `rejected` (`id`, `severity`, `code`, `message`), `input_mode` and `workspace`.

On Vertex the create route returns `503` when the model store is the placeholder or lacks a model (including `bitterness_predictor_v1`), before any GPU job starts. The worker fails the run if any final peptide does not trace to where it says it comes from (the provenance check).

**Local mode.** With `DEV_MODE=true` the job runs as a local process on the weights in `model_store/model_weights/`, with no Vertex job, bucket or image. Job ids then start with `projects/local/locations/local/customJobs/`; the process handle lives in the API process, so after an API restart a running job cannot be cancelled. In this mode the API also answers requests from any origin (CORS `*`), so a standalone page can call it; never set it in production. The worker's output goes to `<run folder>/worker.log`. `deploy/run-food-local.ps1` starts the API in this mode on port 8000 (the dashboard's default address): it links the seven weight folders the food pipeline reads (`esm2_t30_150M` and the allergenicity, cytotoxicity, solubility, aggregation, synthesis-feasibility and bitterness predictors) from `-WeightsDir` into `model_store/model_weights/`, and removes the links when you stop it with Ctrl+C. It needs the full `requirements.txt` environment, because the worker runs the models. Behind the accounts proxy these routes should need no change, judging from its code (it matches by shape, not by route list): a job id in the path is ownership-checked, `request_id` is replaced per user, and the CSV and HTML responses pass through. This has not been run end to end.

**Machine-readable contract.** `web/openapi/peptide.json` is generated from the running app (CI checks it is current) and includes every route in this section. `openapi.yaml` is hand-maintained and covers the original four operations only.

### Food-peptide response shapes

**Create `202`:** `request_id`, `job_id`, `result_path`, `accepted`, `rejected[]`, `input_mode` (`upload` or `library`), `workspace` and `condition_ids[]` (hydrolysate: the id of each condition in request order; empty otherwise).

**Status `200`:** the same fields as `/status` (`status`, `stage`, `vertex_state`, `run_state`, `error`). Read `run_state`; it reads `cancelled` after a cancel.

**Results `200`:** `pipeline` (`"food"`), `job_id`, `run_id`, `status`, `n_final`, then, once the job has succeeded:
- `peptides[]`, best first. Each has `id`, `sequence`, `rank`, `origin_type` (`DIGESTION_DERIVED` or `SYNTHETIC_DESIGN`), `evidence_class` (`THEORETICAL`), `shortlist_position`, `shortlist_reason`, `pareto_front` (the peptide's Pareto front in the model-stage pool, kept apart from `rank` and `shortlist_position`), `objective_values` (its value on each objective the run used, 0 to 1, higher is favourable; for a model objective it is the ranking value, not the model's own output; empty when the run did not record its objectives), `parents_are_template` (`true` for `SYNTHETIC_DESIGN`: the parents are the proteins of the template fragment the peptide was edited from, not proteins that contain its own sequence), `parent_summary` (counts for `parents`: `n_origins`, `n_proteins`, `n_clusters` and `clusters` (`cluster`, `source`, `n_proteins`; largest first), `n_proteins_without_cluster` (proteins the run's cluster file does not list; never given a cluster), and the distinct `pathways` and `food_sources`; for a designed peptide it counts the template's parents), `parents[]` (protein, food source, allergen source, `protein_n_terminus` and `protein_c_terminus` (the two ends of the parent chain, codes as in the library listing; `null` when not recorded), position, pathway, enzymes, pH, and `digestion_detail`: the digestion run again for that origin, with the `stages` (enzymes and pH), `n_side_cut` and `c_side_cut` (P1 and P1' residue, P1's position in the UniProt entry and the enzymes that cut there, or `protein terminus`), `residue_before` and `residue_after`, `cuts_inside_after_the_pathway` and the `product_type`; `null` for a designed peptide and for runs made before it was saved), `parent_clusters[]`, `any_parent_allergen_source` (`true`, `false` or `null`), `digestion_product_type` (`FINAL_PRODUCT` when no enzyme of the pathway can cut inside the peptide, `INTERMEDIATE_PRODUCT` when one still could; `null` for a designed peptide), `scores` (`safety`, `developability`, `digestion_plausibility`, `uncut_bond_fraction`, `coverage`; **each is built so that higher is the favourable outcome**: `safety` is the cytotoxicity score, 1 minus the predicted probability of cytotoxicity, and `developability` is the lowest of the solubility, aggregation, synthesis-feasibility and bitterness scores that count and the sequence-liability score; `safety` comes from the safety models other than IgE binding, which is reported on its own, and `uncut_bond_fraction` does **not** measure survival in the gut), `models` (per screening model: `score`, `label`, `applicability`, `detail`; `output` is the model's own value for what it predicts, and the reports show it: higher means more likely to bind IgE (`allergenicity`; 0.5 is the model's decision boundary), more likely cytotoxic, more likely soluble, more likely aggregation-prone, more likely feasible to synthesise, more likely bitter; `score` is the ranking value, oriented so that higher is the favourable outcome (1 minus `output` for allergenicity, cytotoxicity, aggregation and bitterness; `output` for solubility and synthesis feasibility), and only the ranking uses it; the dossier's `screening.model_outputs` gives, per model, what it predicts, its `output` and what a higher value means), `applicability` (per dimension and `overall`, the worst case), `cleavage` (cut-site counts per protease, `cleavage_positions` per protease, `uncut_bond_fraction`, the rules used and a `statement` of what the fraction does not measure), `glp1_gate_passed` (the GLP-1 gate, see below), `predictions_not_run[]` (the models that did not run for this peptide, for example the aggregation model for a peptide under 5 amino acids), `glp1_classifier_status` (always `Not validated`; the classifier still sets the GLP-1 gate and is a ranking objective), `rationale`, `limitations` and `review` (the biology lead's current decision, or `null`). **Read `applicability` before `scores`.**
- `glp1_gate_passed` for a peptide: whether the GLP-1 activity model calls it active and applies to it. The model is a prediction and is not validated.
- `shortlist[]` (the shortlisted peptides in shortlist order). The shortlist is the top of the Pareto ranking: a peptide is shortlisted, in rank order, when no model itself calls it cytotoxic, aggregation-prone, insoluble or hard to synthesise, fewer than 3 higher-ranked peptides of its parent protein family are already on the list, it is not a near-duplicate (3-mer Jaccard 0.6 or more) of a peptide already on it, and fewer than 4 designed peptides are; the list holds up to 10. Evidence is not a condition. `shortlist_reason` says, for every ranked peptide, why it is on the shortlist or not.
- Also in the results: `gate` (the GLP-1 gate and diversity report. The gate is decided by the GLP-1 activity model, which is not validated: a peptide passes it when the model calls it active and applies to it, and the counts are the peptides that pass it: `min_glp1_active_requested`, `glp1_active_selected_in_pass_1`, `glp1_active_in_final`, `shortfall`, and the peptides dropped for diversity or for the gate), `facts`, `ranking_summary` (how the run narrowed its candidates, from the run's own audit log and ranking report: `stages[]` with the peptides in, out and removed per reason, `hard_rules` with what they removed, `objectives` used and not used, `pareto` with the selection rule, the tie-break order, the number of fronts and the statement that the ranking has no weights, `glp1_gate`, `caps` with the peptides each dropped; a value an older run did not record is `null`), `digestion_warnings[]` (where the digestion run again disagrees with a recorded origin of a ranked peptide: a warning only, it never fails a run), `review_gate` (the biological approval gate: `status` is `NO_SHORTLIST`, `AWAITING_REVIEW`, `IN_REVIEW` or `REVIEW_COMPLETE`; `shortlisted`, `approved[]`, `on_hold[]`, `rejected[]`, `pending[]` and the `rule` that ranks are never changed by the review).
- `protein_qc[]` (the upload records that did not become a protein: `record`, `protein_id` (always `null`), `severity`, `code`, `message` and the record's FASTA `header`), `clusters` (`proteins_per_source`) and `provenance` (`checked`, `issues[]`; a run with an issue fails, so this is normally empty).

**Dossier `200`:** `peptide_id`, `sequence`, `length`, `rank`, `shortlist_position`, `status` (`proposed: biology lead must approve the shortlist, assay concentrations and controls` until a decision is saved, then the decision in words), `origin_type`, `evidence_class`, `summary`, `properties`, `digestion` (`observation_status` `PREDICTED` or `OBSERVED`, with `lcms_evidence` when observed, the `digestion_product_type`, and `routes[]`: one row per protein site and digestion route with the stages, enzymes and pH, the cut before and after the fragment with its flanking residues, the cuts still inside it and `product_type`; for a designed peptide the routes are those of its template fragment, over every pathway that releases it, because the pathway stored on the design's parent origin describes the edited sequence), `provenance` (parents with `parents_are_template`, clusters, and for a designed peptide its template, edits and guide), `checks` (the `gate` with its `passed` flag and `rule`, and the digestion support), `ranking` (`computational_rank`, `pareto_front` and `n_pareto_fronts`, `shortlist_position` and `shortlist_reason`, the cluster and parent families, and the `objectives` values; `objectives` is `null` for a run that did not record which it used), `ranking_summary` (the run's summary, as in the results), `chemistry` (`monoisotopic_mass_da` and `average_mass_da`, with `mass_source`; the `terminal_modifications` the mass assumes (none: free termini); `predicted_liabilities[]` each with its residue `sites` and a text such as `M4: oxidation` or `whole sequence: ...`; `measured_chemical_stability` (`Not measured`); and `protease_susceptibility`, which points to the gut-protease section: the three are separate fields), `safety_screening` (predicted IgE binding as its own risk, reported as the model's own `ige_binding_score` and not as 1 minus it, the parent allergen flag, the other safety models, `sequence_liabilities[]` and `oxidation_risks[]` in words, `predictions_not_run[]`, the models left out of the safety score, `applicability_limits` and the rule that a model that did not run is never a pass), `screening`, `gut_stability` (`uncut_bond_fraction`, its `statement`, cut-site counts and `predicted_cleavage_positions` per protease), `comparison_materials` (the parent proteins and reference peptides: the template, the guide and the run's controls), `limitations`, `not_established[]`, `controls[]`, `assay_plan` and `review` (`decision`, `reason`, `reviewer`, `decided_at`, `allowed_decisions`). The values the biology lead chooses (`assay_plan.set_by_biology_lead.*` and, until they decide, the `review` fields) are `null`. Nothing is estimated for them. A list of required experiments per candidate is not part of the dossier yet.

**Dossier PDF (`application/pdf`, `Content-Disposition: attachment`):** written for the biology lead, in plain words: labelled values (no field names or raw codes), digestion routes spelled out, and edits of a designed peptide as residue, position and change. The first page is an overview of the shortlisted peptides, one line each in shortlist order (the same peptides as the experiment sheet) with origin, applicability and scores, and explains how to read the peptide pages. The second page holds what is the same for every peptide: what is not established, the empty assay-plan cells, how to read the digestion blocks, and the limitations every peptide shares. When the run recorded how it ranked, a third page, "How the list was made", shows the candidate pool at each step with what each hard rule removed, the GLP-1 gate, the objectives, the selection and tie-break rules and the caps with the peptides they dropped. Then comes one A4 landscape page per shortlisted peptide with only what is specific to it: why it ranks, properties, where it comes from, how a designed peptide was made (template, edits, reference peptide), the GLP-1 gate, predicted gut cuts, every screening model with result, score and applicability, predicted IgE binding as its own risk, oxidation risks and other sequence liabilities, the models that did not run, the predicted cut positions of each gut protease with the uncut-bond fraction and what it does not measure, the materials to compare with (parent proteins, reference peptides), any limitation not on the shared page, and the review: the saved decision with its reason, reviewer and time, or empty cells. The shortlist PDF therefore has two pages more than it has peptides, and the one-peptide PDF has three pages. The overview page shows each peptide's review status. The page leaves out technical detail that the JSON dossier keeps (random seed, generator version, database checksum, template id, model methods, Pareto and cluster numbers) and the "; uncalibrated" note that ends each model's detail text in the JSON and HTML dossiers. A page that holds more than fits is set in smaller type, down to 70% of the normal size. A peptide with more than 10 parent sites shows the first 10 and says how many are left out. The text uses the PDF standard font, so a character outside Windows-1252 prints as `?`.

**Experiment sheet (CSV, `Content-Disposition: attachment`):** one row per shortlisted peptide in shortlist order (`row_type` `candidate`). Columns: `row_type`, `shortlist_position`, `rank`, `peptide_id`, `sequence`, `length`, `origin_type`, `parent_proteins`, `food_source`, `parent_allergen_flag`, `predicted_ige_binding`, `oxidation_risks`, `glp1_gate_passed`, `applicability_overall`, `predictions_not_run`, `safety_flagged_models`, then the cells for the biology lead, left empty: `glp1_endpoint`, `concentration_range`, `exposure_time`, `cell_line`, `vehicle`, `viability_control`, `interference_control`, `biological_replicates`, `technical_replicates`, and finally `status`, `decision`, `reviewer`, `comments`. `decision`, `reviewer` and `comments` (the reason) are filled from the decisions saved through the review route and are empty until the biology lead decides.

**Digestion `200`:** `evidence_class` (`THEORETICAL`), `workspace` (echoed from the request), `settings` (the pathways and limits used), `settings_warnings[]`, `rule_validation` (what the protease benchmark says about each rule used), `n_proteins`, `n_peptides` (unique, over all proteins and pathways), `n_origins`, `offset`, `limit`, `truncated`, `peptides[]` (`peptide_id`, `sequence`, `length`, `mono_mass`, `avg_mass`, `pathways[]`, `n_origins`, `parents[]`, `is_limit_product`, `chemistry_notes`, `origins[]` with parent, pathway, stage, enzymes, pH, positions in the product and the precursor, missed cleavages, termini), `cleavage_map[]` (per protein and pathway: `length` and `sites[]` with `p1_position`, `p1_residue`, `p1p_residue`, `cleaved_by[]`) and `limitations[]`. The request fields are `fasta` or `library_proteins` (exactly one), and optionally `workspace` (`hydrolysate` or `purified_peptide`, default `purified_peptide`), `pathways[]` (ids from the settings route), `max_missed_cleavages` (0 to 4), `min_length`, `max_length` (1 to 60), `limit` (1 to 2000, default 500) and `offset`. A rule cannot be supplied.

**Library:** `GET /api/v1/food/library/summary` returns `manifest` (`name`, `uniprot_release`, `retrieved_at`, `note`), `total`, `by_food_source`, `families[]` (`food_source`, `family`, `count`) and `allergen_source_flags` (`allergen_source`, `not_flagged`, `not_recorded`). `GET /api/v1/food/library/proteins` returns `total`, `offset`, `limit` and `proteins[]` (`substrate_id`, `accession`, `name`, `food_source`, `kind`, `length`, `protein_family`, `organism`, `allergen_source`, `sequence_version`, `uniprot_release`, `retrieved_at`, `n_terminus`, `c_terminus`). `n_terminus` and `c_terminus` say what is at each end of the chain, from the FASTA header (`NTERM=`, `CTERM=`): `SIGNAL_CLEAVED`, `PROPEP_CLEAVED`, `TRANSIT_CLEAVED` or `INIT_MET_CLEAVED` (that end is where a signal peptide, propeptide, transit peptide or starting methionine was cut off), `CHAIN_JUNCTION` (that end meets another chain directly, nothing removed between them), `SEQ_START` or `SEQ_END` (first or last residue of the UniProt sequence, so the protein's real end may lie beyond it) and `UNANNOTATED` (UniProt has no annotation for that end). `null` when the input did not say (an uploaded FASTA without those tags).

### Food-peptide errors

| HTTP status | Meaning |
|---|---|
| `404` | Unknown job; the job has not succeeded (results, dossier, PDF and sheet); the run has no shortlisted peptide (shortlist PDF); the peptide is not among the ranked peptides; success was reported but the ranked file is missing |
| `422` | Invalid request (neither or both of `fasta` and `library_proteins`; `food_source` missing with a FASTA, or sent with library proteins); a protein with no food source; a `protein_edits` entry that does not fit (see Edits); no usable FASTA record; an unknown library protein or pathway; a digestion run over 50 proteins or 30,000 residues; a malformed job id |
| `502` | Google API failure, or the run config could not be written (the job is cancelled) |
| `503` | Missing server settings; the model store is the placeholder, lacks a model weight, or is not a `gs://` path; Google credentials unavailable |

### Food-peptide run folder

Under `result_path`: `config.json` (the worker input), `proteins.fasta` (the upload as submitted), `proteins.jsonl` (one `Protein` per line; the worker adds `cluster` and `cluster_source`), `protein_qc_issues.jsonl`, `candidates/food_screening_stage.jsonl` (the peptides that went to the models), `peptides.jsonl` (the ranked peptides, each with its ranking, without their parents), `peptide_origins.jsonl` (one line per parent origin of a ranked peptide; what can be worked out from the proteins and the settings is left out of both files and put back when the API reads them), `digestion_settings.json` (the pathways, enzymes, pH and limits the run digested with), `model_predictions.jsonl` (the models' results of each peptide, saved once), `ranking_report.json` (gate, facts), `provenance_check.json`, `audit_log.jsonl`, `candidates_final.json`, `config_snapshot.yaml`, `stats_<job id>.txt`, `results.json` (worker status) and, in local mode, `worker.log`.

## Immunomodulation studio

A separate, much smaller job: it scores a list of peptides on six cytokine-induction models and runs no pipeline stages. It uses the same status, results-by-job-id and cancel mechanics, under its own prefix.

| Method and path | Purpose |
|---|---|
| `POST /api/v1/jobs/immunomodulation/create` | Submit peptides |
| `GET /api/v1/jobs/immunomodulation/{job_id}/status` | Same envelope as `/status`; `stage` carries batch progress |
| `GET /api/v1/jobs/immunomodulation/{job_id}/results` | Per-peptide predictions |
| `POST /api/v1/jobs/immunomodulation/{job_id}/cancel` | Same as `/cancel` |
| `GET /api/v1/immunomodulation/models` | The six models: version, checksum, cross-validation figures, trained lengths, per-length applicability ranges and similarity cut-offs |

Request: `{"request_id": "...", "peptides": ["ALPMHIR", ">name
AMKPWIQPK", ...]}`, 1 to 10000 entries. Each is checked for standard residues, length 6-50, and duplicates; `422` if none survive. `request_id` names the run; the API accepts any non-empty string but uses it as a storage path segment, so stick to letters, digits, `.`, `-` and `_`. A repeat of the same `request_id` returns the first job instead of starting another, so a client must give every run its own.

**Batches.** The worker splits the accepted peptides into batches of `IMMUNO_BATCH_SIZE` (default 100), loads the models once, and scores one batch at a time through all six models. Results come back in input order. After each batch the status route's `stage` reads, for example, `batch 3 of 12 (300/1200 peptides)`. A failure in any batch fails the whole run; there are no partial results.

Response `202`: the usual `request_id`, `job_id`, `result_path`, plus `accepted` (peptides submitted) and `rejected` (each with `id`, `sequence`, `reason` of `invalid_residues`, `too_short`, `too_long`, `duplicate` or `empty`, and `detail`).

Results: `{pipeline: "immunomodulation", job_id, run_id, status, n_final, results: [{sequence, predictions}]}`. `predictions` is keyed `TNF-alpha`, `IL-6`, `IL-10`, `IL-4`, `IL-13`, `IFN-gamma`; each holds:

| Field | Meaning |
|---|---|
| `probability` | The model's estimate that the peptide induces the cytokine in the training assays' context. Not calibrated and not comparable across cytokines |
| `label` | `1` when `probability >= 0.5` |
| `in_length_range` | Whether the length is inside the model's trained range (kept for compatibility; `applicability` supersedes it) |
| `model` | The `model_store` package that produced the value |
| `applicability` | `{status, reasons, checks, reference, not_checked}`, below |

**Read `applicability` before trusting a probability.** `status` is `in_domain`, `limited_evidence` or `out_of_domain`. It comes from two checks: the peptide's length against the model's trained range (`checks.length_range`), and the number of positive and negative training peptides at exactly that length (`checks.reference_support`; `reference` gives the counts and the minimum of 10 per class). `reasons` explains the status in words. A third check answers *is the peptide similar to what the model was trained on?*: `similarity` is `{best_identity, verdict, similar_at, distant_below}` and `checks.sequence_similarity` is `pass`, `weak` or `fail`. `best_identity` (0-1) is the highest BLOSUM62 alignment identity, over the peptide's length, between it and a shortlist of the model's training peptides (the 30 closest by 2-mer composition); `verdict` is `similar` at or above `similar_at`, `distant` below `distant_below`, else `moderate`. The two cut-offs are per model, taken from how far held-out training peptides were from the other cross-validation folds (10th and 50th percentiles). A `distant` peptide is capped at `limited_evidence`; a similarity result never raises a status. The training peptides themselves are never returned. `not_checked` lists what was not assessed: `embedding_distribution` always, and `sequence_similarity` for weights without a similarity profile, so `in_domain` is not a full domain check. Trained length ranges: IFN-gamma 8-20, IL-6 8-25, IL-13 8-35, IL-10 8-46, IL-4 7-45, TNF-alpha 7-50.

Build details of the models are not returned anywhere: the results carry one probability per cytokine, and the registry and `/api/v1/models` serve the model cards without them.

**Local mode.** With `DEV_MODE=true` the job runs as a local process on the weights in `model_store/model_weights/`, with no Vertex job, bucket or image. Job ids then start with `projects/local/locations/local/customJobs/`; the process handle lives in the API process, so after an API restart a running job cannot be cancelled. In this mode the API also answers requests from any origin (CORS `*`), so a standalone page can call it; never set it in production. Otherwise the job runs on a Vertex Custom Job on `WORKER_IMMUNO_IMAGE_URI` and downloads the weights from `VERTEX_MODEL_STORE`.

Needs `WORKER_IMMUNO_IMAGE_URI` (503 without it, unless `DEV_MODE`) and the shared settings; no seed file. `IMMUNO_BATCH_SIZE` is optional.

## Error responses

Errors use `{"detail": "message"}` or FastAPI's validation-error list under
`detail`. Unexpected application failures may produce an unstructured HTTP 500.

| HTTP status | Create | Status check |
|---|---|---|
| `404` | Not applicable | Job not found |
| `409` | The job for this `request_id` may still be being created (no answer from Vertex yet): send the same request again, not a new one. Also a `request_id` reused for a different request, or one that matches several jobs | Not applicable |
| `422` | Invalid request, stage parameters, brief, or unsupported hemolysis version | Invalid job resource name |
| `502` | Google API or config-publication failure or missing credentials | Google API failure |
| `503` | Missing server settings or configured paths not using GCS | Missing server settings |

## Artifacts

Read results from GCS after status becomes `success`. Only the results endpoint
returns candidate data, and only the summary fields above. Files under
`result_path` include:

- `config.json`: JSON worker input.
- `config_snapshot.yaml`: runner provenance snapshot, not an input format.
- `candidates/<stage_name>.jsonl`: candidate-stage boundary snapshots.
- `candidates_final.json`: final candidates.
- `stats_<numeric_job_id>.txt`: run statistics.
- `run_context.json`: brief and optional objectives.
- `audit_log.jsonl`: execution audit.
- `results.json`: worker status (`running`, `success`, or `failed`).
- `feature_cache/`: saved shared features when enabled.

Internal `run_id` fields contain the numeric Vertex ID. Failed jobs can leave
partial outputs. Worker status can be absent or stale after early failures or
forced termination; Vertex is authoritative.

## Server settings

Required: `VERTEX_CLOUD_PROJECT`, `VERTEX_LOCATION`, `VERTEX_ARTIFACTS_DIR`, `VERTEX_MODEL_STORE`,
`WORKER_IMAGE_URI`, `WORKER_SERVICE_ACCOUNT`.

Pipeline-specific settings are required only for jobs of that pipeline; a missing one returns 503:

| Pipeline | Worker image | Seed peptide file |
|---|---|---|
| `wound_healing` | `WORKER_IMAGE_URI` | `SEED_CANDIDATES_FILE` |
| `metabolic` | `WORKER_METABOLIC_IMAGE_URI` | `SEED_CANDIDATES_FILE_METABOLIC` |
| `cosmetic` | `WORKER_COSMETIC_IMAGE_URI` | `SEED_CANDIDATES_FILE_COSMETIC` |
| `immunomodulation` (own endpoint, see below) | `WORKER_IMMUNO_IMAGE_URI` | none: the peptides are in the request |
| `food` (own endpoint, see below) | `WORKER_FOOD_IMAGE_URI` | none: the proteins are in the request (the optional food library is read by the API from `FOOD_LIBRARY_DIR`: a local folder under `DEV_MODE`, a `gs://` folder in the cloud holding `digestion_substrates.fasta`, `source_records.csv` and `MANIFEST.json`, downloaded once at first use; empty means the copy bundled in the API image; the worker never reads it) |

`IMMUNO_BATCH_SIZE` (optional, default 100) sets how many peptides the immunomodulation worker scores at a time.

Each seed file is a `gs://` FASTA. Seeds are a server setting, so each pipeline's
seed set is fixed by the operator and cannot be changed per request.
Use the project ID or number, not the display name. Artifact/model/seed paths
must be GCS URIs. The service-account setting is an email, not a key file.

`MACHINE_TYPE`/`ACCELERATOR_TYPE`/`ACCELERATOR_COUNT` are set explicitly in
`.env` to `n1-standard-8`/`NVIDIA_TESLA_T4`/`1`.

The OpenAPI file is a standalone contract for these four operations. It does not
change the service's routes or its automatically generated `/openapi.json`.
