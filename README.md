# Wellmatix Peptide Discovery Platform

Generates, screens and ranks candidate peptide sequences for wound healing.

You describe a wound and what the peptide should do — context, desired biological functions,
target pathogens, length and dosing constraints. The pipeline generates candidates, screens them
through physicochemical, functional, structural, safety and synthesis models, and returns a ranked
shortlist with the evidence behind each one.

**Every number it produces is a model's estimate on a computationally generated sequence. None of
it substitutes for wet-lab validation.** The interface says so too; see [What this platform will
not answer](#what-this-platform-will-not-answer).

[![Licence](https://img.shields.io/badge/licence-Apache--2.0-blue)](LICENSE)

**[wellmatix-bio.github.io/peptide_discovery_platform](https://wellmatix-bio.github.io/peptide_discovery_platform/)** — project page, once GitHub Pages is enabled for `main` → `/docs`.

---

## Try it without any cloud account

The pipeline runs locally. No Google Cloud, no Docker, no GPU required.

```bash
git clone https://github.com/Wellmatix-Bio/peptide_discovery_platform.git
cd peptide_discovery_platform
```

```bash
python -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
```

```bash
python main.py configs/runs/test_run.yaml
```

That executes the whole pipeline against local paths. It is slower on CPU, and the predictors need
model weights (see [Model weights](#model-weights)), but nothing about it is a reduced version of
the cloud path — it is the same code.

Running and testing **the web app** on its own is in
[docs/FRONTEND_DEV.md](docs/FRONTEND_DEV.md) — the fast route is `npm test`, which renders the real
pages against captured API responses and needs no server. The full service stack is in
[docs/DEPLOYMENT.md](docs/DEPLOYMENT.md).

---

## What it is made of

| | |
|---|---|
| **Pipelines** | **Three**, sharing one stage registry and one endpoint: wound healing, metabolic (GLP1R / GCGR / GIPR agonists) and cosmetic (skin beauty). A pipeline is a set of stages that replace their wound-healing peers, not a fork |
| **Immunomodulation studio** | A fourth, separate job, not a pipeline: scores a list of peptides (up to 10000 per run, in batches) on six cytokine-induction models — TNF-α, IL-6, IL-10, IL-4, IL-13, IFN-γ — each result carrying an applicability flag. Own endpoints under `/api/v1/jobs/immunomodulation/`, own worker `src/backend/worker_immuno/`, models `model_store/*_induction_predictor_v1/`. With `DEV_MODE=true` it runs locally with no Vertex job. See [API_SPECIFICATION.md](API_SPECIFICATION.md) |
| **Stages** | 14 stage directories under `src/pipeline/`, 8 implemented, plus the metabolic and cosmetic peers |
| **Models** | 36 predictor packages in `model_store/` — ESM-2 embeddings with XGBoost/sklearn heads, a BiLSTM+CNN MIC ensemble, ESMFold for structure, ProtGPT2+LoRA for de novo generation |
| **Job API** | `src/backend/api_e2e/` — submits Vertex AI Custom Jobs, reads their artifacts. One `create` endpoint for all three pipelines, discriminated by a `pipeline` field; the food-peptide and immunomodulation jobs have their own routes. Routes and shapes: [API_SPECIFICATION.md](API_SPECIFICATION.md) |
| **Worker** | `src/backend/worker/` — one run loop. `worker_e2e`, `worker_metabolic` and `worker_cosmetic` are a dozen lines each that name their pipeline and are what the three images run |
| **Studio worker** | `src/backend/worker_immuno/` — its own entry point and image (`WORKER_IMMUNO_IMAGE_URI`); it does not use the run loop |
| **Food-peptide pipeline** | Its own job, `POST /api/v1/jobs/food/create`: four stages (digestion, seven screening models including a GLP-1 activity predictor that is not validated, gut stability, ranking gated on that predictor; the designed-variant stage is switched off), a provenance check on every final peptide, then a shortlist, review dossiers (JSON, HTML or PDF: a shortlist overview, shared information, then one page per shortlisted peptide) and an experiment sheet. A request names its dashboard in `workspace` (`hydrolysate` or `purified_peptide`, default `purified_peptide`); it decides the pipeline and is echoed back; a `hydrolysate` request also carries `conditions` (pathway, process conditions per stage, enzyme ratio, protein concentration), each protein is hydrolysed under each, and the run's result is the best 25 (`src/food/pipeline/stages/hydrolysate.py`; the engines are in `src/food/b_digestion/hydrolysate/`). Input is an uploaded FASTA or proteins chosen from the built-in food protein library (`src/food/a_proteins/library/`, a copy of the Phase 1 library: 524 whey, casein, soy, pea and wheat substrates, UniProt release 2026_04); each protein of a run is saved as a `Protein` record (`proteins.jsonl`, ids `PRT-0001`, ...), an upload is matched to the library by its sequence checksum (an exact match fills the allergen flag, family, version and release; no match leaves them empty and is never an issue), records with no sequence, a non-standard residue or a header range that does not fit are dropped and later duplicates are left out, and `protein_edits` sets fields on individual proteins before the run starts; a peptide page shows the digestion detail (enzymes and pH per route, the cut before and after the fragment with its flanking residues, cuts still inside it, final or intermediate; for a design, its template's), the alignment with the evidence peptide (lengths, identity, both coverages), the computational rank, Pareto front and shortlist position apart, the mass and the liabilities with residue positions, and the PDF has a page on how the list was made; each library chain carries the state of its two ends (a cut-off signal peptide, propeptide, a chain junction, the sequence's own start or end), shown in the dossiers, the PDF, the experiment sheet and the dashboard; set `FOOD_LIBRARY_DIR` to the folder with the three library files (a local folder under `DEV_MODE`, `gs://<bucket>/<folder>` in the cloud, read when the API starts; empty uses the copy in the image); the library is optional, and a protein that is not in it is reported, not rejected. After the ranking, a biological approval gate (`PUT /api/v1/jobs/food/{job_id}/review/{peptide_id}`) keeps the biology lead's decisions and reasons in a log in the run folder; they never change the computed rank. `POST /api/v1/food/digestion/run` runs the digestion engine alone (`src/food/b_digestion/purified_peptide/`). `POST /api/v1/food/hydrolysate/inverse-design` runs the hybrid inverse engine of the hydrolysate simulation (`src/food/b_digestion/hydrolysate/`) to find conditions that reach a target degree of hydrolysis. A hydrolysate run (`workspace: hydrolysate`) keeps each fact once (sequences in `proteins.jsonl`, conditions in `config.json`, results in `hydrolysates.jsonl` and `hydrolysate_compositions.jsonl.gz`) and is read with `GET /api/v1/jobs/food/{job_id}/hydrolysates`. Code in `src/food/` (one folder per module: `a_proteins`, `b_digestion`, `c_discovery`, `shared`, and `pipeline` for the stages), worker and image in `src/backend/worker_food/` (`WORKER_FOOD_IMAGE_URI`). The standalone dashboard `Wellmatix_Food_to_Product_Workable_Dashboard.html` is kept beside the repository, not in it. To run it on this computer with the dashboard, start `deploy/run-food-local.ps1` (local weights, no Vertex job); it also writes the dashboard's `config.js` with the API address, taken from the `WMX_API_BASE_URL` environment variable (default `http://localhost:8000`). A second dashboard, `deploy/food-dashboard/` (`index.html` is a tab shell, `#purified-peptide` or `#hydrolysate`, over two pages: `purified-peptide.html`, the template with the Protein Library page wired to the API: library browsing, FASTA upload and run submission, which sends `workspace: purified_peptide` with its requests, its other pages keeping their data in the browser; and `hydrolysate.html`, whose Run button submits the run's protein under its saved conditions (`workspace: hydrolysate`), whose Composition & ranking page reads `GET /api/v1/jobs/food/{job_id}/hydrolysates` and its `composition` route, and whose Target-driven search calls the inverse-design route; its other pages keep their data in the browser), runs in a container with the API from `deploy/compose.food.yaml`, which submits jobs to Vertex AI with the `worker-food` image (settings listed at the top of that file; `CORS_ORIGINS` names the dashboard's address). Plan and status: [docs/FOOD_DEVELOPMENT_PLAN.md](docs/FOOD_DEVELOPMENT_PLAN.md); validation reports: `docs/validation/food/` Measurements are recorded per ranked peptide with `POST /api/v1/jobs/food/{job_id}/candidates/{peptide_id}/assay-data` (Module E), `GET .../assay-data` and `GET .../assay-data-summary`: experiments of typed, unit-checked measurements per lot, stored under the peptide's id in the run's `assay_data.json`. They never change a peptide's rank, predictions or evidence class. Module D (`production-assessment`) and Module F (`formulation-assessment`) read them; for a hydrolysate run, Module E also takes hydrolysate measurement types (degree of hydrolysis, process recovery and mass, composition, marker content, physical properties) and LC-MS/MS peptide lists (`candidates/{id}/peptide-lists`), summarises a hydrolysate across its lots (`assay-data-summary` without `lot_id`: M, SD between lots, CV, confidence), derives values from them (`derived-values`: yield chain, mass-balance closure, marker retention, effective concentration, peptide-list similarity) and compares measured with predicted (`reconciliation`), and Module D has its own route, `hydrolysate-production-assessment` (dry-solids yield chain, mass balance, composition, potency, materials cost, batch variability); Module F has `hydrolysate-formulation-assessment` (the dose as the main constraint, units per serving, composition, potency and the hydrolysate-specific attributes); the dashboard's Assay Data page writes them. A hydrolysate run's best 25 export as one PDF, one dossier page each (`hydrolysate-dossiers.pdf`). |
| **Accounts** | `services/accounts/` — email/password accounts and the authenticating proxy |
| **Web app** | `web/` — React, TypeScript, one origin, no CORS. Submits wound-healing, metabolic and cosmetic runs; renders all three |
| **Deployment** | `deploy/` — three containers, only the web one publishes a port |

[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) explains how they fit together and what you can leave
out.

---

## What is optional

The core has **no hard dependency** on Google Cloud, on a GPU, or on any copyleft library. Each is
an addition, and each announces itself when missing rather than failing obscurely.

| Leave out | Install with | Without it |
|---|---|---|
| Google Cloud | `pip install -e '.[gcp]'` | Local paths work normally; a `gs://` path raises an error naming the fix |
| `propy3` (GPL-2.0-only) | `pip install -e '.[aggregation]'` | The aggregation screen reports `not_screened` — never a silent pass |
| `s4pred` (GPL-3.0) | [set it up yourself](CONTRIBUTING.md#setting-up-s4pred-optional-gpl-30) | The secondary-structure screen reports itself unavailable and the verdict flags `not_screened` |
| A GPU | — | Runs on CPU, slowly. ESMFold in stage 7 dominates |
| `pymmseqs` (MIT; runs MMseqs2, MIT) | `requirements.txt`, on Linux and macOS only (no Windows build) | The food pipeline gives every protein its own cluster, so the per-family cap does less, and each protein's `cluster_source` in the run's `proteins.jsonl` says so |

Both copyleft packages are optional on purpose. See [docs/LICENSING.md](docs/LICENSING.md).

---

## Model weights

**Not in this repository.** `model_store/<predictor>/` holds code and a model card;
`model_store/model_weights/` is gitignored and populated at run time from wherever
`VERTEX_MODEL_STORE` points.

How outside users obtain them is **not yet settled**. Weights carry their own terms, including
those of the upstream models they derive from (ESM-2, ESMFold, ProtGPT2). **All 16 predictors now
ship a model card** describing architecture, features and test metrics.
Tracked in [docs/LICENSING.md](docs/LICENSING.md).

---

## What this platform will not answer

Stated plainly because the interface states it too:

- **Pathogens other than *E. coli*, *S. aureus* and *P. aeruginosa*.** A pathogen outside that list
  is skipped, not scored — it is not an error and produces no warning in the results.
- **Peptides shorter than 6 or longer than 50 residues.** Refused rather than scored out of domain.
- **Wound contexts and desired functions outside the API's vocabularies.** Note that the 32 example
  briefs in `data/briefs/` use many terms it rejects — see
  [docs/BRIEF_VALIDITY.md](docs/BRIEF_VALIDITY.md).
- **Which models produced a given result.** No run carries a model identity.
- **Whether a candidate works.** That is what a laboratory is for.

---

## Known issues

Open and documented rather than discovered later:

- The biofilm model scores 13 pathogens while a brief may request 3, and `antibiofilm` is a valid
  generation tag but not a valid desired function — [docs/BRIEF_VALIDITY.md](docs/BRIEF_VALIDITY.md)
- `status` is the worker's own self-report and can be stale — a dead worker leaves it reading
  `"running"` or `"pending"`. The API now also returns **`run_state`**, which reconciles it with
  the live Vertex state; that is the field to show a user —
  [API_SPECIFICATION.md](API_SPECIFICATION.md)
- `s4pred` is optional and not vendored (GPL-3.0). The screen it powers reports itself
  unavailable; [CONTRIBUTING.md](CONTRIBUTING.md#setting-up-s4pred-optional-gpl-30) has the setup
  if you want it
- Stage 7's pathway model reports **P(activator)**, not P(involved), and at the shipped threshold
  of 0.5 the activated and inhibited bands meet — so every pathway gets a direction and a 0.501
  coin flip reads as a definite call — [docs/BASELINE.md](docs/BASELINE.md)
- **GIPR potency is returned but is not usable for ranking.** Leave-one-cluster-out R² is
  −0.108 — worse than always predicting the training mean — on 55 labels against 271 for GLP1R.
  The values are flagged (`potency_unreliable_receptors`, shown in the app before a run is
  submitted) and they **still count toward the gates and the ranking score** —
  [docs/LIMITATIONS.md](docs/LIMITATIONS.md)
- **Censored labels are mixed into the metabolic training data.** `EC50_T*` carries sentinel
  "no measurable activity" values at pEC50 exactly 4.0, 5.0 and 6.0 — 7% of GIPR's 56 labels sit
  at 4.0, nearly three standard deviations below its mean. This may be part of why GIPR's R² is
  negative, which would make it cheaper to fix than it looks —
  [docs/LIMITATIONS.md](docs/LIMITATIONS.md)
- The `EC50_T*` columns in the source CSV are **picomolar**, not nanomolar. No shipped code reads
  them, but anyone retraining from the raw column rather than `EC50_LOG_T*` would be out by
  exactly 1000× — [docs/LIMITATIONS.md](docs/LIMITATIONS.md)
- **No worker image is built in CI.** The `images` job builds the API, accounts and web images;
  the three `src/backend/worker_*/Dockerfile` are built and pushed by hand, so a broken one
  surfaces when a Vertex job fails — [docs/DEVOPS_HANDOVER.md](docs/DEVOPS_HANDOVER.md)
- The unimplemented stage directories (s10, s12–s14) have no tests. Every implemented stage —
  s01 through s09 and s11 — now does

---

## Documentation

| | |
|---|---|
| [ARCHITECTURE.md](docs/ARCHITECTURE.md) | How the pieces fit, what is optional |
| [DEPLOYMENT.md](docs/DEPLOYMENT.md) | Running the stack, locally and on a VM |
| [LICENSING.md](docs/LICENSING.md) | Apache-2.0, the copyleft optionals, model weights |
| [CONTRIBUTING.md](CONTRIBUTING.md) | Setup, tests, how changes are reviewed |
| [API_SPECIFICATION.md](API_SPECIFICATION.md) | The job API's endpoints |
| [BASELINE.md](docs/BASELINE.md) | Measured test baseline and the defects behind it |
| [WEB_WALKTHROUGH.md](docs/WEB_WALKTHROUGH.md) | Every page, with screenshots |
| [FRONTEND_DEV.md](docs/FRONTEND_DEV.md) | Running and testing the web app locally, and the generated-types workflow |
| [DEVOPS_HANDOVER.md](docs/DEVOPS_HANDOVER.md) | What a platform team asks for, and where each item actually stands |
| [LIMITATIONS.md](docs/LIMITATIONS.md) | What the models cannot tell you, and the open questions for their owner |
| [REVIEW_LOG.md](docs/REVIEW_LOG.md) | Queries raised in review, what was found, why it was missed |
| [PATHWAY_THRESHOLD.md](docs/PATHWAY_THRESHOLD.md) | For the model owner: the one open modelling decision |
| [HISTORY_SCAN.md](docs/HISTORY_SCAN.md) | Pre-publication scan of the git history, and what it found |
| [MAINTAINING.md](docs/MAINTAINING.md) | For maintainers: triage, releases, and what goes wrong |
| [REPO_CONFIGURATION.md](docs/REPO_CONFIGURATION.md) | Every GitHub setting applied, and why — reusable for another repo |

---

## Licence

Apache-2.0 — see [LICENSE](LICENSE) and [NOTICE](NOTICE). Model weights are **not** covered by it.
