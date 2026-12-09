# glp1_activity_predictor_v1

Scores how likely a short peptide is to raise GLP-1 secretion in an assay, from sequence alone. **Not validated:** see Status.

- **Output:** `p_glp1`, the mean over 71 models of each one's probability (not calibrated); `p_min` and `p_max`, the lowest and highest of those 71; `n_models`.
- **How:** ESM2-150M mean embedding (640-d) -> each model's own scaler -> Linear 640->128 -> BatchNorm -> ReLU -> logistic regression (C=1). The trunk was trained on two tasks, GLP-1 (loss weight 2) and CCK as an auxiliary task (weight 1). The 71 models are the folds of a leave-one-family-out run: each was trained without one peptide family. They are averaged, not selected.
- **Weights:** `model_store/model_weights/glp1_activity_predictor_v1/` (a junction to `D:\AI Peptide Discovery Platform\Models\model_weights\glp1_activity_predictor_v1`): `lofo_ensemble.pt` (the 71 models as stacked tensors, loaded with `weights_only=True`) and `ensemble.json` (provenance and the SHA-256 of each source file).
- **Input:** 20 uppercase standard amino acids. Any length is scored; `applicability(length)` says 3-12.7 residues in domain, up to 29 limited, otherwise out of domain (the GLP-1 training peptides span 3-29).

```python
from model_store.glp1_activity_predictor_v1 import Glp1ActivityPredictor

pred = Glp1ActivityPredictor()
pred.predict_proba_batch(sequences, feature_extractor)   # list[float], P(GLP-1 activity)
pred.predict_batch(sequences, feature_extractor)         # list of {"p_glp1", "p_min", "p_max", "n_models"}
```

## Training data and performance

162 unique peptides, 3-50 residues: 107 with a GLP-1 label (57% positive; label 1 = at least one recorded qualifying assay shows a significant increase), 120 with a CCK label (45% positive), 65 in both. Peptides are grouped into 71 families (median 1 peptide, 57 single-peptide families, largest 9); the 55 CCK-only peptides are always training data.

Pooled out-of-fold results of the shipped setting (GLP-1 weight 2, logistic regression C=1), each +- the standard deviation over 1000 family-bootstrap replicates: AUROC 0.701 +- 0.06, AUPRC 0.79 +- 0.064, MCC 0.305 +- 0.113. The 71 models themselves are the ones scored; **the averaged ensemble was not cross-validated**.

The notebook's own comment names the single-task control (GLP-1 only, AUROC 0.717) as the best setting, but its `BEST_SETTINGS` and the cached models use the multi-task weight 2. The weights here are the cached ones.

## Status

Not validated, and not used in any ranking. The Phase 1 evidence report (section 5) found that an ESM2 + logistic regression GLP-1 model reached AUROC about 0.68 under homology-aware validation, which was not clearly above length alone (0.65), far below source alone (0.90), and 0.45 when whole studies were held out. This model has not been compared with those baselines under the same validation, and with 107 labelled peptides the +- above is wide.

## Export

`scripts/export_glp1_activity_model.py` turns the notebook's `model_cache/training_lofo` (one scikit-learn/torch joblib per family, written by scikit-learn 1.9.1) into `lofo_ensemble.pt`. It checks every converted model against the original on random inputs (largest logit difference 2.3e-05) before writing. The 71 AAC+DPC models of the same folder are not exported.

Training code and metrics: `Models/New folder/training_lofo.ipynb`.
