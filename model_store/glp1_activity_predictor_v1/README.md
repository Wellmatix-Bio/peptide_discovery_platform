# glp1_activity_predictor_v1

Scores how likely a short peptide is to raise GLP-1 secretion in an assay, from sequence alone. **Not validated:** see Status.

- **Output:** `p_glp1`, the model's probability of GLP-1 activity (not calibrated); `p_min` and `p_max`, the lowest and highest of the individual estimates behind it; `n_models`.
- **Weights:** kept outside the repository, in the model store under `glp1_activity_predictor_v1/`. They are not committed to git.
- **Input:** 20 uppercase standard amino acids. Any length is scored; `applicability(length)` says 3-12.7 residues in domain, up to 29 limited, otherwise out of domain.

```python
from model_store.glp1_activity_predictor_v1 import Glp1ActivityPredictor

pred = Glp1ActivityPredictor()
pred.predict_proba_batch(sequences, feature_extractor)   # list[float], P(GLP-1 activity)
pred.predict_batch(sequences, feature_extractor)         # list of {"p_glp1", "p_min", "p_max", "n_models"}
```

## Status

It feeds the GLP-1 gate and one ranking objective of the food pipeline.

It was trained on a small set of labelled peptides, so the uncertainty of its performance is wide. It has not been compared with simple baselines (peptide length, food source) under the same validation, and earlier work found that a comparable sequence-only model was not clearly better than those baselines when whole studies were held out.

`p_glp1` is not calibrated, and the spread between `p_min` and `p_max` is not a confidence interval. It was trained on cell-based secretion assays of peptides, not on foods or mixtures.
