"""Export the leave-one-family-out GLP-1 models of Models/New folder/training_lofo.ipynb to model_store/glp1_activity_predictor_v1's weights folder.

The notebook caches one joblib file per held-out family: the MLP trunk's state_dict, its input StandardScaler and the fitted logistic-regression head. The ESM2-150M ones (640-d input) become
one file of stacked tensors, so the platform needs no scikit-learn pickle (the cache was written by scikit-learn 1.9.1) and loads it with `torch.load(weights_only=True)`.
Each converted model is checked against the original on random inputs before anything is written.

  python scripts/export_glp1_activity_model.py "<notebook folder>/model_cache/training_lofo" "<model_weights>/glp1_activity_predictor_v1"
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import torch
import torch.nn as nn

D_IN, D_HID, HEAD = 640, 128, "LogReg C=1"
WEIGHTS_FILE = "lofo_ensemble.pt"


def original_logits(saved: dict, x: np.ndarray) -> np.ndarray:
    """What the notebook computes: scaler, trunk (Linear, BatchNorm, ReLU) in eval mode, then the head's decision function."""
    trunk = nn.Sequential(nn.Linear(D_IN, D_HID), nn.BatchNorm1d(D_HID), nn.ReLU(), nn.Dropout(0.2))
    trunk.load_state_dict(saved["trunk"])
    trunk.eval()
    with torch.no_grad():
        z = trunk(torch.tensor(saved["scaler"].transform(x), dtype=torch.float32)).numpy()
    return saved["heads"][HEAD].decision_function(z)


def main(cache_dir: Path, out_dir: Path) -> None:
    files = sorted(cache_dir.glob("*.joblib"))
    models = [(f, joblib.load(f)) for f in files]
    esm = [(f, m) for f, m in models if m["trunk"]["0.weight"].shape == (D_HID, D_IN)]
    if not esm:
        raise SystemExit(f"no {D_IN}-d model in {cache_dir}")
    if any(tuple(m["heads"]) != (HEAD,) for _, m in esm):
        raise SystemExit(f"every model must hold exactly the head '{HEAD}'")
    t = lambda name: torch.stack([m["trunk"][name].float() for _, m in esm])  # noqa: E731
    bundle = {
        "scaler_mean": torch.tensor(np.stack([m["scaler"].mean_ for _, m in esm]), dtype=torch.float32),
        "scaler_scale": torch.tensor(np.stack([m["scaler"].scale_ for _, m in esm]), dtype=torch.float32),
        "linear_weight": t("0.weight"), "linear_bias": t("0.bias"),
        "bn_weight": t("1.weight"), "bn_bias": t("1.bias"), "bn_mean": t("1.running_mean"), "bn_var": t("1.running_var"),
        "head_coef": torch.tensor(np.stack([m["heads"][HEAD].coef_[0] for _, m in esm]), dtype=torch.float32),
        "head_intercept": torch.tensor(np.stack([m["heads"][HEAD].intercept_[0] for _, m in esm]), dtype=torch.float32),
    }
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root), str(root / "src")]
    from model_store.glp1_activity_predictor_v1.predictor import ensemble_logits  # the code that will serve the weights

    x = np.random.default_rng(0).normal(size=(32, D_IN)).astype(np.float32)
    got = ensemble_logits(bundle, torch.tensor(x))
    worst = max(float(np.abs(got[i].numpy() - original_logits(m, x)).max()) for i, (_, m) in enumerate(esm))
    if worst > 1e-3:
        raise SystemExit(f"converted models differ from the originals by {worst:.2e}; nothing written")
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(bundle, out_dir / WEIGHTS_FILE)
    (out_dir / "ensemble.json").write_text(json.dumps({
        "weights_file": WEIGHTS_FILE, "n_models": len(esm), "d_in": D_IN, "d_hidden": D_HID, "head": HEAD,
        "source": "Models/New folder/training_lofo.ipynb, model_cache/training_lofo (one model per held-out family)",
        "source_files": {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f, _ in esm},
        "not_exported": f"{len(models) - len(esm)} models of the same folder with another input size (the AAC+DPC comparison)",
        "max_logit_difference_from_originals": worst,
    }, indent=2), encoding="utf-8")
    print(f"{len(esm)} models -> {out_dir / WEIGHTS_FILE} (largest difference from the originals {worst:.1e})")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
