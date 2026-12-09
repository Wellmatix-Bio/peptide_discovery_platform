"""The GLP-1 activity adapter: the real weights with a fake embedder, so no ESM is loaded."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))

from food.c_discovery.screening import adapters  # noqa: E402
from food.c_discovery.screening.model_registry import ScreeningModel  # noqa: E402
from model_store.glp1_activity_predictor_v1 import predictor as mod  # noqa: E402

needs_weights = pytest.mark.skipif(not (mod.MODEL_DIR / mod.WEIGHTS_FILE).exists(), reason="glp1_activity_predictor_v1 weights not present locally")


class FakeExtractor:
    def get_esm2_embedding_batch(self, sequences):
        out = []
        for s in sequences:
            rng = np.random.default_rng(int(hashlib.sha256(s.encode()).hexdigest()[:8], 16))
            out.append(SimpleNamespace(hidden_states=rng.normal(size=(len(s) + 2, mod.ESM_DIM)).astype(np.float32)))
        return out


SEQS = ["GWK", "HAEGTFTSDV", "HAEGTFTSDVSSYLEGQAAKEFIAWLVKGRG"]


@pytest.fixture(autouse=True)
def no_download(monkeypatch):
    monkeypatch.setattr(mod, "sync_model_weights", lambda code_dir: mod.MODEL_DIR)


def names(specs) -> list[str]:
    return [s[0] for s in specs]


def test_the_peptide_slots_run_the_glp1_model_as_an_activity_objective():
    assert names(adapters.SLOTS)[-1] == "glp1_activity" and {n: o for n, o, *_ in adapters.SLOTS}["glp1_activity"] == "activity"


@needs_weights
def test_the_adapter_follows_the_screening_contract():
    slot = ScreeningModel("glp1_activity", {"objective": "activity"})
    slot.load_with(lambda: adapters.Glp1Activity(FakeExtractor()))
    assert slot.status == "ready"
    out = slot.predict(SEQS)  # also checks the score range and the applicability names
    assert set(out) == set(SEQS)
    for s, r in out.items():
        assert r["output"] == r["score"] and 0 <= r["score"] <= 1  # a higher output is the favourable one: no inversion
        assert r["label"] == ("predicted_active" if r["output"] >= 0.5 else "predicted_inactive")
        assert "predicted, not measured" in r["detail"]
    assert [out[s]["applicability"] for s in SEQS] == ["in_domain", "in_domain", "out_of_domain"]  # 3, 10 and 31 residues
