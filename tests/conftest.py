"""Shared test helpers: a tiny synthetic benchmark that follows a known formula."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

MODEL_FILES = {
    # name: (parameters in millions, bits per weight, layers, hidden, feed-forward, kv heads, vocabulary)
    "small-q4.gguf": (500.0, 4.9, 24, 896, 4864, 2, 150000),
    "small-q8.gguf": (500.0, 8.5, 24, 896, 4864, 2, 150000),
    "large-q4.gguf": (3000.0, 4.9, 28, 3072, 8192, 8, 128000),
}


def synthetic_latency(prompt, output, concurrency, model_gb):
    """Ground truth used by the tests: fixed cost + reading + decoding steps + writing."""
    return 20.0 + 0.3 * prompt * concurrency * model_gb + 4.0 * output * model_gb + 0.5 * output * concurrency


@pytest.fixture
def synthetic_batches() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    rows = []
    for shape_id in range(40):
        prompt, output = int(rng.integers(16, 3000)), int(rng.integers(8, 380))
        concurrency = int(rng.choice([1, 2, 4, 8]))
        for name, (params, bits, n_layer, n_embd, n_ff, n_head_kv, n_vocab) in MODEL_FILES.items():
            model_gb = params * 1e6 * bits / 8 / 1e9
            rows.append({
                "model_file": name, "shape_id": shape_id, "shape_set": "core" if shape_id < 30 else "extra2",
                "prompt_tokens": prompt, "output_tokens": output, "concurrency": concurrency,
                "n_params_m": params, "bits_per_weight": bits, "n_layer": n_layer, "n_embd": n_embd,
                "n_ff": n_ff, "n_head_kv": n_head_kv, "n_vocab": n_vocab,
                "latency_ms": synthetic_latency(prompt, output, concurrency, model_gb),
            })
    return pd.DataFrame(rows)
