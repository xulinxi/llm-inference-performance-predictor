"""Evaluation of a trained model on the held-out request shapes, with its uncertainty.

The test set has about a thousand rows but only 36 independent units: every request shape was
measured on every model file, and the errors of one shape are correlated.  Intervals are therefore
bootstrapped over request shapes, not over rows.

The model file that is shipped cannot be scored on those shapes: train.py fits it on all data, test
shapes included, after it has computed the reported errors with a fit on the training shapes only.
`evaluate_config` repeats that second fit, with the model family and hyper-parameters stored in the
model file, so its numbers are the ones train.py reported, now per request shape.

An "evaluation" is a small JSON-able dict: which test rows were scored (`test_set`) and the error of
each request shape (`ape_by_shape`).  Two evaluations with the same `test_set` can be compared shape
by shape, which is what scripts/release_gate.py does.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .data import load_modeling_table
from .features import make_feature_frame
from .modeling import ape, build_model, split_train_test

TARGETS = ["latency_ms", "ttft_ms"]
N_BOOTSTRAP = 2000


def test_set_fingerprint(test: pd.DataFrame) -> dict:
    """Number of rows and shapes, and a hash of which batches they are and what was measured."""
    lines = sorted(f"{row.model_file}|{row.shape_id}|{row.latency_ms:.2f}|{row.ttft_ms:.2f}"
                   for row in test.itertuples())
    return {"rows": len(test), "shapes": int(test["shape_id"].nunique()),
            "sha256": hashlib.sha256("\n".join(lines).encode()).hexdigest()[:16]}


def evaluate_config(config: dict, table: pd.DataFrame | None = None, n_jobs: int = 4) -> dict:
    """Fit the configured model of each target on the training shapes and score it on the test shapes.

    `config` is the "targets" block of model_config.json, as stored in a model file.
    """
    table = (load_modeling_table() if table is None else table).reset_index(drop=True)
    train_rows, test_rows = split_train_test(table)
    features = make_feature_frame(table)
    test = table.iloc[test_rows]
    by_shape = {}
    for target in TARGETS:
        model = build_model(config[target]["model"], config[target]["params"], n_jobs, target)
        model.fit(features.iloc[train_rows], table[target].to_numpy(dtype=float)[train_rows])
        errors = pd.Series(ape(test[target].to_numpy(dtype=float), model.predict(features.iloc[test_rows])))
        grouped = errors.groupby(test["shape_id"].to_numpy())
        by_shape[target] = {str(shape): {"n": int(len(group)), "mean_ape": float(group.mean())}
                            for shape, group in grouped}
    return {"test_set": test_set_fingerprint(test), "ape_by_shape": by_shape}


def evaluate_artifact(path: str | Path) -> dict:
    """Per-shape test errors of the configuration a model file (written by train.py) was trained with."""
    return evaluate_config(joblib.load(path)["model_config"])


def _resampled_means(values: np.ndarray, weights: np.ndarray, seed: int = 0) -> np.ndarray:
    """Weighted mean of `values` in N_BOOTSTRAP resamples of the shapes (rows of `values`)."""
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(values), size=(N_BOOTSTRAP, len(values)))
    return (values[draws] * weights[draws]).sum(axis=1) / weights[draws].sum(axis=1)


def _vectors(evaluation: dict, target: str, shapes: list[str] | None = None) -> tuple[np.ndarray, np.ndarray, list[str]]:
    by_shape = evaluation["ape_by_shape"][target]
    shapes = sorted(by_shape) if shapes is None else shapes
    return (np.array([by_shape[s]["mean_ape"] for s in shapes]),
            np.array([by_shape[s]["n"] for s in shapes], dtype=float), shapes)


def summarize(evaluation: dict) -> dict:
    """MAPE per target with a 95 % interval from a bootstrap over request shapes."""
    summary = {}
    for target in TARGETS:
        values, weights, _ = _vectors(evaluation, target)
        low, high = np.percentile(_resampled_means(values, weights), [2.5, 97.5])
        summary[target] = {"mape": float((values * weights).sum() / weights.sum()), "ci95": [float(low), float(high)]}
    return summary


def paired_difference(candidate: dict, baseline: dict) -> dict:
    """Candidate MAPE minus baseline MAPE per target, in percentage points, with a 95 % interval.

    Both evaluations must cover the same test rows.  The same shapes are drawn for both models in
    every resample, so the interval is that of the difference and is much narrower than the two
    separate intervals: most of the variation between shapes is shared by the two models.
    """
    if candidate["test_set"] != baseline["test_set"]:
        raise ValueError("the two evaluations cover different test rows")
    result = {}
    for target in TARGETS:
        new, weights, shapes = _vectors(candidate, target)
        old, _, _ = _vectors(baseline, target, shapes)
        low, high = np.percentile(_resampled_means(new - old, weights), [2.5, 97.5])
        result[target] = {"baseline_mape": float((old * weights).sum() / weights.sum()),
                          "candidate_mape": float((new * weights).sum() / weights.sum()),
                          "difference": float(((new - old) * weights).sum() / weights.sum()),
                          "ci95": [float(low), float(high)]}
    return result
