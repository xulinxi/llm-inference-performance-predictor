"""Why did the model predict this time?  Per-prediction explanations.

Both shipped models end in gradient-boosted trees that work on a log scale, so
their prediction is a product of factors:

    time-to-first-token = exp(bias) * exp(c_1) * ... * exp(c_n)
    latency             = mechanistic formula * exp(bias) * exp(c_1) * ... * exp(c_n)

The contributions c_i are exact SHAP values of the trees (XGBoost computes them
itself with ``pred_contribs=True``; no extra library is needed).  A factor of
1.10 means "this feature makes the prediction 10 % longer than the average
training request would suggest".  For latency, the mechanistic formula is
additionally split into its four physical terms, in milliseconds.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.compose import TransformedTargetRegressor

from .modeling import HybridRegressor, MechanisticRegressor, WithoutColumns

MECHANISTIC_TERMS = ["fixed cost", "reading the prompts", "decoding steps", "writing the tokens"]


def _tree_contributions(regressor, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """SHAP values (rows x features) and bias of a fitted XGBRegressor, on its own (log) scale."""
    raw = regressor.get_booster().predict(xgb.DMatrix(X), pred_contribs=True)
    return raw[:, :-1], raw[:, -1]


def _factors(names: list[str], contributions: np.ndarray, values: pd.Series) -> list[dict]:
    order = np.argsort(-np.abs(contributions))
    return [{"feature": names[i], "value": float(values.get(names[i], np.nan)),
             "factor": float(np.exp(contributions[i]))} for i in order]


def mechanistic_terms(model: MechanisticRegressor, X: pd.DataFrame) -> np.ndarray:
    """Milliseconds per physical term (rows x 4) of the global mechanistic formula."""
    terms = model._global_terms(X) * model.global_coef_           # 7 columns: 1, p, d, w, p*gb, d*gb, w*gb
    return np.column_stack([terms[:, 0], terms[:, 1] + terms[:, 4], terms[:, 2] + terms[:, 5],
                            terms[:, 3] + terms[:, 6]])


def explain(model, X: pd.DataFrame) -> list[dict]:
    """One explanation per row of the feature frame `X` for a model built by `perf_predictor.modeling`.

    Every explanation multiplies out to the model's own prediction:
    ``baseline_ms * prod(factor) == prediction_ms`` (checked in the tests).
    """
    if isinstance(model, WithoutColumns):     # explain the wrapped model on the columns it sees
        return explain(model.model_, model.visible(X))
    if isinstance(model, HybridRegressor):
        baseline = model.base_.predict(X)
        booster_input = model._booster_input(X, baseline)
        contributions, bias = _tree_contributions(model.booster_, booster_input)
        names = list(booster_input.columns)
        parts = mechanistic_terms(model.base_, X) if not model.base_.model_coef_ else None
        out = []
        for i in range(len(X)):
            start = float(baseline[i] * np.exp(bias[i]))
            item = {
                "kind": "mechanistic formula x learned correction",
                "prediction_ms": float(start * np.exp(contributions[i].sum())),
                "baseline_ms": start,
                "baseline_meaning": "the mechanistic formula for this request, times the average correction",
                "factors": _factors(names, contributions[i], booster_input.iloc[i]),
            }
            if parts is not None:
                item["mechanistic_ms"] = {"total": float(baseline[i]),
                                          **{n: float(v) for n, v in zip(MECHANISTIC_TERMS, parts[i], strict=True)}}
            out.append(item)
        return out
    if isinstance(model, TransformedTargetRegressor) and hasattr(model.regressor_, "get_booster"):
        contributions, bias = _tree_contributions(model.regressor_, X)
        names = list(X.columns)
        return [{
            "kind": "gradient-boosted trees on a log scale",
            "prediction_ms": float(np.exp(bias[i] + contributions[i].sum())),
            "baseline_ms": float(np.exp(bias[i])),
            "baseline_meaning": "the typical (geometric mean) value over the training requests",
            "factors": _factors(names, contributions[i], X.iloc[i]),
        } for i in range(len(X))]
    raise TypeError(f"no explanation available for a model of type {type(model).__name__}")


def global_importance(model, X: pd.DataFrame) -> list[dict]:
    """Mean absolute log-contribution per feature over the rows of `X`, largest first."""
    rows = explain(model, X)
    names = [f["feature"] for f in rows[0]["factors"]]
    total = dict.fromkeys(names, 0.0)
    for row in rows:
        for factor in row["factors"]:
            total[factor["feature"]] += abs(np.log(factor["factor"]))
    ranked = sorted(total.items(), key=lambda item: -item[1])
    return [{"feature": name, "mean_abs_log_factor": value / len(rows)} for name, value in ranked]
