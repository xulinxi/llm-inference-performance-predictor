"""Models, metrics and validation helpers used by the notebook and by train.py.

All targets are times in milliseconds that span three orders of magnitude, so
every model is trained and judged on *relative* error: a 50 ms miss matters
for a 100 ms request and is irrelevant for a 10 s one.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import nnls
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor

from .features import OUTPUT_LENGTH_FEATURES, TARGETS_BLIND_TO_OUTPUT_LENGTH

RANDOM_STATE = 42


# --------------------------------------------------------------------------- metrics

def ape(y_true, y_pred) -> np.ndarray:
    """Absolute percentage error of every prediction."""
    y_true, y_pred = np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)
    return np.abs(y_pred - y_true) / y_true * 100.0


def evaluate(y_true, y_pred) -> dict[str, float]:
    """Relative-error metrics, all in percent except RMSLE."""
    errors = ape(y_true, y_pred)
    log_ratio = np.log(np.maximum(np.asarray(y_pred, dtype=float), 1e-9) / np.asarray(y_true, dtype=float))
    return {
        "mape": float(errors.mean()),
        "median_ape": float(np.median(errors)),
        "p90_ape": float(np.quantile(errors, 0.9)),
        "within_20pct": float((errors <= 20).mean() * 100),
        "rmsle": float(np.sqrt(np.mean(log_ratio**2))),
    }


# --------------------------------------------------------------------------- validation

def grouped_folds(groups, n_splits: int = 5) -> list[tuple[np.ndarray, np.ndarray]]:
    """K-fold split that keeps all rows of a group (e.g. a request shape) in the same fold."""
    groups = np.asarray(groups)
    n_splits = min(n_splits, len(np.unique(groups)))
    placeholder = np.zeros(len(groups))
    return list(GroupKFold(n_splits=n_splits).split(placeholder, placeholder, groups))


def split_train_test(batches: pd.DataFrame, test_set: str = "extra2", test_fraction: float = 0.25,
                     seed: int = RANDOM_STATE) -> tuple[np.ndarray, np.ndarray]:
    """Row positions of the training and the test part, split by request shape.

    The third benchmark pass used its own set of request shapes (`shape_set` ==
    "extra2"), drawn with a different random seed and including two concurrency
    levels (3 and 6) that never occur in the other passes.  Those shapes are the
    test set.  If that pass is missing, a random quarter of the shapes is held out
    instead.  Either way no request shape is on both sides.
    """
    shape_set = batches["shape_set"].to_numpy()
    if (shape_set == test_set).any():
        is_test = shape_set == test_set
    else:
        shapes = np.sort(batches["shape_id"].unique())
        rng = np.random.default_rng(seed)
        test_shapes = rng.choice(shapes, size=max(1, int(round(len(shapes) * test_fraction))), replace=False)
        is_test = batches["shape_id"].isin(test_shapes).to_numpy()
    return np.flatnonzero(~is_test), np.flatnonzero(is_test)


def cv_predict(model, X: pd.DataFrame, y, folds) -> np.ndarray:
    """Out-of-fold predictions: every row is predicted by a model that never saw its group."""
    y = np.asarray(y, dtype=float)
    pred = np.full(len(y), np.nan)
    for train_idx, test_idx in folds:
        fitted = clone(model).fit(X.iloc[train_idx], y[train_idx])
        pred[test_idx] = fitted.predict(X.iloc[test_idx])
    return pred


# --------------------------------------------------------------------------- models

def log_target(regressor) -> TransformedTargetRegressor:
    """Train `regressor` on log(time) and return predictions on the original scale."""
    return TransformedTargetRegressor(regressor=regressor, func=np.log, inverse_func=np.exp)


def make_ridge(alpha: float = 1.0) -> TransformedTargetRegressor:
    """Linear model in log-log space: log(time) = sum of weights x log(feature)."""
    return log_target(make_pipeline(
        FunctionTransformer(np.log, feature_names_out="one-to-one"), StandardScaler(), Ridge(alpha=alpha)
    ))


def make_tree(max_depth: int | None = 10, min_samples_leaf: int = 2) -> TransformedTargetRegressor:
    return log_target(DecisionTreeRegressor(
        max_depth=max_depth, min_samples_leaf=min_samples_leaf, random_state=RANDOM_STATE
    ))


def make_forest(n_estimators: int = 300, max_depth: int | None = None, min_samples_leaf: int = 1,
                max_features: float | str = 0.5, n_jobs: int = 4) -> TransformedTargetRegressor:
    return log_target(RandomForestRegressor(
        n_estimators=n_estimators, max_depth=max_depth, min_samples_leaf=min_samples_leaf,
        max_features=max_features, n_jobs=n_jobs, random_state=RANDOM_STATE,
    ))


def make_xgb(n_estimators: int = 600, learning_rate: float = 0.05, max_depth: int = 5,
             min_child_weight: float = 2, subsample: float = 0.9, colsample_bytree: float = 0.9,
             reg_lambda: float = 1.0, n_jobs: int = 4, **extra) -> XGBRegressor:
    """Plain XGBoost regressor (wrap it in `log_target` to model log(time))."""
    return XGBRegressor(
        n_estimators=n_estimators, learning_rate=learning_rate, max_depth=max_depth,
        min_child_weight=min_child_weight, subsample=subsample, colsample_bytree=colsample_bytree,
        reg_lambda=reg_lambda, n_jobs=n_jobs, random_state=RANDOM_STATE, **extra,
    )


class MechanisticRegressor(RegressorMixin, BaseEstimator):
    """A small physics-style model of the inference server.

        time = b0 + b1 * prompt tokens read + b2 * decoding steps + b3 * tokens written   (all b >= 0)

    * ``per_model=False``: one set of weights for all models; every term also
      appears multiplied by the model size, so bigger models get proportionally
      slower.
    * ``per_model=True``: separate weights for every model file seen in training
      (a "calibration" of that file).  A model file that was never seen falls
      back to the global weights.

    The weights are fitted with non-negative least squares on *relative* errors.
    """

    def __init__(self, per_model: bool = False, min_rows: int = 12, output_terms: bool = True):
        self.per_model = per_model
        self.min_rows = min_rows
        self.output_terms = output_terms   # False: no decoding and writing terms (their weights stay 0)

    def _local_terms(self, X: pd.DataFrame) -> np.ndarray:
        nothing = np.zeros(len(X))
        return np.column_stack([
            np.ones(len(X)), X["batch_prompt_tokens"],
            X["output_tokens"] if self.output_terms else nothing,
            X["batch_output_tokens"] if self.output_terms else nothing,
        ]).astype(float)

    def _global_terms(self, X: pd.DataFrame) -> np.ndarray:
        local = self._local_terms(X)
        return np.column_stack([local, local[:, 1:] * X[["model_gb"]].to_numpy(dtype=float)])

    @staticmethod
    def _keys(X: pd.DataFrame) -> np.ndarray:
        """Identify a model file by (parameters, bits per weight)."""
        return (X["n_params_m"].round(1).astype(str) + "|" + X["bits_per_weight"].round(2).astype(str)).to_numpy()

    @staticmethod
    def _fit_nnls(terms: np.ndarray, y: np.ndarray) -> np.ndarray:
        weights = 1.0 / y  # minimise squared *relative* error
        coef, _ = nnls(terms * weights[:, None], y * weights)
        return coef

    def fit(self, X: pd.DataFrame, y):
        y = np.asarray(y, dtype=float)
        self.global_coef_ = self._fit_nnls(self._global_terms(X), y)
        self.model_coef_: dict[str, np.ndarray] = {}
        if self.per_model:
            keys, local = self._keys(X), self._local_terms(X)
            for key in np.unique(keys):
                rows = keys == key
                if rows.sum() >= self.min_rows:
                    self.model_coef_[key] = self._fit_nnls(local[rows], y[rows])
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        pred = self._global_terms(X) @ self.global_coef_
        if self.model_coef_:
            keys, local = self._keys(X), self._local_terms(X)
            for key, coef in self.model_coef_.items():
                rows = keys == key
                if rows.any():
                    pred[rows] = local[rows] @ coef
        return np.maximum(pred, 1e-3)


class HybridRegressor(RegressorMixin, BaseEstimator):
    """Physics first, machine learning for what physics misses.

        prediction = mechanistic_model(X) * exp(booster(X))

    The gradient-boosted trees only have to learn a correction factor around 1,
    which is a much easier target than the raw time.
    """

    def __init__(self, base=None, booster=None):
        self.base = base
        self.booster = booster

    def fit(self, X: pd.DataFrame, y):
        y = np.asarray(y, dtype=float)
        self.base_ = clone(self.base) if self.base is not None else MechanisticRegressor()
        self.base_.fit(X, y)
        baseline = self.base_.predict(X)
        self.booster_ = clone(self.booster) if self.booster is not None else make_xgb()
        self.booster_.fit(self._booster_input(X, baseline), np.log(y / baseline))
        return self

    @staticmethod
    def _booster_input(X: pd.DataFrame, baseline: np.ndarray) -> pd.DataFrame:
        return X.assign(log_baseline=np.log(baseline))

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        baseline = self.base_.predict(X)
        return baseline * np.exp(self.booster_.predict(self._booster_input(X, baseline)))


class WithoutColumns(RegressorMixin, BaseEstimator):
    """`model`, trained and asked without the named columns.

    Callers keep passing the full feature frame; the columns are dropped here, so the wrapped model
    cannot use them by construction.  Fitted attributes of the wrapped model (``regressor_``,
    ``global_coef_``, ...) can be read through the wrapper.
    """

    def __init__(self, model=None, columns: tuple[str, ...] = ()):
        self.model = model
        self.columns = columns

    def visible(self, X: pd.DataFrame) -> pd.DataFrame:
        return X.drop(columns=list(self.columns), errors="ignore")

    def fit(self, X: pd.DataFrame, y):
        self.model_ = clone(self.model).fit(self.visible(X), y)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.model_.predict(self.visible(X))

    def __getattr__(self, name: str):
        fitted = self.__dict__.get("model_")
        if fitted is None or name.startswith("__"):
            raise AttributeError(name)
        return getattr(fitted, name)


# --------------------------------------------------------------------------- registry

# One place that says what a model name means.  The notebook selects a name and
# its hyper-parameters, writes them to model_config.json, and train.py builds
# exactly that model again from the same registry.
MODEL_BUILDERS = {
    "ridge (log-log)": lambda params, n_jobs: make_ridge(**params),
    "mechanistic, global": lambda params, n_jobs: MechanisticRegressor(per_model=False),
    "mechanistic, per model": lambda params, n_jobs: MechanisticRegressor(per_model=True),
    "decision tree": lambda params, n_jobs: make_tree(**params),
    "random forest": lambda params, n_jobs: make_forest(n_jobs=n_jobs, **params),
    "xgboost": lambda params, n_jobs: log_target(make_xgb(n_jobs=n_jobs, **params)),
    "hybrid (mechanistic x xgboost)": lambda params, n_jobs: HybridRegressor(
        base=MechanisticRegressor(per_model=False), booster=make_xgb(n_jobs=n_jobs, **params)),
    "hybrid, per-model base": lambda params, n_jobs: HybridRegressor(
        base=MechanisticRegressor(per_model=True), booster=make_xgb(n_jobs=n_jobs, **params)),
}


def build_model(name: str, params: dict | None = None, n_jobs: int = 4, target: str | None = None):
    """An untrained model of the named family with the given hyper-parameters.

    For a target that cannot depend on the output length (features.TARGETS_BLIND_TO_OUTPUT_LENGTH)
    the model is built without the features that involve it: the columns are dropped, and the
    mechanistic formula loses its decoding and writing terms.
    """
    if name not in MODEL_BUILDERS:
        raise KeyError(f"unknown model '{name}', choose one of {sorted(MODEL_BUILDERS)}")
    model = MODEL_BUILDERS[name](dict(params or {}), n_jobs)
    if target not in TARGETS_BLIND_TO_OUTPUT_LENGTH:
        return model
    if isinstance(model, MechanisticRegressor):
        model.set_params(output_terms=False)
    elif isinstance(model, HybridRegressor):
        model.base.set_params(output_terms=False)
    return WithoutColumns(model, tuple(OUTPUT_LENGTH_FEATURES))


def candidate_models(n_jobs: int = 4, target: str | None = None) -> dict[str, object]:
    """Every model family with its default settings (the starting point of the comparison)."""
    return {name: build_model(name, n_jobs=n_jobs, target=target) for name in MODEL_BUILDERS}
