import numpy as np

from perf_predictor.features import ALL_FEATURES, make_feature_frame
from perf_predictor.modeling import (
    MODEL_BUILDERS,
    HybridRegressor,
    MechanisticRegressor,
    build_model,
    cv_predict,
    evaluate,
    grouped_folds,
    make_ridge,
    make_xgb,
    split_train_test,
)


def test_metrics_on_a_known_case():
    metrics = evaluate([100.0, 200.0], [110.0, 150.0])
    assert metrics["mape"] == 17.5            # mean of 10 % and 25 %
    assert metrics["within_20pct"] == 50.0


def test_grouped_folds_never_split_a_group():
    groups = np.repeat(np.arange(10), 3)
    for train_idx, test_idx in grouped_folds(groups, n_splits=5):
        assert not set(groups[train_idx]) & set(groups[test_idx])


def test_train_test_split_holds_out_whole_request_shapes(synthetic_batches):
    train_idx, test_idx = split_train_test(synthetic_batches)
    assert set(synthetic_batches["shape_set"].iloc[test_idx]) == {"extra2"}
    assert not set(synthetic_batches["shape_id"].iloc[train_idx]) & set(synthetic_batches["shape_id"].iloc[test_idx])
    # without the dedicated test set, a random quarter of the shapes is held out instead
    no_extra = synthetic_batches.assign(shape_set="core")
    train_idx, test_idx = split_train_test(no_extra)
    assert 0 < len(test_idx) < len(train_idx)
    assert not set(no_extra["shape_id"].iloc[train_idx]) & set(no_extra["shape_id"].iloc[test_idx])


def test_mechanistic_model_recovers_a_latency_that_follows_its_formula(synthetic_batches):
    X, y = make_feature_frame(synthetic_batches), synthetic_batches["latency_ms"].to_numpy()
    folds = grouped_folds(synthetic_batches["shape_id"], n_splits=4)
    for per_model in (False, True):
        pred = cv_predict(MechanisticRegressor(per_model=per_model), X, y, folds)
        assert evaluate(y, pred)["mape"] < 0.5


def test_per_model_weights_fall_back_to_global_ones_for_an_unseen_model(synthetic_batches):
    X, y = make_feature_frame(synthetic_batches), synthetic_batches["latency_ms"].to_numpy()
    unseen = (synthetic_batches["model_file"] == "large-q4.gguf").to_numpy()
    model = MechanisticRegressor(per_model=True).fit(X[~unseen], y[~unseen])
    assert len(model.model_coef_) == 2
    pred = model.predict(X[unseen])
    assert np.all(pred > 0)
    assert evaluate(y[unseen], pred)["mape"] < 1.0   # the formula scales with model size, so it extrapolates


def test_hybrid_and_ridge_models_fit_and_predict_positive_times(synthetic_batches):
    X, y = make_feature_frame(synthetic_batches), synthetic_batches["latency_ms"].to_numpy()
    for model in (HybridRegressor(booster=make_xgb(n_estimators=30, n_jobs=1)), make_ridge()):
        pred = model.fit(X, y).predict(X)
        assert pred.shape == y.shape
        assert np.all(pred > 0)
    assert list(X.columns) == ALL_FEATURES


def test_every_registered_model_can_be_built_trained_and_used(synthetic_batches):
    X, y = make_feature_frame(synthetic_batches), synthetic_batches["latency_ms"].to_numpy()
    small = {"xgboost": {"n_estimators": 20}, "hybrid (mechanistic x xgboost)": {"n_estimators": 20},
             "hybrid, per-model base": {"n_estimators": 20}, "random forest": {"n_estimators": 20}}
    for name in MODEL_BUILDERS:
        pred = build_model(name, small.get(name), n_jobs=1).fit(X, y).predict(X)
        assert np.all(np.isfinite(pred)) and np.all(pred > 0), name


def test_unknown_model_name_is_rejected():
    import pytest
    with pytest.raises(KeyError):
        build_model("no such model")
