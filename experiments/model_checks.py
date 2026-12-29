"""Three checks of what the shipped models do and do not capture.

    uv run python experiments/model_checks.py        # under a minute; writes experiments/model_checks.json

1. Tail of a batch.  The targets are means over the concurrent requests of a batch.  How much later
   than the mean does the slowest request of a batch finish, and get its first token?
2. Output length and time to first token.  The first token is produced before any output exists, so
   the output length should not matter for it, yet the model for time to first token receives the
   features that involve it.  Does it lean on them, and does it need them?
3. Spread over base models.  Test error per base model, to see whether the mean hides a weak one.

Nothing in models/ is read or written; every model here is trained inside this script.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from perf_predictor.data import load_modeling_table  # noqa: E402
from perf_predictor.features import make_feature_frame  # noqa: E402
from perf_predictor.modeling import ape, build_model, cv_predict, grouped_folds, split_train_test  # noqa: E402

RESULTS = ROOT / "experiments" / "model_checks.json"
OUTPUT_FEATURES = ["output_tokens", "batch_output_tokens", "context_tokens", "decode_work", "batch_decode_work",
                   "attention_work"]


def tail_of_a_batch(table: pd.DataFrame) -> dict:
    many = table[table["concurrency"] > 1]
    result = {"batches": int(len(many))}
    for target in ("ttft_ms", "latency_ms"):
        ratio = many[f"{target}_max"] / many[target]
        result[target] = {"median": round(float(ratio.median()), 3), "p90": round(float(ratio.quantile(0.90)), 3),
                          "p95": round(float(ratio.quantile(0.95)), 3),
                          "share_above_1.2": round(float((ratio > 1.2).mean()), 3)}
    return result


def ttft_and_output_length(table: pd.DataFrame, features: pd.DataFrame, config: dict) -> dict:
    train_rows, test_rows = split_train_test(table)
    y = table["ttft_ms"].to_numpy(dtype=float)
    folds = grouped_folds(table["shape_id"].to_numpy()[train_rows], n_splits=5)
    result = {"output_features": OUTPUT_FEATURES}
    fitted = {}
    for label, columns in (("all features", list(features.columns)),
                           ("without output features", [c for c in features.columns if c not in OUTPUT_FEATURES])):
        X = features[columns]
        model = build_model(config["ttft_ms"]["model"], config["ttft_ms"]["params"])
        cv = cv_predict(model, X.iloc[train_rows], y[train_rows], folds)
        fitted[label] = build_model(config["ttft_ms"]["model"], config["ttft_ms"]["params"]).fit(X.iloc[train_rows], y[train_rows])
        test = fitted[label].predict(X.iloc[test_rows])
        result[label] = {"cv_mape": round(float(ape(y[train_rows], cv).mean()), 2),
                         "test_mape": round(float(ape(y[test_rows], test).mean()), 2)}

    # How much does the prediction move when only the output length changes?  One curve per model file,
    # prompt length and concurrency; along a curve the output length goes from 20 to 380 tokens.
    files = table.drop_duplicates("model_file")
    outputs = [20, 50, 100, 200, 380]
    curves = []
    for prompt in (50, 200, 800, 2500):
        for concurrency in (1, 2, 4, 8):
            for output in outputs:
                curves.append(files.assign(prompt_tokens=prompt, output_tokens=output, concurrency=concurrency))
    grid = pd.concat(curves, ignore_index=True)
    grid["prediction"] = fitted["all features"].predict(make_feature_frame(grid))
    per_curve = grid.groupby(["model_file", "prompt_tokens", "concurrency"])["prediction"]
    swing = per_curve.max() / per_curve.min() - 1
    falls = grid.sort_values("output_tokens").groupby(["model_file", "prompt_tokens", "concurrency"])["prediction"].agg(
        lambda values: values.iloc[-1] / values.iloc[0] - 1)
    result["prediction_change_along_output_length"] = {
        "curves": int(len(swing)), "median_swing": round(float(swing.median()), 3),
        "p90_swing": round(float(swing.quantile(0.9)), 3),
        "share_of_curves_falling_more_than_2pct": round(float((falls < -0.02).mean()), 3)}
    return result


def per_base_model(table: pd.DataFrame, features: pd.DataFrame, config: dict) -> dict:
    train_rows, test_rows = split_train_test(table)
    test = table.iloc[test_rows]
    result = {}
    for target in ("latency_ms", "ttft_ms"):
        y = table[target].to_numpy(dtype=float)
        model = build_model(config[target]["model"], config[target]["params"]).fit(features.iloc[train_rows], y[train_rows])
        errors = pd.Series(ape(y[test_rows], model.predict(features.iloc[test_rows])), index=test.index)
        result[target] = {base: round(float(value), 2) for base, value in errors.groupby(test["base_model"]).mean().items()}
    return result


def main() -> None:
    table = load_modeling_table().reset_index(drop=True)
    features = make_feature_frame(table)
    config = json.loads((ROOT / "model_config.json").read_text())["targets"]
    results = {"slowest_request_over_batch_mean": tail_of_a_batch(table),
               "ttft_and_output_length": ttft_and_output_length(table, features, config),
               "test_mape_per_base_model": per_base_model(table, features, config)}
    RESULTS.write_text(json.dumps(results, indent=1) + "\n")
    print(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
