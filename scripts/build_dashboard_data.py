"""Collect the numbers the dashboard page shows into web/dashboard.json.

    uv run python scripts/build_dashboard_data.py

Reads only files of this repository: the trained model, the model comparison written by the
notebook, the benchmark data and the slot-layout experiment.  Nothing is retrained.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from monitoring.drift import repository_report  # noqa: E402
from perf_predictor.data import load_modeling_table  # noqa: E402
from perf_predictor.evaluation import evaluate_config, summarize  # noqa: E402
from perf_predictor.explain import global_importance  # noqa: E402
from perf_predictor.features import make_feature_frame  # noqa: E402
from perf_predictor.modeling import split_train_test  # noqa: E402

OUTPUT = ROOT / "web" / "dashboard.json"


def main() -> None:
    artifact = joblib.load(ROOT / "models" / "latency_model.joblib")
    comparison = json.loads((ROOT / "models" / "model_comparison.json").read_text())
    table = load_modeling_table()
    _, test = split_train_test(table)
    test_features = make_feature_frame(table.iloc[test])

    families = []
    for name in comparison["targets"]["latency_ms"]:
        families.append({"model": name, **{
            target: {"cv_mape": comparison["targets"][target][name].get("cv_mape"),
                     "test_mape": comparison["targets"][target][name].get("test_mape"),
                     "cv_unseen_base_model_mape": comparison["targets"][target][name].get("cv_unseen_base_model_mape")}
            for target in ("latency_ms", "ttft_ms")}})

    # Error per held-out request shape: lets the release gate compare another model with this one shape
    # by shape, and gives the interval shown next to the headline numbers.
    # (A fit on the training shapes only, as in train.py: the shipped models have seen the test shapes.)
    evaluation = evaluate_config(artifact["model_config"], table)
    data = {
        "trained_at": artifact["metadata"]["trained_at"],
        "benchmark": artifact["metadata"]["benchmark"],
        "data": {"batches": artifact["metadata"]["n_batches"], "model_files": artifact["metadata"]["n_model_files"],
                 "request_shapes": artifact["metadata"]["n_request_shapes"], "test_batches": int(len(test))},
        "selected": comparison["selected"],
        "metrics": artifact["metrics"],
        "test_mape_ci95": {target: [round(bound, 2) for bound in values["ci95"]]
                           for target, values in summarize(evaluation).items()},
        "evaluation": evaluation,
        "noise_floor_median_abs_diff_pct": comparison["noise_floor_median_abs_diff_pct"],
        "perfect_model_would_show": comparison["perfect_model_would_show"],
        "model_families": families,
        "global_importance": {target: [{"feature": row["feature"], "value": round(row["mean_abs_log_factor"], 4)}
                                       for row in global_importance(model, test_features)[:10]]
                              for target, model in artifact["models"].items()},
        "monitoring": repository_report(),
    }
    OUTPUT.write_text(json.dumps(data, indent=1) + "\n")
    print(f"wrote {OUTPUT.relative_to(ROOT)} ({OUTPUT.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
