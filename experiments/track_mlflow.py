"""Experiment tracking: re-run the model comparison and log every run to MLflow.

    uv run --with "mlflow>=3,<4" python experiments/track_mlflow.py
    uv run --with "mlflow>=3,<4" mlflow ui --backend-store-uri sqlite:///mlruns.db     # then open http://127.0.0.1:5000

One MLflow run per (target, model family): the hyper-parameters, the grouped cross-validation
error on unseen request shapes, the error on the held-out test shapes and how long the fit took.
The two tuned configurations that the notebook selected (model_config.json) are logged as well and
tagged `shipped`.  Nothing in models/ is written: this script only measures and records.

MLflow is not a dependency of the service or of the tests, which is why it is pulled in with
`--with` instead of living in pyproject.toml.  The tracking database (mlruns.db) is not committed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import mlflow  # noqa: E402

from perf_predictor.data import RAW_REQUESTS, load_modeling_table  # noqa: E402
from perf_predictor.features import features_for, make_feature_frame  # noqa: E402
from perf_predictor.modeling import (  # noqa: E402
    MODEL_BUILDERS,
    build_model,
    cv_predict,
    evaluate,
    grouped_folds,
    split_train_test,
)

TARGETS = ["latency_ms", "ttft_ms"]


def git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--tracking-uri", default=f"sqlite:///{ROOT / 'mlruns.db'}")
    parser.add_argument("--experiment", default="llm-inference-latency")
    parser.add_argument("--n-jobs", type=int, default=4)
    args = parser.parse_args()

    mlflow.set_tracking_uri(args.tracking_uri)
    mlflow.set_experiment(args.experiment)

    table = load_modeling_table()
    train, test = split_train_test(table)
    features = make_feature_frame(table)
    X_train, X_test = features.iloc[train], features.iloc[test]
    folds = grouped_folds(table["shape_id"].to_numpy()[train])
    config = json.loads((ROOT / "model_config.json").read_text())["targets"]
    data_hash = hashlib.sha256(Path(RAW_REQUESTS).read_bytes()).hexdigest()[:12]
    common_tags = {"git_commit": git_commit(), "data_sha256_12": data_hash,
                   "validation": "GroupKFold by request shape, test = shapes of pass 3"}

    rows = []
    for target in TARGETS:
        y_train, y_test = table[target].to_numpy()[train], table[target].to_numpy()[test]
        runs = [(name, {}, False) for name in MODEL_BUILDERS]
        runs.append((config[target]["model"], config[target]["params"], True))
        for name, params, shipped in runs:
            with mlflow.start_run(run_name=f"{target} | {name}{' | tuned' if shipped else ''}"):
                mlflow.set_tags({**common_tags, "target": target, "model_family": name, "shipped": str(shipped).lower()})
                mlflow.log_params({"model_family": name, "target": target, "n_train": len(train), "n_test": len(test),
                                   "n_features": len(features_for(target)), **{f"hp_{k}": v for k, v in params.items()}})
                started = time.perf_counter()
                cv = evaluate(y_train, cv_predict(build_model(name, params, args.n_jobs, target), X_train, y_train, folds))
                model = build_model(name, params, args.n_jobs, target).fit(X_train, y_train)
                seconds = time.perf_counter() - started
                held_out = evaluate(y_test, model.predict(X_test))
                mlflow.log_metrics({**{f"cv_{k}": v for k, v in cv.items()},
                                    **{f"test_{k}": v for k, v in held_out.items()}, "fit_seconds": seconds})
                rows.append((target, name + (" (tuned, shipped)" if shipped else ""), cv["mape"], held_out["mape"], seconds))
                print(f"{target:11s} {rows[-1][1]:42s} cv {cv['mape']:6.2f} %   test {held_out['mape']:6.2f} %   {seconds:5.1f} s")
    print(f"\n{len(rows)} runs logged to {args.tracking_uri}, experiment '{args.experiment}'")


if __name__ == "__main__":
    main()
