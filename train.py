"""Train the final latency models and save them for the prediction service.

    uv run python train.py

Reads the benchmark in data/raw/requests.csv, rebuilds the modelling table,
checks the final model once more on request shapes it has never seen, then
fits it on all data and writes

    models/latency_model.joblib   the two fitted models + everything predict.py needs
    models/metrics.json           the evaluation numbers, human readable

The model family and its hyper-parameters were chosen in notebook.ipynb, which
writes them to model_config.json.
"""
from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import joblib
import numpy as np
import sklearn
import xgboost

from perf_predictor import data
from perf_predictor.features import ALL_FEATURES, MODEL_FEATURES, REQUEST_FEATURES, features_for, make_feature_frame
from perf_predictor.modeling import build_model, cv_predict, evaluate, grouped_folds, split_train_test

HERE = Path(__file__).resolve().parent
DEFAULT_OUTPUT = HERE / "models" / "latency_model.joblib"
# Written by notebook.ipynb: which model family and hyper-parameters won the comparison, per target.
MODEL_CONFIG = HERE / "model_config.json"
CATALOG_COLUMNS = ["model_file", "base_model", "family", "quant", "file_size_mib", *MODEL_FEATURES]


def benchmark_conditions(requests_csv: Path) -> dict:
    """The setup the training data was measured on; the predictions are only valid for it."""
    hardware_file = requests_csv.parent / "hardware.json"
    if not hardware_file.exists():
        return {}
    hardware = json.loads(hardware_file.read_text())
    keys = ["chip", "memory_gb", "os", "backend", "server_slots", "ctx_per_slot", "extra_server_args", "slot_layout"]
    return {**{k: hardware.get(k) for k in keys}, "llama_cpp": (hardware.get("llama_cpp") or [None])[0]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=data.RAW_REQUESTS, help="benchmark CSV (one row per request)")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="where to write the model file")
    parser.add_argument("--config", type=Path, default=MODEL_CONFIG, help="model family and hyper-parameters")
    parser.add_argument("--n-jobs", type=int, default=4, help="CPU threads used for training")
    args = parser.parse_args()

    table = data.load_modeling_table(args.data)
    X = make_feature_frame(table)
    train_idx, test_idx = split_train_test(table)
    print(f"modelling table: {len(table)} batches, {table['model_file'].nunique()} model files, "
          f"{table['shape_id'].nunique()} request shapes")
    print(f"train: {len(train_idx)} batches, test (unseen request shapes): {len(test_idx)} batches")

    config = json.loads(args.config.read_text())["targets"]
    models, metrics = {}, {}
    for target in data.TARGETS:
        y = table[target].to_numpy(dtype=float)
        name, params = config[target]["model"], config[target]["params"]
        model = build_model(name, params, args.n_jobs, target)

        # 1. grouped cross-validation on the training shapes
        folds = grouped_folds(table["shape_id"].to_numpy()[train_idx], n_splits=5)
        cv_pred = cv_predict(model, X.iloc[train_idx], y[train_idx], folds)
        # 2. one final check on the held-out shapes
        fitted = build_model(name, params, args.n_jobs, target).fit(X.iloc[train_idx], y[train_idx])
        test_pred = fitted.predict(X.iloc[test_idx])
        metrics[target] = {
            "model": name,
            "cv_unseen_shapes": evaluate(y[train_idx], cv_pred),
            "test_unseen_shapes": evaluate(y[test_idx], test_pred),
        }
        print(f"{target:11s} {name:32s} cv MAPE {metrics[target]['cv_unseen_shapes']['mape']:5.1f}%   "
              f"test MAPE {metrics[target]['test_unseen_shapes']['mape']:5.1f}%   "
              f"test median APE {metrics[target]['test_unseen_shapes']['median_ape']:5.1f}%")

        # 3. the model that is shipped is trained on everything
        models[target] = build_model(name, params, args.n_jobs, target).fit(X, y)

    catalog = (table[CATALOG_COLUMNS].drop_duplicates("model_file")
               .sort_values(["n_params_m", "bits_per_weight"]).to_dict(orient="records"))
    artifact = {
        "models": models,
        "features": ALL_FEATURES,
        "features_by_target": {target: features_for(target) for target in data.TARGETS},
        "request_features": REQUEST_FEATURES,
        "model_features": MODEL_FEATURES,
        "catalog": catalog,
        "training_ranges": {col: [float(table[col].min()), float(table[col].max())]
                            for col in REQUEST_FEATURES + MODEL_FEATURES},
        "metrics": metrics,
        "model_config": config,
        "metadata": {
            "trained_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "n_batches": len(table),
            "n_model_files": int(table["model_file"].nunique()),
            "n_request_shapes": int(table["shape_id"].nunique()),
            "benchmark": benchmark_conditions(Path(args.data)),
            "python": platform.python_version(),
            "scikit_learn": sklearn.__version__,
            "xgboost": xgboost.__version__,
            "numpy": np.__version__,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, args.output, compress=3)
    (args.output.parent / "metrics.json").write_text(
        json.dumps({"metrics": metrics, "metadata": artifact["metadata"]}, indent=2) + "\n"
    )
    print(f"saved {args.output} ({args.output.stat().st_size / 1e6:.1f} MB) and metrics.json")


if __name__ == "__main__":
    main()
