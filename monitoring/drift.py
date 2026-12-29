"""Has the traffic, or the server, moved away from what the model was trained on?

Two checks, both runnable from the command line:

* **Input drift.**  The population stability index (PSI) compares the distribution of each request
  feature in a window of recent requests with the training data.  The usual reading: below 0.1 no
  drift, 0.1 to 0.25 moderate, above 0.25 the window looks different from the training data.
* **Prediction quality.**  When measured times are available for recent requests, the error of the
  shipped model on them is compared with its error on the test set.  This is the check that catches
  a change of the *server* (another llama.cpp build, other settings), which no input statistic sees.

    uv run python -m monitoring.drift                        # report on the data in this repository
    uv run python -m monitoring.drift --requests log.jsonl   # input drift of logged /predict requests

The service writes one JSON line per answered /predict request to its log (see predict.py); those
lines, exported from CloudWatch or a container log, are what `--requests` reads.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from perf_predictor.data import load_modeling_table
from perf_predictor.features import REQUEST_FEATURES, make_feature_frame
from perf_predictor.modeling import evaluate

ROOT = Path(__file__).resolve().parents[1]
SLOT_EXPERIMENT = ROOT / "data" / "experiments" / "slot_layout.csv"
MODEL_PATH = ROOT / "models" / "latency_model.joblib"
PSI_MODERATE, PSI_HIGH = 0.1, 0.25
QUALITY_ALERT_FACTOR = 2.0   # alert when the error is more than twice the test error
DRIFT_FEATURES = REQUEST_FEATURES + ["model_gb"]


def psi(reference, current, bins: int = 10) -> float:
    """Population stability index of `current` against `reference` (quantile bins of the reference)."""
    reference, current = np.asarray(reference, dtype=float), np.asarray(current, dtype=float)
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:  # (almost) constant reference: compare the share of equal values
        edges = np.array([-np.inf, reference.min() + 1e-9, np.inf])
    edges[0], edges[-1] = -np.inf, np.inf
    ref_share = np.histogram(reference, edges)[0] / len(reference)
    cur_share = np.histogram(current, edges)[0] / len(current)
    ref_share, cur_share = np.clip(ref_share, 1e-4, None), np.clip(cur_share, 1e-4, None)
    return float(np.sum((cur_share - ref_share) * np.log(cur_share / ref_share)))


def psi_level(value: float) -> str:
    return "high" if value > PSI_HIGH else "moderate" if value > PSI_MODERATE else "none"


def input_drift(reference: pd.DataFrame, current: pd.DataFrame, features: list[str] = DRIFT_FEATURES) -> list[dict]:
    """PSI per feature, plus the medians that make the number readable."""
    rows = []
    for name in features:
        if name not in current.columns:
            continue
        value = psi(reference[name], current[name])
        rows.append({"feature": name, "psi": round(value, 3), "drift": psi_level(value),
                     "reference_median": float(np.median(reference[name])),
                     "current_median": float(np.median(current[name]))})
    return rows


def with_descriptors(requests: pd.DataFrame, catalog: list[dict], model_features: list[str]) -> pd.DataFrame:
    """Add the model descriptor columns to rows that name a benchmarked model file."""
    table = pd.DataFrame(catalog)[["model_file", *model_features]]
    return requests.merge(table, on="model_file", how="inner")


def prediction_quality(artifact: dict, measured: pd.DataFrame) -> dict:
    """Error of the shipped models on rows with measured `latency_ms` and `ttft_ms`."""
    features = make_feature_frame(measured)
    out = {"n": int(len(measured))}
    for target, model in artifact["models"].items():
        out[target] = {k: round(v, 2) for k, v in evaluate(measured[target].to_numpy(), model.predict(features)).items()}
    return out


def read_request_log(path: Path) -> pd.DataFrame:
    """The /predict lines of a service log (JSON lines; other lines are skipped)."""
    rows = []
    for line in path.read_text().splitlines():
        start = line.find("{")
        if start < 0:
            continue
        try:
            record = json.loads(line[start:])
        except json.JSONDecodeError:
            continue
        if record.get("event") == "predict":
            rows.append(record)
    return pd.DataFrame(rows)


def simulated_long_prompt_traffic(reference: pd.DataFrame, seed: int = 7) -> pd.DataFrame:
    """A made-up traffic window in which prompts became three times longer and callers moved to the
    larger models: what input drift looks like when a product starts sending whole documents."""
    rng = np.random.default_rng(seed)
    sample = reference.sample(n=500, replace=True, random_state=seed).reset_index(drop=True)
    sample["prompt_tokens"] = np.minimum(sample["prompt_tokens"] * 3, 3900).astype(int)
    big = reference[reference["model_gb"] > reference["model_gb"].median()]
    swap = rng.random(len(sample)) < 0.7
    sample.loc[swap, "model_gb"] = big["model_gb"].sample(n=int(swap.sum()), replace=True, random_state=seed).to_numpy()
    return sample


def repository_report() -> dict:
    """Both checks on data that is in the repository (no service or log needed)."""
    artifact = joblib.load(MODEL_PATH)
    reference = make_feature_frame(load_modeling_table())
    slots = with_descriptors(pd.read_csv(SLOT_EXPERIMENT), artifact["catalog"], artifact["model_features"])
    test_mape = {t: artifact["metrics"][t]["test_unseen_shapes"]["mape"] for t in artifact["models"]}

    windows = {
        "experiment, adjacent slots (the trained setup)": slots[(slots.source == "experiment")
                                                              & (slots.slot_layout == "adjacent")],
        "experiment, server-chosen or spread slots, one group": slots[(slots.source == "experiment")
                                                                    & (slots.slot_layout != "adjacent")
                                                                    & (slots.slot_runs == 1)],
        "experiment, slots split into groups": slots[(slots.source == "experiment") & (slots.slot_runs > 1)],
        "first sweep (server-chosen slots), one group": slots[(slots.source == "first_sweep")
                                                            & (slots.slot_runs == 1)],
        "first sweep (server-chosen slots), split into groups": slots[(slots.source == "first_sweep")
                                                                    & (slots.slot_runs > 1)],
    }
    quality = []
    for name, rows in windows.items():
        result = prediction_quality(artifact, rows)
        worst = max(result[t]["mape"] / test_mape[t] for t in test_mape)
        quality.append({"window": name, **result, "alert": bool(worst > QUALITY_ALERT_FACTOR)})

    first_sweep = make_feature_frame(slots[slots.source == "first_sweep"])
    return {
        "thresholds": {"psi_moderate": PSI_MODERATE, "psi_high": PSI_HIGH,
                       "quality_alert_factor": QUALITY_ALERT_FACTOR, "test_mape": test_mape},
        "input_drift": [
            {"window": "first benchmark sweep (2,012 real batches, same request generator)",
             "simulated": False, "features": input_drift(reference, first_sweep)},
            {"window": "simulated: prompts three times longer, callers moved to larger models",
             "simulated": True, "features": input_drift(reference, simulated_long_prompt_traffic(reference))},
        ],
        "prediction_quality": quality,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--requests", type=Path, help="service log with one JSON line per /predict request")
    parser.add_argument("--json", action="store_true", help="print the report as JSON")
    args = parser.parse_args()

    if args.requests:
        artifact = joblib.load(MODEL_PATH)
        logged = read_request_log(args.requests)
        if logged.empty:
            raise SystemExit(f"no /predict lines found in {args.requests}")
        reference = make_feature_frame(load_modeling_table())
        report = {"window": f"{len(logged)} logged requests", "features": input_drift(reference, logged)}
        del artifact
    else:
        report = repository_report()
    if args.json:
        print(json.dumps(report, indent=2))
        return
    if args.requests:
        print(report["window"])
        print(pd.DataFrame(report["features"]).to_string(index=False))
        return
    for window in report["input_drift"]:
        print(f"\nInput drift: {window['window']}")
        print(pd.DataFrame(window["features"]).to_string(index=False))
    print("\nPrediction quality on measurements that were not used for training (MAPE, %)")
    table = pd.DataFrame([{"window": q["window"], "n": q["n"], "latency": q["latency_ms"]["mape"],
                           "ttft": q["ttft_ms"]["mape"], "alert": q["alert"]} for q in report["prediction_quality"]])
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
