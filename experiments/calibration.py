"""How many measurements does a model the predictor has never seen need?

    uv run python experiments/calibration.py            # about a minute; writes experiments/calibration_results.json
                                                        # and docs/img/calibration.png

The weak spot of the predictor is a base model that is not in the benchmark: with all files of a base
model held out, the error is about three times the error on known models.  A new model can be
measured, though, and a handful of requests takes seconds.  This experiment asks what those few
measurements buy (estimate first, then correct with a few measurements, as profiling-based predictors
do).

Protocol, for each of the 7 base models in turn:
1. train the two shipped model configurations on the other 6 base models, and only on their 72
   training request shapes, so that the scored request shapes are new to the model as well;
2. for every model file of the held-out base model, draw k of its measured batches from the 72
   training request shapes and fit a correction of the predictions on them;
3. score the corrected predictions on that file's 36 test request shapes, which were never drawn.

Two corrections: "scale" multiplies all predictions of the file by one factor (the median ratio of
measured to predicted time; one parameter), "scale and slope" fits log(measured) = a + b * log(predicted)
(two parameters, from k >= 5).  Every (file, k) is repeated with 30 random draws.

Nothing in models/ is read or written: every model here is trained inside this script.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from perf_predictor.data import load_modeling_table  # noqa: E402
from perf_predictor.features import make_feature_frame  # noqa: E402
from perf_predictor.modeling import ape, build_model, split_train_test  # noqa: E402

KS = [0, 1, 2, 3, 5, 10, 20]
DRAWS = 30
RESULTS = ROOT / "experiments" / "calibration_results.json"
FIGURE = ROOT / "docs" / "img" / "calibration.png"


def scale_correction(measured: np.ndarray, predicted: np.ndarray):
    factor = float(np.exp(np.median(np.log(measured / predicted))))
    return lambda prediction: prediction * factor


def scale_and_slope_correction(measured: np.ndarray, predicted: np.ndarray):
    slope, intercept = np.polyfit(np.log(predicted), np.log(measured), 1)
    slope = float(np.clip(slope, 0.5, 1.5))          # a few points must not turn the predictor upside down
    intercept = float(np.mean(np.log(measured) - slope * np.log(predicted)))
    return lambda prediction: np.exp(intercept + slope * np.log(prediction))


def main() -> None:
    table = load_modeling_table().reset_index(drop=True)
    features = make_feature_frame(table)
    train_rows, test_rows = split_train_test(table)
    is_test_shape = np.zeros(len(table), dtype=bool)
    is_test_shape[test_rows] = True
    config = json.loads((ROOT / "model_config.json").read_text())["targets"]
    rng = np.random.default_rng(0)

    errors = {target: {"scale": {k: [] for k in KS}, "scale and slope": {k: [] for k in KS if k >= 5}}
              for target in config}
    per_base = {target: {} for target in config}
    for base in sorted(table["base_model"].unique()):
        held_out = (table["base_model"] == base).to_numpy()
        for target, spec in config.items():
            fit_rows = ~held_out & ~is_test_shape
            model = build_model(spec["model"], spec["params"], target=target).fit(features[fit_rows], table.loc[fit_rows, target])
            predicted = np.asarray(model.predict(features), dtype=float)
            measured = table[target].to_numpy(dtype=float)
            base_errors = {k: [] for k in KS}
            for model_file in sorted(table.loc[held_out, "model_file"].unique()):
                rows = (table["model_file"] == model_file).to_numpy()
                pool, score = np.flatnonzero(rows & ~is_test_shape), np.flatnonzero(rows & is_test_shape)
                for k in KS:
                    for _ in range(DRAWS if k else 1):
                        if k == 0:
                            corrected = predicted[score]
                        else:
                            drawn = rng.choice(pool, size=k, replace=False)
                            corrected = scale_correction(measured[drawn], predicted[drawn])(predicted[score])
                            if k >= 5:
                                both = scale_and_slope_correction(measured[drawn], predicted[drawn])(predicted[score])
                                errors[target]["scale and slope"][k].append(float(ape(measured[score], both).mean()))
                        mape = float(ape(measured[score], corrected).mean())
                        errors[target]["scale"][k].append(mape)
                        base_errors[k].append(mape)
            per_base[target][base] = {str(k): round(float(np.mean(v)), 2) for k, v in base_errors.items()}
        print(f"held out {base:28s} latency k=0 {per_base['latency_ms'][base]['0']:5.1f} %  k=5 "
              f"{per_base['latency_ms'][base]['5']:5.1f} %")

    shipped = json.loads((ROOT / "models" / "metrics.json").read_text())["metrics"]
    summary = {
        "protocol": {"held_out": "one base model at a time (all its files)", "trained_on": "72 training request shapes of the other 6 base models", "calibration_pool": "72 training request shapes",
                     "scored_on": "36 test request shapes", "draws_per_file_and_k": DRAWS, "k": KS},
        "known_models_test_mape": {t: round(shipped[t]["test_unseen_shapes"]["mape"], 2) for t in config},
        "unseen_base_model_mape": {
            target: {method: {str(k): {"mean": round(float(np.mean(v)), 2), "p90_over_files_and_draws": round(float(np.percentile(v, 90)), 2)}
                              for k, v in by_k.items()} for method, by_k in methods.items()}
            for target, methods in errors.items()},
        "per_base_model_scale": per_base,
    }
    RESULTS.write_text(json.dumps(summary, indent=1) + "\n")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharex=True)
    for ax, (target, title) in zip(axes, [("latency_ms", "End-to-end latency"), ("ttft_ms", "Time to first token")], strict=True):
        for method, style in [("scale", "o-"), ("scale and slope", "s--")]:
            by_k = summary["unseen_base_model_mape"][target][method]
            ax.plot([int(k) for k in by_k], [v["mean"] for v in by_k.values()], style, label=f"unseen base model, {method}")
        ax.axhline(summary["known_models_test_mape"][target], color="grey", linestyle=":", label="benchmarked models (test)")
        ax.set_title(title)
        ax.set_xlabel("measured batches of the new model file")
        ax.set_ylabel("MAPE on unseen request shapes (%)")
        ax.set_ylim(bottom=0)
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    FIGURE.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE, dpi=130)

    print()
    for target in config:
        row = summary["unseen_base_model_mape"][target]["scale"]
        print(f"{target:11s} " + "  ".join(f"k={k}: {v['mean']:5.1f} %" for k, v in row.items())
              + f"   (benchmarked models: {summary['known_models_test_mape'][target]:.1f} %)")
    print(f"wrote {RESULTS.relative_to(ROOT)} and {FIGURE.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
