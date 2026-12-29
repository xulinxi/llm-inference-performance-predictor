"""Release gate: is a retrained model worse than the one that is in service?

    uv run python scripts/release_gate.py --candidate candidate/latency_model.joblib          # against web/dashboard.json
    uv run python scripts/release_gate.py --candidate candidate/latency_model.joblib --baseline https://<service>/dashboard.json

The candidate is a model file (.joblib).  Its error per held-out request shape is computed here, by
repeating the fit on the training shapes that train.py reports its errors from (the shipped model
itself is trained on everything and cannot be scored on the test shapes).  The baseline is the
dashboard.json of the model in service, local or behind a URL: scripts/build_dashboard_data.py
stores the same per-shape errors in it.  A model file works as baseline too.

The rule.  The two models are compared request shape by request shape, and the candidate is blocked
when, for either target, it is worse in a way that is both
* real: the whole 95 % interval of "candidate MAPE minus baseline MAPE" lies above zero (bootstrap
  over the 36 test shapes, the same shapes drawn for both models), and
* relevant: the difference is more than 5 % of the baseline's error.
An earlier version only had the second condition, on two separate numbers.  For latency that is 0.3
percentage points, while the error itself is only known to about +/- 0.6 points: without pairing, a
difference of that size cannot be told from chance.  The first condition alone would block on
differences that are certain but tiny, such as the last digits changing between two platforms.

Same rows or no verdict.  A dashboard.json states which test rows it was scored on (count and hash).
If they differ from the candidate's, for example after new benchmark data, the two errors are not
comparable and the gate says so instead of comparing them; the absolute limits then still apply.

Exit code 0: release allowed.  Exit code 1: blocked, with the reason.  tests/test_model_quality.py
keeps the absolute limits.  The held-out shapes are used for this decision and for the numbers in
the README: after many gated releases they would no longer be an untouched test set.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
MIN_RELEVANT = 0.05      # a difference below 5 % of the baseline's error does not block, however certain

from perf_predictor.evaluation import TARGETS, evaluate_artifact, paired_difference, summarize  # noqa: E402


def load_evaluation(source: str) -> dict:
    """{"label", "evaluation" or None, "mape" per target} for a model file, a dashboard.json or a URL."""
    if source.endswith(".joblib"):
        evaluation = evaluate_artifact(source)
        return {"label": source, "evaluation": evaluation,
                "mape": {target: values["mape"] for target, values in summarize(evaluation).items()}}
    if source.startswith(("http://", "https://")):
        with urllib.request.urlopen(source, timeout=60) as response:
            document = json.loads(response.read())
    else:
        document = json.loads(Path(source).read_text())
    return {"label": f"{source} (model trained {document.get('trained_at', 'unknown')})",
            "evaluation": document.get("evaluation"),
            "mape": {target: document["metrics"][target]["test_unseen_shapes"]["mape"] for target in TARGETS}}


def decide(candidate: dict, baseline: dict) -> tuple[list[dict], str]:
    """Rows of the report and the kind of comparison that was possible."""
    if baseline["evaluation"] is None:
        # A dashboard.json written before per-shape errors were stored: only its two summary numbers
        # exist.  Block when the candidate is worse than them beyond its own interval.
        own = summarize(candidate["evaluation"])
        rows = [{"target": target, "baseline_mape": baseline["mape"][target], "candidate_mape": own[target]["mape"],
                 "difference": own[target]["mape"] - baseline["mape"][target],
                 "ci95": [own[target]["ci95"][0] - baseline["mape"][target],
                          own[target]["ci95"][1] - baseline["mape"][target]],
                 "passed": bool(own[target]["ci95"][0] <= baseline["mape"][target]
                                or own[target]["mape"] <= baseline["mape"][target] * (1 + MIN_RELEVANT))}
                for target in TARGETS]
        return rows, "summary only: the baseline has no per-shape errors, the interval is the candidate's own"
    if baseline["evaluation"]["test_set"] != candidate["evaluation"]["test_set"]:
        return [], "not comparable"
    rows = [{"target": target, **values,
             "passed": bool(values["ci95"][0] <= 0 or values["difference"] <= MIN_RELEVANT * values["baseline_mape"])}
            for target, values in paired_difference(candidate["evaluation"], baseline["evaluation"]).items()]
    return rows, "paired by request shape"


def report(rows: list[dict], kind: str, candidate: dict, baseline: dict) -> str:
    test_set = candidate["evaluation"]["test_set"]
    if kind == "not comparable":
        return ("### Release gate: not compared\n\n"
                f"Candidate {candidate['label']} was scored on {test_set['rows']} rows ({test_set['sha256']}), "
                f"baseline {baseline['label']} on {baseline['evaluation']['test_set']['rows']} rows "
                f"({baseline['evaluation']['test_set']['sha256']}).  The test rows differ, so the two errors "
                "are not comparable and this comparison gives no verdict.\n")
    blocked = [row for row in rows if not row["passed"]]
    lines = [f"### Release gate: {'BLOCKED' if blocked else 'passed'}", "",
             f"Candidate: {candidate['label']}.  Baseline: {baseline['label']}.", "",
             f"Comparison: {kind}, on {test_set['rows']} test rows of {test_set['shapes']} request shapes "
             f"({test_set['sha256']}).  Blocked when the whole interval is above zero and the difference is more "
             f"than {MIN_RELEVANT:.0%} of the baseline.", "",
             "| target | baseline MAPE | candidate MAPE | difference (points) | 95 % interval | |",
             "|---|---|---|---|---|---|"]
    for row in rows:
        lines.append(f"| {row['target']} | {row['baseline_mape']:.2f} % | {row['candidate_mape']:.2f} % | "
                     f"{row['difference']:+.2f} | {row['ci95'][0]:+.2f} to {row['ci95'][1]:+.2f} | "
                     f"{'ok' if row['passed'] else 'WORSE'} |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--candidate", required=True, help="model file (.joblib) of the retrained model")
    parser.add_argument("--baseline", default=str(ROOT / "web" / "dashboard.json"),
                        help="the model in service: its dashboard.json (file or URL), or a model file")
    args = parser.parse_args(argv)

    candidate, baseline = load_evaluation(args.candidate), load_evaluation(args.baseline)
    if candidate["evaluation"] is None:
        parser.error("--candidate needs per-shape errors: give the model file")
    rows, kind = decide(candidate, baseline)
    text = report(rows, kind, candidate, baseline)
    print(text)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as summary:
            summary.write(text)
    return 0 if all(row["passed"] for row in rows) else 1


if __name__ == "__main__":
    sys.exit(main())
