"""Release gate: is a retrained model at least as good as the one that is in service?

    uv run python scripts/release_gate.py --candidate candidate/metrics.json                      # against models/metrics.json
    uv run python scripts/release_gate.py --candidate candidate/metrics.json --baseline https://<service>/dashboard.json

Both files hold the errors on the same held-out request shapes (the split is deterministic), so the
numbers are comparable.  The candidate passes when, for both targets, its error on unseen request
shapes is not more than `--tolerance` (default 5 %, relative) above the baseline, on the test shapes
and in cross-validation.  The tolerance is there because two trainings on different machines do not
give bit-identical trees; it is far below the 4.5 % measurement noise turned into MAPE points.

Exit code 0: release allowed.  Exit code 1: blocked, with the reason.  tests/test_model_quality.py
keeps the absolute limits; this gate adds the comparison with what is live.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TARGETS = ["latency_ms", "ttft_ms"]
CHECKS = [("test_unseen_shapes", "test"), ("cv_unseen_shapes", "cross-validation")]
DEFAULT_TOLERANCE = 0.05


def load_metrics(source: str) -> dict:
    """The `metrics` block of a metrics.json, of a dashboard.json, or of either behind a URL."""
    if source.startswith(("http://", "https://")):
        with urllib.request.urlopen(source, timeout=60) as response:
            document = json.loads(response.read())
    else:
        document = json.loads(Path(source).read_text())
    return {"metrics": document["metrics"],
            "trained_at": document.get("trained_at") or document.get("metadata", {}).get("trained_at", "unknown")}


def compare(candidate: dict, baseline: dict, tolerance: float = DEFAULT_TOLERANCE) -> list[dict]:
    """One row per target and check; `passed` is False where the candidate is worse than allowed."""
    rows = []
    for target in TARGETS:
        for key, label in CHECKS:
            old, new = baseline[target][key]["mape"], candidate[target][key]["mape"]
            limit = old * (1 + tolerance)
            rows.append({"target": target, "check": label, "baseline_mape": old, "candidate_mape": new,
                         "limit": limit, "passed": bool(new <= limit)})
    return rows


def report(rows: list[dict], candidate: dict, baseline: dict, tolerance: float) -> str:
    blocked = [row for row in rows if not row["passed"]]
    lines = [f"### Release gate: {'BLOCKED' if blocked else 'passed'}", "",
             f"Candidate trained {candidate['trained_at']}, baseline trained {baseline['trained_at']}, "
             f"tolerance {tolerance:.0%}.", "",
             "| target | check | baseline MAPE | candidate MAPE | limit | |", "|---|---|---|---|---|---|"]
    for row in rows:
        lines.append(f"| {row['target']} | {row['check']} | {row['baseline_mape']:.2f} % | "
                     f"{row['candidate_mape']:.2f} % | {row['limit']:.2f} % | {'ok' if row['passed'] else 'WORSE'} |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--candidate", required=True, help="metrics.json of the retrained model")
    parser.add_argument("--baseline", default=str(ROOT / "models" / "metrics.json"),
                        help="metrics.json or dashboard.json of the model in service (file or URL)")
    parser.add_argument("--tolerance", type=float, default=DEFAULT_TOLERANCE)
    args = parser.parse_args(argv)

    candidate, baseline = load_metrics(args.candidate), load_metrics(args.baseline)
    rows = compare(candidate["metrics"], baseline["metrics"], args.tolerance)
    text = report(rows, candidate, baseline, args.tolerance)
    print(text)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as summary:
            summary.write(text)
    return 0 if all(row["passed"] for row in rows) else 1


if __name__ == "__main__":
    sys.exit(main())
