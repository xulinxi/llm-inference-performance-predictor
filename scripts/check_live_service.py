"""Scheduled check of the running service: is it up, and has its traffic left the training range?

    python3 scripts/check_live_service.py https://<service-url>

Standard library only, read-only (three GET requests), so it runs anywhere.  The workflow
.github/workflows/monitor.yml runs it every day; a non-zero exit fails the run and GitHub sends its
"run failed" e-mail to the repository owner, which is the alert.

Alerts (exit code 1):
* the service does not answer, or `/health` is not ok;
* at least MIN_REQUESTS recent requests, and more than MAX_OUTSIDE_SHARE of them were outside the
  range the models were trained on (the service answered them with a warning);
* with --fail-on-psi: a feature of the recent requests has a population stability index above 0.25;
* with --model-file: the service runs another model file than the given one (GET /version).  The
  workflow passes the committed model, so the alert means "what is live is not what the repository
  and its README describe": after an automatic deployment of a retrained model, commit that model
  or deploy the committed one again.

PSI is always printed but only fails the check on request.  The public demo is used by hand, a few
shapes at a time, which never looks like the benchmark's request mix; an alert that fires every day is
an alert nobody reads.  What is not checked here: prediction quality.  That needs measured times
(monitoring/drift.py), and nothing measures them on a schedule yet.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import urllib.request

MIN_REQUESTS = 30
MAX_OUTSIDE_SHARE = 0.20


def get(base_url: str, path: str) -> dict:
    with urllib.request.urlopen(base_url.rstrip("/") + path, timeout=60) as response:
        return json.loads(response.read())


def findings(health: dict, activity: dict, fail_on_psi: bool = False) -> tuple[list[str], list[str]]:
    """(alerts, notes) for one look at the service."""
    alerts, notes = [], []
    if health.get("status") != "ok":
        alerts.append(f"/health reports {health.get('status')!r}")
    n = activity["n"]
    notes.append(f"{n} recent requests in the window (store: {activity['store']})")
    if n >= MIN_REQUESTS:
        share = activity["outside_training_range"] / n
        line = f"{share:.0%} of the recent requests were outside the training range (limit {MAX_OUTSIDE_SHARE:.0%})"
        (alerts if share > MAX_OUTSIDE_SHARE else notes).append(line)
    else:
        notes.append(f"fewer than {MIN_REQUESTS} requests: no statement about the traffic")
    for row in activity["features"]:
        if row["psi"] is None:
            continue
        line = (f"PSI of {row['feature']}: {row['psi']:.3f} ({row['drift']}), median {row['current_median']:g} "
                f"against {row['reference_median']:g} in training")
        (alerts if fail_on_psi and row["drift"] == "high" else notes).append(line)
    return alerts, notes


def model_findings(version: dict, model_file: str) -> tuple[list[str], list[str]]:
    """Is the model file of the service the given one?"""
    with open(model_file, "rb") as file:
        local = hashlib.sha256(file.read()).hexdigest()
    live = version.get("model_sha256", "")
    if live == local:
        return [], [f"the service runs the model file of this checkout ({local[:16]})"]
    build = version.get("build") or "no build information"
    return [f"the service runs model file {live[:16]} (trained {version.get('trained_at')}, {build}), "
            f"this checkout holds {local[:16]}"], []


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("base_url")
    parser.add_argument("--model-file", help="alert if the service runs another model file than this one")
    parser.add_argument("--fail-on-psi", action="store_true", help="also alert on a high PSI of the recent requests")
    parser.add_argument("--force-alert", action="store_true", help="fail on purpose, to test that the alert arrives")
    args = parser.parse_args(argv)
    try:
        alerts, notes = findings(get(args.base_url, "/health"), get(args.base_url, "/activity"), args.fail_on_psi)
        if args.model_file:
            model_alerts, model_notes = model_findings(get(args.base_url, "/version"), args.model_file)
            alerts, notes = alerts + model_alerts, notes + model_notes
    except Exception as error:  # noqa: BLE001  (any failure to reach the service is the alert)
        alerts, notes = [f"the service did not answer: {error!r}"], []
    if args.force_alert:
        alerts.append("forced alert (test of the notification)")
    text = "\n".join([f"### Live service check: {'ALERT' if alerts else 'ok'}", "",
                      *[f"* ALERT: {a}" for a in alerts], *[f"* {n}" for n in notes]]) + "\n"
    print(text)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as summary:
            summary.write(text)
    return 1 if alerts else 0


if __name__ == "__main__":
    sys.exit(main())
