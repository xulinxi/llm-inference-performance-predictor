"""Scheduled check of the running service: is it up, and has its traffic left the training range?

    python3 scripts/check_live_service.py https://<service-url>

Standard library only, read-only (four GET requests), so it runs anywhere.  The workflow
.github/workflows/monitor.yml runs it every day; a non-zero exit fails the run and GitHub sends its
"run failed" e-mail to the repository owner, which is the alert.

Alerts (exit code 1):
* the service does not answer, or `/health` is not ok;
* at least MIN_REQUESTS recent requests, and more than MAX_OUTSIDE_SHARE of them were outside the
  range the models were trained on (the service answered them with a warning);
* service health (GET /service, the API requests of the last 24 hours): MAX_SERVER_ERRORS or more
  answers with a 5xx status; or, with at least MIN_REQUESTS_FOR_RATES requests, more than
  MAX_SERVER_ERROR_SHARE of them with a 5xx status, or a 95th percentile of the response time above
  MAX_RESPONSE_MS_P95.  A 4xx answer is the service refusing an invalid request and is no alert;
* with --fail-on-psi: a feature of the recent requests has a population stability index above 0.25;
* with --model-file: the service runs another model file than the given one (GET /version).  The
  workflow passes the committed model, so the alert means "what is live is not what the repository
  and its README describe": after an automatic deployment of a retrained model, commit that model
  or deploy the committed one again.

PSI is always printed but only fails the check on request.  The public demo is used by hand, a few
shapes at a time, which never looks like the benchmark's request mix; an alert that fires every day is
an alert nobody reads.  What is not checked here: prediction quality.  That needs measured times
(monitoring/drift.py), and nothing measures them on a schedule yet.  And the service only records the
requests that reached it: one that the platform throttled or cut off at its timeout leaves no record
(README, "What the service health check cannot see").
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import urllib.error
import urllib.request

MIN_REQUESTS = 30
MAX_OUTSIDE_SHARE = 0.20
# The same limits as perf_predictor/activity.py, which marks them on the dashboard; a test keeps the two equal.
MIN_REQUESTS_FOR_RATES = 20
MAX_SERVER_ERROR_SHARE = 0.05
MAX_SERVER_ERRORS = 3
MAX_RESPONSE_MS_P95 = 250.0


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


def service_findings(service: dict) -> tuple[list[str], list[str]]:
    """(alerts, notes) on the error share and the response time of the API requests of the last day."""
    alerts, notes = [], []
    n, errors, hours = service["n"], service["server_errors"], service["hours"]
    line = (f"{n} API requests in the last {hours} hours: {errors} answered with a 5xx status, "
            f"{service['client_errors']} refused with a 4xx status")
    too_many = errors >= MAX_SERVER_ERRORS or (n >= MIN_REQUESTS_FOR_RATES and errors / n > MAX_SERVER_ERROR_SHARE)
    (alerts if too_many else notes).append(
        line + (f" (limits: fewer than {MAX_SERVER_ERRORS}, and at most {MAX_SERVER_ERROR_SHARE:.0%} "
                f"of {MIN_REQUESTS_FOR_RATES} or more requests)" if too_many else ""))
    if service.get("truncated"):
        notes.append(f"the store returned its newest {service['stored']} requests, all younger than {hours} hours: "
                     "the numbers cover less than the full period")
    times = service["response_ms"]
    if times["n"] >= MIN_REQUESTS_FOR_RATES:
        line = (f"response time over {times['n']} requests: median {times['p50']:g} ms, 95th percentile "
                f"{times['p95']:g} ms (limit {MAX_RESPONSE_MS_P95:g} ms)")
        (alerts if times["p95"] > MAX_RESPONSE_MS_P95 else notes).append(line)
    elif times["n"]:
        notes.append(f"response time over {times['n']} requests: median {times['p50']:g} ms; fewer than "
                     f"{MIN_REQUESTS_FOR_RATES} requests, no statement about the 95th percentile")
    first = service["first_of_process"]
    if first["n"]:
        notes.append(f"{first['n']} first requests of a new process, median {first['p50']:g} ms (not in the percentile)")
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
        started = time.perf_counter()
        health = get(args.base_url, "/health")
        health_s = time.perf_counter() - started
        alerts, notes = findings(health, get(args.base_url, "/activity"), args.fail_on_psi)
        notes.insert(0, f"/health answered in {health_s:.1f} s, seen from here (includes starting a new instance)")
        try:
            service_alerts, service_notes = service_findings(get(args.base_url, "/service"))
            alerts, notes = alerts + service_alerts, notes + service_notes
        except urllib.error.HTTPError as error:
            if error.code != 404:
                raise
            notes.append("the service has no /service route (a build from before the service health check)")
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
