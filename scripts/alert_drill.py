"""Alert drill: does the service health alert fire when the service misbehaves, and stay quiet when it does not?

    uv run python scripts/alert_drill.py

Starts the service on this machine three times, sends each one the same 40 requests and then runs the
daily check (scripts/check_live_service.py) against it, exactly as monitor.yml does against the
deployed service:

* healthy: nothing is changed.  The check must pass.
* failing: every fifth prediction raises an exception inside the service.  The check must fail on the
  5xx answers.
* slow: every prediction takes 0.3 s longer.  The check must fail on the response time.

The faults are put into this process only (a wrapper around `predict.predict_rows`); the service code
has no switch that makes it fail, and nothing here touches the deployed service.  The forced alert of
monitor.yml proves that an alert reaches a person; this proves that the alert is raised.
"""
from __future__ import annotations

import contextlib
import io
import json
import socket
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import uvicorn

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import check_live_service  # noqa: E402

import predict  # noqa: E402
from perf_predictor.activity import MemoryStore  # noqa: E402

REQUESTS = 40
BODY = {"prompt_tokens": 600, "output_tokens": 120, "concurrency": 2}


def failing(original):
    calls = {"n": 0}

    def predict_rows(rows):
        calls["n"] += 1
        if calls["n"] % 5 == 0:
            raise RuntimeError("alert drill: injected failure")
        return original(rows)
    return predict_rows


def slow(original):
    def predict_rows(rows):
        time.sleep(0.3)
        return original(rows)
    return predict_rows


SCENARIOS = [("healthy", None, 0), ("failing", failing, 1), ("slow", slow, 1)]


def run(name: str, fault, expected_exit: int) -> bool:
    original = predict.predict_rows
    predict.activity_store, predict.process["answered"] = MemoryStore(), 0
    if fault:
        predict.predict_rows = fault(original)
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(predict.app, host="127.0.0.1", port=port, log_level="critical"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{port}"
    try:
        for _ in range(100):
            with contextlib.suppress(OSError):
                urllib.request.urlopen(base + "/health", timeout=1).close()
                break
            time.sleep(0.1)
        body = json.dumps({**BODY, "model": predict.artifact["catalog"][0]["model_file"]}).encode()
        statuses: dict[int, int] = {}
        for _ in range(REQUESTS):
            request = urllib.request.Request(base + "/predict", data=body, headers={"content-type": "application/json"})
            try:
                with urllib.request.urlopen(request, timeout=30) as answer:
                    status = answer.status
            except urllib.error.HTTPError as error:
                status = error.code
            statuses[status] = statuses.get(status, 0) + 1
        report = io.StringIO()
        with contextlib.redirect_stdout(report):
            exit_code = check_live_service.main([base])
    finally:
        server.should_exit = True
        thread.join(timeout=10)
        predict.predict_rows = original
    ok = exit_code == expected_exit
    print(f"== {name}: {REQUESTS} requests, answers by status {dict(sorted(statuses.items()))}; "
          f"check exit code {exit_code}, expected {expected_exit}: {'as expected' if ok else 'WRONG'}")
    for line in report.getvalue().splitlines():
        if line.startswith("* ALERT") or "response time" in line or "API requests" in line:
            print("   " + line)
    return ok


def main() -> int:
    logging_off = predict.request_log.level
    predict.request_log.setLevel(100)        # the request lines would bury the report
    try:
        results = [run(*scenario) for scenario in SCENARIOS]
    finally:
        predict.request_log.setLevel(logging_off)
    print("drill passed: the alert fires on server errors and on slow answers, and not on a healthy service"
          if all(results) else "DRILL FAILED")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
