"""Does a running service answer with the model file in this checkout?

    uv run python scripts/check_live_parity.py https://<service>          # against models/latency_model.joblib
    uv run python scripts/check_live_parity.py http://localhost:8080 --model candidate/latency_model.joblib

deploy/smoke_test.py checks that a service answers sensibly; an image with the wrong model file
would pass it.  This check computes the expected answers from a local model file and compares:

1. the hash of the model file the service reports (GET /version) with the local file's hash,
2. the answers to a fixed set of requests with the local predictions, to 0.1 %.

It is run after every automatic deployment (the model that was just built), every day against the
committed model (monitor.yml) and by hand before a release.  `--break-expected` shifts the expected
values on purpose: the check must then fail, which is how the rollback path is exercised.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SHAPES = [(40, 20, 1), (800, 150, 4), (2500, 60, 2), (300, 350, 8), (1200, 250, 3), (64, 300, 6)]
TOLERANCE = 0.001


def call(base_url: str, path: str, payload: dict | None = None) -> dict:
    data = None if payload is None else json.dumps(payload).encode()
    request = urllib.request.Request(base_url.rstrip("/") + path, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.loads(response.read())


def expected_answers(model_path: Path) -> tuple[str, list[tuple[dict, dict]]]:
    """Hash of the model file and (request, expected answer) pairs, computed with the service's own code."""
    os.environ["MODEL_PATH"] = str(model_path)
    os.environ.pop("REQUEST_TABLE", None)             # the local import must not touch the live request store
    sys.path.insert(0, str(ROOT))
    import pandas as pd

    import predict

    files = sorted(predict.CATALOG)
    requests = [{"model": files[(index * 5) % len(files)], "prompt_tokens": prompt, "output_tokens": output,
                 "concurrency": concurrency} for index, (prompt, output, concurrency) in enumerate(SHAPES)]
    rows = pd.DataFrame([{**{k: v for k, v in request.items() if k != "model"},
                          **{name: predict.CATALOG[request["model"]][name] for name in predict.MODEL_FEATURES}}
                         for request in requests])
    answers = [{"ttft_ms": prediction.ttft_ms, "latency_ms": prediction.latency_ms}
               for prediction, _ in predict.predict_rows(rows)]
    return hashlib.sha256(model_path.read_bytes()).hexdigest(), list(zip(requests, answers, strict=True))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("url")
    parser.add_argument("--model", default=str(ROOT / "models" / "latency_model.joblib"))
    parser.add_argument("--break-expected", action="store_true", help="rollback drill: expect wrong values")
    args = parser.parse_args(argv)

    sha, pairs = expected_answers(Path(args.model))
    problems = []
    live_sha = call(args.url, "/version")["model_sha256"]
    print(f"model file   local {sha[:16]}   live {live_sha[:16]}")
    if live_sha != sha:
        problems.append("the service runs another model file than the local one")
    for request, expected in pairs:
        if args.break_expected:
            expected = {name: round(value * 1.5, 1) for name, value in expected.items()}
        answer = call(args.url, "/predict", request)
        for name, value in expected.items():
            ok = abs(answer[name] - value) <= TOLERANCE * value + 0.1
            print(f"{'ok   ' if ok else 'WRONG'} {request['model']:42s} {request['prompt_tokens']:5d} "
                  f"{request['output_tokens']:4d} x{request['concurrency']}  {name:10s} expected {value:9.1f}  "
                  f"live {answer[name]:9.1f}")
            if not ok:
                problems.append(f"{name} of {request} is {answer[name]}, expected {value}")
    if problems:
        print(f"\nPARITY FAILED: {len(problems)} problem(s); first: {problems[0]}")
        return 1
    print("\nparity ok: the service answers with this model file")
    return 0


if __name__ == "__main__":
    sys.exit(main())
