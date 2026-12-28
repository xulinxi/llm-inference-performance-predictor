"""Call a running prediction service and check that the answers make sense.

    python3 deploy/smoke_test.py http://localhost:8080
    python3 deploy/smoke_test.py https://<id>.lambda-url.us-east-1.on.aws

Uses only the standard library, so it runs anywhere.
"""
from __future__ import annotations

import json
import sys
import time
import urllib.request


def call(base_url: str, path: str, payload: dict | None = None) -> tuple[dict | list, float]:
    data = None if payload is None else json.dumps(payload).encode()
    request = urllib.request.Request(base_url.rstrip("/") + path, data=data,
                                     headers={"Content-Type": "application/json"})
    started = time.perf_counter()
    with urllib.request.urlopen(request, timeout=60) as response:
        body = json.loads(response.read())
    return body, (time.perf_counter() - started) * 1000


def main() -> None:
    base_url = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8080"

    health, ms = call(base_url, "/health")
    assert health["status"] == "ok", health
    print(f"GET  /health     {ms:7.0f} ms  {health}")

    models, ms = call(base_url, "/models")
    assert len(models) > 0
    print(f"GET  /models     {ms:7.0f} ms  {len(models)} benchmarked model files")

    request = {"model": models[len(models) // 2]["model_file"], "prompt_tokens": 800, "output_tokens": 150,
               "concurrency": 4}
    prediction, ms = call(base_url, "/predict", request)
    assert 0 < prediction["ttft_ms"] <= prediction["latency_ms"], prediction
    print(f"POST /predict    {ms:7.0f} ms  {request}\n      -> {prediction}")

    target = {"prompt_tokens": 800, "output_tokens": 150, "concurrency": 4, "max_latency_ms": 3000}
    recommendation, ms = call(base_url, "/recommend", target)
    candidates = recommendation["candidates"]
    assert len(candidates) == len(models), recommendation
    assert recommendation["recommended"] in (None, candidates[0]["model"]), recommendation
    assert all(c["meets_target"] == (c["latency_ms"] <= target["max_latency_ms"]) for c in candidates), recommendation
    n_ok = sum(c["meets_target"] for c in candidates)
    print(f"POST /recommend  {ms:7.0f} ms  {target}\n      -> recommended {recommendation['recommended']}, "
          f"{n_ok} of {len(candidates)} models meet the target")
    print("smoke test passed")


if __name__ == "__main__":
    main()
