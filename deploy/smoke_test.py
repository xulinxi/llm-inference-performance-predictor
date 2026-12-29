"""Call a running prediction service and check that the answers make sense.

    python3 deploy/smoke_test.py http://localhost:8080
    python3 deploy/smoke_test.py https://<id>.lambda-url.us-east-1.on.aws

Uses only the standard library, so it runs anywhere.
"""
from __future__ import annotations

import json
import sys
import time
import urllib.error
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

    version, ms = call(base_url, "/version")
    assert len(version["model_sha256"]) == 64 and version["trained_at"] == health["trained_at"], version
    print(f"GET  /version    {ms:7.0f} ms  model file {version['model_sha256'][:16]}, build {version['build'] or 'local'}")

    models, ms = call(base_url, "/models")
    assert len(models) > 0
    print(f"GET  /models     {ms:7.0f} ms  {len(models)} benchmarked model files")

    request = {"model": models[len(models) // 2]["model_file"], "prompt_tokens": 800, "output_tokens": 150,
               "concurrency": 4}
    prediction, ms = call(base_url, "/predict", request)
    assert 0 < prediction["ttft_ms"] <= prediction["latency_ms"], prediction
    print(f"POST /predict    {ms:7.0f} ms  {request}\n      -> {prediction}")

    explanation, ms = call(base_url, "/explain", request)
    for target_name in ("latency_ms", "ttft_ms"):
        part = explanation[target_name]
        product = part["baseline_ms"]
        for factor in part["factors"]:
            product *= factor["factor"]
        assert abs(product - part["prediction_ms"]) <= 0.002 * part["prediction_ms"], part
    print(f"POST /explain    {ms:7.0f} ms  latency = {explanation['latency_ms']['baseline_ms']:.0f} ms baseline "
          f"x {len(explanation['latency_ms']['factors'])} factors; largest: "
          f"{explanation['latency_ms']['factors'][0]['feature']} x {explanation['latency_ms']['factors'][0]['factor']:.2f}")

    for path, marker in (("/", "How long will this request take?"), ("/dashboard", "Monitoring")):
        started = time.perf_counter()
        with urllib.request.urlopen(base_url.rstrip("/") + path, timeout=60) as response:
            page = response.read().decode()
        assert marker in page, f"{path} does not look like the web page"
        print(f"GET  {path:<11s} {(time.perf_counter() - started) * 1000:7.0f} ms  web page, {len(page)} characters")
    dashboard, ms = call(base_url, "/dashboard.json")
    assert dashboard["trained_at"] == health["trained_at"], "the dashboard numbers belong to another model"
    print(f"GET  /dashboard.json {ms:3.0f} ms  numbers of the model trained {dashboard['trained_at']}")

    live, ms = call(base_url, "/activity")
    assert live["n"] >= 1 and live["recent"][0]["prompt_tokens"] == request["prompt_tokens"], \
        "the prediction made above is missing from the recent requests"
    print(f"GET  /activity   {ms:7.0f} ms  {live['n']} recent requests, stored in: {live['store']}")

    target = {"prompt_tokens": 800, "output_tokens": 150, "concurrency": 4, "max_latency_ms": 3000}
    recommendation, ms = call(base_url, "/recommend", target)
    candidates = recommendation["candidates"]
    assert len(candidates) == len(models), recommendation
    assert recommendation["recommended"] in (None, candidates[0]["model"]), recommendation
    assert all(c["meets_target"] == (c["latency_ms"] <= target["max_latency_ms"]) for c in candidates), recommendation
    n_ok = sum(c["meets_target"] for c in candidates)
    print(f"POST /recommend  {ms:7.0f} ms  {target}\n      -> recommended {recommendation['recommended']}, "
          f"{n_ok} of {len(candidates)} models meet the target")
    try:
        service, ms = call(base_url, "/service")
    except urllib.error.HTTPError as error:      # an image from before the service health check (a rollback)
        assert error.code == 404, error
        print("GET  /service    not in this build")
    else:
        assert service["n"] >= 3 and service["routes"], "the requests made above are missing from the service health"
        times = service["response_ms"]
        print(f"GET  /service    {ms:7.0f} ms  {service['n']} API requests in {service['hours']} hours, "
              f"{service['server_errors']} server errors, response time median {times['p50']} ms "
              f"over {times['n']}; alerts: {service['alerts'] or 'none'}")
    print("smoke test passed")


if __name__ == "__main__":
    main()
