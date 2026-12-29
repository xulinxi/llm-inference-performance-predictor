"""Contract tests of the prediction service, run against the real trained model."""
import json
import math
from pathlib import Path

import pytest

MODEL_FILE = Path(__file__).resolve().parent.parent / "models" / "latency_model.joblib"
if not MODEL_FILE.exists():
    pytest.skip("models/latency_model.joblib is missing: run `uv run python train.py` first",
                allow_module_level=True)

from fastapi.testclient import TestClient  # noqa: E402

import predict  # noqa: E402

client = TestClient(predict.app)
SHAPE = {"prompt_tokens": 800, "output_tokens": 150, "concurrency": 4}


def any_model() -> str:
    return client.get("/models").json()[0]["model_file"]


def test_health():
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["models_in_catalog"] > 0


def test_catalog_lists_the_benchmarked_model_files():
    catalog = client.get("/models").json()
    assert len(catalog) >= 20
    assert {"model_file", "base_model", "quant", "n_params_m", "bits_per_weight"} <= set(catalog[0])


def test_predict_for_a_known_model():
    response = client.post("/predict", json={"model": any_model(), **SHAPE})
    assert response.status_code == 200
    body = response.json()
    assert body["known_model"] is True
    assert 0 < body["ttft_ms"] <= body["latency_ms"]
    assert body["throughput_tokens_per_s"] > 0
    assert body["warnings"] == []


def test_longer_answers_take_longer():
    model = any_model()
    short = client.post("/predict", json={"model": model, **SHAPE, "output_tokens": 50}).json()
    long = client.post("/predict", json={"model": model, **SHAPE, "output_tokens": 300}).json()
    assert long["latency_ms"] > short["latency_ms"]


def test_bigger_models_are_slower():
    catalog = sorted(client.get("/models").json(), key=lambda m: m["n_params_m"])
    small = client.post("/predict", json={"model": catalog[0]["model_file"], **SHAPE}).json()
    large = client.post("/predict", json={"model": catalog[-1]["model_file"], **SHAPE}).json()
    assert large["latency_ms"] > small["latency_ms"]


def test_predict_for_a_model_described_by_the_caller():
    descriptor = {"n_params_m": 7000.0, "bits_per_weight": 4.9, "n_layer": 32, "n_embd": 4096, "n_ff": 14336,
                  "n_head_kv": 8, "n_vocab": 128000}
    response = client.post("/predict", json={"model_descriptor": descriptor, **SHAPE})
    assert response.status_code == 200
    body = response.json()
    assert body["known_model"] is False
    assert any("not benchmarked" in warning for warning in body["warnings"])
    assert any("n_params_m" in warning for warning in body["warnings"])   # larger than anything benchmarked
    assert any("probably longer" in warning for warning in body["warnings"])
    half = client.post("/predict", json={"model_descriptor": {**descriptor, "n_params_m": 3500.0}, **SHAPE}).json()
    assert body["latency_ms"] > half["latency_ms"] > 0                    # the descriptor is actually used


def test_a_benchmarked_file_gets_the_same_answer_by_name_and_by_descriptor():
    entry = client.get("/models").json()[0]
    descriptor = {name: entry[name] for name in predict.MODEL_FEATURES}
    by_name = client.post("/predict", json={"model": entry["model_file"], **SHAPE}).json()
    by_descriptor = client.post("/predict", json={"model_descriptor": descriptor, **SHAPE}).json()
    assert by_descriptor["latency_ms"] == by_name["latency_ms"]
    assert by_descriptor["ttft_ms"] == by_name["ttft_ms"]


def test_decode_speed_is_only_reported_when_the_two_estimates_can_resolve_it():
    model = any_model()
    decode_heavy = client.post("/predict", json={"model": model, "prompt_tokens": 64, "output_tokens": 300,
                                                 "concurrency": 1}).json()
    assert decode_heavy["decode_tokens_per_s"] > 0
    assert decode_heavy["warnings"] == []

    prompt_heavy = client.post("/predict", json={"model": model, "prompt_tokens": 2877, "output_tokens": 12,
                                                 "concurrency": 2}).json()
    share = (prompt_heavy["latency_ms"] - prompt_heavy["ttft_ms"]) / prompt_heavy["latency_ms"]
    assert share < predict.MIN_DECODE_SHARE, "pick a shape whose latency is dominated by reading the prompt"
    assert prompt_heavy["decode_tokens_per_s"] is None
    assert any("decode_tokens_per_s is not reported" in warning for warning in prompt_heavy["warnings"])


def test_the_bare_url_shows_the_web_page_and_the_api_documentation_stays_available():
    page = client.get("/")
    assert page.status_code == 200 and page.headers["content-type"].startswith("text/html")
    assert "How long will this request take?" in page.text
    assert client.get("/style.css").headers["content-type"].startswith("text/css")
    assert client.get("/docs").status_code == 200


def test_the_dashboard_page_and_its_data_are_served():
    assert "Monitoring" in client.get("/dashboard").text
    data = client.get("/dashboard.json").json()
    assert data["trained_at"] == client.get("/health").json()["trained_at"], \
        "web/dashboard.json belongs to another model: run scripts/build_dashboard_data.py"
    assert {q["alert"] for q in data["monitoring"]["prediction_quality"]} == {True, False}


def test_web_pages_load_nothing_from_other_hosts():
    for path in ("/", "/dashboard"):
        text = client.get(path).text
        assert "http://" not in text and "https://" not in text, f"{path} must work without internet access"


@pytest.mark.parametrize("body", [
    {"model": "qwen2.5-1.5b-instruct-q4_k_m.gguf", "prompt_tokens": 800, "output_tokens": 150, "concurrency": 4},
    {"model_descriptor": {"n_params_m": 3821.1, "bits_per_weight": 4.9, "n_layer": 32, "n_embd": 3072, "n_ff": 8192,
                          "n_head_kv": 32, "n_vocab": 32064},
     "prompt_tokens": 200, "output_tokens": 300, "concurrency": 1},
])
def test_an_explanation_multiplies_out_to_the_prediction(body):
    explanation = client.post("/explain", json=body).json()
    prediction = client.post("/predict", json=body).json()
    for target in ("latency_ms", "ttft_ms"):
        part = explanation[target]
        product = part["baseline_ms"] * math.prod(factor["factor"] for factor in part["factors"])
        assert product == pytest.approx(part["prediction_ms"], rel=1e-3)
        assert part["prediction_ms"] == pytest.approx(prediction[target], rel=1e-3, abs=0.1)
    terms = explanation["latency_ms"]["mechanistic_ms"]
    assert sum(value for name, value in terms.items() if name != "total") == pytest.approx(terms["total"], rel=1e-6)


def test_explain_rejects_what_predict_rejects():
    assert client.post("/explain", json={"model": "no-such-model.gguf", "prompt_tokens": 10, "output_tokens": 10,
                                         "concurrency": 1}).status_code == 404
    assert client.post("/explain", json={"model": "x", "prompt_tokens": -1, "output_tokens": 10,
                                         "concurrency": 1}).status_code == 422


def test_every_prediction_writes_one_log_line_for_the_drift_monitor(caplog):
    predict.request_log.addHandler(caplog.handler)
    try:
        client.post("/predict", json={"model": "qwen2.5-1.5b-instruct-q4_k_m.gguf", "prompt_tokens": 321,
                                      "output_tokens": 45, "concurrency": 2})
    finally:
        predict.request_log.removeHandler(caplog.handler)
    lines = [json.loads(record.getMessage()) for record in caplog.records if record.name == "perf_predictor.requests"]
    assert [line["event"] for line in lines] == ["predict", "request"]      # the second one is for the service health
    assert lines[1]["route"] == "/predict" and lines[1]["status"] == 200
    assert lines[0]["event"] == "predict" and lines[0]["prompt_tokens"] == 321 and lines[0]["model_gb"] > 0


def test_unknown_model_name_is_a_404():
    assert client.post("/predict", json={"model": "no-such-model.gguf", **SHAPE}).status_code == 404


@pytest.mark.parametrize("payload", [
    {**SHAPE},                                                        # neither model nor descriptor
    {"model": "x.gguf", **SHAPE, "concurrency": 0},                   # below the valid range
    {"model": "x.gguf", **SHAPE, "concurrency": 9},                   # more than the server has slots
    {"model": "x.gguf", **SHAPE, "prompt_tokens": 4000, "output_tokens": 500},   # does not fit the context
    {"model": "x.gguf", "prompt_tokens": "many", "output_tokens": 10, "concurrency": 1},
])
def test_invalid_requests_are_rejected(payload):
    assert client.post("/predict", json=payload).status_code == 422


DESCRIPTOR = ('"model_descriptor": {"n_params_m": %s, "bits_per_weight": 5.0, "n_layer": 28, "n_embd": 1536, '
              '"n_ff": 8960, "n_head_kv": 2, "n_vocab": %s}')


# Python's JSON parser accepts NaN, Infinity and numbers that overflow to infinity.  httpx refuses to
# send them with json=, so these bodies are sent as raw text.
@pytest.mark.parametrize(("path", "body"), [
    ("/predict", '{"model": "x.gguf", "prompt_tokens": 1e999, "output_tokens": 10, "concurrency": 1}'),
    ("/predict", '{"model": "x.gguf", "prompt_tokens": NaN, "output_tokens": 10, "concurrency": 1}'),
    ("/predict", '{"prompt_tokens": 800, "output_tokens": 150, "concurrency": 4, ' + DESCRIPTOR % ("1e999", "151936") + "}"),
    ("/predict", '{"prompt_tokens": 800, "output_tokens": 150, "concurrency": 4, ' + DESCRIPTOR % ("NaN", "151936") + "}"),
    ("/predict", '{"prompt_tokens": 800, "output_tokens": 150, "concurrency": 4, '
                 + DESCRIPTOR % ("1777.09", "9" * 400) + "}"),
    ("/recommend", '{"prompt_tokens": 800, "output_tokens": 150, "concurrency": 4, "max_latency_ms": NaN}'),
    ("/recommend", '{"prompt_tokens": 800, "output_tokens": 150, "concurrency": 4, "max_latency_ms": Infinity}'),
    ("/recommend", '{"prompt_tokens": 800, "output_tokens": 150, "concurrency": 4, "max_latency_ms": 3000, '
                   '"max_ttft_ms": -Infinity}'),
    ("/recommend", '{"prompt_tokens": 800, "output_tokens": 150, "concurrency": 4, "note": NaN}'),   # and a field is missing
])
def test_numbers_that_are_not_finite_are_rejected_with_a_readable_answer(path, body):
    response = client.post(path, content=body, headers={"Content-Type": "application/json"})
    assert response.status_code == 422
    detail = response.json()["detail"]
    assert detail and all({"loc", "msg", "type"} == set(error) for error in detail)   # the input is not echoed


@pytest.mark.parametrize(("path", "payload"), [
    ("/predict", {"model": "x.gguf", **SHAPE, "temperature": 0.7}),
    ("/recommend", {**SHAPE, "max_latency_ms": 3000, "max_ttfb_ms": 500}),          # misspelt max_ttft_ms
    ("/recommend", {**SHAPE}),                                                      # the target is missing
    ("/recommend", {**SHAPE, "max_latency_ms": 0}),
    ("/recommend", {**SHAPE, "max_latency_ms": 3000, "concurrency": 9}),
])
def test_unknown_fields_and_invalid_targets_are_rejected(path, payload):
    assert client.post(path, json=payload).status_code == 422


def test_an_oversized_body_is_rejected():
    body = '{"model": "' + "x" * (predict.MAX_BODY_BYTES + 1) + '"}'
    response = client.post("/predict", content=body, headers={"Content-Type": "application/json"})
    assert response.status_code == 413


def test_recommend_ranks_models_that_meet_the_target_first():
    body = client.post("/recommend", json={**SHAPE, "max_latency_ms": 1e9}).json()
    assert all(candidate["meets_target"] for candidate in body["candidates"])
    largest = max(body["candidates"], key=lambda c: (c["n_params_m"], c["bits_per_weight"]))
    assert body["recommended"] == largest["model"]          # with no real limit, take the biggest model

    impossible = client.post("/recommend", json={**SHAPE, "max_latency_ms": 0.001}).json()
    assert impossible["recommended"] is None
    assert not any(candidate["meets_target"] for candidate in impossible["candidates"])


@pytest.mark.parametrize("limit_on", ["latency_ms", "ttft_ms"])
def test_recommend_with_a_target_that_only_some_models_meet(limit_on):
    everything = client.post("/recommend", json={**SHAPE, "max_latency_ms": 1e9}).json()["candidates"]
    values = sorted(candidate[limit_on] for candidate in everything)
    limit = values[len(values) // 2]                                   # the median: about half the models meet it
    target = {"max_latency_ms": limit} if limit_on == "latency_ms" else {"max_latency_ms": 1e9, "max_ttft_ms": limit}
    body = client.post("/recommend", json={**SHAPE, **target}).json()

    meets = [candidate["meets_target"] for candidate in body["candidates"]]
    assert any(meets) and not all(meets)
    assert meets == sorted(meets, reverse=True)                        # all models that meet the target come first
    assert all(candidate["meets_target"] == (candidate[limit_on] <= limit) for candidate in body["candidates"])
    fast_enough = [candidate for candidate in body["candidates"] if candidate["meets_target"]]
    largest = max(fast_enough, key=lambda c: (c["n_params_m"], c["bits_per_weight"]))
    assert body["recommended"] == largest["model"]
    assert body["warnings"] == []


def test_recommend_warns_outside_the_benchmarked_range():
    body = client.post("/recommend", json={"prompt_tokens": 4000, "output_tokens": 90, "concurrency": 8,
                                           "max_latency_ms": 20000}).json()
    assert any("prompt_tokens" in warning for warning in body["warnings"])
    assert any("probably longer" in warning for warning in body["warnings"])


def test_a_prediction_shows_up_in_the_live_activity():
    before = client.get("/activity").json()["n"]
    client.post("/predict", json={"model": any_model(), "prompt_tokens": 777, "output_tokens": 33, "concurrency": 3})
    live = client.get("/activity").json()
    assert live["n"] == min(before + 1, live["window"])
    newest = live["recent"][0]
    assert (newest["prompt_tokens"], newest["output_tokens"], newest["concurrency"]) == (777, 33, 3)
    assert {row["feature"] for row in live["features"]} == {"prompt_tokens", "output_tokens", "concurrency", "model_gb"}


def test_a_failing_request_store_never_fails_a_prediction(monkeypatch):
    class Broken:
        name = "broken"

        def add(self, record):
            raise predict.StoreError("no network")

        def recent(self, limit=200):
            raise predict.StoreError("no network")

        add_request, recent_requests = add, recent

    monkeypatch.setattr(predict, "activity_store", Broken())
    assert client.post("/predict", json={"model": any_model(), **SHAPE}).status_code == 200
    assert client.get("/activity").status_code == 503
    assert client.get("/service").status_code == 503


def test_an_output_length_range_gives_a_latency_range():
    body = {"model": "qwen2.5-1.5b-instruct-q4_k_m.gguf", "prompt_tokens": 800, "output_tokens": 300, "concurrency": 4}
    plain = client.post("/predict", json=body).json()
    assert "latency_ms_low" not in plain and "decode_tokens_per_s" in plain
    ranged = client.post("/predict", json={**body, "output_tokens_low": 40}).json()
    short = client.post("/predict", json={**body, "output_tokens": 40}).json()
    assert ranged["latency_ms"] == plain["latency_ms"]                 # the upper end is the plain answer
    assert ranged["latency_ms_low"] == short["latency_ms"] < ranged["latency_ms"]
    same = client.post("/predict", json={**body, "output_tokens_low": 300}).json()
    assert same["latency_ms_low"] == same["latency_ms"]


def test_the_lower_output_length_must_not_exceed_the_upper_one():
    body = {"model": "qwen2.5-1.5b-instruct-q4_k_m.gguf", "prompt_tokens": 800, "output_tokens": 100, "concurrency": 1,
            "output_tokens_low": 101}
    assert client.post("/predict", json=body).status_code == 422
    assert client.post("/explain", json=body).status_code == 422


def test_the_api_documentation_says_that_the_output_length_is_an_assumption():
    schema = client.get("/openapi.json").json()["components"]["schemas"]["PredictRequest"]["properties"]
    assert "max_tokens" in schema["output_tokens"]["description"]
    assert "output_tokens_low" in schema


def test_the_first_example_of_the_readme_is_what_this_model_answers():
    """README, repository and service must tell the same numbers (checked while the README describes this model)."""
    readme = (Path(predict.__file__).resolve().parent / "README.md").read_text()
    if client.get("/health").json()["trained_at"] not in readme:
        pytest.skip("another model than the one the README was written for (for example a retrained one in CI)")
    answer = client.post("/predict", json={"model": "qwen2.5-1.5b-instruct-q4_k_m.gguf", "prompt_tokens": 800,
                                           "output_tokens": 150, "concurrency": 4}).json()
    assert f'"ttft_ms": {answer["ttft_ms"]}' in readme and f'"latency_ms": {answer["latency_ms"]}' in readme


def test_time_to_first_token_does_not_depend_on_the_output_length():
    """The first token is produced before any output exists; the model for it never sees the output length."""
    request = {"model": "qwen2.5-1.5b-instruct-q4_k_m.gguf", "prompt_tokens": 800, "concurrency": 4}
    answers = [client.post("/predict", json={**request, "output_tokens": n}).json() for n in (1, 20, 150, 380)]
    assert len({answer["ttft_ms"] for answer in answers}) == 1
    assert answers[0]["latency_ms"] < answers[1]["latency_ms"] < answers[2]["latency_ms"] < answers[3]["latency_ms"]
