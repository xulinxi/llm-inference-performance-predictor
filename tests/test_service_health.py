"""Service health: every API request leaves a record, and the daily check alerts on errors and slow answers."""
import datetime as dt
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import check_live_service  # noqa: E402

import predict  # noqa: E402
from perf_predictor import activity  # noqa: E402

BODY = {"model": predict.artifact["catalog"][0]["model_file"], "prompt_tokens": 600, "output_tokens": 120,
        "concurrency": 2}
NOW = dt.datetime(2026, 12, 29, 12, 0, tzinfo=dt.UTC)


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(predict, "activity_store", activity.MemoryStore())
    monkeypatch.setitem(predict.process, "answered", 0)
    return TestClient(predict.app, raise_server_exceptions=False)


def request(minutes_ago=1.0, status=200, ms=40.0, first=False, route="/predict"):
    time = (NOW - dt.timedelta(minutes=minutes_ago)).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"
    return {"time": time, "route": route, "status": status, "response_ms": ms, "first_of_process": first}


def test_every_api_request_leaves_one_record_whatever_its_outcome(client, monkeypatch):
    assert client.post("/predict", json=BODY).status_code == 200
    assert client.post("/predict", json={**BODY, "model": "no-such-file.gguf"}).status_code == 404
    assert client.post("/explain", json={**BODY, "prompt_tokens": -1}).status_code == 422
    monkeypatch.setattr(predict, "predict_rows", lambda rows: 1 / 0)
    assert client.post("/predict", json=BODY).status_code == 500
    records = predict.activity_store.recent_requests()
    assert [(r["route"], r["status"]) for r in records] == [
        ("/predict", 500), ("/explain", 422), ("/predict", 404), ("/predict", 200)]
    assert [r["first_of_process"] for r in records] == [False, False, False, True]
    assert all(0 < r["response_ms"] < 10_000 for r in records)


def test_pages_and_read_only_routes_are_not_counted_as_traffic(client):
    for path in ("/health", "/version", "/models", "/activity", "/service", "/dashboard", "/no-such-page"):
        client.get(path)
    assert predict.activity_store.recent_requests() == []


def test_the_service_route_reports_what_the_requests_did(client, monkeypatch):
    for _ in range(4):
        client.post("/predict", json=BODY)
    monkeypatch.setattr(predict, "predict_rows", lambda rows: 1 / 0)
    client.post("/predict", json=BODY)
    answer = client.get("/service").json()
    assert (answer["n"], answer["server_errors"], answer["client_errors"]) == (5, 1, 0)
    assert answer["server_error_share"] == 0.2 and answer["alerts"] == []       # one error is below both limits
    assert answer["response_ms"]["n"] == 4 and answer["first_of_process"]["n"] == 1
    assert answer["routes"] == [{"route": "/predict", "requests": 5, "server_errors": 1}]


def test_a_failing_store_fails_neither_the_request_nor_the_next_one(client, monkeypatch):
    class Broken(activity.MemoryStore):
        def add_request(self, record):
            raise activity.StoreError("table gone")

    monkeypatch.setattr(predict, "activity_store", Broken())
    assert client.post("/predict", json=BODY).status_code == 200
    assert client.post("/recommend", json={"prompt_tokens": 600, "output_tokens": 120, "concurrency": 2,
                                           "max_latency_ms": 3000}).status_code == 200


def test_a_request_record_survives_the_dynamodb_attribute_format():
    original = activity.new_request_record("/predict", 503, 12.345, True)
    assert original["response_ms"] == 12.35
    stored = activity.to_attributes(original, activity.REQUEST_FIELDS)
    assert stored["status"] == {"N": "503"} and stored["first_of_process"] == {"BOOL": True}
    assert activity.from_attributes(stored, activity.REQUEST_FIELDS) == original


def test_only_the_requests_of_the_last_day_count():
    records = [request(5), request(60 * 23), request(60 * 25, status=500), request(60 * 48, status=500),
               request(60 * 72, status=500)]
    summary = activity.summarize_service(records, "test", now=NOW)
    assert (summary["n"], summary["stored"], summary["server_errors"], summary["alerts"]) == (2, 5, 0, [])


def test_client_errors_are_not_server_errors():
    summary = activity.summarize_service([request(i, status=422) for i in range(1, 40)], "test", now=NOW)
    assert summary["client_errors"] == 39 and summary["server_errors"] == 0 and summary["alerts"] == []


@pytest.mark.parametrize("records, alert", [
    ([request(i) for i in range(1, 41)], None),
    ([request(1, status=500), request(2, status=500)] + [request(i) for i in range(3, 12)], None),   # 2 of 11
    ([request(i, status=500) for i in (1, 2, 3)] + [request(4)], "5xx"),                              # three errors
    ([request(1, status=502), request(2, status=500)] + [request(i) for i in range(3, 33)], "5xx"),   # 2 of 32 = 6 %
    ([request(1, status=500)] + [request(i) for i in range(2, 33)], None),                            # 1 of 32 = 3 %
    ([request(i, ms=400.0) for i in range(1, 4)] + [request(i) for i in range(4, 34)], "response time"),
    ([request(i, ms=400.0) for i in range(1, 11)], None),                         # slow, but too few to say
    ([request(i, ms=3000.0, first=True) for i in range(1, 6)] + [request(i) for i in range(6, 36)], None),
])
def test_alerts_of_the_service_and_of_the_daily_check_agree(records, alert):
    summary = activity.summarize_service(records, "test", now=NOW)
    alerts, notes = check_live_service.service_findings(summary)
    assert bool(summary["alerts"]) == bool(alerts) == (alert is not None), (summary["alerts"], alerts)
    if alert:
        assert alert in summary["alerts"][0] and alert in alerts[0].replace("answered with a 5xx", "5xx")
    assert notes or alerts


def test_the_two_copies_of_the_limits_are_equal():
    for name in ("MIN_REQUESTS_FOR_RATES", "MAX_SERVER_ERROR_SHARE", "MAX_SERVER_ERRORS", "MAX_RESPONSE_MS_P95"):
        assert getattr(check_live_service, name) == getattr(activity, name), name


def test_a_full_store_inside_one_day_is_reported_as_incomplete():
    records = [request(i / 10) for i in range(1, activity.WINDOW + 1)]
    summary = activity.summarize_service(records, "test", now=NOW)
    assert summary["truncated"] is True
    assert any("less than the full period" in note for note in check_live_service.service_findings(summary)[1])


def test_the_daily_check_reads_a_build_without_the_service_route(monkeypatch, capsys):
    def get(base_url, path):
        if path == "/service":
            raise check_live_service.urllib.error.HTTPError(base_url + path, 404, "Not Found", None, None)
        return {"/health": {"status": "ok"},
                "/activity": {"n": 0, "store": "test", "outside_training_range": 0, "features": []}}[path]

    monkeypatch.setattr(check_live_service, "get", get)
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    assert check_live_service.main(["http://example.invalid"]) == 0
    assert "no /service route" in capsys.readouterr().out


def test_the_dynamo_store_keeps_requests_in_their_own_partition(monkeypatch):
    sent = []
    monkeypatch.setattr(activity.DynamoStore, "_call", lambda self, action, payload: sent.append((action, payload)) or {})
    store = activity.DynamoStore("table", "us-east-1")
    store.add_request(activity.new_request_record("/predict", 200, 10.0, False))
    assert store.recent_requests() == []
    assert sent[0][1]["Item"]["pk"] == {"S": "http"} and "prompt_tokens" not in sent[0][1]["Item"]
    assert sent[1][1]["ExpressionAttributeValues"] == {":p": {"S": "http"}} and sent[1][1]["ConsistentRead"] is True
