"""The request store behind the dashboard's live panel."""
import datetime as dt
import json

import numpy as np
import pytest

from perf_predictor import activity


def record(prompt=800, model="a.gguf"):
    return activity.new_record({"prompt_tokens": prompt, "output_tokens": 150, "concurrency": 4}, model, 1.1, 1990.0,
                               771.0, False)


def test_memory_store_returns_the_newest_first_and_forgets_the_oldest():
    store = activity.MemoryStore(size=3)
    for prompt in (1, 2, 3, 4):
        store.add(record(prompt))
    assert [r["prompt_tokens"] for r in store.recent()] == [4, 3, 2]


def test_a_record_survives_the_dynamodb_attribute_format():
    original = record()
    assert activity.from_attributes(activity.to_attributes(original)) == original
    custom = activity.new_record({"prompt_tokens": 1, "output_tokens": 2, "concurrency": 3}, None, 2.5, 10.0, 5.0, True)
    assert activity.from_attributes(activity.to_attributes(custom)) == custom


def test_the_signature_has_the_structure_of_aws_signature_version_4():
    headers = activity.sign(b"{}", "dynamodb.us-east-1.amazonaws.com", "us-east-1", "DynamoDB_20120810.Query",
                            "AKIDEXAMPLE", "wJalrXUtnFEMI/K7MDENG+bPxRfiCYEXAMPLEKEY", "token",
                            now=dt.datetime(2026, 1, 2, 3, 4, 5, tzinfo=dt.UTC))
    assert headers["x-amz-date"] == "20260102T030405Z" and "host" not in headers
    assert headers["authorization"].startswith(
        "AWS4-HMAC-SHA256 Credential=AKIDEXAMPLE/20260102/us-east-1/dynamodb/aws4_request, "
        "SignedHeaders=content-type;host;x-amz-date;x-amz-security-token;x-amz-target, Signature=")
    assert len(headers["authorization"].rsplit("=", 1)[1]) == 64
    again = activity.sign(b"{} ", "dynamodb.us-east-1.amazonaws.com", "us-east-1", "DynamoDB_20120810.Query",
                          "AKIDEXAMPLE", "wJalrXUtnFEMI/K7MDENG+bPxRfiCYEXAMPLEKEY", "token",
                          now=dt.datetime(2026, 1, 2, 3, 4, 5, tzinfo=dt.UTC))
    assert again["authorization"] != headers["authorization"], "the body is part of what is signed"


def test_dynamo_store_sends_put_and_query_and_reads_the_answer(monkeypatch):
    sent = []

    class Answer:
        def __init__(self, body):
            self.body = body

        def read(self):
            return self.body

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def fake_urlopen(request, timeout):
        payload = json.loads(request.data)
        sent.append((request.get_header("X-amz-target"), payload))
        if request.get_header("X-amz-target").endswith("Query"):
            return Answer(json.dumps({"Items": [sent[0][1]["Item"]]}).encode())
        return Answer(b"{}")

    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "AKIDEXAMPLE")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "secret")
    monkeypatch.setattr(activity.urllib.request, "urlopen", fake_urlopen)
    store = activity.DynamoStore("table", "us-east-1")
    original = record()
    store.add(original)
    assert store.recent() == [original]
    (put_target, put), (query_target, query) = sent
    assert put_target == "DynamoDB_20120810.PutItem" and put["Item"]["pk"] == {"S": "predict"}
    assert int(put["Item"]["expires"]["N"]) > dt.datetime.now(dt.UTC).timestamp()
    assert query_target == "DynamoDB_20120810.Query" and query["ScanIndexForward"] is False


def test_missing_credentials_are_a_store_error_not_a_crash(monkeypatch):
    monkeypatch.delenv("AWS_ACCESS_KEY_ID", raising=False)
    with pytest.raises(activity.StoreError):
        activity.DynamoStore("table", "us-east-1").add(record())


def test_summary_reports_drift_only_with_enough_requests():
    rng = np.random.default_rng(0)
    reference = {"prompt_tokens": activity.reference_bins(rng.integers(16, 3000, 2000))}
    few = activity.summarize([record(3900) for _ in range(5)], reference, "test")
    assert few["n"] == 5 and few["features"][0]["psi"] is None
    many = activity.summarize([record(3900) for _ in range(40)], reference, "test")
    assert many["features"][0]["drift"] == "high" and many["models"] == [{"model_file": "a.gguf", "requests": 40}]
    assert activity.summarize([], reference, "test")["n"] == 0
