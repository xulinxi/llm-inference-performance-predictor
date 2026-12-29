"""Recent /predict requests: where they are kept, and how far they are from the training data.

The dashboard's live panel reads this.  Two stores with the same two methods:

* `MemoryStore`: the last requests of this process.  Used locally and in the tests.
* `DynamoStore`: an Amazon DynamoDB table, used on AWS Lambda, where a process lives for minutes
  and several run side by side, so memory is no place to count anything.

The DynamoDB calls are two signed HTTPS requests written with the standard library.  The AWS SDK
would add about 80 MB to the image and to every cold start for one `PutItem` and one `Query`.

What is stored per request: its time, its shape (three numbers), the model file name and size and the
two estimates.  Nothing about the caller.

The same stores keep a second kind of record, one per request to an API route whatever its outcome:
route, status code and how long the service took to answer.  `summarize_service` turns them into the
numbers of the dashboard's service panel and of the daily alert (scripts/check_live_service.py).
"""
from __future__ import annotations

import datetime as dt
import hashlib
import hmac
import json
import os
import urllib.error
import urllib.request
import uuid
from collections import Counter, deque

import numpy as np

PSI_MODERATE, PSI_HIGH = 0.1, 0.25
DRIFT_FEATURES = ["prompt_tokens", "output_tokens", "concurrency", "model_gb"]
MIN_REQUESTS_FOR_PSI = 30        # below this a PSI is noise
WINDOW = 200                     # the panel looks at this many most recent requests
KEEP_DAYS = 30                   # DynamoDB deletes older items by itself (time to live)
FIELDS = ["time", "prompt_tokens", "output_tokens", "concurrency", "model_file", "model_gb", "latency_ms",
          "ttft_ms", "outside_training_range"]
INTEGER_FIELDS = {"prompt_tokens", "output_tokens", "concurrency", "status"}

# Service health: one record per request to an API route (predict.py, RECORDED_ROUTES).
REQUEST_FIELDS = ["time", "route", "status", "response_ms", "first_of_process"]
SERVICE_HOURS = 24               # the alert looks at the requests of the last day
MIN_REQUESTS_FOR_RATES = 20      # below this a share or a percentile is noise
MAX_SERVER_ERROR_SHARE = 0.05    # of the requests of the last day, once there are enough of them
MAX_SERVER_ERRORS = 3            # ... or this many answers with a 5xx status, however few requests there were
MAX_RESPONSE_MS_P95 = 250.0      # 95th percentile of the response time, first requests of a process left out


# --------------------------------------------------------------------------- drift arithmetic

def reference_bins(reference, bins: int = 10) -> dict:
    """Quantile bins of a reference sample: the inner edges and the share of the sample in each bin."""
    reference = np.asarray(reference, dtype=float)
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    # an (almost) constant reference has no inner edges: compare the share of equal values instead
    inner = np.array([reference.min() + 1e-9]) if len(edges) < 3 else edges[1:-1]
    share = np.histogram(reference, [-np.inf, *inner, np.inf])[0] / len(reference)
    return {"edges": [float(e) for e in inner], "share": [float(s) for s in share],
            "median": float(np.median(reference))}


def psi_against_bins(bins: dict, current) -> float:
    """Population stability index of `current` against a reference described by `reference_bins`."""
    current = np.asarray(current, dtype=float)
    cur_share = np.histogram(current, [-np.inf, *bins["edges"], np.inf])[0] / len(current)
    ref_share, cur_share = np.clip(bins["share"], 1e-4, None), np.clip(cur_share, 1e-4, None)
    return float(np.sum((cur_share - ref_share) * np.log(cur_share / ref_share)))


def psi_level(value: float) -> str:
    return "high" if value > PSI_HIGH else "moderate" if value > PSI_MODERATE else "none"


def summarize(records: list[dict], reference: dict, store: str) -> dict:
    """What the dashboard shows about the most recent requests (newest first in `records`)."""
    out = {"store": store, "window": WINDOW, "n": len(records), "min_requests_for_psi": MIN_REQUESTS_FOR_PSI,
           "thresholds": {"psi_moderate": PSI_MODERATE, "psi_high": PSI_HIGH},
           "newest": records[0]["time"] if records else None, "oldest": records[-1]["time"] if records else None,
           "features": [], "models": [], "outside_training_range": 0, "recent": records[:10]}
    if not records:
        return out
    for name in DRIFT_FEATURES:
        values = [r[name] for r in records if r.get(name) is not None]
        if not values or name not in reference:
            continue
        row = {"feature": name, "reference_median": reference[name]["median"],
               "current_median": float(np.median(values)), "psi": None, "drift": None}
        if len(values) >= MIN_REQUESTS_FOR_PSI:
            row["psi"] = round(psi_against_bins(reference[name], values), 3)
            row["drift"] = psi_level(row["psi"])
        out["features"].append(row)
    counts = Counter(r.get("model_file") or "custom descriptor" for r in records)
    out["models"] = [{"model_file": name, "requests": n} for name, n in counts.most_common(8)]
    out["outside_training_range"] = sum(1 for r in records if r.get("outside_training_range"))
    return out


def new_request_record(route: str, status: int, response_ms: float, first_of_process: bool) -> dict:
    now = dt.datetime.now(dt.UTC)
    return {"time": now.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z", "route": route, "status": int(status),
            "response_ms": round(float(response_ms), 2), "first_of_process": bool(first_of_process)}


def percentile(values: list[float], q: float) -> float | None:
    return round(float(np.percentile(values, q)), 1) if values else None


def summarize_service(records: list[dict], store: str, now: dt.datetime | None = None) -> dict:
    """Error share and response time of the API requests of the last SERVICE_HOURS (newest first in `records`).

    A 4xx answer is the service working (it refused an invalid request) and is counted apart from the
    5xx answers, which are its failures.  The first request of a process pays for one-time work (on AWS
    Lambda: a new instance), so the percentiles are taken over the others and the first ones are shown
    apart.  `alerts` is what scripts/check_live_service.py fails on.
    """
    now = now or dt.datetime.now(dt.UTC)
    since = (now - dt.timedelta(hours=SERVICE_HOURS)).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"
    recent = [r for r in records if r["time"] >= since]
    # the store returns at most WINDOW records: when all of them are younger than a day, the day is not complete
    truncated = len(records) >= WINDOW and len(recent) == len(records)
    server = [r for r in recent if r["status"] >= 500]
    client = [r for r in recent if 400 <= r["status"] < 500]
    warm = [r["response_ms"] for r in recent if not r["first_of_process"]]
    first = [r["response_ms"] for r in recent if r["first_of_process"]]
    n = len(recent)
    out = {"store": store, "hours": SERVICE_HOURS, "n": n, "stored": len(records), "truncated": truncated,
           "newest": records[0]["time"] if records else None,
           "server_errors": len(server), "client_errors": len(client),
           "server_error_share": round(len(server) / n, 4) if n else None,
           "response_ms": {"n": len(warm), "p50": percentile(warm, 50), "p95": percentile(warm, 95),
                           "max": percentile(warm, 100)},
           "first_of_process": {"n": len(first), "p50": percentile(first, 50), "max": percentile(first, 100)},
           "routes": [{"route": route, "requests": count,
                       "server_errors": sum(1 for r in server if r["route"] == route)}
                      for route, count in Counter(r["route"] for r in recent).most_common()],
           "thresholds": {"min_requests": MIN_REQUESTS_FOR_RATES, "server_error_share": MAX_SERVER_ERROR_SHARE,
                          "server_errors": MAX_SERVER_ERRORS, "response_ms_p95": MAX_RESPONSE_MS_P95},
           "recent": records[:WINDOW], "alerts": []}
    if len(server) >= MAX_SERVER_ERRORS:
        out["alerts"].append(f"{len(server)} requests of the last {SERVICE_HOURS} hours were answered with a "
                             f"5xx status (limit: fewer than {MAX_SERVER_ERRORS})")
    elif n >= MIN_REQUESTS_FOR_RATES and len(server) / n > MAX_SERVER_ERROR_SHARE:
        out["alerts"].append(f"{len(server) / n:.1%} of the {n} requests of the last {SERVICE_HOURS} hours were "
                             f"answered with a 5xx status (limit {MAX_SERVER_ERROR_SHARE:.0%})")
    if len(warm) >= MIN_REQUESTS_FOR_RATES and out["response_ms"]["p95"] > MAX_RESPONSE_MS_P95:
        out["alerts"].append(f"95th percentile of the response time over the last {SERVICE_HOURS} hours: "
                             f"{out['response_ms']['p95']:.0f} ms over {len(warm)} requests "
                             f"(limit {MAX_RESPONSE_MS_P95:.0f} ms)")
    return out


def new_record(shape: dict, model_file: str | None, model_gb: float, latency_ms: float, ttft_ms: float,
               outside_training_range: bool) -> dict:
    now = dt.datetime.now(dt.UTC)
    return {"time": now.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z", **{k: int(shape[k]) for k in DRIFT_FEATURES[:3]},
            "model_file": model_file, "model_gb": round(float(model_gb), 4), "latency_ms": float(latency_ms),
            "ttft_ms": float(ttft_ms), "outside_training_range": bool(outside_training_range)}


# --------------------------------------------------------------------------- stores

class MemoryStore:
    name = "memory of this process (lost on restart)"

    def __init__(self, size: int = WINDOW) -> None:
        self._records: deque[dict] = deque(maxlen=size)
        self._requests: deque[dict] = deque(maxlen=size)

    def add(self, record: dict) -> None:
        self._records.appendleft(record)

    def recent(self, limit: int = WINDOW) -> list[dict]:
        return list(self._records)[:limit]

    def add_request(self, record: dict) -> None:
        self._requests.appendleft(record)

    def recent_requests(self, limit: int = WINDOW) -> list[dict]:
        return list(self._requests)[:limit]


class StoreError(RuntimeError):
    pass


class DynamoStore:
    """Two partitions ("predict" and "http"), each sorted by time: the newest records are one Query away."""
    name = "DynamoDB table"

    def __init__(self, table: str, region: str, timeout: float = 2.0) -> None:
        self.table, self.region, self.timeout = table, region, timeout
        self.host = f"dynamodb.{region}.amazonaws.com"

    # -- public
    def add(self, record: dict) -> None:
        self._put("predict", record, FIELDS)

    def recent(self, limit: int = WINDOW) -> list[dict]:
        return self._newest("predict", limit, FIELDS)

    def add_request(self, record: dict) -> None:
        self._put("http", record, REQUEST_FIELDS)

    def recent_requests(self, limit: int = WINDOW) -> list[dict]:
        return self._newest("http", limit, REQUEST_FIELDS)

    def _put(self, partition: str, record: dict, fields: list[str]) -> None:
        expires = int(dt.datetime.now(dt.UTC).timestamp()) + KEEP_DAYS * 86400
        item = {"pk": {"S": partition}, "sk": {"S": f"{record['time']}#{uuid.uuid4().hex[:8]}"},
                "expires": {"N": str(expires)}, **to_attributes(record, fields)}
        self._call("PutItem", {"TableName": self.table, "Item": item})

    def _newest(self, partition: str, limit: int, fields: list[str]) -> list[dict]:
        answer = self._call("Query", {
            "TableName": self.table, "KeyConditionExpression": "pk = :p",
            "ExpressionAttributeValues": {":p": {"S": partition}}, "ScanIndexForward": False, "Limit": limit,
            "ConsistentRead": True})      # a request answered a moment ago must be in the answer (smoke test, alert)
        return [from_attributes(item, fields) for item in answer.get("Items", [])]

    # -- signed request (AWS Signature Version 4)
    def _call(self, action: str, payload: dict) -> dict:
        body = json.dumps(payload).encode()
        try:
            headers = sign(body, self.host, self.region, f"DynamoDB_20120810.{action}",
                           os.environ["AWS_ACCESS_KEY_ID"], os.environ["AWS_SECRET_ACCESS_KEY"],
                           os.environ.get("AWS_SESSION_TOKEN"))
            request = urllib.request.Request(f"https://{self.host}/", data=body, headers=headers, method="POST")
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                return json.loads(response.read() or b"{}")
        except urllib.error.HTTPError as error:
            detail = error.read().decode(errors="replace")[:200]
            raise StoreError(f"DynamoDB {action} failed with HTTP {error.code}: {detail}") from error
        except (urllib.error.URLError, TimeoutError, KeyError) as error:
            raise StoreError(f"DynamoDB {action} failed: {error!r}") from error


def to_attributes(record: dict, fields: list[str] = FIELDS) -> dict:
    out = {}
    for key in fields:
        value = record.get(key)
        if value is None:
            continue
        if isinstance(value, bool):
            out[key] = {"BOOL": value}
        elif isinstance(value, (int, float)):
            out[key] = {"N": repr(value)}
        else:
            out[key] = {"S": str(value)}
    return out


def from_attributes(item: dict, fields: list[str] = FIELDS) -> dict:
    out = {key: None for key in fields}
    for key in fields:
        if key not in item:
            continue
        (kind, value), = item[key].items()
        if kind == "N":
            number = float(value)
            out[key] = int(number) if key in INTEGER_FIELDS else number
        else:
            out[key] = value
    return out


def sign(body: bytes, host: str, region: str, target: str, access_key: str, secret_key: str,
         session_token: str | None, now: dt.datetime | None = None) -> dict:
    """Headers of a signed DynamoDB request (AWS Signature Version 4)."""
    now = now or dt.datetime.now(dt.UTC)
    amz_date, date = now.strftime("%Y%m%dT%H%M%SZ"), now.strftime("%Y%m%d")
    headers = {"content-type": "application/x-amz-json-1.0", "host": host, "x-amz-date": amz_date,
               "x-amz-target": target}
    if session_token:
        headers["x-amz-security-token"] = session_token
    signed = ";".join(sorted(headers))
    canonical = "\n".join(["POST", "/", "", *[f"{k}:{headers[k]}" for k in sorted(headers)], "", signed,
                           hashlib.sha256(body).hexdigest()])
    scope = f"{date}/{region}/dynamodb/aws4_request"
    to_sign = "\n".join(["AWS4-HMAC-SHA256", amz_date, scope, hashlib.sha256(canonical.encode()).hexdigest()])
    key = f"AWS4{secret_key}".encode()
    for part in (date, region, "dynamodb", "aws4_request"):
        key = hmac.new(key, part.encode(), hashlib.sha256).digest()
    signature = hmac.new(key, to_sign.encode(), hashlib.sha256).hexdigest()
    headers["authorization"] = (f"AWS4-HMAC-SHA256 Credential={access_key}/{scope}, SignedHeaders={signed}, "
                                f"Signature={signature}")
    del headers["host"]      # urllib sets it from the URL
    return headers


def make_store():
    """DynamoDB when the service is told a table name (deploy/cloudformation.yaml does that), else memory."""
    table = os.environ.get("REQUEST_TABLE")
    if table:
        return DynamoStore(table, os.environ.get("AWS_REGION", "us-east-1"))
    return MemoryStore()
