"""Recent /predict requests: where they are kept, and how far they are from the training data.

The dashboard's live panel reads this.  Two stores with the same two methods:

* `MemoryStore`: the last requests of this process.  Used locally and in the tests.
* `DynamoStore`: an Amazon DynamoDB table, used on AWS Lambda, where a process lives for minutes
  and several run side by side, so memory is no place to count anything.

The DynamoDB calls are two signed HTTPS requests written with the standard library.  The AWS SDK
would add about 80 MB to the image and to every cold start for one `PutItem` and one `Query`.

What is stored per request: its time, its shape (three numbers), the model file name and size and the
two estimates.  Nothing about the caller.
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

    def add(self, record: dict) -> None:
        self._records.appendleft(record)

    def recent(self, limit: int = WINDOW) -> list[dict]:
        return list(self._records)[:limit]


class StoreError(RuntimeError):
    pass


class DynamoStore:
    """One partition ("predict"), sorted by time: the newest requests are one Query away."""
    name = "DynamoDB table"

    def __init__(self, table: str, region: str, timeout: float = 2.0) -> None:
        self.table, self.region, self.timeout = table, region, timeout
        self.host = f"dynamodb.{region}.amazonaws.com"

    # -- public
    def add(self, record: dict) -> None:
        expires = int(dt.datetime.now(dt.UTC).timestamp()) + KEEP_DAYS * 86400
        item = {"pk": {"S": "predict"}, "sk": {"S": f"{record['time']}#{uuid.uuid4().hex[:8]}"},
                "expires": {"N": str(expires)}, **to_attributes(record)}
        self._call("PutItem", {"TableName": self.table, "Item": item})

    def recent(self, limit: int = WINDOW) -> list[dict]:
        answer = self._call("Query", {
            "TableName": self.table, "KeyConditionExpression": "pk = :p",
            "ExpressionAttributeValues": {":p": {"S": "predict"}}, "ScanIndexForward": False, "Limit": limit})
        return [from_attributes(item) for item in answer.get("Items", [])]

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


def to_attributes(record: dict) -> dict:
    out = {}
    for key in FIELDS:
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


def from_attributes(item: dict) -> dict:
    out = {key: None for key in FIELDS}
    for key in FIELDS:
        if key not in item:
            continue
        (kind, value), = item[key].items()
        if kind == "N":
            number = float(value)
            out[key] = int(number) if key in ("prompt_tokens", "output_tokens", "concurrency") else number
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
