"""Quality gate: fail the build if a retrained model is clearly worse than the one in the README.

The limits leave room for small differences between platforms and library versions: the shipped
model reaches 5.8 % (latency) and 12.7 % (time to first token) on the held-out request shapes.
"""
import json
from pathlib import Path

import pytest

METRICS_FILE = Path(__file__).resolve().parent.parent / "models" / "metrics.json"
if not METRICS_FILE.exists():
    pytest.skip("models/metrics.json is missing: run `uv run python train.py` first", allow_module_level=True)

METRICS = json.loads(METRICS_FILE.read_text())["metrics"]

# Mean absolute percentage error allowed on request shapes the model has never seen.
MAX_TEST_MAPE = {"latency_ms": 8.0, "ttft_ms": 16.0}


@pytest.mark.parametrize("target", sorted(MAX_TEST_MAPE))
def test_error_on_unseen_request_shapes_stays_below_the_limit(target):
    assert METRICS[target]["test_unseen_shapes"]["mape"] <= MAX_TEST_MAPE[target]


@pytest.mark.parametrize("target", sorted(MAX_TEST_MAPE))
def test_cross_validation_and_test_error_agree(target):
    # A large gap would mean the test shapes behave differently from the training shapes.
    cv = METRICS[target]["cv_unseen_shapes"]["mape"]
    test = METRICS[target]["test_unseen_shapes"]["mape"]
    assert abs(cv - test) <= 4.0
