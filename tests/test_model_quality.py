"""Quality gate: fail the build if a retrained model is clearly worse than the one in the README.

The shipped model reaches 5.8 % (latency) and 12.7 % (time to first token) on the held-out request
shapes, with 95 % intervals of 5.3 to 6.4 % and 11.0 to 14.4 % (bootstrap over the 36 shapes, see
perf_predictor/evaluation.py).  The limits sit above the upper ends of those intervals, by a quarter
for latency and a tenth for the time to first token: a model that crosses them is worse than the
shipped one beyond what the test shapes leave to chance.  They are a floor for any model; the finer
question "worse than the model in service?" is answered by scripts/release_gate.py.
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
