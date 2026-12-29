"""The release gate and the scheduled check of the live service."""
import copy
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import check_live_service  # noqa: E402
import release_gate  # noqa: E402

SHIPPED = ROOT / "models" / "metrics.json"


def shipped() -> dict:
    return json.loads(SHIPPED.read_text())


def test_the_shipped_model_passes_against_itself():
    metrics = shipped()["metrics"]
    assert all(row["passed"] for row in release_gate.compare(metrics, metrics))
    assert release_gate.main(["--candidate", str(SHIPPED)]) == 0


@pytest.mark.parametrize("target", release_gate.TARGETS)
@pytest.mark.parametrize("key", ["test_unseen_shapes", "cv_unseen_shapes"])
def test_a_worse_candidate_is_blocked(tmp_path, target, key):
    candidate = copy.deepcopy(shipped())
    candidate["metrics"][target][key]["mape"] *= 1.10          # 10 % worse, tolerance is 5 %
    path = tmp_path / "metrics.json"
    path.write_text(json.dumps(candidate))
    assert release_gate.main(["--candidate", str(path)]) == 1
    failed = [row for row in release_gate.compare(candidate["metrics"], shipped()["metrics"]) if not row["passed"]]
    assert [(row["target"]) for row in failed] == [target]


def test_a_slightly_different_or_better_candidate_passes(tmp_path):
    candidate = copy.deepcopy(shipped())
    candidate["metrics"]["latency_ms"]["test_unseen_shapes"]["mape"] *= 1.03   # inside the tolerance
    candidate["metrics"]["ttft_ms"]["test_unseen_shapes"]["mape"] *= 0.80      # better
    path = tmp_path / "metrics.json"
    path.write_text(json.dumps(candidate))
    assert release_gate.main(["--candidate", str(path)]) == 0


def test_the_dashboard_file_can_serve_as_the_baseline():
    assert release_gate.main(["--candidate", str(SHIPPED), "--baseline", str(ROOT / "web" / "dashboard.json")]) == 0


def activity(n, outside, psi=None):
    return {"n": n, "store": "test", "outside_training_range": outside,
            "features": [{"feature": "prompt_tokens", "psi": psi, "drift": None if psi is None else "high",
                          "current_median": 3000, "reference_median": 225.5}]}


def test_live_check_alerts_on_an_unhealthy_service_and_on_traffic_outside_the_training_range():
    assert check_live_service.findings({"status": "ok"}, activity(100, 5))[0] == []
    assert len(check_live_service.findings({"status": "down"}, activity(100, 5))[0]) == 1
    assert len(check_live_service.findings({"status": "ok"}, activity(100, 30))[0]) == 1
    # too few requests say nothing about the traffic
    assert check_live_service.findings({"status": "ok"}, activity(10, 10))[0] == []


def test_live_check_reports_psi_but_fails_on_it_only_on_request():
    alerts, notes = check_live_service.findings({"status": "ok"}, activity(100, 0, psi=4.2))
    assert alerts == [] and any("PSI of prompt_tokens" in note for note in notes)
    assert len(check_live_service.findings({"status": "ok"}, activity(100, 0, psi=4.2), fail_on_psi=True)[0]) == 1


def test_live_check_fails_when_the_service_cannot_be_reached():
    assert check_live_service.main(["http://127.0.0.1:9"]) == 1
