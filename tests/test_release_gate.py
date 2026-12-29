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

from perf_predictor.evaluation import evaluate_artifact, paired_difference, summarize  # noqa: E402

MODEL = ROOT / "models" / "latency_model.joblib"
DASHBOARD = ROOT / "web" / "dashboard.json"


@pytest.fixture(scope="module")
def shipped() -> dict:
    return evaluate_artifact(MODEL)


def worse(evaluation: dict, target: str, factor: float) -> dict:
    """The same evaluation with every shape's error of one target multiplied by `factor`."""
    changed = copy.deepcopy(evaluation)
    for shape in changed["ape_by_shape"][target].values():
        shape["mean_ape"] *= factor
    return changed


def as_dashboard(tmp_path, evaluation: dict, name: str = "dashboard.json") -> str:
    document = json.loads(DASHBOARD.read_text())
    document["evaluation"] = evaluation
    path = tmp_path / name
    path.write_text(json.dumps(document))
    return str(path)


def test_the_evaluation_reproduces_the_reported_errors_and_brackets_them(shipped):
    reported = json.loads((ROOT / "models" / "metrics.json").read_text())["metrics"]
    for target, values in summarize(shipped).items():
        # the same fit as in train.py; half a point of room for another platform than the one that trained
        assert values["mape"] == pytest.approx(reported[target]["test_unseen_shapes"]["mape"], abs=0.5)
        assert values["ci95"][0] < values["mape"] < values["ci95"][1]
        assert (values["ci95"][1] - values["ci95"][0]) / values["mape"] > 0.05     # 36 shapes: not a point value
    assert shipped["test_set"]["shapes"] == 36 and shipped["test_set"]["rows"] == 36 * 28


def test_the_shipped_model_passes_against_itself_and_against_its_dashboard(shipped):
    difference = paired_difference(shipped, shipped)
    assert all(values["difference"] == 0 and values["ci95"] == [0, 0] for values in difference.values())
    assert release_gate.main(["--candidate", str(MODEL)]) == 0
    assert release_gate.main(["--candidate", str(MODEL), "--baseline", str(DASHBOARD)]) == 0


@pytest.mark.parametrize("target", release_gate.TARGETS)
def test_a_candidate_that_is_worse_on_every_shape_is_blocked(shipped, target):
    candidate = {"label": "candidate", "evaluation": worse(shipped, target, 1.10)}
    rows, kind = release_gate.decide(candidate, {"label": "baseline", "evaluation": shipped, "mape": {}})
    assert kind == "paired by request shape"
    assert [row["target"] for row in rows if not row["passed"]] == [target]
    assert "BLOCKED" in release_gate.report(rows, kind, candidate, {"label": "baseline", "evaluation": shipped})


def test_a_better_candidate_and_a_candidate_inside_the_noise_pass(shipped):
    baseline = {"label": "baseline", "evaluation": shipped, "mape": {}}
    better = {"label": "candidate", "evaluation": worse(shipped, "ttft_ms", 0.8)}
    assert all(row["passed"] for row in release_gate.decide(better, baseline)[0])
    # worse on half of the shapes, better on the other half by the same factor: no clear direction
    mixed = copy.deepcopy(shipped)
    for index, shape in enumerate(sorted(mixed["ape_by_shape"]["latency_ms"])):
        mixed["ape_by_shape"]["latency_ms"][shape]["mean_ape"] *= 1.15 if index % 2 else 0.85
    rows, _ = release_gate.decide({"label": "candidate", "evaluation": mixed}, baseline)
    latency = next(row for row in rows if row["target"] == "latency_ms")
    assert latency["passed"] and latency["ci95"][0] < 0 < latency["ci95"][1]
    # worse on every shape, so certainly worse, but by 1 %: real and irrelevant
    tiny = {"label": "candidate", "evaluation": worse(shipped, "latency_ms", 1.01)}
    rows, _ = release_gate.decide(tiny, baseline)
    latency = next(row for row in rows if row["target"] == "latency_ms")
    assert latency["ci95"][0] > 0 and latency["passed"]


def test_different_test_rows_give_no_verdict_instead_of_a_comparison(tmp_path, shipped, capsys):
    other = copy.deepcopy(shipped)
    other["test_set"] = {**other["test_set"], "rows": other["test_set"]["rows"] + 28, "sha256": "0" * 16}
    for target in release_gate.TARGETS:                       # far better numbers, on other rows
        for shape in other["ape_by_shape"][target].values():
            shape["mean_ape"] *= 0.1
    assert release_gate.main(["--candidate", str(MODEL), "--baseline", as_dashboard(tmp_path, other)]) == 0
    assert "not compared" in capsys.readouterr().out
    with pytest.raises(ValueError):
        paired_difference(shipped, other)


def test_a_baseline_without_per_shape_errors_is_compared_on_its_summary(tmp_path, shipped):
    document = json.loads(DASHBOARD.read_text())
    del document["evaluation"]
    path = tmp_path / "old-dashboard.json"
    path.write_text(json.dumps(document))
    assert release_gate.main(["--candidate", str(MODEL), "--baseline", str(path)]) == 0
    for target in release_gate.TARGETS:                       # a baseline far better than the candidate's interval
        document["metrics"][target]["test_unseen_shapes"]["mape"] *= 0.5
    path.write_text(json.dumps(document))
    assert release_gate.main(["--candidate", str(MODEL), "--baseline", str(path)]) == 1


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


def test_live_check_compares_the_model_file_of_the_service_with_the_checkout():
    import hashlib
    sha = hashlib.sha256(MODEL.read_bytes()).hexdigest()
    alerts, notes = check_live_service.model_findings({"model_sha256": sha}, str(MODEL))
    assert alerts == [] and sha[:16] in notes[0]
    alerts, _ = check_live_service.model_findings(
        {"model_sha256": "f" * 64, "trained_at": "later", "build": {"workflow_run": "123"}}, str(MODEL))
    assert len(alerts) == 1 and "123" in alerts[0]
