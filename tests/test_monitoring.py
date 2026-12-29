"""The drift checks: PSI behaves as documented and the report on the repository data keeps its meaning."""
import json

import numpy as np
import pandas as pd
import pytest

from monitoring.drift import PSI_HIGH, PSI_MODERATE, input_drift, psi, read_request_log, repository_report


def test_psi_is_near_zero_for_two_samples_of_the_same_distribution():
    rng = np.random.default_rng(0)
    assert psi(rng.lognormal(5, 1, 5000), rng.lognormal(5, 1, 5000)) < PSI_MODERATE / 2


def test_psi_is_high_when_the_distribution_moves():
    rng = np.random.default_rng(0)
    assert psi(rng.lognormal(5, 1, 5000), rng.lognormal(6, 1, 5000)) > PSI_HIGH


def test_psi_handles_features_with_few_distinct_values():
    reference = np.repeat([1, 2, 4, 8], 250)
    assert psi(reference, reference) == pytest.approx(0.0, abs=1e-9)
    assert psi(reference, np.repeat([8], 1000)) > PSI_HIGH


def test_input_drift_names_the_feature_that_moved():
    rng = np.random.default_rng(1)
    reference = pd.DataFrame({"prompt_tokens": rng.integers(16, 3000, 2000), "output_tokens": rng.integers(8, 380, 2000)})
    current = reference.sample(800, random_state=1).assign(prompt_tokens=lambda d: d["prompt_tokens"] * 3)
    result = {row["feature"]: row["drift"] for row in input_drift(reference, current, ["prompt_tokens", "output_tokens"])}
    assert result == {"prompt_tokens": "high", "output_tokens": "none"}


def test_request_log_lines_are_found_between_other_log_lines(tmp_path):
    log = tmp_path / "service.log"
    record = {"event": "predict", "prompt_tokens": 800, "output_tokens": 150, "concurrency": 4, "model_gb": 0.9}
    log.write_text("INFO: started\n" + json.dumps(record) + "\n2026-12-28 12:00:00 " + json.dumps(record)
                   + "\n{broken json\n" + json.dumps({"event": "other"}) + "\n")
    assert len(read_request_log(log)) == 2


def test_the_report_on_the_repository_data_flags_split_slots_and_nothing_else():
    report = repository_report()
    quality = {row["window"]: row for row in report["prediction_quality"]}
    for name, row in quality.items():
        assert row["alert"] == ("split" in name), name
    real, simulated = report["input_drift"]
    assert not real["simulated"] and all(feature["drift"] == "none" for feature in real["features"])
    assert simulated["simulated"] and any(feature["drift"] == "high" for feature in simulated["features"])
