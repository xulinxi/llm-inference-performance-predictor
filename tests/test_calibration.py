"""The calibration experiment: its two corrections, and that the stored results match the README."""
import json
from pathlib import Path

import numpy as np

from experiments.calibration import KS, scale_and_slope_correction, scale_correction

ROOT = Path(__file__).resolve().parents[1]
RESULTS = json.loads((ROOT / "experiments" / "calibration_results.json").read_text())


def test_scale_correction_recovers_a_constant_factor():
    predicted = np.array([100.0, 250.0, 900.0])
    correct = scale_correction(predicted * 1.4, predicted)
    assert np.allclose(correct(np.array([50.0, 2000.0])), [70.0, 2800.0])


def test_scale_correction_ignores_one_outlier():
    predicted = np.array([100.0, 200.0, 300.0, 400.0, 500.0])
    measured = predicted * 1.2
    measured[0] *= 10                                   # one bad measurement
    assert np.isclose(scale_correction(measured, predicted)(1000.0), 1200.0)


def test_scale_and_slope_correction_recovers_a_power_law_and_limits_the_slope():
    predicted = np.array([100.0, 200.0, 400.0, 800.0, 1600.0])
    correct = scale_and_slope_correction(2.0 * predicted ** 1.1, predicted)
    assert np.isclose(correct(1000.0), 2.0 * 1000.0 ** 1.1)
    wild = scale_and_slope_correction(predicted ** 3.0, predicted)
    assert np.isclose(wild(200.0) / wild(100.0), 2 ** 1.5)      # slope clipped to 1.5


def test_stored_results_cover_every_k_and_calibration_helps():
    for target in ("latency_ms", "ttft_ms"):
        by_k = RESULTS["unseen_base_model_mape"][target]["scale"]
        assert [int(k) for k in by_k] == KS
        assert by_k["5"]["mean"] < 0.7 * by_k["0"]["mean"]          # the headline claim of the README
        assert by_k["20"]["mean"] >= RESULTS["known_models_test_mape"][target]
    assert len(RESULTS["per_base_model_scale"]["latency_ms"]) == 7


def test_readme_quotes_the_stored_results():
    readme = (ROOT / "README.md").read_text()
    for target in ("latency_ms", "ttft_ms"):
        by_k = RESULTS["unseen_base_model_mape"][target]["scale"]
        for k in ("0", "5", "20"):
            assert f"{by_k[k]['mean']:.1f} %" in readme
    assert "docs/img/calibration.png" in readme and (ROOT / "docs" / "img" / "calibration.png").exists()
