"""The parity check of a deployment, run here against the service in a test client."""
import hashlib
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import check_live_parity  # noqa: E402

import predict  # noqa: E402

client = TestClient(predict.app)


@pytest.fixture
def local_service(monkeypatch):
    def call(base_url, path, payload=None):
        response = client.get(path) if payload is None else client.post(path, json=payload)
        assert response.status_code == 200, response.text
        return response.json()
    monkeypatch.setattr(check_live_parity, "call", call)


def test_version_names_the_model_file_that_is_loaded():
    version = client.get("/version").json()
    assert version["model_sha256"] == hashlib.sha256(predict.MODEL_PATH.read_bytes()).hexdigest()
    assert version["trained_at"] == client.get("/health").json()["trained_at"]
    assert version["build"] == {}                      # no deployment wrote build_info.json here


def test_parity_holds_for_the_model_the_service_runs(local_service, capsys):
    assert check_live_parity.main(["http://service"]) == 0
    assert "parity ok" in capsys.readouterr().out


def test_parity_fails_when_the_expected_values_are_wrong(local_service, capsys):
    assert check_live_parity.main(["http://service", "--break-expected"]) == 1
    assert "PARITY FAILED" in capsys.readouterr().out


def test_parity_fails_when_the_service_runs_another_model_file(local_service, tmp_path, capsys):
    other = tmp_path / "latency_model.joblib"
    other.write_bytes(predict.MODEL_PATH.read_bytes() + b"\n")     # same model, another file
    assert check_live_parity.main(["http://service", "--model", str(other)]) == 1
    assert "another model file" in capsys.readouterr().out
