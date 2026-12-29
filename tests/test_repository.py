"""The documents and the committed files of the repository have to belong together."""
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
PLACEHOLDER = re.compile(r"__[A-Z][A-Z0-9_]*__")     # e.g. __RESULTS_TABLE__: text that was never filled in


@pytest.mark.parametrize("document", ["README.md", "data/README.md", "notebook.ipynb"])
def test_documents_have_no_unfilled_placeholders(document):
    assert sorted(set(PLACEHOLDER.findall((ROOT / document).read_text()))) == []


@pytest.mark.parametrize("path", [
    "pyproject.toml", "uv.lock", "requirements.txt", "Dockerfile", "notebook.ipynb", "train.py", "predict.py",
    "model_config.json", "models/latency_model.joblib", "models/metrics.json", "models/model_comparison.json",
    "data/raw/requests.csv", "data/raw/server_runs.csv", "data/raw/hardware.json", "data/raw/thermal_pressure.csv",
    "data/experiments/side_experiments.csv", "data/experiments/slot_layout.csv", "data/experiments/prompt_cache.csv",
    "data/experiments/rejected_runs.csv",
    "deploy/cloudformation.yaml", "deploy/deploy.sh", "deploy/teardown.sh", "deploy/smoke_test.py",
    "docs/img/predict.png", "docs/img/dashboard.png", "web/index.html", "web/dashboard.html", "web/style.css", "web/dashboard.json", "perf_predictor/explain.py",
    "perf_predictor/activity.py",
    "monitoring/drift.py", "scripts/build_dashboard_data.py", "scripts/release_gate.py", "scripts/check_live_service.py", "experiments/track_mlflow.py",
    "scripts/check_live_parity.py", "perf_predictor/evaluation.py", "experiments/calibration.py", "experiments/model_checks.py",
    "experiments/model_checks.json", "experiments/calibration_results.json", "docs/img/calibration.png",
])
def test_files_the_readme_relies_on_are_committed(path):
    assert (ROOT / path).is_file(), f"{path} is named in the README but missing"


def test_every_path_in_the_repository_layout_exists():
    # The README shows the layout as a tree: "├── name   description", children start with "│".
    readme = (ROOT / "README.md").read_text()
    layout = readme.split("## Repository layout", 1)[1].split("```", 2)[1]
    parent, missing = "", []
    for line in layout.strip().splitlines():
        nested = line.startswith("│")
        names = re.sub(r"^[│├└─\s]+", "", line).split("  ")[0]
        for name in names.split(", "):
            if not nested and name.endswith("/"):
                parent = name
            path = parent + name if nested else name
            if not (ROOT / path).exists():
                missing.append(path)
    assert missing == []


def test_the_notebook_is_committed_with_the_outputs_of_one_complete_run():
    notebook = json.loads((ROOT / "notebook.ipynb").read_text())
    code_cells = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
    # executed from top to bottom in a fresh kernel, without an error ...
    assert [cell["execution_count"] for cell in code_cells] == list(range(1, len(code_cells) + 1))
    outputs = [output for cell in code_cells for output in cell["outputs"]]
    assert not [output for output in outputs if output["output_type"] == "error"]
    # ... with the full tuning grids (the quick mode prints a notice), and with its conclusions written
    assert "NOTEBOOK_FAST=1" not in json.dumps(outputs)
    text = "\n".join("".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "markdown")
    assert "to be written" not in text


def test_the_shipped_model_is_the_one_the_notebook_selected():
    # notebook.ipynb writes model_config.json and models/model_comparison.json, train.py writes models/metrics.json
    config = json.loads((ROOT / "model_config.json").read_text())["targets"]
    metrics = json.loads((ROOT / "models" / "metrics.json").read_text())["metrics"]
    comparison = json.loads((ROOT / "models" / "model_comparison.json").read_text())
    for target, chosen in config.items():
        assert metrics[target]["model"] == chosen["model"] == comparison["selected"][target]
        # both evaluate the same model on the same held-out request shapes
        in_notebook = comparison["targets"][target][chosen["model"]]["test_mape"]
        assert metrics[target]["test_unseen_shapes"]["mape"] == pytest.approx(in_notebook, abs=0.5)
