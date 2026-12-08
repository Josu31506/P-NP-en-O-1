from __future__ import annotations

import ast
import json
from pathlib import Path


NOTEBOOK = Path(__file__).resolve().parents[1] / "submission_notebook.ipynb"


def _cells():
    return json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]


def test_submission_notebook_code_cells_compile_without_saved_outputs():
    for index, cell in enumerate(_cells()):
        if cell["cell_type"] != "code":
            continue
        source = "".join(cell["source"])
        compile(source, f"submission-notebook-cell-{index}", "exec")
        assert cell.get("outputs", []) == []
        assert cell.get("execution_count") is None


def test_submission_notebook_training_recipe_declares_exactly_48_members():
    cells = _cells()
    bootstrap = "".join(cells[2]["source"])
    training = "".join(cells[4]["source"])
    assert "TRAIN_MODE = True" in bootstrap
    tree = ast.parse(training)
    expert_jobs = next(
        ast.literal_eval(node.value)
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "expert_jobs" for target in node.targets)
    )
    base_command = next(
        node.args[0]
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "run_training_step"
        and isinstance(node.args[0], ast.List)
        and any(isinstance(item, ast.Constant) and item.value == "--models" for item in node.args[0].elts)
    )
    values = [item.value for item in base_command.elts if isinstance(item, ast.Constant)]
    model_count = len(values[values.index("--models") + 1].split(","))
    seed_count = len(values[values.index("--seeds") + 1].split(","))
    assert model_count * seed_count == 18
    assert len(expert_jobs) * 3 == 30
    assert "len(base_files) != 18" in training
    assert "len(expert_files) != 30" in training


def test_notebook_uses_kaggle_official_inputs_and_exports_provenance():
    cells = _cells()
    bootstrap = "".join(cells[2]["source"])
    training = "".join(cells[4]["source"])
    submission = "".join(cells[8]["source"])
    manifest = "".join(cells[9]["source"])
    assert 'Path("/kaggle/input")' in bootstrap
    assert '"train.npz"' in bootstrap and '"test.npz"' in bootstrap
    assert '"static.npz"' in bootstrap and '"sample_submission.csv"' in bootstrap
    assert 'if TRAIN_MODE else []' in bootstrap  # inference-only mode never opens train.npz
    assert "--force" in training
    assert "f15_submission_artifacts" in submission
    assert "checkpointSha256" in manifest and "sha256_file(submission_path)" in manifest
    assert '"containsDataset": False' in manifest
