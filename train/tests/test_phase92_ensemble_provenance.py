from pathlib import Path

import pytest
import numpy as np

from train.experiments.final_hybrid.audit import validate_oof_ensemble_manifest
from train.experiments.final_hybrid.compare_phase92 import (
    _residual_complementarity,
    _residual_correlations,
    eligible_equal_base_models,
)
from train.utils.data import DATA_DIR


ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize(
    ("seed", "ensemble_root"),
    [
        (0, ROOT / "train/outputs/phase_9_1/ensembles"),
        (1, ROOT / "train/outputs/phase_9_2/ensembles/S1"),
        (2, ROOT / "train/outputs/phase_9_2/ensembles/S2"),
    ],
)
def test_available_seed_ensemble_provenance(seed, ensemble_root):
    """Validate private official artifacts when present; clean checkouts skip."""
    manifest = ensemble_root / "F1" / "manifest.json"
    if not manifest.is_file() or not (DATA_DIR / "train.npz").is_file():
        pytest.skip("official private ensemble or dataset is unavailable")

    validated = validate_oof_ensemble_manifest(
        manifest, repo_root=ROOT, data_dir=DATA_DIR
    )

    assert validated["manifest"]["seed"] == seed
    assert validated["manifest"]["fold"] == "F1"
    assert validated["variables"] == ("RH", "T", "U", "V")


@pytest.mark.parametrize("variable", ("U", "V"))
def test_equal_base_reference_excludes_rt_for_wind(variable):
    assert "rt" not in eligible_equal_base_models(variable)


@pytest.mark.parametrize("variable", ("RH", "T"))
def test_equal_base_reference_keeps_rt_for_thermodynamic_outputs(variable):
    assert "rt" in eligible_equal_base_models(variable)


def test_residual_complementarity_reports_marginal_alpha_gain_on_official_hours():
    truth = np.zeros((2, 1, 1, 4), dtype=np.float32)
    f15 = np.full_like(truth, 2.0)
    h03 = np.full_like(truth, 1.0)
    times = np.asarray(("2024010100", "2024010101"))

    result = _residual_complementarity(h03, f15, truth, times)

    assert result["RH"]["n"] == 1
    assert result["RH"]["mse_h03"] == 1.0
    assert result["RH"]["mse_f15"] == 4.0
    assert result["RH"]["residual_correlation_h03_f15"] is None
    assert result["RH"]["marginal_normalized_rmse_gain_alpha_0_10"] > 0
    assert result["RH"]["h03_lower_absolute_error_fraction"] == 1.0


def test_j01a_and_h03_residual_correlations_are_reported_separately():
    times = np.asarray([f"20240101{hour:02d}" for hour in range(24)])
    truth = np.zeros((24, 1, 1, 4), dtype=np.float32)
    f15 = np.zeros_like(truth)
    h03 = np.zeros_like(truth)
    official_values = np.arange(8, dtype=np.float32)
    f15[[0, 3, 6, 9, 12, 15, 18, 21], 0, 0, :] = official_values[:, None]
    h03[[0, 3, 6, 9, 12, 15, 18, 21], 0, 0, :] = official_values[::-1, None]
    j01_a = 0.90 * f15 + 0.10 * h03

    h03_vs_f15 = _residual_correlations(h03, f15, truth, times)
    j01_a_vs_f15 = _residual_correlations(j01_a, f15, truth, times)

    assert h03_vs_f15["RH"] == pytest.approx(-1.0)
    assert j01_a_vs_f15["RH"] == pytest.approx(1.0)
