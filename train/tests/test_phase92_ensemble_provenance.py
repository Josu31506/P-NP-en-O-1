from pathlib import Path

import pytest

from train.experiments.final_hybrid.audit import validate_oof_ensemble_manifest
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
