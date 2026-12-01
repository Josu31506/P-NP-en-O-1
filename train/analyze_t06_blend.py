"""Check whether the single completed T06 prediction complements frozen E05."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
from train.analyze_temporal_blends import ENSEMBLE, OUT, _base_prediction, _read
from train.utils.data import climatology, load_data, make_folds
from train.utils.metrics import evaluate

ROOT = Path(__file__).resolve().parents[1]
ALPHAS = (0.0, .05, .10, .15, .20, .25)

def run():
    cfg = json.loads((ENSEMBLE / "frozen_ensemble_configs.json").read_text(encoding="utf-8"))
    weights = np.asarray(cfg["E05_all_per_variable_simplex"]["weights_fit_jointly_F1_F2"], dtype=np.float64)
    train, _ = load_data()
    splits = dict(make_folds(train, ["F1", "F2"]))
    rows = []
    for fold, split in splits.items():
        base, truth, times = _base_prediction("E05", fold, weights)
        seed_bundles = [_read(OUT / f"T06_{fold}_seed{seed}_predictions.npz") for seed in (0, 1, 2)]
        t06, ttruth, ttimes = seed_bundles[0]
        for current, current_truth, current_times in seed_bundles[1:]:
            if not np.array_equal(ttruth, current_truth) or not np.array_equal(ttimes, current_times):
                raise ValueError(f"T06 seed alignment mismatch on {fold}")
        t06 = np.mean(np.stack([bundle[0] for bundle in seed_bundles]).astype(np.float64), axis=0).astype(np.float32)
        if not np.array_equal(truth, ttruth) or not np.array_equal(times, ttimes):
            raise ValueError(f"T06 alignment mismatch on {fold}")
        clim = climatology(split.Y_train, split.times_train)
        for alpha in ALPHAS:
            pred = (1-alpha)*base + alpha*t06
            metric = evaluate(pred, truth, times, clim, hours=range(0, 24, 3))
            rows.append({"fold": fold, "alpha_t06": alpha, "score_3h": metric["score"],
                         **{f"rmse_3h_{key}": value for key, value in metric["rmse"].items()}})
    out = pd.DataFrame(rows)
    (OUT / "t06_blend_grid.csv").parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT / "t06_blend_grid.csv", index=False)
    return out

if __name__ == "__main__":
    print(f"Wrote {len(run())} private T06 blend evaluations")
