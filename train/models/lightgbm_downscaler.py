"""LightGBM por variable para downscaling residual punto a punto."""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from train.models.base import Model
from train.utils.data import Split, dayofyear_features, hour_of_day, make_windows
from train.utils.common import log_fit_progress

log = logging.getLogger(__name__)
VARS = ("RH", "T", "U", "V")


class LightGBMDownscaler(Model):
    """Regresores por variable que predicen el residuo sobre GFS interpolado.

    Cada observación de entrenamiento es una combinación hora-celda WRF. Para
    controlar memoria se muestrean hasta ``max_samples`` observaciones, usando
    un único muestreo compartido por las cuatro variables.
    """

    def __init__(
        self,
        epochs: int = 200,
        learning_rate: float = 0.05,
        num_leaves: int = 31,
        max_samples: int = 250_000,
        min_child_samples: int = 100,
        reg_lambda: float = 1.0,
        colsample_bytree: float = 0.85,
        seed: int = 0,
        n_jobs: int = -1,
    ):
        # `epochs` es el nombre compatible con el presupuesto común de run_test;
        # aquí representa el número de árboles.
        self.epochs = int(epochs)
        self.learning_rate = float(learning_rate)
        self.num_leaves = int(num_leaves)
        self.max_samples = int(max_samples)
        self.min_child_samples = int(min_child_samples)
        self.reg_lambda = float(reg_lambda)
        self.colsample_bytree = float(colsample_bytree)
        self.seed = int(seed)
        self.n_jobs = int(n_jobs)
        self.config = {
            "epochs": self.epochs,
            "learning_rate": self.learning_rate,
            "num_leaves": self.num_leaves,
            "max_samples": self.max_samples,
            "min_child_samples": self.min_child_samples,
            "reg_lambda": self.reg_lambda,
            "colsample_bytree": self.colsample_bytree,
            "seed": self.seed,
            "n_jobs": self.n_jobs,
        }

    def _set_geometry(self, split: Split) -> None:
        st = split.static
        ny, nx = st.dem.shape
        rr, cc = np.indices((ny, nx))
        lat = np.broadcast_to(st.wrf_lats[:, None], (ny, nx))
        lon = np.broadcast_to(st.wrf_lons[None, :], (ny, nx))

        gy = (lat - st.gfs_lats[0]) / (st.gfs_lats[-1] - st.gfs_lats[0]) * (len(st.gfs_lats) - 1)
        gx = (lon - st.gfs_lons[0]) / (st.gfs_lons[-1] - st.gfs_lons[0]) * (len(st.gfs_lons) - 1)
        gy = np.clip(gy, 0, len(st.gfs_lats) - 1).reshape(-1)
        gx = np.clip(gx, 0, len(st.gfs_lons) - 1).reshape(-1)
        self.r0_ = np.floor(gy).astype(np.intp)
        self.c0_ = np.floor(gx).astype(np.intp)
        self.r1_ = np.minimum(self.r0_ + 1, len(st.gfs_lats) - 1)
        self.c1_ = np.minimum(self.c0_ + 1, len(st.gfs_lons) - 1)
        self.fr_ = (gy - self.r0_).astype(np.float32)
        self.fc_ = (gx - self.c0_).astype(np.float32)

        dem = np.asarray(st.dem, dtype=np.float32)
        dem_y, dem_x = np.gradient(dem)
        lat_norm = (lat - lat.mean()) / (lat.std() + 1e-6)
        lon_norm = (lon - lon.mean()) / (lon.std() + 1e-6)
        dem_norm = (dem - dem.mean()) / (dem.std() + 1e-6)
        scale = max(float(dem.std()), 1.0)
        self.static_features_ = np.stack(
            [lat_norm, lon_norm, dem_norm, dem_y / scale, dem_x / scale], axis=-1
        ).reshape(-1, 5).astype(np.float32)
        self.n_cells_ = ny * nx

    def _features_for_cells(
        self, window: np.ndarray, timestamp: str, cells: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Devuelve features y la interpolación bilineal más reciente de GFS."""
        cells = np.asarray(cells, dtype=np.intp)
        r0, r1 = self.r0_[cells], self.r1_[cells]
        c0, c1 = self.c0_[cells], self.c1_[cells]
        fr, fc = self.fr_[cells], self.fc_[cells]
        corners = ((r0, c0), (r0, c1), (r1, c0), (r1, c1))
        weights = (
            (1 - fr) * (1 - fc), (1 - fr) * fc,
            fr * (1 - fc), fr * fc,
        )

        fields = []
        interpolated = []
        for lag in range(3):
            values = []
            for var in range(4):
                corner_values = [window[lag, r, c, var] for r, c in corners]
                fields.extend(corner_values)
                values.append(sum(w * x for w, x in zip(weights, corner_values)))
            interpolated.append(np.stack(values, axis=1))

        # Temporal changes at the fine-grid target location expose tendencies
        # without forcing the tree to infer them from separate lag features.
        fields.extend((interpolated[2] - interpolated[1]).T)
        fields.extend((interpolated[1] - interpolated[0]).T)
        fields.extend(self.static_features_[cells].T)

        hour = int(str(timestamp)[-2:])
        angle = 2.0 * np.pi * hour / 24.0
        doy = dayofyear_features(np.asarray([timestamp], dtype=str))[0]
        time_features = np.array(
            [np.sin(angle), np.cos(angle), doy[0], doy[1]], dtype=np.float32
        )
        fields.extend(np.broadcast_to(time_features[:, None], (4, len(cells))))
        x = np.stack(fields, axis=1).astype(np.float32, copy=False)
        return x, interpolated[2].astype(np.float32, copy=False)

    def fit(self, split: Split) -> None:
        if split.Y is None:
            raise ValueError("LightGBMDownscaler necesita Y para entrenar")
        try:
            import lightgbm as lgb
        except ImportError as exc:
            raise ImportError(
                "LightGBMDownscaler requiere lightgbm; instala las dependencias de requirements.txt"
            ) from exc

        self._set_geometry(split)
        idx = split.train_indices
        windows = make_windows(split.X, split.times)[idx]
        times = split.times[idx]
        n_times = len(idx)
        total = n_times * self.n_cells_
        n_sample = min(total, max(self.n_cells_, self.max_samples))
        rng = np.random.default_rng(self.seed)
        sampled = rng.choice(total, size=n_sample, replace=False)
        sampled.sort()
        tpos = sampled // self.n_cells_
        cells = sampled % self.n_cells_

        features = None
        targets = np.empty((n_sample, 4), dtype=np.float32)
        cursor = 0
        target = split.Y[idx]
        unique_times, counts = np.unique(tpos, return_counts=True)
        for pos, count in zip(unique_times, counts):
            selected_cells = cells[cursor:cursor + count]
            block_x, baseline = self._features_for_cells(
                windows[pos], times[pos], selected_cells
            )
            if features is None:
                features = np.empty((n_sample, block_x.shape[1]), dtype=np.float32)
            features[cursor:cursor + count] = block_x
            targets[cursor:cursor + count] = (
                target[pos].reshape(self.n_cells_, 4)[selected_cells] - baseline
            )
            cursor += count

        self.models_ = []
        for var, name in enumerate(VARS):
            model_t0 = time.time()
            train_data = lgb.Dataset(
                features,
                label=targets[:, var],
                params={"max_bin": 63},
                free_raw_data=True,
            )
            model = lgb.train(
                params={
                    "objective": "regression",
                    "metric": "rmse",
                    "learning_rate": self.learning_rate,
                    "num_leaves": self.num_leaves,
                    "max_bin": 63,
                    "min_data_in_leaf": self.min_child_samples,
                    "lambda_l2": self.reg_lambda,
                    "feature_fraction": self.colsample_bytree,
                    "bagging_fraction": 0.8,
                    "bagging_freq": 1,
                    "seed": self.seed + var,
                    "num_threads": self.n_jobs,
                    "verbosity": -1,
                },
                train_set=train_data,
                num_boost_round=self.epochs,
            )
            self.models_.append(model)
            log_fit_progress(
                log,
                model="lightgbm",
                variable=name,
                stage="boosting",
                iteration=self.epochs,
                total_iterations=self.epochs,
                samples=n_sample,
                elapsed_s=time.time() - model_t0,
            )

    def predict(self, split: Split) -> np.ndarray:
        if not hasattr(self, "models_"):
            raise RuntimeError("llama a fit() antes de predict()")
        self._set_geometry(split)
        idx = split.eval_indices
        windows = make_windows(split.X, split.times)
        pred = np.empty((len(idx), self.n_cells_, 4), dtype=np.float32)
        cells = np.arange(self.n_cells_, dtype=np.intp)
        for out_pos, pos in enumerate(idx):
            features, baseline = self._features_for_cells(
                windows[pos], split.times[pos], cells
            )
            for var, model in enumerate(self.models_):
                pred[out_pos, :, var] = baseline[:, var] + model.predict(features).astype(np.float32)
        pred[:, :, 0] = np.clip(pred[:, :, 0], 0.0, 100.0)
        return pred.reshape(len(idx), *split.static.dem.shape, 4)

    def save(self, path: str | Path) -> None:
        if not hasattr(self, "models_"):
            raise RuntimeError("no hay modelos entrenados para guardar")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with ZipFile(path, "w", compression=ZIP_DEFLATED) as archive:
            archive.writestr("config.json", json.dumps(self.config, ensure_ascii=False))
            for name, model in zip(VARS, self.models_):
                archive.writestr(f"{name}.txt", model.model_to_string())

    @classmethod
    def load(cls, path: str | Path) -> "LightGBMDownscaler":
        try:
            import lightgbm as lgb
        except ImportError as exc:
            raise ImportError(
                "LightGBMDownscaler requiere lightgbm; instala las dependencias de requirements.txt"
            ) from exc
        with ZipFile(path) as archive:
            config = json.loads(archive.read("config.json"))
            obj = cls(**config)
            obj.models_ = [
                lgb.Booster(model_str=archive.read(f"{name}.txt").decode("utf-8"))
                for name in VARS
            ]
        return obj
