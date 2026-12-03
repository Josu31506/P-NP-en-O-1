"""LightGBM V: predice anomalía WRF sobre climatología horaria y espacial."""

from __future__ import annotations

import io
import json
import logging
import time
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pandas as pd

from train.models.base import Model
from train.models.cnn_terrain import terrain_features
from train.models.lightgbm_downscaler import LightGBMDownscaler
from train.utils.common import log_fit_progress
from train.utils.data import Split, dayofyear_features, hour_of_day, make_windows
from train.utils.metrics import climatology

log = logging.getLogger(__name__)
HOURS_3H = np.arange(0, 24, 3)


class LightGBMVAnomaly(Model):
    """Boosting tabular enfocado solo en V.

    Predice `Y_V - climatología_V(hora, celda)`. Las entradas son anomalías
    horarias GFS, esquinas e interpolación bilineal en tres lags, vector/dirección
    del viento, tendencias, relieve y coordenadas. Selecciona el número de
    árboles en un holdout cronológico interno usando horas 3h y luego reentrena
    con todo el train externo del fold.
    """

    PROGRESS_NAME = "lightgbm_v_anomaly"
    FIT_BUDGET_IS_BOOSTING_ROUNDS = True

    def __init__(
        self,
        epochs: int = 1200,
        learning_rate: float = 0.03,
        num_leaves: int = 31,
        max_samples: int = 300_000,
        validation_samples: int = 120_000,
        min_child_samples: int = 100,
        reg_lambda: float = 1.0,
        colsample_bytree: float = 0.85,
        early_stopping_rounds: int = 80,
        val_frac: float = 0.15,
        seed: int = 0,
        n_jobs: int = -1,
    ):
        self.epochs = int(epochs)  # máximo de árboles; run_test fija el valor seleccionado
        self.learning_rate = float(learning_rate)
        self.num_leaves = int(num_leaves)
        self.max_samples = int(max_samples)
        self.validation_samples = int(validation_samples)
        self.min_child_samples = int(min_child_samples)
        self.reg_lambda = float(reg_lambda)
        self.colsample_bytree = float(colsample_bytree)
        self.early_stopping_rounds = int(early_stopping_rounds)
        self.val_frac = float(val_frac)
        self.seed = int(seed)
        self.n_jobs = int(n_jobs)
        self.config = {
            "epochs": self.epochs,
            "learning_rate": self.learning_rate,
            "num_leaves": self.num_leaves,
            "max_samples": self.max_samples,
            "validation_samples": self.validation_samples,
            "min_child_samples": self.min_child_samples,
            "reg_lambda": self.reg_lambda,
            "colsample_bytree": self.colsample_bytree,
            "early_stopping_rounds": self.early_stopping_rounds,
            "val_frac": self.val_frac,
            "seed": self.seed,
            "n_jobs": self.n_jobs,
        }

    @staticmethod
    def _hourly_mean(values: np.ndarray, times: np.ndarray) -> np.ndarray:
        hours = hour_of_day(times)
        out = np.empty((24,) + values.shape[1:], dtype=np.float32)
        overall = values.mean(axis=0)
        for hour in range(24):
            selected = values[hours == hour]
            out[hour] = selected.mean(axis=0) if len(selected) else overall
        return out

    @staticmethod
    def _complete_lags(times: np.ndarray) -> np.ndarray:
        parsed = pd.to_datetime(times, format="%Y%m%d%H")
        lookup = set(parsed)
        return np.asarray([
            stamp - pd.Timedelta(hours=1) in lookup
            and stamp - pd.Timedelta(hours=2) in lookup
            for stamp in parsed
        ], dtype=bool)

    def _set_geometry(self, split: Split) -> None:
        # Reutiliza el mapeo bilineal coarse->fine del LightGBM existente.
        LightGBMDownscaler._set_geometry(self, split)
        terrain = terrain_features(split.static)[0].transpose(1, 2, 0).reshape(-1, 6)
        self.static_features_ = np.concatenate((self.static_features_, terrain), axis=1)
        self.aspect_sin_ = terrain[:, 1]
        self.aspect_cos_ = terrain[:, 2]

    def _features_for_cells(
        self, raw_window: np.ndarray, anomaly_window: np.ndarray,
        timestamp: str, cells: np.ndarray,
    ) -> np.ndarray:
        cells = np.asarray(cells, dtype=np.intp)
        r0, r1 = self.r0_[cells], self.r1_[cells]
        c0, c1 = self.c0_[cells], self.c1_[cells]
        fr, fc = self.fr_[cells], self.fc_[cells]
        corners = ((r0, c0), (r0, c1), (r1, c0), (r1, c1))
        weights = ((1-fr)*(1-fc), (1-fr)*fc, fr*(1-fc), fr*fc)
        columns = []
        raw_bilinear = np.empty((3, 4, len(cells)), dtype=np.float32)
        anomaly_bilinear = np.empty_like(raw_bilinear)

        for lag in range(3):
            for var in range(4):
                raw_corner = [raw_window[lag, rr, cc, var] for rr, cc in corners]
                anom_corner = [anomaly_window[lag, rr, cc, var] for rr, cc in corners]
                columns.extend(anom_corner)
                anom_interp = sum(w * x for w, x in zip(weights, anom_corner))
                raw_interp = sum(w * x for w, x in zip(weights, raw_corner))
                anomaly_bilinear[lag, var] = anom_interp
                raw_bilinear[lag, var] = raw_interp
                columns.extend((anom_interp, raw_interp))

            u, v = raw_bilinear[lag, 2], raw_bilinear[lag, 3]
            speed = np.maximum(np.hypot(u, v), 1e-3)
            aspect_sin, aspect_cos = self.aspect_sin_[cells], self.aspect_cos_[cells]
            columns.extend((
                speed, u / speed, v / speed,
                u * aspect_sin + v * aspect_cos,
                u * aspect_cos - v * aspect_sin,
            ))

        columns.extend((anomaly_bilinear[2] - anomaly_bilinear[1]).reshape(4, -1))
        columns.extend((anomaly_bilinear[1] - anomaly_bilinear[0]).reshape(4, -1))
        columns.extend(self.static_features_[cells].T)

        hour = int(str(timestamp)[-2:])
        angle = 2.0 * np.pi * hour / 24.0
        doy = dayofyear_features(np.asarray([timestamp], dtype=str))[0]
        time_features = np.asarray(
            [np.sin(angle), np.cos(angle), doy[0], doy[1]], dtype=np.float32)
        columns.extend(np.broadcast_to(time_features[:, None], (4, len(cells))))
        return np.stack(columns, axis=1).astype(np.float32, copy=False)

    def _sample_design(
        self,
        split: Split,
        time_ids: np.ndarray,
        raw_windows: np.ndarray,
        anomaly_windows: np.ndarray,
        target_clim: np.ndarray,
        limit: int,
        seed: int,
        *,
        three_hour_only: bool = False,
        complete_only: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        ids = np.asarray(time_ids, dtype=np.int64)
        if three_hour_only:
            ids = ids[np.isin(hour_of_day(split.times[ids]), HOURS_3H)]
        if complete_only is not None:
            ids = ids[complete_only[ids]]
        if not len(ids):
            raise ValueError("No hay horas válidas para construir la muestra LightGBM V")

        total = len(ids) * self.n_cells_
        n_rows = min(total, max(self.n_cells_, int(limit)))
        rng = np.random.default_rng(seed)
        sampled = np.sort(rng.choice(total, size=n_rows, replace=False))
        local_time = sampled // self.n_cells_
        cells = sampled % self.n_cells_
        X = np.empty((n_rows, 0), dtype=np.float32)
        y = np.empty(n_rows, dtype=np.float32)
        cursor = 0
        unique, counts = np.unique(local_time, return_counts=True)
        feature_width = None
        for pos, count in zip(unique, counts):
            selected = cells[cursor:cursor + count]
            ti = ids[pos]
            block = self._features_for_cells(
                raw_windows[ti], anomaly_windows[ti], split.times[ti], selected)
            if feature_width is None:
                feature_width = block.shape[1]
                X = np.empty((n_rows, feature_width), dtype=np.float32)
            X[cursor:cursor + count] = block
            target_v = split.Y[ti].reshape(self.n_cells_, 4)[selected, 3]
            base_v = target_clim[hour_of_day(split.times[ti]), ..., 3].reshape(-1)[selected]
            y[cursor:cursor + count] = target_v - base_v
            cursor += count
        return X, y

    def _params(self) -> dict:
        return {
            "objective": "regression", "metric": "rmse",
            "learning_rate": self.learning_rate,
            "num_leaves": self.num_leaves,
            "max_bin": 127,
            "min_data_in_leaf": self.min_child_samples,
            "lambda_l2": self.reg_lambda,
            "feature_fraction": self.colsample_bytree,
            "bagging_fraction": 0.8, "bagging_freq": 1,
            "seed": self.seed, "num_threads": self.n_jobs, "verbosity": -1,
        }

    def _fit_booster(self, split: Split, fit_ids: np.ndarray, rounds: int,
                     target_clim: np.ndarray, gfs_clim: np.ndarray,
                     raw_windows: np.ndarray, seed: int):
        import lightgbm as lgb

        gfs_anomaly = split.X - gfs_clim[hour_of_day(split.times)]
        anomaly_windows = make_windows(gfs_anomaly, split.times)
        complete = self._complete_lags(split.times)
        x_train, y_train = self._sample_design(
            split, fit_ids, raw_windows, anomaly_windows, target_clim,
            self.max_samples, seed, complete_only=complete)
        train_set = lgb.Dataset(x_train, label=y_train, params={"max_bin": 127})
        booster = lgb.train(self._params(), train_set, num_boost_round=rounds)
        return booster, anomaly_windows, x_train.shape[0]

    def fit(self, split: Split) -> None:
        if split.Y is None:
            raise ValueError("LightGBMVAnomaly necesita Y para entrenar")
        try:
            import lightgbm as lgb
        except ImportError as exc:
            raise ImportError("LightGBMVAnomaly requiere lightgbm") from exc

        self._set_geometry(split)
        idx = np.asarray(split.train_indices, dtype=np.int64)
        raw_windows = make_windows(split.X, split.times)
        n_val = max(1, int(round(len(idx) * self.val_frac))) if self.val_frac > 0 and len(idx) >= 30 else 0
        if n_val:
            fit_ids, val_ids = idx[:-n_val], idx[-n_val:]
            target_clim = climatology(split.Y[fit_ids], split.times[fit_ids])
            gfs_clim = self._hourly_mean(split.X[fit_ids], split.times[fit_ids])
            gfs_anomaly = split.X - gfs_clim[hour_of_day(split.times)]
            anomaly_windows = make_windows(gfs_anomaly, split.times)
            complete = self._complete_lags(split.times)
            x_train, y_train = self._sample_design(
                split, fit_ids, raw_windows, anomaly_windows, target_clim,
                self.max_samples, self.seed, complete_only=complete)
            x_valid, y_valid = self._sample_design(
                split, val_ids, raw_windows, anomaly_windows, target_clim,
                self.validation_samples, self.seed + 101, three_hour_only=True)
            train_set = lgb.Dataset(x_train, label=y_train, params={"max_bin": 127})
            valid_set = lgb.Dataset(x_valid, label=y_valid, reference=train_set,
                                    params={"max_bin": 127})
            start = time.time()
            selector = lgb.train(
                self._params(), train_set, num_boost_round=self.epochs,
                valid_sets=[valid_set], valid_names=["inner_3h_V"],
                callbacks=[lgb.early_stopping(
                    self.early_stopping_rounds, first_metric_only=True, verbose=False),
                    lgb.log_evaluation(period=0)],
            )
            best_round = int(selector.best_iteration or self.epochs)
            val_rmse = float(selector.best_score["inner_3h_V"]["rmse"])
            baseline_rmse = float(np.sqrt(np.mean(np.square(y_valid))))
            self.best_internal_score_ = 1.0 - val_rmse / max(baseline_rmse, 1e-8)
            log_fit_progress(
                log, model=self.PROGRESS_NAME, variable="V", stage="early_stop",
                iteration=best_round, total_iterations=self.epochs,
                loss=val_rmse, val_score=self.best_internal_score_,
                samples=len(y_valid), elapsed_s=time.time() - start)
            del selector, x_train, y_train, x_valid, y_valid, train_set, valid_set, anomaly_windows

            # El runner delega el refit al modelo porque el presupuesto es
            # número de árboles, no actualizaciones por minibatch.
            self.clim_ = climatology(split.Y[idx], split.times[idx])
            self.gfs_clim_ = self._hourly_mean(split.X[idx], split.times[idx])
            self.booster_, _, n_refit = self._fit_booster(
                split, idx, best_round, self.clim_, self.gfs_clim_, raw_windows,
                self.seed + 211)
            self.best_epoch_ = best_round
            self.best_updates_ = None
            self.best_iteration_ = best_round
            self.refit_info_ = {
                "source": "best_boosting_rounds_internal_refit",
                "selected_rounds": best_round,
                "probe_train_hours": int(len(fit_ids)),
                "refit_train_hours": int(len(idx)),
                "refit_samples": int(n_refit),
            }
        else:
            self.clim_ = climatology(split.Y[idx], split.times[idx])
            self.gfs_clim_ = self._hourly_mean(split.X[idx], split.times[idx])
            self.booster_, _, n_refit = self._fit_booster(
                split, idx, self.epochs, self.clim_, self.gfs_clim_, raw_windows,
                self.seed + 211)
            self.best_epoch_ = int(self.epochs)
            self.best_updates_ = None
            self.best_internal_score_ = None
            self.best_iteration_ = int(self.epochs)
            self.refit_info_ = {
                "source": "full_train_no_internal_holdout",
                "selected_rounds": int(self.epochs),
                "refit_train_hours": int(len(idx)),
                "refit_samples": int(n_refit),
            }

    def predict(self, split: Split) -> np.ndarray:
        if not hasattr(self, "booster_"):
            raise RuntimeError("llama a fit() antes de predict()")
        self._set_geometry(split)
        ids = np.asarray(split.eval_indices, dtype=np.int64)
        gfs_anomaly = split.X - self.gfs_clim_[hour_of_day(split.times)]
        raw_windows = make_windows(split.X, split.times)
        anomaly_windows = make_windows(gfs_anomaly, split.times)
        cells = np.arange(self.n_cells_, dtype=np.intp)
        residuals = []
        for start in range(0, len(ids), 8):
            batch_ids = ids[start:start + 8]
            features = np.concatenate([
                self._features_for_cells(raw_windows[ti], anomaly_windows[ti],
                                         split.times[ti], cells)
                for ti in batch_ids
            ], axis=0)
            residuals.append(self.booster_.predict(features).astype(np.float32))
        residual = np.concatenate(residuals).reshape(len(ids), self.n_cells_)
        hours = hour_of_day(split.times[ids])
        pred = self.clim_[hours].copy().reshape(len(ids), self.n_cells_, 4)
        pred[..., 3] += residual
        return pred.reshape(len(ids), *split.static.dem.shape, 4).astype(np.float32)

    def save(self, path: str | Path) -> None:
        if not hasattr(self, "booster_"):
            raise RuntimeError("no hay modelo entrenado para guardar")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with ZipFile(path, "w", compression=ZIP_DEFLATED) as archive:
            archive.writestr("config.json", json.dumps(self.config, ensure_ascii=False))
            archive.writestr("metadata.json", json.dumps({
                "best_iteration": self.best_iteration_,
            }))
            for name, array in (("clim.npy", self.clim_), ("gfs_clim.npy", self.gfs_clim_)):
                buffer = io.BytesIO()
                np.save(buffer, array)
                archive.writestr(name, buffer.getvalue())
            archive.writestr("V.txt", self.booster_.model_to_string())

    @classmethod
    def load(cls, path: str | Path) -> "LightGBMVAnomaly":
        try:
            import lightgbm as lgb
        except ImportError as exc:
            raise ImportError("LightGBMVAnomaly requiere lightgbm") from exc
        with ZipFile(path) as archive:
            obj = cls(**json.loads(archive.read("config.json")))
            obj.clim_ = np.load(io.BytesIO(archive.read("clim.npy")))
            obj.gfs_clim_ = np.load(io.BytesIO(archive.read("gfs_clim.npy")))
            metadata = json.loads(archive.read("metadata.json"))
            obj.best_iteration_ = int(metadata["best_iteration"])
            obj.best_epoch_ = obj.best_iteration_
            obj.booster_ = lgb.Booster(model_str=archive.read("V.txt").decode("utf-8"))
        return obj
