"""Experto termodinámico RH/T con anomalías GFS y dirección del viento.

Es la variante `out_vars=("RH","T")` de `CNNUVV2`. La evidencia del
2026-12-01 (`cnn_uv_v2`) mostró que las features enriquecidas no ayudan a
U/V pero sí a T; este modelo aísla esa ganancia entrenando solo el grupo
termodinámico. Devuelve climatología en U/V para poder combinarlo con el
experto U/V del especialista.
"""

from __future__ import annotations

from train.models.cnn_uv_v2 import CNNUVV2


class CNNRTAnomaly(CNNUVV2):
    PROGRESS_NAME = "cnn_rt_anomaly"

    def __init__(
        self,
        width: int = 64,
        epochs: int = 25,
        batch_size: int = 32,
        lr: float = 2e-3,
        weight_decay: float = 1e-4,
        val_frac: float = 0.15,
        seed: int = 0,
        device: str = "auto",
        v_loss_weight: float = 1.0,
        use_div_vort: bool = False,
        use_advection: bool = False,
        n_lags: int = 3,
        out_vars: tuple[str, ...] | str = ("RH", "T"),
        recency_tau: float | None = None,
        recency_floor: float = 0.0,
        recency_vars: tuple[str, ...] | list[str] | str | None = None,
        input_noise_std: float = 0.0,
        dropout: float = 0.0,
        mixup_alpha: float = 0.0,
        official_metric: bool = False,
    ):
        super().__init__(
            width=width,
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            weight_decay=weight_decay,
            val_frac=val_frac,
            seed=seed,
            device=device,
            v_loss_weight=v_loss_weight,
            use_div_vort=use_div_vort,
            use_advection=use_advection,
            n_lags=n_lags,
            out_vars=out_vars,
            recency_tau=recency_tau,
            recency_floor=recency_floor,
            recency_vars=recency_vars,
            input_noise_std=input_noise_std,
            dropout=dropout,
            mixup_alpha=mixup_alpha,
            official_metric=official_metric,
        )
