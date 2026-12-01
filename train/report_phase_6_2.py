"""Build the local, ignored Phase 6.2 quantitative report."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from train.analyze_temporal_blends import ROOT
from train.utils.data import climatology, load_data, make_folds
from train.utils.metrics import evaluate

OUT = ROOT / "train" / "outputs" / "phase_6_2"
ARCH = ROOT / "train" / "outputs" / "advanced_terrain_hpo"


def _f3_score(path: Path) -> float:
    with np.load(path, allow_pickle=False) as z:
        prediction = z["prediction"]
        truth = z["truth"]
        times = z["times"].astype(str)
    train, _ = load_data()
    split = dict(make_folds(train, ["F3"]))["F3"]
    clim = climatology(split.Y_train, split.times_train)
    return float(evaluate(prediction, truth, times, clim, hours=range(0, 24, 3))["score"])


def build() -> Path:
    lines = ["# Phase 6.2 — informe local privado", "",
             "> Este archivo vive en `train/outputs/` y no debe publicarse. Incluye métricas y fingerprints derivados del dataset.", "",
             "## HPO F1/F2 y finalistas F3", "",
             "Los rankings se congelaron con F1/F2 antes de consultar F3. F3 solo es diagnóstico.", "",
             "| Arquitectura | Trial | Objetivo F1/F2 congelado | Score F3 media ± sd (3 seeds) | Fit F3 medio (s) | VRAM pico (MiB) |", "|---|---:|---:|---:|---:|---:|"]
    for architecture in ("resnet", "transformer"):
        folder = ARCH / architecture
        ranking = json.loads((folder / "finalist_ranking.json").read_text(encoding="utf-8"))
        metrics = pd.read_csv(folder / "finalist_metrics.csv")
        search = pd.read_csv(folder / f"{architecture}_hpo_trials.csv")
        search_best = search.loc[search.state == "COMPLETE", "objective_mean_score_3h"].astype(float).max()
        best_config = json.loads((folder / f"{architecture}_best_config.json").read_text(encoding="utf-8"))
        completed = int((search.state == "COMPLETE").sum())
        ordered = search.loc[search.state == "COMPLETE"].sort_values("number")
        objective = ordered.objective_mean_score_3h.astype(float).to_numpy()
        checkpoints = sorted(set((max(1, len(objective)//4), max(1, len(objective)//2), len(objective))))
        evolution = [(n, float(np.max(objective[:n]))) for n in checkpoints]
        for item in ranking["ranking"]:
            trial = int(item["trial_number"])
            group = metrics[(metrics.trial_number == trial) & (metrics.fold == "F3")]
            lines.append(f"| {architecture} | {trial} | {float(item['objective_mean_score_3h_F1_F2']):.6f} | "
                         f"{group.score_3h.mean():.6f} ± {group.score_3h.std(ddof=1):.6f} | "
                         f"{group.fit_seconds.mean():.1f} | {group.peak_vram_bytes.max()/1024**2:.0f} |")
        evolution_text = ", ".join(f"trial {n}: {value:.6f}" for n, value in evolution)
        lines += ["", f"{architecture}: {completed} completed HPO trials; maximum F1/F2 objective `{search_best:.6f}`. "
                  f"Cumulative-best checkpoints: {evolution_text}.",
                  f"Frozen best configuration (trial {best_config['trial_number']}): `{json.dumps(best_config['config'], sort_keys=True)}`.", ""]

    f3 = json.loads((OUT / "f3_candidates" / "f3_candidate_metrics_private.json").read_text(encoding="utf-8"))
    f3.append(json.loads((OUT / "f3_candidates" / "h02_f3_execution.json").read_text(encoding="utf-8")))
    f3.append(json.loads((ROOT / "train" / "outputs" / "phase_6_1" / "terrain_heads" / "h03_f3_diagnostic.json").read_text(encoding="utf-8")))
    lines += ["## Diagnósticos F3 entrenados o reutilizados", "",
              "| Modelo | Seed | Score diagnóstico | Fit (s) | VRAM pico (MiB) |", "|---|---:|---:|---:|---:|"]
    for row in f3:
        lines.append(f"| {row.get('model_id', row.get('model', 'H03'))} | {row.get('seed', 0)} | "
                     f"{float(row['score_3h']):.6f} | {float(row.get('fit_seconds', row.get('fit_seconds', 0))):.1f} | "
                     f"{float(row.get('peak_vram_bytes', 0))/1024**2:.0f} |")

    e08 = pd.read_csv(OUT / "e08_candidate_results_private.csv")
    lines += ["## E08 incremental selection", "",
              "| Base | Candidate | F1/F2 mean (best alpha) | Alpha | F3 frozen from F1/F2 |", "|---|---|---:|---:|---:|"]
    for base in ("E05", "S06"):
        strategy = f"incremental_{base}"
        fit = e08[(e08.strategy == strategy) & (e08.fold == "F1_F2_mean")]
        f3 = e08[(e08.strategy == strategy) & (e08.fold == "F3_frozen_from_F1_F2")]
        for candidate, group in fit.groupby("candidate"):
            best = group.loc[group.score.idxmax()]
            diagnostic = f3[f3.candidate == candidate].iloc[0]
            lines.append(f"| {base} | {candidate} | {best.score:.6f} | {best.alpha:.2f} | {diagnostic.score:.6f} |")

    reduced = json.loads((OUT / "e08_weights_private.json").read_text(encoding="utf-8"))["e08_e"]
    lines += ["", "## E08-E reduced set", "",
              f"Members selected using F1/F2 transfer stability: `{', '.join(reduced['members'])}`.",
              f"F3 diagnostic score: `{reduced['f3_diagnostic_score']:.6f}`.",
              "F3 was not used to select members or weights.", ""]
    old = pd.read_csv(ROOT / "train" / "outputs" / "phase_6_1" / "temporal_blend_grid.csv")
    new = pd.read_csv(OUT / "temporal_blend_grid.csv")
    def s06_st01(frame):
        row = frame[(frame.base == "S06") & (frame.temporal == "ST01")
                    & (frame.direction == "temporal_transfer") & (frame.fold == "F3")
                    & (frame.selection == "frozen_F1_F2_choice_diagnostic_F3")]
        return float(row.score_3h.iloc[0])
    boot = json.loads((OUT / "temporal_block_bootstrap.json").read_text(encoding="utf-8"))
    selected_boot = [r for r in boot if r["model"] == "S06+ST01"]
    lines += ["## S06 F3 corrección y bootstrap", "",
              f"S06+ST01 F3 anterior (semilla sustituida): `{s06_st01(old):.6f}`; recalculado con M1–M4, seeds 0–2: `{s06_st01(new):.6f}`.",
              f"El bootstrap corregido incluye {len(selected_boot)} intervalos por bloques de 1, 2 y 4 días; resultados completos en `temporal_block_bootstrap.json`.", ""]

    diagnostics = pd.read_csv(OUT / "e08_diagnostics_private.csv")
    audit = json.loads((OUT / "f3_input_audit.json").read_text(encoding="utf-8"))
    lines += ["## Cobertura y limitaciones", "",
              f"Artefactos S06 F3 validados: {audit['artifact_count']}; artefactos de los top cinco ResNet/Transformer: {audit['finalist_artifact_count']}.",
              f"Diagnósticos E08 estratificados: {len(diagnostics)} filas en {', '.join(sorted(diagnostics.group.unique()))}.",
              "La procedencia de los NPZ HPO antiguos de M3/M4 es legacy: truth/timestamps/configuración de trial se cotejaron, pero el archivo no incluye metadata autocontenida. F3 ya fue consultado varias veces y no es holdout independiente.",
              "Ningún resultado local equivale a una puntuación Kaggle. No se verificó score de envío para S06 ni E08. No se incorporan predicciones, coeficientes, checkpoints, datasets, fingerprints ni métricas privadas a Git.", ""]
    destination = OUT / "phase_6_2_report_private.md"
    destination.write_text("\n".join(lines), encoding="utf-8")
    return destination


if __name__ == "__main__":
    path = build()
    print(f"Wrote private Phase 6.2 report: {path.relative_to(ROOT)}")
