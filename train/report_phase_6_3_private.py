"""Assemble a local-only Phase 6.3 review from saved prediction artifacts."""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "train" / "outputs" / "phase_6_3"
SOURCE = ROOT / "train" / "outputs" / "phase_6_2"
E05_CONFIG = ROOT / "train" / "outputs" / "terrain_ensemble" / "frozen_ensemble_configs.json"
os.environ["TERRAIN_PHASE_OUTPUT"] = str(SOURCE)
from train.analyze_e08 import MODELS, _candidate, _moments, _score
from train.analyze_temporal_blends import _base_prediction, _temporal_prediction
from train.utils.data import climatology, load_data, make_folds


def _row(frame: pd.DataFrame, strategy: str, candidate: str, fold: str,
         alpha: float | None = None) -> float:
    selected = frame[(frame.strategy == strategy) & (frame.candidate == candidate) & (frame.fold == fold)]
    if alpha is not None:
        selected = selected[selected.alpha == alpha]
    if len(selected) != 1:
        raise ValueError(f"expected one result for {strategy}/{candidate}/{fold}, found {len(selected)}")
    return float(selected.iloc[0].score)


def _score_prediction(prediction, truth, times, split) -> float:
    clim = climatology(split.Y_train, split.times_train)
    moments, clim_mse = _moments([prediction], truth, times, clim)
    return _score(np.ones((4, 1), dtype=np.float64), moments, clim_mse)


def _fold_scores(members, weights, inner_weights, folds) -> dict[str, float]:
    scores = {}
    weights = np.asarray(weights, dtype=np.float64)
    active = [index for index in range(len(members)) if np.any(weights[:, index] != 0)]
    active_members, active_weights = [members[i] for i in active], weights[:, active]
    for fold in ("F1", "F2", "F3"):
        predictions, truth, times = [], None, None
        for member in active_members:
            prediction, member_truth, member_times = _candidate(member, fold, inner_weights)
            if truth is not None and (not np.array_equal(truth, member_truth) or not np.array_equal(times, member_times)):
                raise ValueError(f"unaligned comparison inputs for {member}/{fold}")
            truth, times = member_truth, member_times
            predictions.append(prediction)
        combined = np.einsum("vm,mtyxv->tyxv", active_weights,
                              np.stack(predictions).astype(np.float64)).astype(np.float32)
        scores[fold] = _score_prediction(combined, truth, times, folds[fold])
    return scores


def run() -> Path:
    results = pd.read_csv(SOURCE / "e08_candidate_results_private.csv")
    fitted = json.loads((SOURCE / "e08_weights_private.json").read_text(encoding="utf-8"))
    e08b = json.loads((OUT / "e08_b_70_30_private.json").read_text(encoding="utf-8"))
    e05_config = json.loads(E05_CONFIG.read_text(encoding="utf-8"))
    inner_weights = np.asarray(e05_config["E05_all_per_variable_simplex"]["weights_fit_jointly_F1_F2"], dtype=np.float64)
    train, _ = load_data()
    folds = dict(make_folds(train, ["F1", "F2", "F3"]))

    # Re-score the fixed finalists from saved predictions to retain separate F1 and F2 values.
    top_specs = [
        {"name": "E08-B", "members": ["S06", "ST01"], "weights": np.tile([.70, .30], (4, 1)),
         "alpha": .30, "networks": 15,
         "configuration": "70% S06 + 30% ST01; S06 M1–M4 seeds 0,1,2 with frozen E05 per-variable inner weights; ST01 ConvGRU seeds 0,1,2."},
        {"name": "E08-A", "members": ["E05", "ST01"], "weights": np.tile([.70, .30], (4, 1)),
         "alpha": .30, "networks": 7,
         "configuration": "70% E05 + 30% ST01; E05 M1–M4 frozen seed-0 members and ST01 ConvGRU seeds 0,1,2."},
        {"name": "S06+H03", "members": ["S06", "H03"], "weights": np.tile([.75, .25], (4, 1)),
         "alpha": .25, "networks": 13,
         "configuration": "75% S06 + 25% H03; S06 M1–M4 seeds 0,1,2 with frozen E05 per-variable inner weights; H03 frozen seed 0."},
    ]
    for item in top_specs:
        item["fold_scores"] = _fold_scores(item["members"], item["weights"], inner_weights, folds)
        item["f1"] = item["fold_scores"]["F1"]
        item["f2"] = item["fold_scores"]["F2"]
        item["f1_f2"] = (item["f1"] + item["f2"]) / 2
        item["f3"] = item["fold_scores"]["F3"]
    top_specs.sort(key=lambda row: row["f1_f2"], reverse=True)

    c = fitted["e08_c"]
    d_candidates = results[(results.strategy == "simplex_e08_d") & (results.fold == "F1_F2_fit")]
    d_best = d_candidates.sort_values("score", ascending=False).iloc[0]
    d_key, d_alpha = str(d_best.candidate), float(d_best.alpha)
    d_weights = fitted["e08_d"][d_key]
    e = fitted["e08_e"]
    comparison_specs = [
        {"candidate": "E08-C", "members": c["members"], "weights": c["weights_fit_F1_F2"],
         "detail": "alpha=.01 anchored to E05; optimized result placed all mass on E05."},
        {"candidate": "E08-D", "members": list(MODELS), "weights": d_weights,
         "detail": f"E05-anchored per-variable simplex; alpha={d_alpha:.3f}."},
        {"candidate": "E08-E", "members": e["members"], "weights": e["weights_fit_F1_F2"],
         "detail": "reduced set E05/S06/T01/T06 with F1/F2 joint weights; transfer scores are separately saved."},
    ]
    for item in comparison_specs:
        item["fold_scores"] = _fold_scores(item["members"], item["weights"], inner_weights, folds)
        item["f1"], item["f2"], item["f3"] = (item["fold_scores"][fold] for fold in ("F1", "F2", "F3"))
        item["f1_f2"] = (item["f1"] + item["f2"]) / 2
    actual_networks = {"E08-C": 4, "E08-D": 5, "E08-E": 4}

    report = [
        "# Phase 6.3 — revisión privada de candidatos", "",
        "> Informe local. Contiene métricas derivadas de folds ya usados y debe permanecer fuera de Git.", "",
        "## Tres mejores por media F1/F2", "",
        "| Puesto | Candidato | F1 | F2 | Media F1/F2 | F3 diagnóstico | Alpha | Redes | Configuración |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for rank, item in enumerate(top_specs, 1):
        report.append(f"| {rank} | {item['name']} | {item['f1']:.6f} | {item['f2']:.6f} | "
                      f"{item['f1_f2']:.6f} | {item['f3']:.6f} | {item['alpha']:.2f} | "
                      f"{item['networks']} | {item['configuration']} |")
    report += ["", "## Comparación E08-C/D/E", "",
               "| Candidato | F1 | F2 | Media F1/F2 | F3 diagnóstico | Redes activas | Configuración | Observación |",
               "|---|---:|---:|---:|---:|---:|---|---|"]
    for item in comparison_specs:
        report.append(f"| {item['candidate']} | {item['f1']:.6f} | {item['f2']:.6f} | "
                      f"{item['f1_f2']:.6f} | {item['f3']:.6f} | {actual_networks[item['candidate']]} | "
                      f"{','.join(item['members'])} | {item['detail']} |")
    e_transfer = fitted["e08_e"]["transfer_scores"]
    report += ["", f"E08-E transferencia separada: F1→F2={e_transfer['F2']:.6f}; "
               f"F2→F1={e_transfer['F1']:.6f}; media={np.mean(list(e_transfer.values())):.6f}. "
               "La tabla anterior puntúa su matriz conjunta F1/F2; no debe confundirse con la evaluación cruzada transfer."]

    report += ["", "## Transferencia y bootstrap de E08-B", "",
               "El alpha fijo de transferencia es 0.30; la rejilla original de transferencia se detenía en 0.25. "
               "F3 no se usó para elegir alpha.", "",
               "| Ajuste | Evaluación | Alpha de rejilla | Score rejilla | Score alpha 0.30 |",
               "|---|---|---:|---:|---:|"]
    for item in e08b["transfer_grid_results_alpha_0_05_to_0_25"]:
        report.append(f"| {item['fit_fold']} | {item['eval_fold']} | {item['grid_alpha']:.2f} | "
                      f"{item['grid_score_3h']:.6f} | {item['fixed_alpha_0_30_score_3h']:.6f} |")
    report += ["", "Bootstrap pareado F3 para alpha fijo 0.30, 2000 réplicas:", "",
               "| Bloque (días) | Delta frente a E05 | IC 95% |", "|---:|---:|---:|"]
    for item in e08b["bootstrap_f3_alpha_0_30"]:
        report.append(f"| {item['block_days']} | {item['observed_delta_vs_E05']:.6f} | "
                      f"[{item['ci95_low']:.6f}, {item['ci95_high']:.6f}] |")
    report += ["", "## Pesos/configuración reproducibles", "",
               f"E08-B inner weights: `{E05_CONFIG.relative_to(ROOT)}` (SHA-256 `{e08b['inner_s06_weights_sha256']}`).",
               "Las matrices exactas de E08-C/D/E quedan en `train/outputs/phase_6_2/e08_weights_private.json`; "
               "los pesos del E05 base están en `train/outputs/terrain_ensemble/frozen_ensemble_configs.json`. "
               "Estos archivos permanecen ignorados por Git. El notebook E08 no incorpora coeficientes.", "",
               "## Límites", "",
               "- Alpha 0.30 es el límite superior de la rejilla; no se probó una mezcla más ST01-dominante.",
               "- F3 fue consultado y solo se reporta como diagnóstico; no es un holdout independiente.",
               "- Los intervalos bootstrap describen incertidumbre temporal de un fold ya inspeccionado; "
               "no sustituyen validación independiente.",
               "- E08-B aún no tiene score Kaggle. El 0.47446 previo no se atribuye a este candidato.", ""]

    OUT.mkdir(parents=True, exist_ok=True)
    report_path = OUT / "phase_6_3_candidate_review_private.md"
    report_path.write_text("\n".join(report), encoding="utf-8")
    private = {"schema_version": 1, "top_three": top_specs, "e08_b": e08b,
               "e08_c": {**c, "fold_scores": comparison_specs[0]["fold_scores"]},
               "e08_d": {"name": d_key, "alpha": d_alpha, "weights": d_weights,
                         "fold_scores": comparison_specs[1]["fold_scores"]},
               "e08_e": {**e, "fold_scores": comparison_specs[2]["fold_scores"]},
               "public_kaggle_score": None}
    (OUT / "phase_6_3_private_config.json").write_text(
        json.dumps(private, indent=2, sort_keys=True,
                   default=lambda value: value.tolist() if isinstance(value, np.ndarray) else str(value)) + "\n",
        encoding="utf-8"
    )
    print(f"Wrote private review: {report_path}")
    return report_path


if __name__ == "__main__":
    run()
