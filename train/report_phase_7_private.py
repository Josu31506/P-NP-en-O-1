"""Write the local-only quantitative Phase 7 report from saved records."""
from __future__ import annotations

import json
from pathlib import Path

import optuna
import pandas as pd
import torch

from train.run_convgru_hpo import OUTPUT, STUDY_NAME

ROOT = Path(__file__).resolve().parents[1]
REPORT = OUTPUT / "phase7_report_private.md"
BASELINE_PATH = ROOT / "train" / "outputs" / "phase_6_3" / "phase_6_3_private_config.json"
ENSEMBLE_PATH = OUTPUT / "phase7_ensemble_analysis_private.json"


def _fmt(value, digits=6):
    return "—" if value is None else f"{float(value):.{digits}f}"


def run() -> Path:
    storage = f"sqlite:///{(OUTPUT / 'convgru_hpo.sqlite3').as_posix()}"
    study = optuna.load_study(study_name=STUDY_NAME, storage=storage)
    trials = list(study.trials)
    complete = [trial for trial in trials if trial.state == optuna.trial.TrialState.COMPLETE]
    started = [trial.datetime_start for trial in trials if trial.datetime_start is not None]
    ended = [trial.datetime_complete for trial in trials if trial.datetime_complete is not None]
    wall_seconds = (max(ended) - min(started)).total_seconds() if started and ended else None
    total_fit = sum(float(trial.user_attrs.get("fit_seconds_total", 0.0)) for trial in complete)
    peak_mib = max((int(trial.user_attrs.get("peak_vram_bytes", 0)) for trial in complete), default=0) / 2**20
    ranked = sorted(complete, key=lambda trial: float(trial.value), reverse=True)
    e08 = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))
    e08b = e08["e08_b"]
    ensemble = json.loads(ENSEMBLE_PATH.read_text(encoding="utf-8"))

    lines = [
        "# Phase 7 — private quantitative report", "",
        "> Local validation and model metadata only. Keep this file under ignored `train/outputs/phase_7/`; do not publish it.", "",
        "## ConvGRU HPO", "",
        f"- Study: `{STUDY_NAME}`; completed trials: {len(complete)} / total records: {len(trials)}.",
        f"- Wall span from first trial start to last completed trial: {_fmt(wall_seconds, 1)} s.",
        f"- Sum of completed model fit time across F1/F2: {_fmt(total_fit, 1)} s.",
        f"- Maximum recorded CUDA allocation: {_fmt(peak_mib, 1)} MiB on {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'GPU metadata unavailable'}.",
        f"- Best completed objective: {_fmt(study.best_value if complete else None)}. Selection: mean official `score_3h` on F1/F2.",
        f"- Reused ST01 control: {_fmt(next((t.value for t in complete if t.user_attrs.get('reused_existing_st01_control')), None))}; CNN Geometry HPO reference: 0.190511.",
        "- Only completed trials count. The target is total trials, control included; the SQLite study is resumable.",
        "- The best trial configuration is recorded below. It is private experiment metadata, not a trained checkpoint.", "",
        "| Trial | State | F1/F2 objective | Fit seconds | Parameters | Peak MiB | Configuration |",
        "|---:|---|---:|---:|---:|---:|---|",
    ]
    for trial in sorted(trials, key=lambda t: t.number):
        attrs = trial.user_attrs
        config = attrs.get("configuration") or trial.params
        fit = attrs.get("fit_seconds_total", attrs.get("fit_seconds_total_reused"))
        vram = attrs.get("peak_vram_bytes")
        lines.append(f"| {trial.number} | {trial.state.name} | {_fmt(trial.value)} | {_fmt(fit,1)} | "
                     f"{attrs.get('parameter_count','—')} | {_fmt(None if vram is None else vram/2**20,1)} | "
                     f"`{json.dumps(config, sort_keys=True)}` |")
    if ranked:
        winner = ranked[0]
        config = winner.user_attrs.get("configuration") or winner.params
        lines += ["", f"Best trial #{winner.number} config: `{json.dumps(config, sort_keys=True)}`.",
                  "All new single-seed configurations are compared directly with the reused ST01 control. "
                  "No hyperparameter configuration is sent to Kaggle for selection."]
        if float(winner.value) <= 0.16347041726112366:
            lines.append("No new single-seed HPO trial surpassed the ST01 control on F1/F2; no additional seeds were spent on non-promising HPO finalists.")

    lines += ["", "## E09: recurrent blend", "",
              f"- E08-B reference local mean F1/F2: {_fmt((e08b['fold_scores']['F1']['score_3h'] + e08b['fold_scores']['F2']['score_3h']) / 2)}; historical saved reference: {_fmt(e08b['f1_f2_mean'])}.",
              f"- Scalar grid winner: alpha={ensemble['e09_scalar_best_mean_alpha']:.2f}; mean F1/F2={_fmt(ensemble['e09_scalar_best_mean_score'])}.",
              f"- Per-variable alpha (RH,T,U,V): `{json.dumps(ensemble['e09_variable_alpha_regularization']['selected_alpha'], sort_keys=True)}`; quadratic penalty centered at 0.30, lambda=0.01.",
              "- Transfer F1→F2 / F2→F1 is in the records below; alpha was selected on the source fold only.", "",
              "| Fit fold | Eval fold | Alpha | Score |", "|---|---|---:|---:|"]
    for row in ensemble["e09_transfer"]:
        lines.append(f"| {row['fit_fold']} | {row['eval_fold']} | {row['alpha']:.2f} | {_fmt(row['score_3h'])} |")
    variable_scores = ensemble["e09_variable_fold_scores"]
    e09_var_scores = {fold: sum(values.values()) / len(values) for fold, values in variable_scores.items()}
    lines.append(f"Per-variable E09 local mean F1/F2: {_fmt((e09_var_scores['F1'] + e09_var_scores['F2']) / 2)} "
                 f"(F1={_fmt(e09_var_scores['F1'])}, F2={_fmt(e09_var_scores['F2'])}).")

    lines += ["", "## E10: incremental H03", "",
              "| Candidate | H03 weight | Mean F1/F2 |", "|---|---:|---:|"]
    seen = set()
    for row in ensemble["e10_best_on_f1_f2"]:
        key = (row["candidate"], row["h03_weight"])
        if key in seen:
            continue
        seen.add(key)
        lines.append(f"| {row['candidate']} | {row['h03_weight']:.2f} | {_fmt(row['score_3h'])} |")
        if len(seen) == 6:
            break
    lines += ["", f"F3 diagnostic (not used for selection): E08-B={_fmt(ensemble['f3_diagnostic_only']['E08-B']['score_3h'])}; "
              f"E10-B H03 0.25={_fmt(ensemble['f3_diagnostic_only']['E10-B_H03_0.25']['score_3h'])}.",
              "Paired F3 block bootstrap for E10-B vs E08-B (2000 replicates):", "",
              "| Block days | Delta | 95% interval |", "|---:|---:|---:|"]
    for row in ensemble["f3_paired_block_bootstrap_e10b_vs_e08b"]:
        lines.append(f"| {row['block_days']} | {_fmt(row['observed_delta_vs_e08b'])} | [{_fmt(row['ci95_low'])}, {_fmt(row['ci95_high'])}] |")

    e08a = next((row for row in e08.get("top_three", []) if row.get("name") == "E08-A"), None)
    best_e10 = ensemble["e10_best_on_f1_f2"][0]
    lines += ["", "## Three highest local candidates", "",
              "| Rank | Candidate | Mean F1/F2 | Configuration |", "|---:|---|---:|---|"]
    top_candidates = [
        ("E10-B / E09-C", best_e10["score_3h"], "75% E08-B + 25% H03; E08-B = 70% S06 + 30% ST01; H03 seed 0."),
        ("E08-B", e08b["f1_f2_mean"], "70% S06 + 30% ST01; S06 M1–M4 seeds 0,1,2 and ST01 seeds 0,1,2."),
    ]
    if e08a:
        top_candidates.append(("E08-A", e08a["f1_f2"], e08a["configuration"]))
    for rank, (name, score, config) in enumerate(top_candidates, 1):
        lines.append(f"| {rank} | {name} | {_fmt(score)} | {config} |")
    lines += ["", "Historical E08-C/D/E comparison (local selection and diagnostic scores):", "",
              "| Candidate | F1 | F2 | Mean F1/F2 | F3 diagnostic |", "|---|---:|---:|---:|---:|"]
    for label, key in (("E08-C", "e08_c"), ("E08-D", "e08_d"), ("E08-E", "e08_e")):
        row = e08[key]
        folds = row["fold_scores"]
        f1, f2, f3 = (float(folds[name]) if not isinstance(folds[name], dict) else float(folds[name]["score_3h"])
                      for name in ("F1", "F2", "F3"))
        lines.append(f"| {label} | {_fmt(f1)} | {_fmt(f2)} | {_fmt((f1+f2)/2)} | {_fmt(f3)} |")

    lines += ["", "## E08-C/D/E historical comparison and E11 efficiency", "",
              f"- E08-B has 15 networks; E08-A has 7. The earlier E08-C/D/E local scores and configurations remain in `{BASELINE_PATH.relative_to(ROOT)}`.",
              "- E10-B at 25% H03 has 16 networks if H03 is run once alongside the 15 E08-B members.",
              "- Checkpoint sizes and end-to-end CPU/GPU latency are not inferred from prediction-artifact sizes or untrained models. Where archived per-model fit/predict metrics exist, they remain in private source output CSV files; a combined end-to-end benchmark was not run.",
              "- The historical Kaggle E08-B score is 0.47757. No new Kaggle submission or score was produced in this phase.", "",
              "## Limitations", "",
              "- Configurations with 12-hour windows and larger widths/layer counts dominate runtime. Keep SQLite for a later resume.",
              "- F1/F2 are selection folds; F3/F4 have been exposed in the broader experiment. F3 diagnostics and bootstrap intervals are not independent validation.",
              "- The E09 per-variable values are based on two folds and can overfit. Alpha 0.30 was a previous grid boundary; alpha above 0.60 was not explored.",
              "- H03's single-seed contribution is small; its F3 block interval for one-day blocks includes zero. Keep E08-B as the principal reference pending a genuinely untouched evaluation.",
              "- No local score demonstrates meteorological improvement on an untouched test period.", ""]
    if len(complete) < 20:
        target_line = "- Configurations with 12-hour windows and larger widths/layer counts dominate runtime. Keep SQLite for a later resume."
        index = lines.index(target_line)
        lines.insert(index, f"- The initial 20-trial target was not reached in the configured approximately 60-minute run ({len(complete)} completed trials including the control); SQLite remains resumable.")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(lines), encoding="utf-8")
    return REPORT


if __name__ == "__main__":
    print(run())
