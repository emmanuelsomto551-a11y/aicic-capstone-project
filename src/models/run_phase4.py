"""Run Phase 4 end to end: train, evaluate, save the four models, write tables, charts and a JSON summary.

Usage (from the project root, with the .venv active):
    python -m src.models.run_phase4                 # everything, full settings
    python -m src.models.run_phase4 --quick         # fast smoke run (fewer repeats / seeds / bootstraps)
    python -m src.models.run_phase4 --tasks student anomaly
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.anomaly_detection import run_anomaly_detection
from src.models.forecasting import run_forecasting
from src.models.model_utils import CHARTS_DIR, MODELS_DIR, REPORT_DIR, ensure_dirs, library_versions, to_jsonable
from src.models.segmentation import run_segmentation
from src.models.student_risk import run_student_risk

ALL_TASKS = ["student", "anomaly", "forecast", "segment"]


def run_phase4(
    tasks: list[str] | None = None,
    quick: bool = False,
    save: bool = True,
    models_dir: Path | None = None,
    charts_dir: Path | None = None,
    report_dir: Path | None = None,
) -> dict[str, Any]:
    tasks = tasks or ALL_TASKS
    models_dir, charts_dir, report_dir = Path(models_dir or MODELS_DIR), Path(charts_dir or CHARTS_DIR), Path(report_dir or REPORT_DIR)
    ensure_dirs(models_dir, charts_dir, report_dir)
    common = dict(models_dir=models_dir, charts_dir=charts_dir, report_dir=report_dir, save=save)
    summary: dict[str, Any] = {
        "phase": "Phase 4 - Machine Learning Modelling",
        "synthetic_data_notice": "All results describe the Phase 1 synthetic demonstration data, not real AICIC students, stock or sales.",
        "quick_mode": quick,
        "libraries": library_versions(),
    }
    timings: dict[str, float] = {}

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if "student" in tasks:
            t = time.time()
            r = run_student_risk(n_repeats=2 if quick else 10, **common)
            timings["student"] = time.time() - t
            summary["student_risk"] = {k: v for k, v in r.items()}
        if "anomaly" in tasks:
            t = time.time()
            r = run_anomaly_detection(n_seeds=3 if quick else 10, **common)
            timings["anomaly"] = time.time() - t
            summary["anomaly_detection"] = r
        if "forecast" in tasks:
            t = time.time()
            r = run_forecasting(**common)
            timings["forecast"] = time.time() - t
            summary["forecasting"] = r
        if "segment" in tasks:
            t = time.time()
            r = run_segmentation(n_boot=5 if quick else 30, **common)
            timings["segment"] = time.time() - t
            summary["segmentation"] = r

    summary["timings_seconds"] = {k: round(v, 1) for k, v in timings.items()}
    if save:
        (report_dir / "phase4_model_summary.json").write_text(json.dumps(to_jsonable(summary), indent=2), encoding="utf-8")
    return summary


def _print_headline(summary: dict[str, Any]) -> None:
    print("=" * 78)
    print("PHASE 4 SUMMARY (synthetic data)")
    print("=" * 78)
    if "student_risk" in summary:
        s = summary["student_risk"]
        t = s["cohort_results"]
        print(f"[student] chosen model: {s['chosen_label']}  | oracle ceiling (234 cohort): {s['checks']['oracle']['oracle_auc_due_30d']:.3f}")
        print(t[["model", "roc_auc_mean", "roc_auc_std", "recall_mean", "precision_mean"]].round(3).to_string(index=False))
        print(f"  shuffled-label AUC: {s['checks']['shuffled_label']['shuffled_auc_mean']:.3f} | leakage warning: {s['checks']['leakage_warning']}")
    if "anomaly_detection" in summary:
        a = summary["anomaly_detection"]
        print(f"[anomaly] rule >3 confusion: {a['rule_confusion']} | IF final: precision {a['final_model_metrics']['precision']:.2f}, recall {a['final_model_metrics']['recall']:.2f}")
    if "forecasting" in summary:
        f = summary["forecasting"]
        print(f"[forecast] best by backtest MAE (revenue): {f['best_by_backtest']} | prophet installed: {f['prophet_available']}")
        print(f["backtest_revenue"][["model", "mae_mean", "rmse_mean"]].round(0).to_string(index=False))
    if "segmentation" in summary:
        g = summary["segmentation"]
        print(f"[segment] k={g['k_star']} silhouette={g['silhouette_star']:.3f} ({g['structure_strength']}); default-rate-by-cluster p={g['default_rate_across_clusters_test']['p']:.3f}")
    print("timings (s):", summary["timings_seconds"])


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run Phase 4 modelling")
    parser.add_argument("--tasks", nargs="+", choices=ALL_TASKS, default=ALL_TASKS)
    parser.add_argument("--quick", action="store_true", help="fewer repeats/seeds for a fast smoke run")
    parser.add_argument("--no-save", action="store_true", help="do not write models or the JSON summary")
    args = parser.parse_args(argv)
    summary = run_phase4(args.tasks, quick=args.quick, save=not args.no_save)
    _print_headline(summary)


if __name__ == "__main__":
    main()
