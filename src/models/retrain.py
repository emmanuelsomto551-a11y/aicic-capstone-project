"""Phase 5.3 - Retraining, versioning and a promotion rule.

Pipeline:  data check -> train in a staging folder -> evaluate -> compare with the active
version -> save under models/versions/<name>/vYYYYMMDD-N/ -> promote (copy to the flat
models/ file) only if the promotion rule passes -> update models/registry.json.

PROMOTION RULE (stated policy, not learned): a candidate replaces the active version only
if its primary metric is NOT WORSE than the active version's by more than a per-model
margin.  Margins are deliberately modest because Phase 4 showed CV noise (+-0.07 AUC) is
larger than the gaps between models; the rule guards against clear regressions, it does
not claim to detect small improvements.

This is a DEMONSTRATION on the Phase 1 synthetic data.  Retraining on the same data gives
the same metrics, so the candidate is promoted; `decide_promotion` is unit-tested with
worse candidates to show the rejection path.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import joblib
import numpy as np
import pandas as pd

from .model_utils import MODELS_DIR, PROCESSED_DIR, RANDOM_STATE
from .phase5_common import (
    PHASE5_REPORT_DIR,
    check_data_drift,
    ensure_phase5_dirs,
    find_estimator,
    library_versions,
    to_jsonable,
)

REGISTRY_NAME = "registry.json"

TASKS: dict[str, dict[str, Any]] = {
    "student": dict(model="overdue_classifier", artifact="overdue_classifier_pipeline.joblib",
                    metric="roc_auc_cv_mean", higher_is_better=True, margin=0.02,
                    margin_type="absolute"),
    "anomaly": dict(model="inventory_isolation_forest", artifact="inventory_isolation_forest.joblib",
                    metric="precision_at_k", higher_is_better=True, margin=0.10,
                    margin_type="absolute"),
    "forecast": dict(model="sales_forecaster", artifact="sales_forecaster_prophet.joblib",
                     metric="mae_ngn", higher_is_better=False, margin=0.05,
                     margin_type="relative"),
    "segment": dict(model="student_kmeans_cluster", artifact="student_kmeans_cluster.joblib",
                    metric="silhouette", higher_is_better=True, margin=0.02,
                    margin_type="absolute"),
}


# --------------------------------------------------------------------------- pure logic
def decide_promotion(new: float | None, active: float | None, higher_is_better: bool,
                     margin: float, margin_type: str = "absolute") -> tuple[bool, str]:
    """The promotion rule. Pure function, unit-tested."""
    if new is None or (isinstance(new, float) and math.isnan(new)):
        return False, "candidate metric unavailable; keeping the active version"
    if active is None or (isinstance(active, float) and math.isnan(active)):
        return True, "no active metric to compare with; promoting"
    tol = margin * abs(active) if margin_type == "relative" else margin
    if higher_is_better:
        ok = new >= active - tol
        verb = f"{new:.4f} vs active {active:.4f} (allowed drop {tol:.4f})"
    else:
        ok = new <= active + tol
        verb = f"{new:.4f} vs active {active:.4f} (allowed rise {tol:.4f})"
    return ok, ("not worse than active by more than the margin: " if ok
                else "worse than active by more than the margin: ") + verb


def next_version(existing: list[str], today: datetime | None = None) -> str:
    stamp = (today or datetime.now(timezone.utc)).strftime("%Y%m%d")
    n = 1 + sum(1 for v in existing if v.startswith(f"v{stamp}-"))
    return f"v{stamp}-{n}"


# files and columns monitored for drift (incoming batch vs the data the active models used)
DRIFT_TARGETS: dict[str, list[str]] = {
    "cleaned_student_finance.csv": ["TotalFee", "DepositPaid", "InstallmentsPaid",
                                    "PreviousOverdueCount", "BalanceRatio"],
    "merged_daily_operations.csv": ["UsedQuantity", "RecordedServiceQuantity", "UnaccountedUsage"],
    "cleaned_transactions.csv": ["Quantity", "TotalAmount"],
}


def run_drift_check(incoming_dir: Path, baseline_dir: Path | None = None) -> dict[str, Any]:
    """Compare processed CSVs in `incoming_dir` with the baseline (current processed data)."""
    base_dir = Path(baseline_dir or PROCESSED_DIR)
    out: dict[str, Any] = {"incoming_dir": str(incoming_dir), "files": {}, "worst_status": "stable"}
    rank = {"stable": 0, "unknown": 0, "missing": 0, "moderate shift": 1, "significant shift": 2}
    worst = 0
    for fname, cols in DRIFT_TARGETS.items():
        b_path, n_path = base_dir / fname, Path(incoming_dir) / fname
        if not (b_path.exists() and n_path.exists()):
            out["files"][fname] = "skipped (file missing in baseline or incoming folder)"
            continue
        b, n = pd.read_csv(b_path), pd.read_csv(n_path)
        for d in (b, n):
            if "BalanceRatio" in cols and {"TotalFee", "DepositPaid"} <= set(d.columns):   # always recompute from raw
                d["BalanceRatio"] = (d["TotalFee"] - d["DepositPaid"]) / d["TotalFee"]
        tbl = check_data_drift(b, n, cols)
        out["files"][fname] = tbl.to_dict("records")
        worst = max([worst] + [rank.get(s, 0) for s in tbl["status"]])
    out["worst_status"] = {0: "stable", 1: "moderate shift", 2: "significant shift"}[worst]
    out["note"] = ("Advisory: drift does not block promotion. A significant shift means the "
                   "candidate should be reviewed before it replaces the active model.")
    return out


def data_fingerprint(processed_dir: Path | None = None) -> str:
    """Short hash of the processed CSVs, so each version records what it was trained on."""
    h = hashlib.sha256()
    d = Path(processed_dir or PROCESSED_DIR)
    for p in sorted(d.glob("*.csv")):
        h.update(p.name.encode())
        h.update(p.read_bytes())
    return h.hexdigest()[:16]


# --------------------------------------------------------------------------- registry
def load_registry(path: Path) -> dict[str, Any]:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {"schema_version": 1, "models": {}}


def save_registry(reg: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(to_jsonable(reg), indent=2), encoding="utf-8")


def _entry(reg: dict[str, Any], task: str) -> dict[str, Any]:
    cfg = TASKS[task]
    return reg["models"].setdefault(cfg["model"], {
        "task": task, "artifact": cfg["artifact"], "primary_metric": cfg["metric"],
        "higher_is_better": cfg["higher_is_better"], "margin": cfg["margin"],
        "margin_type": cfg["margin_type"], "active_version": None, "versions": [],
    })


def active_record(entry: dict[str, Any]) -> dict[str, Any] | None:
    for v in entry["versions"]:
        if v["version"] == entry["active_version"]:
            return v
    return None


# --------------------------------------------------------------------------- evaluation
def eval_student(path: Path, n_repeats: int = 10) -> dict[str, Any]:
    from sklearn.base import clone
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import RepeatedStratifiedKFold
    from .model_utils import load_student_frame, split_student_xy, student_cohort

    pipe = find_estimator(joblib.load(path), "predict_proba")
    X, y = split_student_xy(student_cohort(load_student_frame()))
    y = np.asarray(y).astype(int)
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=n_repeats, random_state=RANDOM_STATE)
    aucs = []
    for tr, te in cv.split(X, y):
        m = clone(pipe).fit(X.iloc[tr], y[tr])
        aucs.append(roc_auc_score(y[te], m.predict_proba(X.iloc[te])[:, 1]))
    return {"roc_auc_cv_mean": float(np.mean(aucs)), "roc_auc_cv_sd": float(np.std(aucs)),
            "n": int(len(y)), "n_folds": len(aucs)}


def eval_anomaly(path: Path) -> dict[str, Any]:
    from .anomaly_explanations import build_explanation_table, evaluate_against_labels
    _, scored = build_explanation_table(artifact_path=path)
    ev = evaluate_against_labels(scored)
    if ev is None:
        return {"precision_at_k": float("nan"), "note": "no SyntheticAnomaly column"}
    # k = number of planted anomalies, so the metric does not depend on contamination
    k = ev["n_planted_anomalies"]
    top = scored.sort_values("AnomalyScore", ascending=False).head(k)
    return {"precision_at_k": float(top["SyntheticAnomaly"].astype(int).mean()), "k": k,
            "n_flagged": ev["n_flagged"], "flag_precision": ev["precision"],
            "flag_recall": ev["recall"]}


def eval_forecast(path: Path) -> dict[str, Any]:
    """Expanding-window MAE (4 origins x 14 operating days) of the artifact's default method,
    using the same baselines as Phase 4. Prophet-default artifacts fall back to the global
    mean and say so."""
    from . import forecasting as fc
    art = joblib.load(path)
    method = str(find_key_safe(art, "default_method") or "global_mean")
    if method.startswith("moving_average_"):
        win = int(method.split("_")[-1])
        fn = lambda tr, fut: fc.fc_moving_average(tr, fut, window=win)
    else:
        fn = getattr(fc, f"fc_{method}", None)
    evaluated = method
    if fn is None:
        fn, evaluated = fc.fc_global_mean, "global_mean (fallback)"
    s = fc.load_series("revenue")
    errs = []
    for origin in (64, 78, 92, 106):
        train, test = s.iloc[:origin], s.iloc[origin:origin + 14]
        if len(test) == 0:
            continue
        errs.append(np.abs(np.asarray(fn(train, test.index)) - test.to_numpy()))
    mae = float(np.mean(np.concatenate(errs)))
    return {"mae_ngn": mae, "evaluated_method": evaluated, "default_method": method}


def eval_segment(path: Path) -> dict[str, Any]:
    from sklearn.metrics import silhouette_score
    from .model_utils import load_student_frame
    pipe = find_estimator(joblib.load(path), "predict")
    stu = load_student_frame()
    prep, km = pipe.named_steps["prep"], pipe.named_steps["kmeans"]
    Xs = prep.transform(stu)
    return {"silhouette": float(silhouette_score(Xs, km.predict(Xs))), "k": int(km.n_clusters)}


def find_key_safe(obj: Any, key: str) -> Any:
    from .phase5_common import find_key
    return find_key(obj, key)


EVALUATORS: dict[str, Callable[[Path], dict[str, Any]]] = {
    "student": eval_student, "anomaly": eval_anomaly,
    "forecast": eval_forecast, "segment": eval_segment,
}


# --------------------------------------------------------------------------- file ops
def _artifact_files(directory: Path, artifact: str) -> list[Path]:
    stem = Path(artifact).stem
    return sorted(p for p in directory.iterdir() if p.is_file() and p.name.startswith(stem))


def _store_version(models_dir: Path, model: str, version: str, src_dir: Path,
                   artifact: str, metrics: dict[str, Any], extra: dict[str, Any]) -> Path:
    vdir = models_dir / "versions" / model / version
    vdir.mkdir(parents=True, exist_ok=True)
    for f in _artifact_files(src_dir, artifact):
        shutil.copy2(f, vdir / f.name)
    (vdir / "version_metrics.json").write_text(
        json.dumps(to_jsonable({"metrics": metrics, **extra}), indent=2), encoding="utf-8")
    return vdir


def _activate(models_dir: Path, vdir: Path, artifact: str) -> None:
    for f in _artifact_files(vdir, artifact):
        shutil.copy2(f, models_dir / f.name)


# --------------------------------------------------------------------------- orchestration
def bootstrap_registry(tasks: list[str], models_dir: Path, registry_path: Path,
                       evaluators: dict[str, Callable] | None = None,
                       fingerprint: str = "") -> dict[str, Any]:
    """Register the models already in models/ as the first active versions (no retraining)."""
    evaluators = evaluators or EVALUATORS
    reg = load_registry(registry_path)
    for t in tasks:
        cfg, entry = TASKS[t], _entry(reg, t)
        flat = models_dir / cfg["artifact"]
        if entry["active_version"] or not flat.exists():
            continue
        version = next_version([v["version"] for v in entry["versions"]])
        metrics = evaluators[t](flat)
        _store_version(models_dir, cfg["model"], version, models_dir, cfg["artifact"], metrics,
                       {"note": "bootstrap: existing Phase 4 artifact"})
        entry["versions"].append({
            "version": version, "created_at": datetime.now(timezone.utc).isoformat(),
            "status": "active", "origin": "bootstrap (Phase 4 artifact)", "metrics": metrics,
            "data_fingerprint": fingerprint, "libraries": library_versions(),
            "path": f"versions/{cfg['model']}/{version}",
        })
        entry["active_version"] = version
    save_registry(reg, registry_path)
    return reg


def run_retrain(tasks: list[str] | None = None, quick: bool = False, force: bool = False,
                dry_run: bool = False, models_dir: Path | None = None,
                registry_path: Path | None = None,
                train_fn: Callable[..., Any] | None = None,
                evaluators: dict[str, Callable] | None = None,
                fingerprint: str | None = None, write_report: bool = True,
                incoming_dir: Path | None = None) -> dict[str, Any]:
    """data -> train -> evaluate -> save -> (maybe) promote."""
    ensure_phase5_dirs()
    tasks = tasks or list(TASKS)
    models_dir = Path(models_dir or MODELS_DIR)
    registry_path = Path(registry_path or models_dir / REGISTRY_NAME)
    evaluators = evaluators or EVALUATORS
    fp = fingerprint if fingerprint is not None else data_fingerprint()

    # 1. data check
    if fingerprint is None and not (Path(PROCESSED_DIR) / "cleaned_student_finance.csv").exists():
        raise FileNotFoundError("Processed data missing. Run the Phase 2 pipeline first.")

    # 2. make sure the current models are registered as the baseline
    reg = bootstrap_registry(tasks, models_dir, registry_path, evaluators, fp)

    # 3. train candidates in a staging folder (flat models/ files stay untouched)
    if train_fn is None:
        from .run_phase4 import run_phase4 as train_fn
    staging = Path(tempfile.mkdtemp(prefix="aicic_retrain_"))
    try:
        train_fn(tasks=tasks, quick=quick, save=True, models_dir=staging / "models",
                 charts_dir=staging / "charts", report_dir=staging / "reports")

        report: dict[str, Any] = {"run_at": datetime.now(timezone.utc).isoformat(),
                                  "dry_run": dry_run, "quick": quick, "force": force,
                                  "demonstration_note": "Demonstration on synthetic data.",
                                  "decisions": {}}
        if incoming_dir is not None:
            report["data_drift"] = run_drift_check(Path(incoming_dir))
        for t in tasks:
            cfg, entry = TASKS[t], _entry(reg, t)
            staged = staging / "models" / cfg["artifact"]
            if not staged.exists():
                report["decisions"][cfg["model"]] = {"promoted": False, "reason": "no staged artifact"}
                continue
            # 4. evaluate candidate
            metrics = evaluators[t](staged)
            active = active_record(entry)
            active_val = active["metrics"].get(cfg["metric"]) if active else None
            ok, reason = decide_promotion(metrics.get(cfg["metric"]), active_val,
                                          cfg["higher_is_better"], cfg["margin"], cfg["margin_type"])
            promote = ok or force
            if force and not ok:
                reason = "FORCED despite rule: " + reason
            decision = {"promoted": promote and not dry_run, "would_promote": promote, "reason": reason,
                        "candidate_metrics": metrics, "active_metrics": active["metrics"] if active else None,
                        "primary_metric": cfg["metric"], "margin": cfg["margin"],
                        "margin_type": cfg["margin_type"]}
            if not dry_run:
                # 5. save under versions/ (kept even if rejected, for audit)
                version = next_version([v["version"] for v in entry["versions"]])
                _store_version(models_dir, cfg["model"], version, staging / "models", cfg["artifact"],
                               metrics, {"decision": reason})
                rec = {"version": version, "created_at": datetime.now(timezone.utc).isoformat(),
                       "status": "candidate", "origin": "retrain", "metrics": metrics,
                       "data_fingerprint": fp, "libraries": library_versions(),
                       "path": f"versions/{cfg['model']}/{version}", "decision": reason}
                entry["versions"].append(rec)
                # 6. promote
                if promote:
                    for v in entry["versions"]:
                        if v["status"] == "active":
                            v["status"] = "archived"
                    rec["status"] = "active"
                    entry["active_version"] = version
                    _activate(models_dir, models_dir / rec["path"], cfg["artifact"])
                else:
                    rec["status"] = "rejected"
                decision["version"] = version
            report["decisions"][cfg["model"]] = decision
        if not dry_run:
            save_registry(reg, registry_path)
        if write_report:
            (PHASE5_REPORT_DIR / "retrain_report.json").write_text(
                json.dumps(to_jsonable(report), indent=2), encoding="utf-8")
        return report
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Retrain models and promote them under a stated rule.")
    ap.add_argument("--tasks", nargs="*", choices=list(TASKS), default=None)
    ap.add_argument("--quick", action="store_true", help="fewer CV repeats (faster)")
    ap.add_argument("--dry-run", action="store_true", help="evaluate and decide, change nothing")
    ap.add_argument("--force", action="store_true", help="promote even if the rule says no")
    ap.add_argument("--incoming-dir", type=Path, default=None,
                    help="folder of a new batch of processed CSVs; adds a PSI/KS drift report")
    a = ap.parse_args()
    rep = run_retrain(a.tasks, quick=a.quick, force=a.force, dry_run=a.dry_run,
                      incoming_dir=a.incoming_dir)
    if "data_drift" in rep:
        print(f"data drift (worst column status): {rep['data_drift']['worst_status']}")
    for model, d in rep["decisions"].items():
        print(f"{model:30s} promoted={d['promoted']!s:5}  {d['reason']}")


if __name__ == "__main__":
    main()
