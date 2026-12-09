"""Task 1 - Student payment-risk classification (supervised).

Design decisions (all defended in the Phase 4 notes):
* MAIN population = the 234 students due within 30 days. The other 116 are label 0 *by definition*
  (the target is "defaults within 30 days"), so including them lets any model look good for free.
  They are kept only as a clearly-labelled REFERENCE population.
* Reference models (dummy, 2-feature logistic regression) tell us whether a model learned anything.
* Evaluation = repeated stratified 5x10 CV, pipeline refit per fold, never a single 80/20 split.
* Deployed model = the SIMPLEST deployable candidate within one standard error of the best ROC-AUC.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.features.pipelines import (
    StudentFeatureTransformer,
    build_student_full_preprocessing_pipeline,
    get_student_numeric_features,
)

from . import evaluation as ev
from .model_utils import (
    CHARTS_DIR,
    MODELS_DIR,
    RANDOM_STATE,
    REPORT_DIR,
    STUDENT_HORIZON_DAYS,
    STUDENT_RAW_INPUT_COLUMNS,
    assert_no_forbidden_columns,
    ensure_dirs,
    load_student_frame,
    save_artifact,
    split_student_xy,
    student_cohort,
)

try:  # XGBoost is optional (brief: "optionally XGBoost")
    from xgboost import XGBClassifier
except Exception:  # pragma: no cover - depends on the local environment
    XGBClassifier = None

TWO_FEATURES = ["PreviousOverdueCount", "BalanceRatio"]  # mirrors the generator's risk formula
ARTIFACT_NAME = "overdue_classifier_pipeline.joblib"


@dataclass(frozen=True)
class CandidateSpec:
    key: str
    family: str  # dummy | logreg_2feat | logreg | random_forest | xgboost
    feature_set: str  # reduced | full
    include_dud: bool  # include DaysUntilDue?
    deployable: bool
    complexity: int  # used by the "simplest within 1 SE" rule

    @property
    def label(self) -> str:
        dud = "with DaysUntilDue" if self.include_dud else "no DaysUntilDue"
        names = {
            "dummy": "Dummy (prior)",
            "logreg_2feat": "Logistic Reg. (2 features)",
            "logreg_l1": "Logistic Reg. L1 (auto-select)",
            "logreg": "Logistic Reg.",
            "random_forest": "Random Forest",
            "xgboost": "XGBoost",
        }
        if self.family in ("dummy", "logreg_2feat"):
            return names[self.family]
        if self.family == "logreg_l1":
            return f"{names[self.family]} [{self.feature_set}, {dud}]"
        return f"{names[self.family]} [{self.feature_set}, {dud}]"


def candidate_specs(include_xgboost: bool = True) -> list[CandidateSpec]:
    """All candidates. `complexity` orders them for the "simplest within 1 SE" rule."""
    specs = [
        CandidateSpec("dummy", "dummy", "reduced", False, False, 0),
        CandidateSpec("logreg_2feat", "logreg_2feat", "reduced", False, True, 1),
        CandidateSpec("logreg_l1__reduced__nodud", "logreg_l1", "reduced", False, True, 2),
        CandidateSpec("logreg__reduced__nodud", "logreg", "reduced", False, True, 3),
        CandidateSpec("logreg__reduced__dud", "logreg", "reduced", True, True, 4),
        CandidateSpec("logreg__full__nodud", "logreg", "full", False, True, 5),
        CandidateSpec("logreg__full__dud", "logreg", "full", True, True, 6),
        CandidateSpec("rf__reduced__nodud", "random_forest", "reduced", False, True, 7),
        CandidateSpec("rf__reduced__dud", "random_forest", "reduced", True, True, 8),
        CandidateSpec("rf__full__dud", "random_forest", "full", True, True, 9),
    ]
    if include_xgboost and XGBClassifier is not None:
        specs += [
            CandidateSpec("xgb__reduced__nodud", "xgboost", "reduced", False, True, 10),
            CandidateSpec("xgb__reduced__dud", "xgboost", "reduced", True, True, 11),
        ]
    return specs


def _prep(spec: CandidateSpec) -> Pipeline:
    return build_student_full_preprocessing_pipeline(feature_set=spec.feature_set, include_days_until_due=spec.include_dud)


def make_estimator(spec: CandidateSpec, random_state: int = RANDOM_STATE) -> Pipeline:
    """Build one unfitted end-to-end pipeline: raw student columns in -> probability out."""
    if spec.family == "dummy":
        return Pipeline([("prep", _prep(spec)), ("clf", DummyClassifier(strategy="prior"))])

    if spec.family == "logreg_2feat":
        fe = StudentFeatureTransformer(feature_set="reduced", include_days_until_due=False)
        select = ColumnTransformer([("num", StandardScaler(), TWO_FEATURES)], remainder="drop")
        clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000)
        return Pipeline([("prep", Pipeline([("feature_engineering", fe), ("column_transformer", select)])), ("clf", clf)])

    if spec.family == "logreg":
        clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000)
    elif spec.family == "logreg_l1":
        # L1 shrinks useless coefficients to exactly 0 -> data-driven feature selection (C fixed a priori).
        clf = LogisticRegression(C=0.1, l1_ratio=1.0, solver="saga", class_weight="balanced", max_iter=5000, random_state=random_state)
    elif spec.family == "random_forest":
        clf = RandomForestClassifier(
            n_estimators=300,
            max_depth=4,
            min_samples_leaf=8,
            class_weight="balanced_subsample",
            random_state=random_state,
            n_jobs=1,
        )
    elif spec.family == "xgboost":
        if XGBClassifier is None:
            raise RuntimeError("xgboost is not installed")
        clf = XGBClassifier(
            n_estimators=150,
            max_depth=2,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_weight=3,
            reg_lambda=5.0,
            eval_metric="logloss",
            random_state=random_state,
            n_jobs=1,
            verbosity=0,
        )
    else:
        raise ValueError(f"Unknown family {spec.family!r}")
    return Pipeline([("prep", _prep(spec)), ("clf", clf)])


def predictor_columns(spec: CandidateSpec) -> list[str]:
    """Names of the engineered predictor columns this candidate sees (for the leakage assertion)."""
    if spec.family == "logreg_2feat":
        return list(TWO_FEATURES)
    return get_student_numeric_features(spec.feature_set, spec.include_dud) + ["Course"]


# --------------------------------------------------------------------------------------
# Experiments
# --------------------------------------------------------------------------------------
def _row(population: str, spec: CandidateSpec, res: dict[str, Any]) -> dict[str, Any]:
    s = res["summary"]
    row: dict[str, Any] = {
        "population": population,
        "model_key": spec.key,
        "model": spec.label,
        "n_features": len(predictor_columns(spec)),
        "deployable": spec.deployable,
    }
    for m, v in s.items():
        row[f"{m}_mean"] = v["mean"]
        row[f"{m}_std"] = v["std"]
    return row


def run_population(
    name: str,
    df: pd.DataFrame,
    specs: list[CandidateSpec],
    n_splits: int,
    n_repeats: int,
) -> tuple[pd.DataFrame, dict[str, dict[str, Any]]]:
    """Cross-validate every candidate on one population."""
    X, y = split_student_xy(df)
    rows, results = [], {}
    for spec in specs:
        assert_no_forbidden_columns(predictor_columns(spec), spec.key)
        res = cross_validate_classifier_wrapper(spec, X, y, n_splits, n_repeats)
        results[spec.key] = res
        rows.append(_row(name, spec, res))
    return pd.DataFrame(rows), results


def cross_validate_classifier_wrapper(spec, X, y, n_splits, n_repeats):
    return ev.cross_validate_classifier(make_estimator(spec), X, y, n_splits=n_splits, n_repeats=n_repeats)


def paired_auc_comparison(chosen_key: str, results: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """Fold-by-fold AUC difference (chosen - other). All models share identical CV splits, so this is a paired test."""
    base = results[chosen_key]["fold_metrics"]["roc_auc"].to_numpy()
    out = []
    for key, res in results.items():
        if key == chosen_key:
            continue
        other = res["fold_metrics"]["roc_auc"].to_numpy()
        diff = base - other
        out.append(
            {
                "other_model": key,
                "mean_auc_diff": float(diff.mean()),
                "sd_diff": float(diff.std(ddof=1)),
                "chosen_better_in_pct_folds": float((diff > 0).mean() * 100.0),
            }
        )
    return sorted(out, key=lambda r: r["mean_auc_diff"], reverse=True)


def l1_selected_features(cohort: pd.DataFrame, specs: list[CandidateSpec]) -> dict[str, Any]:
    """Which predictors does the L1 logistic regression keep (non-zero coefficient) on the full cohort?"""
    spec = next((sp for sp in specs if sp.family == "logreg_l1"), None)
    if spec is None:
        return {"available": False}
    X, y = split_student_xy(cohort)
    model = make_estimator(spec).fit(X, y)
    names = model.named_steps["prep"].named_steps["column_transformer"].get_feature_names_out()
    coefs = model.named_steps["clf"].coef_.ravel()
    kept = {str(n): float(c) for n, c in zip(names, coefs) if abs(c) > 1e-8}
    return {"available": True, "kept_features": kept, "n_kept": len(kept), "n_total": int(len(names))}


def select_deployed_model(cohort_table: pd.DataFrame, specs: list[CandidateSpec], n_splits: int) -> dict[str, Any]:
    """Simplest deployable model whose mean ROC-AUC is within one standard error of the best."""
    spec_by_key = {s.key: s for s in specs}
    pool = cohort_table[cohort_table["deployable"]].copy()
    best = pool.loc[pool["roc_auc_mean"].idxmax()]
    se = float(best["roc_auc_std"]) / math.sqrt(n_splits)
    cutoff = float(best["roc_auc_mean"]) - se
    eligible = pool[pool["roc_auc_mean"] >= cutoff].copy()
    eligible["complexity"] = eligible["model_key"].map(lambda k: spec_by_key[k].complexity)
    chosen = eligible.sort_values(["complexity", "roc_auc_mean"], ascending=[True, False]).iloc[0]
    return {
        "chosen_key": str(chosen["model_key"]),
        "best_key": str(best["model_key"]),
        "best_auc": float(best["roc_auc_mean"]),
        "one_se": se,
        "auc_cutoff": cutoff,
        "eligible_keys": eligible["model_key"].tolist(),
        "rule": "simplest deployable model with mean ROC-AUC >= best - 1 SE (SE = SD(fold AUC)/sqrt(n_splits))",
    }


def run_student_risk(
    n_splits: int = 5,
    n_repeats: int = 10,
    models_dir: Path | None = None,
    charts_dir: Path | None = None,
    report_dir: Path | None = None,
    processed_dir: Path | None = None,
    save: bool = True,
    include_xgboost: bool = True,
    candidate_keys: list[str] | None = None,
) -> dict[str, Any]:
    models_dir = Path(models_dir or MODELS_DIR)
    charts_dir = Path(charts_dir or CHARTS_DIR)
    report_dir = Path(report_dir or REPORT_DIR)
    ensure_dirs(models_dir, charts_dir, report_dir)

    stu = load_student_frame(processed_dir)
    cohort = student_cohort(stu)
    specs = candidate_specs(include_xgboost)
    if candidate_keys is not None:
        specs = [sp for sp in specs if sp.key in set(candidate_keys)]
    oracle = ev.oracle_auc(stu, cohort)

    # ---- main population (234) and reference population (350) -------------------------------
    cohort_table, cohort_res = run_population("due<=30d (n=234)", cohort, specs, n_splits, n_repeats)
    ref_keys = {"dummy", "logreg_2feat", "logreg_l1__reduced__nodud", "logreg__reduced__nodud", "logreg__reduced__dud", "rf__reduced__nodud", "rf__reduced__dud", "xgb__reduced__nodud", "xgb__reduced__dud"}
    ref_specs = [s for s in specs if s.key in ref_keys]
    ref_table, ref_res = run_population("all students (n=350, reference)", stu, ref_specs, n_splits, n_repeats)

    # ---- model selection --------------------------------------------------------------------
    selection = select_deployed_model(cohort_table, specs, n_splits)
    chosen_spec = next(s for s in specs if s.key == selection["chosen_key"])
    chosen_res = cohort_res[chosen_spec.key]
    X_c, y_c = split_student_xy(cohort)

    # ---- sanity checks ----------------------------------------------------------------------
    shuffle = ev.shuffled_label_check(make_estimator(chosen_spec), X_c, y_c)
    two_rows = cohort_table.loc[cohort_table.model_key == "logreg_2feat", "roc_auc_mean"]
    two_feat_auc = float(two_rows.iloc[0]) if len(two_rows) else float("nan")
    best_auc = float(cohort_table.loc[cohort_table.deployable, "roc_auc_mean"].max())
    checks = {
        "oracle": oracle,
        "shuffled_label": shuffle,
        "shuffled_auc_near_chance": bool(0.40 <= shuffle["shuffled_auc_mean"] <= 0.60),
        "two_feature_auc": two_feat_auc,
        "best_deployable_auc": best_auc,
        "best_auc_vs_oracle_gap": best_auc - oracle["oracle_auc_due_30d"],
        "leakage_warning": bool(best_auc > oracle["oracle_auc_due_30d"] + 0.07),
        "forbidden_columns_checked": sorted(__import__("src.models.model_utils", fromlist=["x"]).FORBIDDEN_PREDICTOR_COLUMNS),
    }

    paired = paired_auc_comparison(chosen_spec.key, cohort_res)
    l1_features = l1_selected_features(cohort, specs)

    # ---- operating points / risk bands (out-of-fold, so honest but still optimistic) ------------
    oof = chosen_res["oof_proba_mean"]
    bands = ev.risk_bands_from_oof(y_c.values, oof)
    recall_point = ev.threshold_for_recall(y_c.values, oof, 0.70)
    cm = chosen_res["confusion_matrix_mean"]

    # ---- refit the chosen pipeline on the whole cohort and save it ---------------------------------
    final = make_estimator(chosen_spec).fit(X_c, y_c.values)
    meta = {
        "task": "student_payment_risk",
        "model_key": chosen_spec.key,
        "model_label": chosen_spec.label,
        "target": "WillDefaultWithin30Days",
        "training_population": "students due within 30 days of the reference date (n=%d)" % len(cohort),
        "horizon_days": STUDENT_HORIZON_DAYS,
        "api_rule": "Only score students with DaysUntilDue between 1 and 30; for others answer 'outside the 30-day horizon'.",
        "required_input_columns": STUDENT_RAW_INPUT_COLUMNS,
        "reference_date_note": "Pass ReferenceDate explicitly (API: today's date). There is no hidden today() fallback.",
        "predictor_columns": predictor_columns(chosen_spec),
        "selection": selection,
        "paired_auc_vs_chosen": paired,
        "l1_selected_features": l1_features,
        "cv": {"n_splits": n_splits, "n_repeats": n_repeats, "summary": chosen_res["summary"]},
        "oracle_ceiling": oracle,
        "risk_bands_from_oof": bands,
        "decision_threshold": 0.5,
        "recall_70_operating_point": recall_point,
        "class_balance": {"n": int(len(y_c)), "defaults": int(y_c.sum()), "rate": float(y_c.mean())},
    }
    if save:
        save_artifact(final, ARTIFACT_NAME, meta, models_dir)

    # ---- reports + charts ---------------------------------------------------------------------
    all_table = pd.concat([cohort_table, ref_table], ignore_index=True)
    all_table.to_csv(report_dir / "student_risk_cv_results.csv", index=False)
    chart_paths = plot_student_charts(cohort_table, ref_table, oracle, chosen_spec, cm, charts_dir)

    return {
        "task": "student_payment_risk",
        "cohort_n": int(len(cohort)),
        "reference_n": int(len(stu)),
        "cv_settings": {"n_splits": n_splits, "n_repeats": n_repeats},
        "xgboost_available": XGBClassifier is not None,
        "cohort_results": cohort_table,
        "reference_results": ref_table,
        "selection": selection,
        "paired_auc_vs_chosen": paired,
        "l1_selected_features": l1_features,
        "checks": checks,
        "confusion_matrix_mean": cm.tolist(),
        "risk_bands_from_oof": bands,
        "recall_70_operating_point": recall_point,
        "charts": chart_paths,
        "artifact": str(models_dir / ARTIFACT_NAME) if save else None,
        "chosen_key": chosen_spec.key,
        "chosen_label": chosen_spec.label,
    }


# --------------------------------------------------------------------------------------
# Charts
# --------------------------------------------------------------------------------------
def plot_student_charts(cohort_table, ref_table, oracle, chosen_spec, cm, charts_dir: Path) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    paths = []

    def panel(ax, table, title, oracle_value):
        t = table.iloc[::-1].reset_index(drop=True)
        y = np.arange(len(t))
        colors = ["#94a3b8" if not d else "#1d4ed8" for d in t["deployable"]]
        ax.barh(y, t["roc_auc_mean"], xerr=t["roc_auc_std"], color=colors, ecolor="#334155", capsize=3)
        ax.set_yticks(y)
        ax.set_yticklabels(t["model"], fontsize=8)
        ax.axvline(0.5, color="#dc2626", ls="--", lw=1, label="Chance (0.50)")
        ax.axvline(oracle_value, color="#16a34a", ls="-", lw=1.5, label=f"Generator ceiling ({oracle_value:.3f})")
        ax.set_xlim(0.3, 1.0)
        ax.set_xlabel("ROC-AUC (mean +/- SD over 50 folds)")
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, fontsize=8, frameon=False)

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    panel(axes[0], cohort_table, "MAIN: students due within 30 days (n=234)", oracle["oracle_auc_due_30d"])
    panel(axes[1], ref_table, "REFERENCE: all 350 (116 are label 0 by definition)", oracle["oracle_auc_all_350"])
    fig.suptitle("Payment-risk models: grey = reference models, blue = deployable candidates (synthetic data)", fontsize=11)
    fig.tight_layout()
    p1 = charts_dir / "overdue_model_comparison.png"
    fig.savefig(p1, dpi=200, bbox_inches="tight")
    plt.close(fig)
    paths.append(str(p1))

    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:.1f}", ha="center", va="center", fontsize=13, color="#0f172a")
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["No default", "Default"])
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["No default", "Default"])
    ax.set_xlabel("Predicted (threshold 0.50)")
    ax.set_ylabel("Actual")
    ax.set_title(f"Out-of-fold confusion matrix\n{chosen_spec.label}", fontsize=9, fontweight="bold")
    fig.tight_layout()
    p2 = charts_dir / "overdue_confusion_matrix.png"
    fig.savefig(p2, dpi=200, bbox_inches="tight")
    plt.close(fig)
    paths.append(str(p2))
    return paths
