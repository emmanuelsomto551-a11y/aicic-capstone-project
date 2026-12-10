"""Phase 5.1 - Classifier explainability.

Produces, on the n = 234 due-window cohort:
  * standardised logistic-regression coefficients (deployed 2-feature model and a
    full-feature logistic regression),
  * Random Forest impurity importances (shown ONLY to contrast with permutation),
  * grouped permutation importance on HELD-OUT folds (drop in ROC-AUC),
  * a check of the ranking against the data generator's true formula.

Why grouped permutation?  `BalanceRatio` is built from TotalFee and DepositPaid, and
`DepositRatio` is its exact complement.  Permuting one engineered column at a time lets
its twin carry the signal, so each looks unimportant.  Shuffling the *raw* columns that
define one idea together measures what the model really loses.
"""
from __future__ import annotations

import json
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .model_utils import (
    CHARTS_DIR,
    MODELS_DIR,
    RANDOM_STATE,
    STUDENT_RAW_INPUT_COLUMNS,
    assert_no_forbidden_columns,
    load_student_frame,
    split_student_xy,
    student_cohort,
)
from .phase5_common import (
    df_to_md,
    PHASE5_REPORT_DIR,
    SYNTHETIC_NOTICE,
    ensure_phase5_dirs,
    feature_names_after,
    find_estimator,
    to_jsonable,
)

ARTIFACT = "overdue_classifier_pipeline.joblib"

# Raw columns that jointly define one idea are shuffled together (same row order).
FEATURE_GROUPS: dict[str, list[str]] = {
    "PreviousOverdueCount": ["PreviousOverdueCount"],
    "Balance ratio (TotalFee + DepositPaid)": ["TotalFee", "DepositPaid"],
    "InstallmentsPaid": ["InstallmentsPaid"],
    "Course": ["Course"],
    "Dates (DueDate, LastPaymentDate)": ["DueDate", "LastPaymentDate"],
}
PREV = "PreviousOverdueCount"
BAL = "Balance ratio (TotalFee + DepositPaid)"
SHOULD_BE_ZERO = ["Course", "InstallmentsPaid"]

# engineered columns excluded from the explanatory full models
EXPLAIN_DROP = {"DaysUntilDue"}   # the 30-day cliff; ablation handled in Phase 4


# --------------------------------------------------------------------------- models
def build_full_models(deployed: Pipeline, X: pd.DataFrame) -> dict[str, Pipeline]:
    """Full-feature Random Forest and Logistic Regression for *explanation only*.

    They reuse the deployed pipeline's first step (the StudentFeatureTransformer) so the
    engineered features are identical to the ones used in Phase 4.  If your first step
    does not return a DataFrame, set_output(transform="pandas") is tried.
    """
    # Phase 4's deployed pipeline wraps StudentFeatureTransformer + ColumnTransformer inside a "prep"
    # Pipeline whose ColumnTransformer drops everything outside TWO_FEATURES. Unwrap it so the
    # explanatory full-feature models receive all engineered reduced features (including Course & dates).
    raw_step = deployed.steps[0][1]
    if isinstance(raw_step, Pipeline) and "feature_engineering" in raw_step.named_steps:
        first = clone(raw_step.named_steps["feature_engineering"])
    elif isinstance(raw_step, Pipeline):
        first = clone(raw_step.steps[0][1])
    else:
        first = clone(raw_step)
    eng = first.fit_transform(X)
    if not isinstance(eng, pd.DataFrame):
        # The transformer returns a NumPy array: ask sklearn to emit a DataFrame instead.
        # This needs get_feature_names_out() on the transformer (see get_student_numeric_features()
        # in src/features/pipelines.py for the names it should return).
        try:
            first = clone(deployed.steps[0][1]).set_output(transform="pandas")
            eng = first.fit_transform(X)
        except Exception as exc:
            raise TypeError(
                "StudentFeatureTransformer returns an array and set_output(transform='pandas') is "
                "not supported. Add get_feature_names_out() to it (or return a DataFrame) so the "
                "explanation models can select columns by name.") from exc
    num = [c for c in eng.select_dtypes(include="number").columns if c not in EXPLAIN_DROP]
    cat = [c for c in eng.columns
           if c not in num and not pd.api.types.is_datetime64_any_dtype(eng[c])
           and c not in EXPLAIN_DROP]
    assert_no_forbidden_columns(num + cat, "explainability full models")

    def prep(scale: bool) -> ColumnTransformer:
        steps = [("impute", SimpleImputer(strategy="median"))]
        if scale:
            steps.append(("scale", StandardScaler()))
        parts = [("num", Pipeline(steps), num)]
        if cat:
            parts.append(("cat", OneHotEncoder(handle_unknown="ignore"), cat))
        return ColumnTransformer(parts, verbose_feature_names_out=False)

    rf = Pipeline([
        ("features", clone(first)), ("prep", prep(False)),
        ("clf", RandomForestClassifier(n_estimators=300, min_samples_leaf=5,
                                       random_state=RANDOM_STATE, n_jobs=1)),
    ])
    lr = Pipeline([
        ("features", clone(first)), ("prep", prep(True)),
        ("clf", LogisticRegression(max_iter=2000)),
    ])
    return {"random_forest": rf, "logreg_full": lr}


# --------------------------------------------------------------------------- tables
def logreg_coefficients(fitted: Pipeline, X: pd.DataFrame | None = None) -> pd.DataFrame:
    coef = np.asarray(fitted[-1].coef_).ravel()
    names = feature_names_after(fitted, len(coef), X)
    return (pd.DataFrame({"feature": names, "coef": coef,
                          "odds_ratio_per_1sd": np.exp(coef)})
            .assign(abs_coef=lambda d: d["coef"].abs())
            .sort_values("abs_coef", ascending=False).reset_index(drop=True))


def rf_impurity_importances(fitted: Pipeline, X: pd.DataFrame | None = None) -> pd.DataFrame:
    imp = np.asarray(fitted[-1].feature_importances_)
    names = feature_names_after(fitted, len(imp), X)
    return (pd.DataFrame({"feature": names, "importance": imp})
            .sort_values("importance", ascending=False).reset_index(drop=True))


def oof_grouped_permutation(estimator: Any, X: pd.DataFrame, y, groups: dict[str, list[str]]
                            | None = None, n_splits: int = 5, n_repeats: int = 4,
                            n_perm: int = 10, seed: int = RANDOM_STATE) -> pd.DataFrame:
    """Mean drop in ROC-AUC on held-out folds when a feature group is shuffled.

    The estimator is cloned and refitted inside every fold, so nothing is evaluated on
    data it has seen.  `sd` is the spread across all (fold, shuffle) pairs.
    """
    groups = groups or FEATURE_GROUPS
    rng = np.random.default_rng(seed)
    y = np.asarray(y).astype(int)
    cv = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)
    drops: dict[str, list[float]] = {g: [] for g in groups}
    for tr, te in cv.split(X, y):
        model = clone(estimator).fit(X.iloc[tr], y[tr])
        Xte, yte = X.iloc[te], y[te]
        if len(np.unique(yte)) < 2:
            continue
        base = roc_auc_score(yte, model.predict_proba(Xte)[:, 1])
        for g, cols in groups.items():
            for _ in range(n_perm):
                Xp = Xte.copy()
                idx = rng.permutation(len(Xp))
                Xp[cols] = Xte[cols].iloc[idx].to_numpy()   # same shuffle for every column
                drops[g].append(base - roc_auc_score(yte, model.predict_proba(Xp)[:, 1]))
    return (pd.DataFrame({"group": list(drops),
                          "mean_auc_drop": [float(np.mean(v)) for v in drops.values()],
                          "sd": [float(np.std(v)) for v in drops.values()]})
            .sort_values("mean_auc_drop", ascending=False).reset_index(drop=True))


# --------------------------------------------------------------------------- generator check
def generator_weights(cohort: pd.DataFrame) -> dict[str, float]:
    """Standardised effect sizes implied by the generator formula
    risk = 0.15 + 0.12*PreviousOverdueCount + 0.35*BalanceRatio  (within the cohort)."""
    bal = (cohort["TotalFee"] - cohort["DepositPaid"]) / cohort["TotalFee"]
    w_prev = 0.12 * float(cohort["PreviousOverdueCount"].std(ddof=0))
    w_bal = 0.35 * float(bal.std(ddof=0))
    return {"prev_overdue": w_prev, "balance_ratio": w_bal,
            "ratio_prev_to_balance": w_prev / w_bal if w_bal else float("nan")}


def generator_check(perm: pd.DataFrame, coef_deployed: pd.DataFrame,
                    gen_w: dict[str, float]) -> list[dict[str, Any]]:
    """Compare the importance ranking with what the generator says it should be.
    A failed claim is not a bug to hide - it is something to investigate."""
    p = perm.set_index("group")
    checks: list[dict[str, Any]] = []

    top2 = list(perm["group"].head(2))
    checks.append({
        "claim": "PreviousOverdueCount and the balance ratio are the top two groups",
        "holds": set(top2) == {PREV, BAL},
        "detail": f"top two by permutation drop: {top2}",
    })
    for g in SHOULD_BE_ZERO:
        if g in p.index:
            m, s = float(p.loc[g, "mean_auc_drop"]), float(p.loc[g, "sd"])
            checks.append({
                "claim": f"{g} is indistinguishable from zero (|mean drop| < 1 SD)",
                "holds": abs(m) < s,
                "detail": f"mean drop {m:+.4f}, SD {s:.4f}",
            })
    prev_c = coef_deployed[coef_deployed["feature"].str.contains("PreviousOverdueCount")]
    bal_c = coef_deployed[coef_deployed["feature"].str.contains("BalanceRatio")]
    if len(prev_c) and len(bal_c):
        c_prev, c_bal = float(prev_c["coef"].iloc[0]), float(bal_c["coef"].iloc[0])
        checks.append({
            "claim": "Deployed logistic coefficient is larger for prior overdues than for balance ratio",
            "holds": abs(c_prev) > abs(c_bal),
            "detail": (f"coef prev={c_prev:+.4f}, balance={c_bal:+.4f}; "
                       f"generator-implied weight ratio (prev/balance, standardised) = "
                       f"{gen_w['ratio_prev_to_balance']:.2f}; "
                       f"model ratio = {abs(c_prev) / abs(c_bal) if c_bal else float('nan'):.2f}"),
        })
    return checks


# --------------------------------------------------------------------------- per-record explainer
def _clean(name: str) -> str:
    return name.split("__", 1)[-1]


def explain_student_record(record: Any, pipeline: Any = None, horizon_days: int = 30) -> dict[str, Any]:
    """Per-student explanation, the counterpart of anomaly_explanations.explain_record().

    `record` holds the RAW fields (STUDENT_RAW_INPUT_COLUMNS, including ReferenceDate).
    * Due after `horizon_days`: no probability, only the horizon message.
    * Otherwise: probability, plus (for a linear final model) each feature's contribution in
      log-odds relative to an average student of the training cohort (a standardised value of
      0 contributes nothing). Contributions plus the intercept equal the model's log-odds.
    Reusable by the Phase 6 /predict_overdue route."""
    if pipeline is None:
        pipeline = find_estimator(joblib.load(MODELS_DIR / ARTIFACT), "predict_proba")
    X = (pd.DataFrame([record]) if isinstance(record, dict)
         else record.to_frame().T if isinstance(record, pd.Series) else record.copy())
    X = X[STUDENT_RAW_INPUT_COLUMNS].copy()
    assert_no_forbidden_columns(X.columns, "explain_student_record")
    for c in ("DueDate", "LastPaymentDate", "ReferenceDate"):
        X[c] = pd.to_datetime(X[c])
    for c in ("TotalFee", "DepositPaid", "InstallmentsPaid", "PreviousOverdueCount"):
        X[c] = pd.to_numeric(X[c])

    days = int((X["DueDate"].iloc[0] - X["ReferenceDate"].iloc[0]).days)
    base = {"days_until_due": days, "horizon_days": horizon_days, "disclaimer":
            "Decision-support estimate from a model trained on synthetic data; staff should verify."}
    if days > horizon_days:
        return {**base, "in_horizon": False, "probability": None, "contributions": None,
                "sentence": f"Due in {days} days, outside the {horizon_days}-day horizon: the model "
                            "scores only students due within that window, so no probability is given."}

    prob = float(pipeline.predict_proba(X)[0, 1])
    clf = pipeline.steps[-1][1]
    out = {**base, "in_horizon": True, "probability": prob, "contributions": None}
    if not hasattr(clf, "coef_"):
        out["sentence"] = (f"Estimated probability of default within {horizon_days} days: {prob:.0%}. "
                           "Per-feature contributions are only available for the linear model.")
        return out
    Z = X
    for _, step in pipeline.steps[:-1]:
        Z = step.transform(Z)
    z = np.asarray(Z, dtype=float).ravel()
    coef = np.asarray(clf.coef_).ravel()
    names = [_clean(n) for n in feature_names_after(pipeline, len(coef), X)]
    contrib = coef * z
    intercept = float(np.asarray(clf.intercept_).ravel()[0])
    rows = sorted(({"feature": n, "standardised_value": float(v), "coef": float(c),
                    "contribution_log_odds": float(k),
                    "direction": "raises risk" if k > 0 else "lowers risk" if k < 0 else "neutral"}
                   for n, v, c, k in zip(names, z, coef, contrib)),
                  key=lambda r: -abs(r["contribution_log_odds"]))
    top = rows[0]
    out.update(contributions=rows, intercept=intercept, log_odds=intercept + float(contrib.sum()),
               sentence=(f"Estimated probability of default within {horizon_days} days: {prob:.0%}. "
                         f"Biggest driver: {top['feature']} {top['direction']} "
                         f"({top['contribution_log_odds']:+.2f} log-odds versus an average student in the "
                         f"training cohort). {base['disclaimer']}"))
    return out


# --------------------------------------------------------------------------- chart
def plot_importance(out: dict[str, pd.DataFrame], path) -> None:
    fig, ax = plt.subplots(2, 2, figsize=(15, 10))

    c = out["coef_deployed"].iloc[::-1]
    ax[0, 0].barh(c["feature"], c["coef"], color="#2a6f97")
    ax[0, 0].set_title("A. Deployed logistic regression\n(standardised coefficients)")
    ax[0, 0].set_xlabel("Coefficient (log-odds per +1 SD)")
    ax[0, 0].axvline(0, color="k", lw=0.8)

    p = out["perm_deployed"].iloc[::-1]
    ax[0, 1].barh(p["group"], p["mean_auc_drop"], xerr=p["sd"], color="#2a6f97", capsize=3)
    ax[0, 1].set_title("B. Deployed model: permutation importance\n(held-out folds, ±1 SD)")
    ax[0, 1].set_xlabel("Drop in ROC-AUC when shuffled")
    ax[0, 1].axvline(0, color="k", lw=0.8)

    r = out["rf_impurity"].head(10).iloc[::-1]
    ax[1, 0].barh(r["feature"], r["importance"], color="#c9a227")
    ax[1, 0].set_title("C. Random Forest impurity importance\n(in-sample; favours continuous features)")
    ax[1, 0].set_xlabel("Mean decrease in impurity")

    q = out["perm_rf"].iloc[::-1]
    ax[1, 1].barh(q["group"], q["mean_auc_drop"], xerr=q["sd"], color="#c9a227", capsize=3)
    ax[1, 1].set_title("D. Random Forest: permutation importance\n(held-out folds, ±1 SD)")
    ax[1, 1].set_xlabel("Drop in ROC-AUC when shuffled")
    ax[1, 1].axvline(0, color="k", lw=0.8)

    fig.suptitle(f"What drives student default risk? (synthetic data, due-window cohort n = {out['n_cohort']})",
                 fontsize=14)
    fig.text(0.5, 0.005, "Error bars show spread across folds and shuffles; differences smaller "
             "than the bars should not be over-read.", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.02, 1, 0.96))
    fig.savefig(path, dpi=300)
    plt.close(fig)


def write_notes(out: dict[str, Any], path) -> None:
    lines = ["# Phase 5.1 - Classifier explainability notes", "", f"_{SYNTHETIC_NOTICE}_", "",
             "## Generator consistency checks", ""]
    for c in out["generator_checks"]:
        lines.append(f"- **{'PASS' if c['holds'] else 'INVESTIGATE'}** - {c['claim']}. {c['detail']}")
    lines += ["", "## Deployed logistic regression (standardised)", "",
              out["coef_deployed"].round(4).pipe(df_to_md), "",
              "## Random Forest - permutation importance (held-out folds)", "",
              out["perm_rf"].round(4).pipe(df_to_md), "",
              "## Random Forest - impurity importance (top 10, in-sample)", "",
              out["rf_impurity"].head(10).round(4).pipe(df_to_md), "",
              "## How to read this", "",
              "- Permutation importance is measured on data the model was not trained on; "
              "impurity importance is not, and favours continuous features.",
              "- With n = 234 and a CV spread of about 0.07 AUC, trust the top two groups and "
              "the 'near zero' groups; do not read the order of small bars.",
              "- The deployed model has two inputs by design, so Course and InstallmentsPaid "
              "have zero weight in it by construction. That check is only informative for "
              "the Random Forest and the full logistic regression."]
    path.write_text("\n".join(lines), encoding="utf-8")


# --------------------------------------------------------------------------- runner
def run_explainability(save: bool = True, n_repeats: int = 4, n_perm: int = 10) -> dict[str, Any]:
    ensure_phase5_dirs()
    stu = load_student_frame()
    cohort = student_cohort(stu)
    X, y = split_student_xy(cohort)

    deployed = joblib.load(MODELS_DIR / ARTIFACT)
    deployed = find_estimator(deployed, "predict_proba")
    full = build_full_models(deployed, X)

    fitted_dep = clone(deployed).fit(X, y)
    fitted_rf = clone(full["random_forest"]).fit(X, y)
    fitted_lr = clone(full["logreg_full"]).fit(X, y)

    out: dict[str, Any] = {
        "coef_deployed": logreg_coefficients(fitted_dep, X),
        "coef_logreg_full": logreg_coefficients(fitted_lr, X),
        "rf_impurity": rf_impurity_importances(fitted_rf, X),
        "perm_deployed": oof_grouped_permutation(deployed, X, y, n_repeats=n_repeats, n_perm=n_perm),
        "perm_rf": oof_grouped_permutation(full["random_forest"], X, y, n_repeats=n_repeats, n_perm=n_perm),
        "perm_logreg_full": oof_grouped_permutation(full["logreg_full"], X, y, n_repeats=n_repeats, n_perm=n_perm),
    }
    out["generator_weights"] = generator_weights(cohort)
    out["generator_checks"] = generator_check(out["perm_rf"], out["coef_deployed"],
                                              out["generator_weights"])
    out["n_cohort"] = len(y)

    if save:
        plot_importance(out, CHARTS_DIR / "overdue_feature_importance.png")
        (PHASE5_REPORT_DIR / "phase5_explainability.json").write_text(
            json.dumps(to_jsonable({"synthetic_data_notice": SYNTHETIC_NOTICE, **out}), indent=2),
            encoding="utf-8")
        write_notes(out, PHASE5_REPORT_DIR / "explainability_notes.md")
    return out


if __name__ == "__main__":
    res = run_explainability()
    for k in ("coef_deployed", "perm_deployed", "perm_rf", "perm_logreg_full", "rf_impurity"):
        print(f"\n== {k} ==\n{res[k].round(4).to_string(index=False)}")
    print("\n== generator checks ==")
    for c in res["generator_checks"]:
        print(("PASS        " if c["holds"] else "INVESTIGATE ") + c["claim"] + " | " + c["detail"])
