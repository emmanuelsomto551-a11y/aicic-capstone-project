"""Evaluation helpers shared by the Phase 4 classification experiments.

Key ideas
---------
* Repeated stratified k-fold CV with the WHOLE pipeline refit inside every fold, so imputers,
  scalers and encoders only ever learn from that fold's training rows (no leakage).
* Out-of-fold (OOF) probabilities are collected for every repeat, so a confusion matrix and
  risk-band table can be built from predictions the model never trained on.
* An "oracle" ROC-AUC (the generator's own risk formula) tells us the best score any model
  could reach on the synthetic labels; far above it means leakage, not skill.
* A shuffled-label check proves the pipeline cannot "find" signal in noise.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import RepeatedStratifiedKFold

from .model_utils import RANDOM_STATE

METRIC_NAMES = ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "precision_at_top20", "lift_at_top20"]


# --------------------------------------------------------------------------------------
# Oracle ceiling (reproduces the Phase 3 numbers: 0.8090 on all 350, 0.6332 on the cohort)
# --------------------------------------------------------------------------------------
def generator_risk(stu: pd.DataFrame, within_horizon_only: bool) -> np.ndarray:
    """The generator's true default probability: 0.15 + 0.12*PrevOverdue + 0.35*BalanceRatio (cap 0.95)."""
    base = np.minimum(0.15 + stu["PreviousOverdueCount"] * 0.12 + stu["BalanceRatio"] * 0.35, 0.95)
    mask = stu["Balance"] > 0
    if within_horizon_only:
        mask = mask & (stu["DaysUntilDue"] <= 30)
    return np.where(mask, base, 0.0)


def oracle_auc(stu_all: pd.DataFrame, stu_cohort: pd.DataFrame) -> dict[str, float]:
    """ROC-AUC of the generator's own risk formula = the practical ceiling for any model."""
    return {
        "oracle_auc_all_350": float(
            roc_auc_score(stu_all["WillDefaultWithin30Days"], generator_risk(stu_all, True))
        ),
        "oracle_auc_due_30d": float(
            roc_auc_score(stu_cohort["WillDefaultWithin30Days"], generator_risk(stu_cohort, False))
        ),
    }


# --------------------------------------------------------------------------------------
# Cross-validation
# --------------------------------------------------------------------------------------
def _precision_at_top(y_true: np.ndarray, score: np.ndarray, frac: float) -> tuple[float, float]:
    k = max(1, int(math.ceil(frac * len(y_true))))
    order = np.argsort(-score, kind="mergesort")[:k]
    prec = float(np.mean(y_true[order]))
    base = float(np.mean(y_true))
    return prec, (prec / base if base > 0 else float("nan"))


def cross_validate_classifier(
    estimator: Any,
    X: pd.DataFrame,
    y: pd.Series | np.ndarray,
    n_splits: int = 5,
    n_repeats: int = 10,
    random_state: int = RANDOM_STATE,
    threshold: float = 0.5,
    top_frac: float = 0.20,
) -> dict[str, Any]:
    """Repeated stratified k-fold CV; the full pipeline is cloned and refit in every fold."""
    y_arr = np.asarray(y).astype(int)
    cv = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=random_state)
    n = len(y_arr)
    oof = np.full((n_repeats, n), np.nan)
    rows: list[dict[str, float]] = []

    for split_idx, (train_idx, test_idx) in enumerate(cv.split(X, y_arr)):
        repeat = split_idx // n_splits
        model = clone(estimator)
        model.fit(X.iloc[train_idx], y_arr[train_idx])
        proba = model.predict_proba(X.iloc[test_idx])[:, 1]
        oof[repeat, test_idx] = proba

        y_te = y_arr[test_idx]
        pred = (proba >= threshold).astype(int)
        p_top, lift = _precision_at_top(y_te, proba, top_frac)
        rows.append(
            {
                "repeat": repeat,
                "fold": split_idx % n_splits,
                "accuracy": accuracy_score(y_te, pred),
                "precision": precision_score(y_te, pred, zero_division=0),
                "recall": recall_score(y_te, pred, zero_division=0),
                "f1": f1_score(y_te, pred, zero_division=0),
                "roc_auc": roc_auc_score(y_te, proba),
                "pr_auc": average_precision_score(y_te, proba),
                "precision_at_top20": p_top,
                "lift_at_top20": lift,
            }
        )

    fold_df = pd.DataFrame(rows)
    summary = {m: {"mean": float(fold_df[m].mean()), "std": float(fold_df[m].std(ddof=1))} for m in METRIC_NAMES}
    cms = np.array([confusion_matrix(y_arr, (oof[r] >= threshold).astype(int), labels=[0, 1]) for r in range(n_repeats)])
    return {
        "fold_metrics": fold_df,
        "summary": summary,
        "oof_proba_mean": np.nanmean(oof, axis=0),
        "oof_by_repeat": oof,
        "confusion_matrix_mean": cms.mean(axis=0),
        "n_splits": n_splits,
        "n_repeats": n_repeats,
        "threshold": threshold,
        "base_rate": float(np.mean(y_arr)),
        "n": int(n),
    }


def shuffled_label_check(
    estimator: Any,
    X: pd.DataFrame,
    y: pd.Series | np.ndarray,
    n_shuffles: int = 3,
    n_splits: int = 5,
    n_repeats: int = 2,
    random_state: int = RANDOM_STATE,
) -> dict[str, Any]:
    """Re-run CV on randomly permuted labels. Honest pipelines score ROC-AUC ~ 0.5 here."""
    rng = np.random.default_rng(random_state)
    y_arr = np.asarray(y).astype(int)
    aucs = []
    for _ in range(n_shuffles):
        y_perm = rng.permutation(y_arr)
        res = cross_validate_classifier(
            estimator, X, y_perm, n_splits=n_splits, n_repeats=n_repeats, random_state=int(rng.integers(0, 10_000))
        )
        aucs.append(res["summary"]["roc_auc"]["mean"])
    return {"shuffled_auc_runs": [float(a) for a in aucs], "shuffled_auc_mean": float(np.mean(aucs))}


def risk_bands_from_oof(y: np.ndarray, score: np.ndarray, quantiles: tuple[float, float] = (1 / 3, 2 / 3)) -> dict[str, Any]:
    """Tercile risk bands built from OUT-OF-FOLD scores, with the observed default rate in each band."""
    y = np.asarray(y).astype(int)
    lo, hi = np.quantile(score, quantiles)
    band = np.where(score < lo, "Low", np.where(score < hi, "Medium", "High"))
    table = []
    for name in ("Low", "Medium", "High"):
        m = band == name
        table.append({"band": name, "n": int(m.sum()), "defaults": int(y[m].sum()), "default_rate": float(y[m].mean()) if m.any() else float("nan")})
    return {"low_upper": float(lo), "medium_upper": float(hi), "bands": table}


def threshold_for_recall(y: np.ndarray, score: np.ndarray, target_recall: float = 0.70) -> dict[str, float]:
    """Highest score threshold that still reaches `target_recall` on the default class (OOF, so optimistic)."""
    precision, recall, thresholds = precision_recall_curve(np.asarray(y).astype(int), score)
    ok = np.where(recall[:-1] >= target_recall)[0]
    if len(ok) == 0:
        return {"target_recall": target_recall, "threshold": float("nan"), "precision": float("nan"), "recall": float("nan")}
    i = ok[-1]  # recall is non-increasing in threshold, so the last index meeting the target has the highest threshold
    return {"target_recall": target_recall, "threshold": float(thresholds[i]), "precision": float(precision[i]), "recall": float(recall[i])}
