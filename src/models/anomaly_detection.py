"""Task 2 - Inventory anomaly detection (unsupervised) on item-day rows.

Why per-item features?  UsedQuantity mixes sheets, grams, sets and pouches on one scale, and the raw
DiscrepancyRatio explodes when the denominator is tiny (e.g. 66 / 2 = 33.0) or is undefined (4 NaN rows).
So the detector sees:
  * UnaccountedRobustZ       - UnaccountedUsage standardised PER ITEM with a robust median/MAD scale
  * UnaccountedCostSignedLog - UnaccountedUsage x UnitCost in NGN (signed log), comparable across items
The per-item medians/MADs are saved inside the model artifact so the Phase 6 API can score ONE new record.

`SyntheticAnomaly` is NEVER a model input. It is only used afterwards to score the detectors.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler

from .model_utils import (
    CHARTS_DIR,
    MODELS_DIR,
    RANDOM_STATE,
    REPORT_DIR,
    assert_no_forbidden_columns,
    ensure_dirs,
    load_merged_operations,
    save_artifact,
)

ARTIFACT_NAME = "inventory_isolation_forest.joblib"
CONTAMINATION = 0.02  # = 12 / 600. We only know this because we built the data (say so in the defence).

CORE_FEATURES = ["UnaccountedRobustZ", "UnaccountedCostSignedLog"]
EXTENDED_FEATURES = CORE_FEATURES + [
    "UnaccountedVsTypicalUsage",
    "CashRevenueShare",
    "StockTurnoverRatio",
    "TotalTransactions",
]
REQUIRED_INPUT_COLUMNS = ["ItemID", "UsedQuantity", "RecordedServiceQuantity", "UnitCost"]


# --------------------------------------------------------------------------------------
# Feature engineering (stateless apart from the saved per-item statistics)
# --------------------------------------------------------------------------------------
def fit_item_stats(df: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Per-item robust centre/scale of UnaccountedUsage and typical daily usage (no labels used)."""
    stats: dict[str, dict[str, float]] = {}
    for item, g in df.groupby("ItemID"):
        med = float(g["UnaccountedUsage"].median())
        mad = float((g["UnaccountedUsage"] - med).abs().median())
        stats[str(item)] = {
            "median_unaccounted": med,
            "robust_scale": max(1.4826 * mad, 1.0),  # never below 1 unit -> no tiny-denominator blow-ups
            "median_used": max(float(g["UsedQuantity"].median()), 1.0),
        }
    return stats


def add_unaccounted(df: pd.DataFrame) -> pd.DataFrame:
    """Make sure UnaccountedUsage exists (Used - Recorded); lets the API send raw fields only."""
    out = df.copy()
    if "UnaccountedUsage" not in out.columns:
        out["UnaccountedUsage"] = out["UsedQuantity"] - out["RecordedServiceQuantity"]
    return out


def build_features(df: pd.DataFrame, item_stats: dict[str, dict[str, float]], feature_names: list[str]) -> pd.DataFrame:
    """Engineer the detector inputs. Raises on an item the detector has never seen."""
    d = add_unaccounted(df)
    unknown = sorted(set(d["ItemID"].astype(str)) - set(item_stats))
    if unknown:
        raise ValueError(f"Unknown ItemID(s) {unknown}; the detector was fitted on {sorted(item_stats)}")
    med = d["ItemID"].astype(str).map(lambda i: item_stats[i]["median_unaccounted"])
    scale = d["ItemID"].astype(str).map(lambda i: item_stats[i]["robust_scale"])
    typical = d["ItemID"].astype(str).map(lambda i: item_stats[i]["median_used"])
    cost = d["UnaccountedUsage"] * d["UnitCost"]

    feats = pd.DataFrame(index=d.index)
    feats["UnaccountedRobustZ"] = (d["UnaccountedUsage"] - med) / scale
    feats["UnaccountedCostSignedLog"] = np.sign(cost) * np.log1p(np.abs(cost))
    feats["UnaccountedVsTypicalUsage"] = d["UnaccountedUsage"] / typical
    for col in ("CashRevenueShare", "StockTurnoverRatio", "TotalTransactions"):
        feats[col] = d[col] if col in d.columns else 0.0
    out = feats[feature_names]
    assert_no_forbidden_columns(out.columns, "anomaly features")
    return out


# --------------------------------------------------------------------------------------
# Detectors + scoring
# --------------------------------------------------------------------------------------
def fit_isolation_forest(X: pd.DataFrame, contamination: float, seed: int) -> IsolationForest:
    return IsolationForest(n_estimators=300, contamination=contamination, random_state=seed).fit(X)


def if_scores(model: IsolationForest, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """(anomaly score where HIGHER = more anomalous, 0/1 flag)."""
    score = -model.score_samples(X)
    flagged = (model.predict(X) == -1).astype(int)
    return score, flagged


def lof_scores(X: pd.DataFrame, contamination: float) -> tuple[np.ndarray, np.ndarray]:
    Xs = StandardScaler().fit_transform(X)
    lof = LocalOutlierFactor(n_neighbors=20, contamination=contamination)
    flagged = (lof.fit_predict(Xs) == -1).astype(int)
    return -lof.negative_outlier_factor_, flagged


def evaluate_detector(y_true: np.ndarray, score: np.ndarray, flagged: np.ndarray) -> dict[str, float]:
    """Score a detector against the evaluation-only SyntheticAnomaly labels."""
    y = np.asarray(y_true).astype(int)
    f = np.asarray(flagged).astype(int)
    tp = int(((f == 1) & (y == 1)).sum())
    fp = int(((f == 1) & (y == 0)).sum())
    fn = int(((f == 0) & (y == 1)).sum())
    tn = int(((f == 0) & (y == 0)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    k = int(y.sum())
    top_k = np.argsort(-np.asarray(score), kind="mergesort")[:k]
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "n_flagged": int(f.sum()),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "pr_auc": float(average_precision_score(y, score)),
        "roc_auc": float(roc_auc_score(y, score)),
        "precision_at_k": float(y[top_k].mean()),
    }


def rule_unaccounted_gt(df: pd.DataFrame, threshold: float = 3.0) -> tuple[np.ndarray, np.ndarray]:
    """Rule baseline: flag when UnaccountedUsage (native units) is above `threshold`."""
    score = df["UnaccountedUsage"].to_numpy(dtype=float)
    return score, (score > threshold).astype(int)


def rule_discrepancy_pct_gt(df: pd.DataFrame, threshold_pct: float = 35.0) -> tuple[np.ndarray, np.ndarray]:
    """Brief-style rule: flag when usage exceeds recorded sales by > threshold %.
    Rows with no recorded sales but some usage (undefined %) are flagged too, as a real rule would."""
    pct = df["DiscrepancyPct"].to_numpy(dtype=float)
    undefined = df["ZeroRecordedUsageFlag"].to_numpy(dtype=int) == 1
    flagged = ((np.nan_to_num(pct, nan=-np.inf) > threshold_pct) | undefined).astype(int)
    score = np.where(np.isnan(pct), np.where(undefined, np.inf, 0.0), pct)
    score = np.where(np.isinf(score), np.nanmax(pct[~np.isnan(pct)]) + 1.0, score)
    return score, flagged


def score_item_days(artifact: dict[str, Any], df: pd.DataFrame) -> pd.DataFrame:
    """Score new item-day records with a saved artifact (this is what the Phase 6 API will call)."""
    d = add_unaccounted(df)
    X = build_features(d, artifact["item_stats"], artifact["feature_names"])
    score = -artifact["model"].score_samples(X)
    out = d[["ItemID", "UsedQuantity", "RecordedServiceQuantity", "UnaccountedUsage", "UnitCost"]].copy()
    out["EstimatedDiscrepancyCostNGN"] = np.maximum(out["UnaccountedUsage"], 0) * out["UnitCost"]
    out["AnomalyScore"] = score
    out["IsAnomaly"] = (score > artifact["flag_threshold"]).astype(int)
    return out


# --------------------------------------------------------------------------------------
# Experiment runner
# --------------------------------------------------------------------------------------
def _mean_std(rows: list[dict[str, float]]) -> dict[str, float]:
    keys = rows[0].keys()
    out: dict[str, float] = {}
    for k in keys:
        vals = np.array([r[k] for r in rows], dtype=float)
        out[k] = float(vals.mean())
        out[f"{k}_std"] = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
    return out


def run_anomaly_detection(
    n_seeds: int = 10,
    models_dir: Path | None = None,
    charts_dir: Path | None = None,
    report_dir: Path | None = None,
    processed_dir: Path | None = None,
    save: bool = True,
) -> dict[str, Any]:
    models_dir = Path(models_dir or MODELS_DIR)
    charts_dir = Path(charts_dir or CHARTS_DIR)
    report_dir = Path(report_dir or REPORT_DIR)
    ensure_dirs(models_dir, charts_dir, report_dir)

    df = load_merged_operations(processed_dir)
    y = df["SyntheticAnomaly"].to_numpy(dtype=int)  # EVALUATION ONLY
    stats = fit_item_stats(df)
    X_core = build_features(df, stats, CORE_FEATURES)
    X_ext = build_features(df, stats, EXTENDED_FEATURES)

    rows: list[dict[str, Any]] = []

    def add(method: str, features: str, contamination: float | None, metrics: dict[str, float], note: str = "") -> None:
        rows.append({"method": method, "features": features, "contamination": contamination, "note": note, **metrics})

    # ---- rule baselines (deterministic) ----------------------------------------------------
    s1, f1 = rule_unaccounted_gt(df, 3.0)
    rule1 = evaluate_detector(y, s1, f1)
    add("Rule: UnaccountedUsage > 3", "UnaccountedUsage", None, rule1, "native units")
    s2, f2 = rule_discrepancy_pct_gt(df, 35.0)
    rule2 = evaluate_detector(y, s2, f2)
    add("Rule: DiscrepancyPct > 35%", "DiscrepancyPct", None, rule2, "brief-style ratio rule")

    # ---- Isolation Forest (stochastic -> several seeds) ----------------------------------------
    def multi_seed(X: pd.DataFrame, contamination: float) -> dict[str, float]:
        runs = []
        for seed in range(n_seeds):
            m = fit_isolation_forest(X, contamination, seed)
            sc, fl = if_scores(m, X)
            runs.append(evaluate_detector(y, sc, fl))
        return _mean_std(runs)

    if_core = multi_seed(X_core, CONTAMINATION)
    add("Isolation Forest", "core (2 per-item features)", CONTAMINATION, if_core, f"mean of {n_seeds} seeds")
    add("Isolation Forest", "extended (6 features)", CONTAMINATION, multi_seed(X_ext, CONTAMINATION), f"mean of {n_seeds} seeds")
    add("Isolation Forest", "core (2 per-item features)", 0.01, multi_seed(X_core, 0.01), "sensitivity: contamination 0.01")
    add("Isolation Forest", "core (2 per-item features)", 0.05, multi_seed(X_core, 0.05), "sensitivity: contamination 0.05")
    lsc, lfl = lof_scores(X_core, CONTAMINATION)
    add("Local Outlier Factor", "core (2 per-item features)", CONTAMINATION, evaluate_detector(y, lsc, lfl), "k=20, standardised")

    results = pd.DataFrame(rows)

    # ---- final model: Isolation Forest on CORE features (chosen a priori, not by peeking at labels) ----
    final_model = fit_isolation_forest(X_core, CONTAMINATION, RANDOM_STATE)
    final_score, final_flag = if_scores(final_model, X_core)
    final_metrics = evaluate_detector(y, final_score, final_flag)

    flagged = df.loc[final_flag == 1, ["Date", "ItemID", "ItemName", "Unit", "RecordedServiceQuantity", "UsedQuantity", "UnaccountedUsage", "EstimatedLeakageCostNGN"]].copy()
    flagged["AnomalyScore"] = final_score[final_flag == 1]
    flagged["SyntheticAnomaly_evaluation_only"] = y[final_flag == 1]
    flagged = flagged.sort_values("AnomalyScore", ascending=False).reset_index(drop=True)
    flagged.insert(0, "Rank", np.arange(1, len(flagged) + 1))
    missed = df.loc[(y == 1) & (final_flag == 0), ["Date", "ItemID", "UnaccountedUsage", "EstimatedLeakageCostNGN"]]

    artifact = {
        "kind": "inventory_isolation_forest",
        "model": final_model,
        "item_stats": stats,
        "feature_names": CORE_FEATURES,
        "contamination": CONTAMINATION,
        "flag_threshold": float(-final_model.offset_),
        "score_definition": "AnomalyScore = -IsolationForest.score_samples(X); higher = more anomalous",
        "required_input_columns": REQUIRED_INPUT_COLUMNS,
    }
    meta = {
        "task": "inventory_anomaly_detection",
        "granularity": "item-day (600 rows = 120 days x 5 items)",
        "feature_names": CORE_FEATURES,
        "contamination": CONTAMINATION,
        "contamination_note": "0.02 = 12/600, known only because the anomalies were injected by our own generator.",
        "evaluation_labels": "SyntheticAnomaly used ONLY to score the detector, never as an input.",
        "item_stats": stats,
        "flag_threshold": artifact["flag_threshold"],
        "final_model_metrics_vs_synthetic_labels": final_metrics,
        "rule_baseline_metrics": rule1,
        "flag_meaning": "A flag means 'check this item-day', not proof of theft or fraud.",
    }
    if save:
        save_artifact(artifact, ARTIFACT_NAME, meta, models_dir)

    results.to_csv(report_dir / "anomaly_detection_results.csv", index=False)
    flagged.to_csv(report_dir / "anomaly_flagged_item_days.csv", index=False)
    chart = plot_anomaly_chart(df, final_score, final_model, results, charts_dir)

    return {
        "task": "inventory_anomaly_detection",
        "n_item_days": int(len(df)),
        "n_synthetic_anomalies": int(y.sum()),
        "results": results,
        "rule_confusion": {k: rule1[k] for k in ("tp", "fp", "fn", "tn")},
        "rule_pct_confusion": {k: rule2[k] for k in ("tp", "fp", "fn", "tn")},
        "final_model_metrics": final_metrics,
        "flag_threshold": artifact["flag_threshold"],
        "flagged_item_days": flagged,
        "missed_anomalies": missed,
        "normal_unaccounted_range": [int(df.loc[y == 0, "UnaccountedUsage"].min()), int(df.loc[y == 0, "UnaccountedUsage"].max())],
        "anomaly_unaccounted_range": [int(df.loc[y == 1, "UnaccountedUsage"].min()), int(df.loc[y == 1, "UnaccountedUsage"].max())],
        "charts": [chart],
        "artifact": str(models_dir / ARTIFACT_NAME) if save else None,
    }


def plot_anomaly_chart(df, score, model, results, charts_dir: Path) -> str:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    y = df["SyntheticAnomaly"].to_numpy(dtype=int)
    thr = -model.offset_
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    bins = np.linspace(score.min(), score.max(), 45)
    axes[0].hist(score[y == 0], bins=bins, color="#3b82f6", alpha=0.85, label=f"Normal item-days (n={(y == 0).sum()})")
    axes[0].hist(score[y == 1], bins=bins, color="#dc2626", alpha=0.9, label=f"Injected anomalies (n={(y == 1).sum()}, evaluation label)")
    axes[0].axvline(thr, color="#0f172a", ls="--", lw=1.4, label=f"Flag threshold ({thr:.3f})")
    axes[0].set_yscale("log")
    axes[0].set_xlabel("Isolation Forest anomaly score (higher = more unusual)")
    axes[0].set_ylabel("Item-days (log scale)")
    axes[0].set_title("Anomaly score distribution (synthetic data)", fontsize=11, fontweight="bold")
    axes[0].legend(fontsize=8, loc="upper right")

    pick = [
        ("Rule: UnaccountedUsage > 3", "Rule >3 units"),
        ("Rule: DiscrepancyPct > 35%", "Rule >35%"),
        ("Local Outlier Factor", "LOF"),
    ]
    labels, prec, rec, f1s = [], [], [], []
    for method, short in pick:
        r = results[results.method == method].iloc[0]
        labels.append(short); prec.append(r.precision); rec.append(r.recall); f1s.append(r.f1)
    for feats, short, cont in [("extended (6 features)", "IF extended", 0.02), ("core (2 per-item features)", "IF core", 0.02)]:
        r = results[(results.method == "Isolation Forest") & (results.features == feats) & (results.contamination == cont)].iloc[0]
        labels.append(short); prec.append(r.precision); rec.append(r.recall); f1s.append(r.f1)
    x = np.arange(len(labels)); w = 0.26
    axes[1].bar(x - w, prec, w, label="Precision", color="#1d4ed8")
    axes[1].bar(x, rec, w, label="Recall", color="#16a34a")
    axes[1].bar(x + w, f1s, w, label="F1", color="#f59e0b")
    axes[1].set_xticks(x); axes[1].set_xticklabels(labels, fontsize=9)
    axes[1].set_ylim(0, 1.08); axes[1].set_ylabel("Score vs injected anomalies")
    axes[1].set_title("Detectors compared (12 injected anomalies in 600 item-days)", fontsize=11, fontweight="bold")
    axes[1].legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3, frameon=False)
    fig.tight_layout()
    path = charts_dir / "anomaly_isolation_forest_scores.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return str(path)
