"""Phase 5.2 - Plain-language explanations of flagged inventory item-days.

For every item-day the saved Isolation Forest flags we produce one row with the date,
item, quantity recorded by POS receipts, quantity the stock log says was used, the
unaccounted units, the estimated naira cost, and the anomaly score, plus a short
rule-based sentence.  A flag is a prompt for a human check, not proof of theft.

`SyntheticAnomaly` is used ONLY at the end, to report how well the flags match the
generator's planted events.  It never reaches the model.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .anomaly_detection import (
    CORE_FEATURES,
    add_unaccounted,
    build_features,
    fit_item_stats,
)
from .model_utils import CHARTS_DIR, MODELS_DIR, load_merged_operations
from .phase5_common import (
    NOT_PROOF_NOTICE,
    PHASE5_REPORT_DIR,
    SYNTHETIC_NOTICE,
    df_to_md,
    ensure_phase5_dirs,
    find_estimator,
    find_key,
    to_jsonable,
)

ARTIFACT = "inventory_isolation_forest.joblib"
RULE_THRESHOLD = 3          # Phase 4 baseline: UnaccountedUsage > 3
CHART_NAME = "inventory_anomaly_explained.png"   # deliberately NOT the Phase 3 file name


def unit_from_name(item_name: str) -> str:
    """'A4 Paper (Sheets)' -> 'sheets'.  Falls back to 'units'."""
    m = re.search(r"\(([^)]+)\)", str(item_name))
    return m.group(1).strip().lower() if m else "units"


def short_item_name(item_name: str) -> str:
    return re.sub(r"\s*\([^)]*\)", "", str(item_name)).strip()


def explain_record(date: Any, item_name: str, recorded: float, used: float, unit_cost: float,
                   anomaly_score: float | None = None, typical_gap: float | None = None,
                   robust_scale: float | None = None) -> str:
    """Rule-based one-paragraph explanation. Reused by the API in Phase 6."""
    unit = unit_from_name(item_name)
    name = short_item_name(item_name)
    gap = used - recorded
    when = pd.Timestamp(date).strftime("%d %b %Y")
    if gap > 0:
        loss = gap * unit_cost
        s = (f"On {when}, POS receipts account for {recorded:,.0f} {unit} of {name}, but the "
             f"stock log shows {used:,.0f} {unit} used. That leaves {gap:,.0f} {unit} "
             f"unaccounted for (about NGN {loss:,.0f} at NGN {unit_cost:,.2f} per unit).")
        if recorded > 0:
            s += f" Usage was {used / recorded:.2f}x the recorded sales."
        if typical_gap is not None and robust_scale:
            s += (f" This item's usual gap is {typical_gap:,.1f} {unit}; today's gap is "
                  f"{(gap - typical_gap) / robust_scale:.1f} robust standard deviations above it.")
        s += (" Possible causes include unrecorded sales, spoilage or test prints, a "
              "miscounted stock log or a mis-keyed receipt.")
    elif gap < 0:
        s = (f"On {when}, POS receipts imply {recorded:,.0f} {unit} of {name}, but the stock log "
             f"shows only {used:,.0f} {unit} used ({-gap:,.0f} {unit} fewer than sales imply). "
             "Possible causes include a mis-keyed receipt, a miscounted stock log or a "
             "different consumption rate than assumed.")
    else:
        s = f"On {when}, receipts and the stock log agree for {name}, but the pattern was unusual."
    if anomaly_score is not None:
        s += f" Anomaly score {anomaly_score:.3f} (higher = more unusual)."
    return s + " This is a prompt for a human check, not proof of theft."


# --------------------------------------------------------------------------- scoring
def score_item_days(merged: pd.DataFrame, artifact: Any) -> pd.DataFrame:
    """Score every item-day with the saved detector (no labels used)."""
    model = find_estimator(artifact, "decision_function")
    if model is None:
        raise ValueError("No estimator with decision_function found in the anomaly artifact.")
    item_stats = find_key(artifact, "item_stats") or fit_item_stats(merged)
    names = find_key(artifact, ("feature_names", "features", "feature_columns")) or CORE_FEATURES
    names = list(names)

    feats = build_features(merged, item_stats, names)
    has_df = isinstance(feats, pd.DataFrame) and set(names) <= set(feats.columns)
    scaler = find_key(artifact, ("scaler",))
    if scaler is not None and hasattr(scaler, "transform") and not hasattr(model, "steps"):
        X_arr = feats[names].to_numpy() if has_df else np.asarray(feats)
        X = scaler.transform(X_arr)
    elif has_df and hasattr(model, "feature_names_in_"):
        X = feats[names]
    else:
        X = feats[names].to_numpy() if has_df else np.asarray(feats)

    out = merged.copy()
    out["AnomalyScore"] = -model.decision_function(X)       # higher = more abnormal
    out["IsolationForestFlag"] = model.predict(X) == -1
    out["ItemStats"] = [item_stats.get(str(i), {}) for i in out["ItemID"]]
    return out


def build_explanation_table(merged: pd.DataFrame | None = None, artifact: Any = None,
                            artifact_path: Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (flagged_table, all_scored_item_days)."""
    merged = add_unaccounted(load_merged_operations() if merged is None else merged)
    artifact = artifact if artifact is not None else joblib.load(artifact_path or MODELS_DIR / ARTIFACT)
    scored = score_item_days(merged, artifact)

    scored["Unit"] = scored["ItemName"].map(unit_from_name)
    scored["EstimatedLossNGN"] = np.maximum(scored["UnaccountedUsage"], 0) * scored["UnitCost"]
    scored["RuleFlag"] = scored["UnaccountedUsage"] > RULE_THRESHOLD
    scored["AnomalyRank"] = scored["AnomalyScore"].rank(ascending=False, method="first").astype(int)

    flagged = scored[scored["IsolationForestFlag"]].sort_values("AnomalyScore", ascending=False).copy()
    flagged["Explanation"] = [
        explain_record(r.Date, r.ItemName, r.RecordedServiceQuantity, r.UsedQuantity, r.UnitCost,
                       r.AnomalyScore, r.ItemStats.get("median_unaccounted"),
                       r.ItemStats.get("robust_scale"))
        for r in flagged.itertuples()
    ]
    cols = ["Date", "ItemID", "ItemName", "Unit", "RecordedServiceQuantity", "UsedQuantity",
            "UnaccountedUsage", "UnitCost", "EstimatedLossNGN", "AnomalyScore", "AnomalyRank",
            "RuleFlag", "Explanation"]
    return flagged[cols].reset_index(drop=True), scored


def evaluate_against_labels(scored: pd.DataFrame) -> dict[str, Any] | None:
    """Evaluation only: compare flags with the generator's planted anomalies."""
    if "SyntheticAnomaly" not in scored.columns:
        return None
    y = scored["SyntheticAnomaly"].astype(int).to_numpy()
    flag = scored["IsolationForestFlag"].to_numpy()
    k = int(flag.sum())
    top = scored.sort_values("AnomalyScore", ascending=False).head(max(k, 1))
    tp = int((flag & (y == 1)).sum())
    return {
        "n_item_days": len(scored), "n_planted_anomalies": int(y.sum()), "n_flagged": k,
        "true_positives": tp, "false_positives": int(k - tp),
        "false_negatives": int(((~flag) & (y == 1)).sum()),
        "precision": tp / k if k else float("nan"),
        "recall": tp / y.sum() if y.sum() else float("nan"),
        "precision_at_k": float(top["SyntheticAnomaly"].astype(int).mean()),
        "note": "SyntheticAnomaly used for evaluation only; it is not a model input.",
    }


# --------------------------------------------------------------------------- chart / report
def plot_flagged(flagged: pd.DataFrame, path) -> None:
    d = flagged.sort_values("EstimatedLossNGN")
    labels = [f"{pd.Timestamp(r.Date):%d %b} - {short_item_name(r.ItemName)}" for r in d.itertuples()]
    fig, ax = plt.subplots(figsize=(10, max(4, 0.45 * len(d) + 1.5)))
    bars = ax.barh(labels, d["EstimatedLossNGN"], color="#b5483a")
    for b, s in zip(bars, d["AnomalyScore"]):
        ax.text(b.get_width(), b.get_y() + b.get_height() / 2, f"  score {s:.2f}",
                va="center", fontsize=8)
    ax.set_xlabel("Estimated cost of unaccounted units (NGN)")
    ax.set_ylabel("Flagged item-day")
    ax.set_title("Flagged inventory item-days: estimated cost of unaccounted usage\n"
                 "(synthetic data; a flag is a prompt for a human check, not proof of theft)")
    ax.set_xlim(0, d["EstimatedLossNGN"].max() * 1.18 if len(d) else 1)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


def run_anomaly_explanations(save: bool = True) -> dict[str, Any]:
    ensure_phase5_dirs()
    flagged, scored = build_explanation_table()
    total_cost = float(scored["EstimatedLossNGN"].sum())
    flagged_cost = float(flagged["EstimatedLossNGN"].sum())
    summary = {
        "synthetic_data_notice": SYNTHETIC_NOTICE, "disclaimer": NOT_PROOF_NOTICE,
        "n_item_days": len(scored), "n_flagged": len(flagged),
        "estimated_loss_all_item_days_ngn": total_cost,
        "estimated_loss_flagged_ngn": flagged_cost,
        "flagged_share_of_loss": flagged_cost / total_cost if total_cost else float("nan"),
        "routine_loss_ngn": total_cost - flagged_cost,
        "rule_flag_count": int(scored["RuleFlag"].sum()),
        "flagged_also_rule_flagged": int(flagged["RuleFlag"].sum()),
        "evaluation_vs_planted_labels": evaluate_against_labels(scored),
    }
    if save:
        flagged.to_csv(PHASE5_REPORT_DIR / "anomaly_explanations.csv", index=False)
        md = ["# Phase 5.2 - Flagged inventory item-days", "", f"_{SYNTHETIC_NOTICE}_", "",
              f"**{NOT_PROOF_NOTICE}**", "",
              f"{summary['n_flagged']} of {summary['n_item_days']} item-days flagged; "
              f"estimated cost of unaccounted units on flagged days NGN {flagged_cost:,.0f} "
              f"({summary['flagged_share_of_loss']:.0%} of NGN {total_cost:,.0f} across all item-days).", "",
              df_to_md(flagged.drop(columns=["Explanation", "ItemID", "Unit"])
                       .assign(Date=lambda d: pd.to_datetime(d["Date"]).dt.strftime("%Y-%m-%d")).round(2)), "",
              "## Plain-language explanations", ""]
        md += [f"{i}. {t}" for i, t in enumerate(flagged["Explanation"], 1)]
        (PHASE5_REPORT_DIR / "anomaly_explanations.md").write_text("\n".join(md), encoding="utf-8")
        (PHASE5_REPORT_DIR / "anomaly_summary.json").write_text(
            json.dumps(to_jsonable(summary), indent=2), encoding="utf-8")
        if len(flagged):
            plot_flagged(flagged, CHARTS_DIR / CHART_NAME)
    return {"flagged": flagged, "scored": scored, "summary": summary}


if __name__ == "__main__":
    r = run_anomaly_explanations()
    print(json.dumps(to_jsonable(r["summary"]), indent=2))
    for t in r["flagged"]["Explanation"].head(3):
        print("\n-", t)
