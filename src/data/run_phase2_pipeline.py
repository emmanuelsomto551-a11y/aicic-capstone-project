"""Run Phase 2: Clean raw datasets, merge operations, engineer features, and save processed CSVs."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.clean_datasets import (
    clean_inventory_logs,
    clean_student_finance,
    clean_transactions,
)
from src.data.merge_operations import merge_transactions_and_inventory
from src.features.engineer_features import (
    engineer_student_finance_features,
    engineer_transaction_features,
)


RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
REPORT_DIR = PROJECT_ROOT / "reports" / "phase2"


def run_phase2() -> dict:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    raw_tx = pd.read_csv(RAW_DIR / "transactions.csv")
    raw_inv = pd.read_csv(RAW_DIR / "inventory_logs.csv")
    raw_stu = pd.read_csv(RAW_DIR / "student_finance.csv")

    cleaned_tx, tx_report = clean_transactions(raw_tx)
    cleaned_inv, inv_report = clean_inventory_logs(raw_inv)
    cleaned_stu, stu_report = clean_student_finance(raw_stu)

    featured_tx = engineer_transaction_features(cleaned_tx)
    merged_ops = merge_transactions_and_inventory(featured_tx, cleaned_inv)
    featured_stu = engineer_student_finance_features(cleaned_stu)

    tx_out = PROCESSED_DIR / "cleaned_transactions.csv"
    inv_out = PROCESSED_DIR / "cleaned_inventory_logs.csv"
    merged_out = PROCESSED_DIR / "merged_daily_operations.csv"
    stu_out = PROCESSED_DIR / "cleaned_student_finance.csv"

    featured_tx.to_csv(tx_out, index=False)
    cleaned_inv.to_csv(inv_out, index=False)
    merged_ops.to_csv(merged_out, index=False)
    featured_stu.to_csv(stu_out, index=False)

    item_breakdown = (
        merged_ops.groupby(["ItemID", "ItemName", "Unit"], as_index=False)
        .agg(
            days=("Date", "count"),
            recorded=("RecordedServiceQuantity", "sum"),
            used=("UsedQuantity", "sum"),
            unaccounted=("UnaccountedUsage", "sum"),
            estimated_leakage_cost_ngn=("EstimatedLeakageCostNGN", "sum"),
            max_defined_discrepancy_ratio=("DiscrepancyRatio", "max"),
            zero_recorded_usage_flags=("ZeroRecordedUsageFlag", "sum"),
        )
        .to_dict(orient="records")
    )

    routine_mask = merged_ops["SyntheticAnomaly"] == 0 if "SyntheticAnomaly" in merged_ops.columns else pd.Series(True, index=merged_ops.index)
    routine_cost = float(merged_ops.loc[routine_mask, "EstimatedLeakageCostNGN"].sum())
    anomaly_cost = float(merged_ops.loc[~routine_mask, "EstimatedLeakageCostNGN"].sum())

    summary = {
        "phase": "Phase 2 — Data Cleaning, Merging & Feature Engineering",
        "synthetic_data_notice": (
            "All metrics below are derived from Phase 1 synthetic demonstration datasets "
            "and assumed consumable conversion factors, not observed AICIC operational losses."
        ),
        "currency": "NGN",
        "cleaning_reports": {
            "transactions": tx_report,
            "inventory_logs": inv_report,
            "student_finance": stu_report,
        },
        "processed_outputs": {
            "cleaned_transactions": {"rows": int(len(featured_tx)), "cols": int(featured_tx.shape[1])},
            "cleaned_inventory_logs": {"rows": int(len(cleaned_inv)), "cols": int(cleaned_inv.shape[1])},
            "merged_daily_operations": {"rows": int(len(merged_ops)), "cols": int(merged_ops.shape[1])},
            "cleaned_student_finance": {"rows": int(len(featured_stu)), "cols": int(featured_stu.shape[1])},
        },
        "reconciliation_highlights": {
            "total_estimated_excess_cost_ngn": float(merged_ops["EstimatedLeakageCostNGN"].sum()),
            "routine_variation_cost_ngn": routine_cost,
            "injected_anomaly_cost_ngn": anomaly_cost,
            "zero_recorded_usage_flag_count": int(merged_ops["ZeroRecordedUsageFlag"].sum()),
            "max_defined_discrepancy_ratio": float(merged_ops["DiscrepancyRatio"].max()),
            "unaccounted_by_item": item_breakdown,
        },
        "student_finance_highlights": {
            "target_column": "WillDefaultWithin30Days",
            "target_definition": "Simulated 30-day forward payment default outcome (mapped from DefaultedWithin30Days)",
            "total_paid_equals_deposit_paid": bool((featured_stu["TotalPaid"] == featured_stu["DepositPaid"]).all()) if "TotalPaid" in featured_stu.columns else None,
            "will_default_within_30_days_rate": float(featured_stu["WillDefaultWithin30Days"].mean()),
            "will_default_within_30_days_count": int(featured_stu["WillDefaultWithin30Days"].sum()),
            "currently_overdue_at_snapshot_count": int(featured_stu["IsCurrentlyOverdue"].sum()),
            "mean_deposit_ratio": float(featured_stu["DepositRatio"].mean()),
            "min_days_until_due": int(featured_stu["DaysUntilDue"].min()),
            "max_days_until_due": int(featured_stu["DaysUntilDue"].max()),
        },
    }

    (REPORT_DIR / "phase2_summary.json").write_text(
        json.dumps(summary, indent=4), encoding="utf-8"
    )
    return summary


if __name__ == "__main__":
    result = run_phase2()
    print(json.dumps(result, indent=2))
