"""Merge daily Business Centre POS transactions with daily physical inventory logs
and engineer operational discrepancy features.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


# Domain mapping from Business Centre POS service quantities to consumable usage.
# Toner assumptions reflect synthetic model yields (0.04 g/B&W page ~= 25 pages/g;
# 0.06 g/Color page) and should be calibrated to actual AICIC printer yields.
CONSUMABLE_FACTORS = {
    "ITM-01": [("Printing (B&W)", 1.0), ("Printing (Color)", 1.0), ("Photocopying", 1.0)],
    "ITM-02": [("Printing (B&W)", 0.04)],
    "ITM-03": [("Printing (Color)", 0.06)],
    "ITM-04": [("Spiral Binding", 1.0)],
    "ITM-05": [("Lamination", 1.0)],
}

CONSUMABLE_UNITS = {
    "ITM-01": "sheets",
    "ITM-02": "grams",
    "ITM-03": "grams",
    "ITM-04": "sets",
    "ITM-05": "pouches",
}


def aggregate_daily_transactions(transactions_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate individual walk-in transactions to daily operational summaries."""
    tx = transactions_df.copy()
    tx["Date"] = pd.to_datetime(tx["Date"])

    daily_totals = (
        tx.groupby("Date", as_index=False)
        .agg(
            TotalTransactions=("TransactionID", "count"),
            TotalQuantitySold=("Quantity", "sum"),
            TotalRevenue=("TotalAmount", "sum"),
        )
    )

    # Daily revenue split by PaymentMethod (Cash vs Transfer)
    payment_rev = (
        tx.pivot_table(
            index="Date",
            columns="PaymentMethod",
            values="TotalAmount",
            aggfunc="sum",
            fill_value=0.0,
        )
        .reset_index()
    )
    payment_rev.columns.name = None
    for method in ["Cash", "Transfer"]:
        if method not in payment_rev.columns:
            payment_rev[method] = 0.0
    payment_rev = payment_rev.rename(
        columns={"Cash": "CashRevenue", "Transfer": "TransferRevenue"}
    )[["Date", "CashRevenue", "TransferRevenue"]]

    # Daily transaction counts by PaymentMethod
    payment_counts = (
        tx.pivot_table(
            index="Date",
            columns="PaymentMethod",
            values="TransactionID",
            aggfunc="count",
            fill_value=0,
        )
        .reset_index()
    )
    payment_counts.columns.name = None
    for method in ["Cash", "Transfer"]:
        if method not in payment_counts.columns:
            payment_counts[method] = 0
    payment_counts = payment_counts.rename(
        columns={"Cash": "CashTransactionCount", "Transfer": "TransferTransactionCount"}
    )[["Date", "CashTransactionCount", "TransferTransactionCount"]]

    # Daily quantities by ServiceType
    service_qty = (
        tx.pivot_table(
            index="Date",
            columns="ServiceType",
            values="Quantity",
            aggfunc="sum",
            fill_value=0,
        )
        .reset_index()
    )
    service_qty.columns.name = None

    service_col_map = {
        "Printing (B&W)": "PrintingBWQty",
        "Printing (Color)": "PrintingColorQty",
        "Photocopying": "PhotocopyingQty",
        "Spiral Binding": "SpiralBindingQty",
        "Lamination": "LaminationQty",
    }
    for raw_service, clean_col in service_col_map.items():
        if raw_service not in service_qty.columns:
            service_qty[clean_col] = 0
        else:
            service_qty = service_qty.rename(columns={raw_service: clean_col})

    service_qty = service_qty[["Date"] + list(service_col_map.values())]
    service_qty["TotalPaperPagesRecorded"] = (
        service_qty["PrintingBWQty"]
        + service_qty["PrintingColorQty"]
        + service_qty["PhotocopyingQty"]
    )

    daily = (
        daily_totals.merge(payment_rev, on="Date", how="left")
        .merge(payment_counts, on="Date", how="left")
        .merge(service_qty, on="Date", how="left")
    )
    daily["CashRevenueShare"] = np.where(
        daily["TotalRevenue"] > 0,
        daily["CashRevenue"] / daily["TotalRevenue"],
        0.0,
    )
    return daily.sort_values("Date").reset_index(drop=True)


def compute_recorded_service_quantity(row: pd.Series) -> int:
    """Map daily POS service volumes to the expected consumption for a given ItemID.

    Note: int() daily truncation matches generate_datasets.py so rounding bias cancels
    in UnaccountedUsage. Changing only one side to unrounded floats would introduce
    ~NGN 16,460.40 of artificial toner leakage; update both together for continuous
    real-world toner measurements.
    """
    service_col_lookup = {
        "Printing (B&W)": "PrintingBWQty",
        "Printing (Color)": "PrintingColorQty",
        "Photocopying": "PhotocopyingQty",
        "Spiral Binding": "SpiralBindingQty",
        "Lamination": "LaminationQty",
    }
    rules = CONSUMABLE_FACTORS.get(row["ItemID"], [])
    expected = sum(row.get(service_col_lookup[svc], 0) * factor for svc, factor in rules)
    return int(expected)


def merge_transactions_and_inventory(
    transactions_df: pd.DataFrame, inventory_df: pd.DataFrame
) -> pd.DataFrame:
    """Merge daily POS summaries with daily inventory logs on Date and compute discrepancies.

    Discrepancy handling for zero-POS item-days:
    - When RecordedServiceQuantity > 0: DiscrepancyRatio = UsedQuantity / RecordedServiceQuantity.
    - When RecordedServiceQuantity == 0 and UsedQuantity == 0: DiscrepancyRatio = 1.0 (exact match).
    - When RecordedServiceQuantity == 0 and UsedQuantity > 0: DiscrepancyRatio is NaN
      (undefined denominator) and ZeroRecordedUsageFlag = 1 flags the special case.
    """
    daily_tx = aggregate_daily_transactions(transactions_df)
    inv = inventory_df.copy()
    inv["Date"] = pd.to_datetime(inv["Date"])

    merged = inv.merge(daily_tx, on="Date", how="left")

    fill_zero_cols = [
        "TotalTransactions",
        "TotalQuantitySold",
        "TotalRevenue",
        "CashRevenue",
        "TransferRevenue",
        "CashTransactionCount",
        "TransferTransactionCount",
        "PrintingBWQty",
        "PrintingColorQty",
        "PhotocopyingQty",
        "SpiralBindingQty",
        "LaminationQty",
        "TotalPaperPagesRecorded",
        "CashRevenueShare",
    ]
    for col in fill_zero_cols:
        merged[col] = merged[col].fillna(0)

    merged["Unit"] = merged["ItemID"].map(CONSUMABLE_UNITS).fillna("units")
    merged["RecordedServiceQuantity"] = merged.apply(
        compute_recorded_service_quantity, axis=1
    )
    merged["UnaccountedUsage"] = (
        merged["UsedQuantity"] - merged["RecordedServiceQuantity"]
    )
    merged["ZeroRecordedUsageFlag"] = (
        (merged["RecordedServiceQuantity"] == 0) & (merged["UsedQuantity"] > 0)
    ).astype(int)
    merged["DiscrepancyRatio"] = np.where(
        merged["RecordedServiceQuantity"] > 0,
        merged["UsedQuantity"] / merged["RecordedServiceQuantity"],
        np.where(merged["UsedQuantity"] == 0, 1.0, np.nan),
    )
    merged["DiscrepancyPct"] = np.where(
        merged["RecordedServiceQuantity"] > 0,
        (merged["UnaccountedUsage"] / merged["RecordedServiceQuantity"]) * 100.0,
        np.where(merged["UsedQuantity"] == 0, 0.0, np.nan),
    )
    merged["EstimatedLeakageCostNGN"] = (
        np.maximum(merged["UnaccountedUsage"], 0) * merged["UnitCost"]
    )
    merged["StockTurnoverRatio"] = merged["UsedQuantity"] / np.maximum(
        merged["StartingStock"] + merged["RestockedQuantity"], 1
    )

    merged["DayOfWeek"] = merged["Date"].dt.day_name()
    merged["DayOfWeekNum"] = merged["Date"].dt.day_of_week
    merged["IsSaturday"] = (merged["DayOfWeekNum"] == 5).astype(int)

    return merged.sort_values(["Date", "ItemID"]).reset_index(drop=True)
