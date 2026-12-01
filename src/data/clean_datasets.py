"""Deliberate, reusable data-cleaning functions for all three AICIC datasets.

These functions are designed for both the Phase 1 synthetic CSVs and future
real operational CSV uploads or manual entries from AICIC staff.
"""

from __future__ import annotations

from typing import Any
import numpy as np
import pandas as pd


REQUIRED_TRANSACTION_COLS = [
    "TransactionID",
    "Date",
    "Time",
    "ServiceType",
    "Quantity",
    "UnitPrice",
    "TotalAmount",
    "PaymentMethod",
]

REQUIRED_INVENTORY_COLS = [
    "Date",
    "ItemID",
    "ItemName",
    "StartingStock",
    "UsedQuantity",
    "RemainingStock",
    "UnitCost",
]

REQUIRED_STUDENT_COLS = [
    "StudentID",
    "Name",
    "Course",
    "TotalFee",
    "DepositPaid",
    "Balance",
    "DueDate",
    "LastPaymentDate",
    "InstallmentsPaid",
    "PreviousOverdueCount",
    "AccessEligible",
]

SERVICE_TYPE_MAP = {
    "printing (b&w)": "Printing (B&W)",
    "printing b&w": "Printing (B&W)",
    "b&w printing": "Printing (B&W)",
    "black and white printing": "Printing (B&W)",
    "printing (color)": "Printing (Color)",
    "printing (colour)": "Printing (Color)",
    "color printing": "Printing (Color)",
    "colour printing": "Printing (Color)",
    "photocopying": "Photocopying",
    "photocopy": "Photocopying",
    "spiral binding": "Spiral Binding",
    "binding": "Spiral Binding",
    "lamination": "Lamination",
}

PAYMENT_METHOD_MAP = {
    "cash": "Cash",
    "transfer": "Transfer",
    "bank transfer": "Transfer",
    "bank_transfer": "Transfer",
}


def _validate_required_columns(df: pd.DataFrame, required: list[str], name: str) -> None:
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"{name} dataset is missing required columns: {missing}")


def _normalize_text_series(series: pd.Series) -> pd.Series:
    return series.astype("string").str.strip().str.replace(r"\s+", " ", regex=True)


def clean_transactions(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Clean Business Centre POS transactions.

    Cleaning steps:
    1. Validate required schema columns.
    2. Trim whitespace and standardize ServiceType and PaymentMethod labels.
    3. Parse Date and Time columns into standard formats.
    4. Coerce numeric fields and drop invalid negative or zero-quantity rows.
    5. Remove exact duplicates and duplicate TransactionIDs.
    6. Reconcile TotalAmount = Quantity * UnitPrice if inconsistent.
    """
    _validate_required_columns(df, REQUIRED_TRANSACTION_COLS, "Transactions")
    cleaned = df.copy()
    initial_rows = len(cleaned)

    # 1. Text normalization
    cleaned["TransactionID"] = _normalize_text_series(cleaned["TransactionID"]).str.upper()
    cleaned["ServiceType"] = _normalize_text_series(cleaned["ServiceType"])
    cleaned["ServiceType"] = (
        cleaned["ServiceType"]
        .str.lower()
        .map(SERVICE_TYPE_MAP)
        .fillna(cleaned["ServiceType"])
    )
    cleaned["PaymentMethod"] = _normalize_text_series(cleaned["PaymentMethod"])
    cleaned["PaymentMethod"] = (
        cleaned["PaymentMethod"]
        .str.lower()
        .map(PAYMENT_METHOD_MAP)
        .fillna(cleaned["PaymentMethod"].str.title())
    )

    # 2. Date and time parsing
    cleaned["Date"] = pd.to_datetime(cleaned["Date"], errors="coerce")
    parsed_time = pd.to_datetime(
        cleaned["Time"].astype(str).str.strip(), format="%H:%M:%S", errors="coerce"
    )
    # Fallback for varied time strings in future uploads (e.g., HH:MM)
    missing_time_mask = parsed_time.isna() & cleaned["Time"].notna()
    if missing_time_mask.any():
        parsed_hm = pd.to_datetime(
            cleaned.loc[missing_time_mask, "Time"].astype(str).str.strip(),
            format="%H:%M",
            errors="coerce",
        )
        still_missing = parsed_hm.isna()
        if still_missing.any():
            parsed_hm.loc[still_missing] = pd.to_datetime(
                cleaned.loc[missing_time_mask, "Time"].loc[still_missing].astype(str).str.strip(),
                format="mixed",
                errors="coerce",
            )
        parsed_time.loc[missing_time_mask] = parsed_hm
    cleaned["Time"] = parsed_time.dt.strftime("%H:%M:%S")
    cleaned["Hour"] = parsed_time.dt.hour

    # 3. Numeric coercion
    for col in ["Quantity", "UnitPrice", "TotalAmount"]:
        cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")

    # Drop rows missing critical operational fields
    critical_cols = [
        "TransactionID",
        "Date",
        "ServiceType",
        "Quantity",
        "UnitPrice",
        "PaymentMethod",
    ]
    before_missing_drop = len(cleaned)
    cleaned = cleaned.dropna(subset=critical_cols)
    dropped_missing = before_missing_drop - len(cleaned)

    # Drop invalid negative or non-positive quantities/prices
    before_invalid_drop = len(cleaned)
    valid_mask = (cleaned["Quantity"] > 0) & (cleaned["UnitPrice"] >= 0)
    cleaned = cleaned.loc[valid_mask].copy()
    dropped_invalid_numeric = before_invalid_drop - len(cleaned)

    # Fill missing Time with midday default only if Date is valid
    imputed_times = int(cleaned["Time"].isna().sum())
    if imputed_times > 0:
        cleaned["Time"] = cleaned["Time"].fillna("12:00:00")
        cleaned["Hour"] = cleaned["Hour"].fillna(12).astype(int)
    else:
        cleaned["Hour"] = cleaned["Hour"].astype(int)

    # 4. Deduplicate exact rows and duplicate TransactionIDs
    before_dedup = len(cleaned)
    cleaned = cleaned.drop_duplicates()
    exact_dups_removed = before_dedup - len(cleaned)

    before_id_dedup = len(cleaned)
    cleaned = cleaned.drop_duplicates(subset=["TransactionID"], keep="first")
    id_dups_removed = before_id_dedup - len(cleaned)

    # 5. Preserve mismatch signal before reconciling TotalAmount = Quantity * UnitPrice
    expected_total = cleaned["Quantity"] * cleaned["UnitPrice"]
    repaired_totals = int(
        (cleaned["TotalAmount"].isna() | ((cleaned["TotalAmount"] - expected_total).abs() > 0.01)).sum()
    )
    cleaned["TotalAmountMismatch"] = (cleaned["TotalAmount"] - expected_total).fillna(0.0)
    cleaned["TotalAmount"] = expected_total

    cleaned["Quantity"] = cleaned["Quantity"].astype(int)
    cleaned = cleaned.sort_values(["Date", "Time", "TransactionID"]).reset_index(drop=True)

    report = {
        "dataset": "transactions",
        "initial_rows": int(initial_rows),
        "final_rows": int(len(cleaned)),
        "dropped_missing_critical": int(dropped_missing),
        "dropped_invalid_numeric": int(dropped_invalid_numeric),
        "imputed_times": imputed_times,
        "exact_duplicates_removed": int(exact_dups_removed),
        "duplicate_ids_removed": int(id_dups_removed),
        "repaired_total_amounts": repaired_totals,
    }
    return cleaned, report


def clean_inventory_logs(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Clean daily physical inventory stock audit logs.

    Cleaning steps:
    1. Validate required schema columns.
    2. Normalize ItemID and ItemName formatting.
    3. Parse Date column and coerce numeric stock/cost columns.
    4. Remove negative/invalid stock rows and deduplicate (Date, ItemID).
    5. Verify stock equation: StartingStock + RestockedQuantity - UsedQuantity = RemainingStock.
    """
    _validate_required_columns(df, REQUIRED_INVENTORY_COLS, "Inventory logs")
    cleaned = df.copy()
    initial_rows = len(cleaned)

    cleaned["ItemID"] = _normalize_text_series(cleaned["ItemID"]).str.upper()
    cleaned["ItemName"] = _normalize_text_series(cleaned["ItemName"])
    cleaned["Date"] = pd.to_datetime(cleaned["Date"], errors="coerce")

    if "RestockedQuantity" not in cleaned.columns:
        cleaned["RestockedQuantity"] = 0

    numeric_cols = [
        "StartingStock",
        "UsedQuantity",
        "RemainingStock",
        "UnitCost",
        "RestockedQuantity",
    ]
    for col in numeric_cols:
        cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")

    before_missing = len(cleaned)
    cleaned = cleaned.dropna(
        subset=["Date", "ItemID", "ItemName", "StartingStock", "UsedQuantity", "UnitCost"]
    )
    cleaned["RestockedQuantity"] = cleaned["RestockedQuantity"].fillna(0)
    dropped_missing = before_missing - len(cleaned)

    before_invalid = len(cleaned)
    valid_mask = (
        (cleaned["StartingStock"] >= 0)
        & (cleaned["UsedQuantity"] >= 0)
        & (cleaned["UnitCost"] >= 0)
        & (cleaned["RestockedQuantity"] >= 0)
    )
    cleaned = cleaned.loc[valid_mask].copy()
    dropped_invalid_numeric = before_invalid - len(cleaned)

    before_dedup = len(cleaned)
    cleaned = cleaned.drop_duplicates()
    exact_dups_removed = before_dedup - len(cleaned)

    before_key_dedup = len(cleaned)
    cleaned = cleaned.drop_duplicates(subset=["Date", "ItemID"], keep="last")
    key_dups_removed = before_key_dedup - len(cleaned)

    expected_remaining = (
        cleaned["StartingStock"] + cleaned["RestockedQuantity"] - cleaned["UsedQuantity"]
    )
    repaired_remaining = int(
        (
            cleaned["RemainingStock"].isna()
            | ((cleaned["RemainingStock"] - expected_remaining).abs() > 0.01)
        ).sum()
    )
    cleaned["RemainingStockMismatch"] = (cleaned["RemainingStock"] - expected_remaining).fillna(0.0)
    cleaned["RemainingStock"] = expected_remaining

    cleaned = cleaned.sort_values(["Date", "ItemID"]).reset_index(drop=True)

    report = {
        "dataset": "inventory_logs",
        "initial_rows": int(initial_rows),
        "final_rows": int(len(cleaned)),
        "dropped_missing_critical": int(dropped_missing),
        "dropped_invalid_numeric": int(dropped_invalid_numeric),
        "exact_duplicates_removed": int(exact_dups_removed),
        "duplicate_item_date_removed": int(key_dups_removed),
        "repaired_remaining_stock": repaired_remaining,
    }
    return cleaned, report


def clean_student_finance(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Clean Student Finance tuition and instalment records.

    Cleaning steps:
    1. Validate required schema columns.
    2. Standardize StudentID, Name, Course, and AccessEligible text formatting.
    3. Parse DueDate, LastPaymentDate, and ObservationDate (if present).
    4. Coerce financial/count columns and drop invalid negative fees or deposits.
    5. Deduplicate StudentIDs and verify Balance = TotalFee - DepositPaid.
    """
    _validate_required_columns(df, REQUIRED_STUDENT_COLS, "Student finance")
    cleaned = df.copy()
    initial_rows = len(cleaned)

    cleaned["StudentID"] = _normalize_text_series(cleaned["StudentID"]).str.upper()
    cleaned["Name"] = _normalize_text_series(cleaned["Name"])
    cleaned["Course"] = _normalize_text_series(cleaned["Course"])
    cleaned["AccessEligible"] = (
        _normalize_text_series(cleaned["AccessEligible"])
        .str.lower()
        .map({"yes": "Yes", "true": "Yes", "1": "Yes", "no": "No", "false": "No", "0": "No"})
        .fillna("No")
    )

    cleaned["DueDate"] = pd.to_datetime(cleaned["DueDate"], errors="coerce")
    cleaned["LastPaymentDate"] = pd.to_datetime(cleaned["LastPaymentDate"], errors="coerce")
    if "ObservationDate" in cleaned.columns:
        cleaned["ObservationDate"] = pd.to_datetime(cleaned["ObservationDate"], errors="coerce")

    for col in [
        "TotalFee",
        "DepositPaid",
        "Balance",
        "InstallmentsPaid",
        "PreviousOverdueCount",
    ]:
        cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")

    before_missing = len(cleaned)
    cleaned = cleaned.dropna(
        subset=["StudentID", "Name", "Course", "TotalFee", "DepositPaid", "DueDate"]
    )
    dropped_missing = before_missing - len(cleaned)

    cleaned["InstallmentsPaid"] = cleaned["InstallmentsPaid"].fillna(0).clip(lower=0).astype(int)
    cleaned["PreviousOverdueCount"] = (
        cleaned["PreviousOverdueCount"].fillna(0).clip(lower=0).astype(int)
    )

    before_invalid = len(cleaned)
    valid_mask = (
        (cleaned["TotalFee"] > 0)
        & (cleaned["DepositPaid"] >= 0)
        & (cleaned["DepositPaid"] <= cleaned["TotalFee"])
    )
    cleaned = cleaned.loc[valid_mask].copy()
    dropped_invalid_numeric = before_invalid - len(cleaned)

    before_dedup = len(cleaned)
    cleaned = cleaned.drop_duplicates()
    exact_dups_removed = before_dedup - len(cleaned)

    before_id_dedup = len(cleaned)
    cleaned = cleaned.drop_duplicates(subset=["StudentID"], keep="first")
    id_dups_removed = before_id_dedup - len(cleaned)

    expected_balance = cleaned["TotalFee"] - cleaned["DepositPaid"]
    repaired_balances = int(
        (cleaned["Balance"].isna() | ((cleaned["Balance"] - expected_balance).abs() > 0.01)).sum()
    )
    cleaned["Balance"] = expected_balance

    if "TotalPaid" in cleaned.columns:
        cleaned["TotalPaid"] = pd.to_numeric(cleaned["TotalPaid"], errors="coerce").fillna(
            cleaned["DepositPaid"]
        )

    cleaned = cleaned.sort_values("StudentID").reset_index(drop=True)

    report = {
        "dataset": "student_finance",
        "initial_rows": int(initial_rows),
        "final_rows": int(len(cleaned)),
        "dropped_missing_critical": int(dropped_missing),
        "dropped_invalid_numeric": int(dropped_invalid_numeric),
        "exact_duplicates_removed": int(exact_dups_removed),
        "duplicate_ids_removed": int(id_dups_removed),
        "repaired_balances": repaired_balances,
        "missing_last_payment_dates": int(cleaned["LastPaymentDate"].isna().sum()),
    }
    return cleaned, report
