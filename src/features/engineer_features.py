"""Domain feature engineering for Student Finance and Business Centre datasets."""

from __future__ import annotations

import numpy as np
import pandas as pd


def engineer_transaction_features(transactions_df: pd.DataFrame) -> pd.DataFrame:
    """Add calendar and operational time features to cleaned transactions."""
    df = transactions_df.copy()
    df["Date"] = pd.to_datetime(df["Date"])
    if "Hour" not in df.columns:
        parsed_time = pd.to_datetime(df["Time"].astype(str), format="%H:%M:%S", errors="coerce")
        df["Hour"] = parsed_time.dt.hour.fillna(12).astype(int)

    df["DayOfWeek"] = df["Date"].dt.day_name()
    df["DayOfWeekNum"] = df["Date"].dt.day_of_week
    df["WeekNumber"] = df["Date"].dt.isocalendar().week.astype(int)
    df["Month"] = df["Date"].dt.month
    df["IsSaturday"] = (df["DayOfWeekNum"] == 5).astype(int)
    return df


def engineer_student_finance_features(
    student_df: pd.DataFrame,
    reference_date: str | pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Engineer leak-free predictive features and target label for Student Finance.

    Features engineered:
    - Balance: TotalFee - DepositPaid
    - DepositRatio: DepositPaid / TotalFee
    - BalanceRatio: Balance / TotalFee
    - DaysUntilDue: (DueDate - ReferenceDate) in days
    - DaysSinceLastPayment: (ReferenceDate - LastPaymentDate) in days (NaN if no payment yet)
    - AvgInstallmentAmount: DepositPaid / InstallmentsPaid (0 if InstallmentsPaid == 0)
    - HasPriorOverdue: 1 if PreviousOverdueCount > 0 else 0
    - HasMadePayment: 1 if InstallmentsPaid > 0 else 0
    - IsCurrentlyOverdue: Snapshot status flag (1 if ReferenceDate > DueDate and Balance > 0).
      Excluded from predictive features to prevent temporal leakage.

    Target column `WillDefaultWithin30Days`:
    - When `DefaultedWithin30Days` is present (simulated 30-day forward outcome in
      the synthetic dataset), `WillDefaultWithin30Days` maps directly to it.
    - When `DefaultedWithin30Days` is absent (e.g., closed real AICIC historical
      snapshots), it falls back to `IsCurrentlyOverdue` — note that real training
      datasets must be labeled using observed post-deadline outcomes rather than
      same-day snapshot status.
    """
    df = student_df.copy()
    df["DueDate"] = pd.to_datetime(df["DueDate"])
    df["LastPaymentDate"] = pd.to_datetime(df["LastPaymentDate"], errors="coerce")

    if reference_date is not None:
        ref_dates = pd.Series(pd.Timestamp(reference_date).normalize(), index=df.index)
    elif "ObservationDate" in df.columns and df["ObservationDate"].notna().all():
        ref_dates = pd.to_datetime(df["ObservationDate"])
    else:
        raise ValueError(
            "Missing reference date: pass `reference_date` explicitly or provide "
            "a non-null `ObservationDate` column to avoid silent date drift."
        )

    df["ReferenceDate"] = ref_dates
    df["Balance"] = df["TotalFee"] - df["DepositPaid"]
    df["DepositRatio"] = np.where(df["TotalFee"] > 0, df["DepositPaid"] / df["TotalFee"], 0.0)
    df["BalanceRatio"] = np.where(df["TotalFee"] > 0, df["Balance"] / df["TotalFee"], 0.0)
    df["DaysUntilDue"] = (df["DueDate"] - df["ReferenceDate"]).dt.days
    df["DaysSinceLastPayment"] = (df["ReferenceDate"] - df["LastPaymentDate"]).dt.days
    df["AvgInstallmentAmount"] = np.where(
        df["InstallmentsPaid"] > 0,
        df["DepositPaid"] / df["InstallmentsPaid"],
        0.0,
    )
    df["HasPriorOverdue"] = (df["PreviousOverdueCount"] > 0).astype(int)
    df["HasMadePayment"] = (df["InstallmentsPaid"] > 0).astype(int)
    df["IsCurrentlyOverdue"] = (
        (df["ReferenceDate"] > df["DueDate"]) & (df["Balance"] > 0)
    ).astype(int)

    if "DefaultedWithin30Days" in df.columns:
        df["WillDefaultWithin30Days"] = df["DefaultedWithin30Days"].astype(int)
    else:
        df["WillDefaultWithin30Days"] = df["IsCurrentlyOverdue"].astype(int)

    return df
