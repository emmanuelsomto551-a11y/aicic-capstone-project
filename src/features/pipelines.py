"""Reproducible Scikit-Learn preprocessing pipelines free of data leakage.

All scalers, imputers, and encoders returned by these builders are unfitted.
They must be fitted ONLY on training data (inside train/test splits or CV folds).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


STUDENT_NUMERIC_FEATURES = [
    "TotalFee",
    "DepositPaid",
    "Balance",
    "InstallmentsPaid",
    "PreviousOverdueCount",
    "DepositRatio",
    "BalanceRatio",
    "DaysUntilDue",
    "DaysSinceLastPayment",
    "AvgInstallmentAmount",
    "HasPriorOverdue",
    "HasMadePayment",
]

STUDENT_CATEGORICAL_FEATURES = ["Course"]

ANOMALY_NUMERIC_FEATURES = [
    "UsedQuantity",
    "RecordedServiceQuantity",
    "UnaccountedUsage",
    "DiscrepancyRatio",
    "DiscrepancyPct",
    "ZeroRecordedUsageFlag",
    "CashRevenueShare",
    "TotalTransactions",
    "StockTurnoverRatio",
]

ANOMALY_CATEGORICAL_FEATURES = ["ItemID"]

CLUSTERING_NUMERIC_FEATURES = [
    "DepositRatio",
    "BalanceRatio",
    "InstallmentsPaid",
    "PreviousOverdueCount",
    "AvgInstallmentAmount",
    "DaysSinceLastPayment",
]


class StudentFeatureTransformer(BaseEstimator, TransformerMixin):
    """Custom Scikit-Learn transformer computing derived Student Finance features.

    Accepts a DataFrame containing raw student columns (TotalFee, DepositPaid,
    InstallmentsPaid, PreviousOverdueCount, DueDate, LastPaymentDate, Course,
    and optional ReferenceDate/ObservationDate) and outputs the exact leak-free
    predictor columns expected by `build_student_overdue_preprocessor()`.
    """

    def __init__(self, reference_date: str | None = None) -> None:
        self.reference_date = reference_date

    def fit(self, X: pd.DataFrame, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        df["DueDate"] = pd.to_datetime(df["DueDate"], errors="coerce")
        df["LastPaymentDate"] = pd.to_datetime(df["LastPaymentDate"], errors="coerce")

        if self.reference_date is not None:
            ref_dates = pd.Series(pd.Timestamp(self.reference_date).normalize(), index=df.index)
        elif "ReferenceDate" in df.columns and df["ReferenceDate"].notna().any():
            ref_dates = pd.to_datetime(df["ReferenceDate"])
        elif "ObservationDate" in df.columns and df["ObservationDate"].notna().any():
            ref_dates = pd.to_datetime(df["ObservationDate"])
        else:
            ref_dates = pd.Series(pd.Timestamp.today().normalize(), index=df.index)

        balance = df["TotalFee"] - df["DepositPaid"]
        out = pd.DataFrame(index=df.index)
        out["TotalFee"] = df["TotalFee"].astype(float)
        out["DepositPaid"] = df["DepositPaid"].astype(float)
        out["Balance"] = balance.astype(float)
        out["InstallmentsPaid"] = df["InstallmentsPaid"].astype(float)
        out["PreviousOverdueCount"] = df["PreviousOverdueCount"].astype(float)
        out["DepositRatio"] = np.where(
            df["TotalFee"] > 0, df["DepositPaid"] / df["TotalFee"], 0.0
        )
        out["BalanceRatio"] = np.where(df["TotalFee"] > 0, balance / df["TotalFee"], 0.0)
        out["DaysUntilDue"] = (df["DueDate"] - ref_dates).dt.days.astype(float)
        out["DaysSinceLastPayment"] = (ref_dates - df["LastPaymentDate"]).dt.days.astype(float)
        out["AvgInstallmentAmount"] = np.where(
            df["InstallmentsPaid"] > 0,
            df["DepositPaid"] / df["InstallmentsPaid"],
            0.0,
        )
        out["HasPriorOverdue"] = (df["PreviousOverdueCount"] > 0).astype(float)
        out["HasMadePayment"] = (df["InstallmentsPaid"] > 0).astype(float)
        out["Course"] = df["Course"].astype(str)
        return out[STUDENT_NUMERIC_FEATURES + STUDENT_CATEGORICAL_FEATURES]


def build_student_overdue_preprocessor() -> ColumnTransformer:
    """Build ColumnTransformer for Student Finance overdue classification."""
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, STUDENT_NUMERIC_FEATURES),
            ("cat", categorical_transformer, STUDENT_CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


def build_student_full_preprocessing_pipeline(
    reference_date: str | None = None,
) -> Pipeline:
    """Bundle custom StudentFeatureTransformer and ColumnTransformer into one Pipeline."""
    return Pipeline(
        steps=[
            ("feature_engineering", StudentFeatureTransformer(reference_date=reference_date)),
            ("column_transformer", build_student_overdue_preprocessor()),
        ]
    )


def build_anomaly_preprocessor() -> ColumnTransformer:
    """Build ColumnTransformer for Business Centre inventory anomaly detection."""
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, ANOMALY_NUMERIC_FEATURES),
            ("cat", categorical_transformer, ANOMALY_CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


def build_student_clustering_preprocessor() -> ColumnTransformer:
    """Build ColumnTransformer for Student Finance payment-behavior clustering."""
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, CLUSTERING_NUMERIC_FEATURES),
        ],
        remainder="drop",
    )
