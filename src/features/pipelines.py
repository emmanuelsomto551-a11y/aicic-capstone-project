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


STUDENT_NUMERIC_FEATURES_FULL = [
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

# Reduced feature set removes exact complement (DepositRatio = 1 - BalanceRatio),
# binary duplicate HasPriorOverdue, and raw Balance/DepositPaid amounts.
STUDENT_NUMERIC_FEATURES_REDUCED = [
    "TotalFee",
    "InstallmentsPaid",
    "PreviousOverdueCount",
    "BalanceRatio",
    "DaysUntilDue",
    "DaysSinceLastPayment",
    "AvgInstallmentAmount",
    "HasMadePayment",
]

# Lightweight 2-feature set aligned with the empirical risk formula
STUDENT_NUMERIC_FEATURES_TWO_FEATURE = [
    "PreviousOverdueCount",
    "BalanceRatio",
]

# Backward-compatible default alias
STUDENT_NUMERIC_FEATURES = STUDENT_NUMERIC_FEATURES_FULL
STUDENT_CATEGORICAL_FEATURES = ["Course"]

# Per-item normalized / NGN-weighted anomaly features (avoids mixing sheets, grams,
# sets, and pouches on one raw UsedQuantity scale).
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

ANOMALY_NGN_FEATURES = [
    "UnaccountedUsage",
    "EstimatedLeakageCostNGN",
    "DiscrepancyRatio",
    "DiscrepancyPct",
    "ZeroRecordedUsageFlag",
    "CashRevenueShare",
    "StockTurnoverRatio",
]

ANOMALY_CATEGORICAL_FEATURES = ["ItemID"]

# Includes HasMadePayment alongside median imputation with add_indicator=True so
# students with zero installments (missing DaysSinceLastPayment) are not merged
# into the median borrower group. DepositRatio is excluded to avoid double-weighting
# the exact complement of BalanceRatio (DepositRatio = 1 - BalanceRatio).
CLUSTERING_NUMERIC_FEATURES = [
    "BalanceRatio",
    "InstallmentsPaid",
    "PreviousOverdueCount",
    "AvgInstallmentAmount",
    "DaysSinceLastPayment",
    "HasMadePayment",
]


class StudentFeatureTransformer(BaseEstimator, TransformerMixin):
    """Custom Scikit-Learn transformer computing derived Student Finance features.

    Accepts a DataFrame containing raw student columns (TotalFee, DepositPaid,
    InstallmentsPaid, PreviousOverdueCount, DueDate, LastPaymentDate, Course,
    and ReferenceDate/ObservationDate when `reference_date` is not passed) and
    outputs the exact leak-free predictor columns expected by
    `build_student_overdue_preprocessor()`.
    """

    def __init__(
        self,
        reference_date: str | None = None,
        feature_set: str = "full",
        include_days_until_due: bool = True,
    ) -> None:
        self.reference_date = reference_date
        self.feature_set = feature_set
        self.include_days_until_due = include_days_until_due

    def fit(self, X: pd.DataFrame, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        df["DueDate"] = pd.to_datetime(df["DueDate"], errors="coerce")
        df["LastPaymentDate"] = pd.to_datetime(df["LastPaymentDate"], errors="coerce")

        if self.reference_date is not None:
            ref_dates = pd.Series(pd.Timestamp(self.reference_date).normalize(), index=df.index)
        elif "ReferenceDate" in df.columns and df["ReferenceDate"].notna().all():
            ref_dates = pd.to_datetime(df["ReferenceDate"])
        elif "ObservationDate" in df.columns and df["ObservationDate"].notna().all():
            ref_dates = pd.to_datetime(df["ObservationDate"])
        else:
            raise ValueError(
                "Missing reference date: pass `reference_date` explicitly (e.g. from API "
                "date.today().isoformat()) or provide non-null ObservationDate/ReferenceDate."
            )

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

        num_cols = get_student_numeric_features(
            feature_set=self.feature_set,
            include_days_until_due=self.include_days_until_due,
        )
        if self.feature_set == "two_feature":
            return out[num_cols]
        return out[num_cols + STUDENT_CATEGORICAL_FEATURES]

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        """Return output column names for Scikit-Learn Pipeline introspection."""
        num_cols = get_student_numeric_features(
            feature_set=self.feature_set,
            include_days_until_due=self.include_days_until_due,
        )
        if self.feature_set == "two_feature":
            return np.asarray(num_cols, dtype=object)
        return np.asarray(num_cols + STUDENT_CATEGORICAL_FEATURES, dtype=object)


def get_student_numeric_features(
    feature_set: str = "full",
    include_days_until_due: bool = True,
) -> list[str]:
    """Return configured numeric feature list (`full`, `reduced`, or `two_feature`)."""
    if feature_set == "full":
        cols = list(STUDENT_NUMERIC_FEATURES_FULL)
    elif feature_set == "reduced":
        cols = list(STUDENT_NUMERIC_FEATURES_REDUCED)
    elif feature_set == "two_feature":
        cols = list(STUDENT_NUMERIC_FEATURES_TWO_FEATURE)
    else:
        raise ValueError(
            f"Unknown feature_set: {feature_set!r}. Expected 'full', 'reduced', or 'two_feature'."
        )

    if not include_days_until_due:
        cols = [c for c in cols if c != "DaysUntilDue"]
    return cols


def build_student_overdue_preprocessor(
    feature_set: str = "full",
    include_days_until_due: bool = True,
) -> ColumnTransformer:
    """Build ColumnTransformer for Student Finance 30-day default classification."""
    numeric_cols = get_student_numeric_features(
        feature_set=feature_set,
        include_days_until_due=include_days_until_due,
    )
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("scaler", StandardScaler()),
        ]
    )
    transformers = [("num", numeric_transformer, numeric_cols)]
    if feature_set != "two_feature":
        categorical_transformer = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]
        )
        transformers.append(("cat", categorical_transformer, STUDENT_CATEGORICAL_FEATURES))

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
    )


def build_student_full_preprocessing_pipeline(
    reference_date: str | None = None,
    feature_set: str = "full",
    include_days_until_due: bool = True,
) -> Pipeline:
    """Bundle custom StudentFeatureTransformer and ColumnTransformer into one Pipeline."""
    return Pipeline(
        steps=[
            (
                "feature_engineering",
                StudentFeatureTransformer(
                    reference_date=reference_date,
                    feature_set=feature_set,
                    include_days_until_due=include_days_until_due,
                ),
            ),
            (
                "column_transformer",
                build_student_overdue_preprocessor(
                    feature_set=feature_set,
                    include_days_until_due=include_days_until_due,
                ),
            ),
        ]
    )


def build_anomaly_preprocessor(use_ngn_features: bool = False) -> ColumnTransformer:
    """Build ColumnTransformer for Business Centre item-day inventory anomaly detection."""
    numeric_cols = ANOMALY_NGN_FEATURES if use_ngn_features else ANOMALY_NUMERIC_FEATURES
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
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
            ("num", numeric_transformer, numeric_cols),
            ("cat", categorical_transformer, ANOMALY_CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


def build_student_clustering_preprocessor() -> ColumnTransformer:
    """Build ColumnTransformer for Student Finance payment-behavior clustering."""
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("scaler", StandardScaler()),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, CLUSTERING_NUMERIC_FEATURES),
        ],
        remainder="drop",
    )
