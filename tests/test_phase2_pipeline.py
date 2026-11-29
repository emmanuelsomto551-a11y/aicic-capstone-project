"""Unit tests for Phase 2 cleaning, merging, feature engineering, and pipelines."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.clean_datasets import (
    clean_inventory_logs,
    clean_student_finance,
    clean_transactions,
)
from src.data.merge_operations import merge_transactions_and_inventory
from src.features.engineer_features import engineer_student_finance_features
from src.features.pipelines import (
    build_anomaly_preprocessor,
    build_student_clustering_preprocessor,
    build_student_full_preprocessing_pipeline,
)


class TestPhase2Pipeline(unittest.TestCase):
    def test_clean_transactions_handles_dirty_rows(self) -> None:
        dirty = pd.DataFrame(
            [
                {
                    "TransactionID": "txn-1",
                    "Date": "2026-01-05",
                    "Time": "09:15:00",
                    "ServiceType": "  printing (b&w) ",
                    "Quantity": 10,
                    "UnitPrice": 50,
                    "TotalAmount": 999,
                    "PaymentMethod": "cash",
                },
                {
                    "TransactionID": "txn-1",
                    "Date": "2026-01-05",
                    "Time": "09:15:00",
                    "ServiceType": "Printing (B&W)",
                    "Quantity": 10,
                    "UnitPrice": 50,
                    "TotalAmount": 500,
                    "PaymentMethod": "Cash",
                },
                {
                    "TransactionID": "txn-2",
                    "Date": "2026-01-05",
                    "Time": "10:00",
                    "ServiceType": "photocopy",
                    "Quantity": -5,
                    "UnitPrice": 30,
                    "TotalAmount": -150,
                    "PaymentMethod": "bank transfer",
                },
                {
                    "TransactionID": "txn-3",
                    "Date": "2026-01-05",
                    "Time": "11:30",
                    "ServiceType": "Lamination",
                    "Quantity": 2,
                    "UnitPrice": 200,
                    "TotalAmount": 400,
                    "PaymentMethod": "bank transfer",
                },
            ]
        )
        cleaned, report = clean_transactions(dirty)
        self.assertEqual(len(cleaned), 2)
        self.assertEqual(report["dropped_invalid_numeric"], 1)
        self.assertEqual(report["duplicate_ids_removed"], 1)
        self.assertEqual(report["repaired_total_amounts"], 1)
        self.assertEqual(cleaned.loc[0, "TransactionID"], "TXN-1")
        self.assertEqual(cleaned.loc[0, "ServiceType"], "Printing (B&W)")
        self.assertEqual(cleaned.loc[0, "PaymentMethod"], "Cash")
        self.assertEqual(cleaned.loc[0, "TotalAmount"], 500)
        self.assertEqual(cleaned.loc[1, "PaymentMethod"], "Transfer")

    def test_merge_handles_zero_recorded_quantity(self) -> None:
        tx = pd.DataFrame(
            [
                {
                    "TransactionID": "TXN-1",
                    "Date": "2026-01-05",
                    "Time": "09:00:00",
                    "ServiceType": "Printing (B&W)",
                    "Quantity": 100,
                    "UnitPrice": 50,
                    "TotalAmount": 5000,
                    "PaymentMethod": "Cash",
                }
            ]
        )
        inv = pd.DataFrame(
            [
                {
                    "Date": "2026-01-05",
                    "ItemID": "ITM-01",
                    "ItemName": "A4 Paper (Sheets)",
                    "StartingStock": 1000,
                    "UsedQuantity": 120,
                    "RemainingStock": 880,
                    "UnitCost": 15.0,
                    "RestockedQuantity": 0,
                },
                {
                    "Date": "2026-01-05",
                    "ItemID": "ITM-05",
                    "ItemName": "Lamination Pouches",
                    "StartingStock": 500,
                    "UsedQuantity": 2,
                    "RemainingStock": 498,
                    "UnitCost": 80.0,
                    "RestockedQuantity": 0,
                },
            ]
        )
        tx_c, _ = clean_transactions(tx)
        inv_c, _ = clean_inventory_logs(inv)
        merged = merge_transactions_and_inventory(tx_c, inv_c)

        row_paper = merged.loc[merged["ItemID"] == "ITM-01"].iloc[0]
        row_lam = merged.loc[merged["ItemID"] == "ITM-05"].iloc[0]

        self.assertEqual(row_paper["Unit"], "sheets")
        self.assertEqual(row_paper["RecordedServiceQuantity"], 100)
        self.assertEqual(row_paper["UnaccountedUsage"], 20)
        self.assertEqual(row_paper["ZeroRecordedUsageFlag"], 0)
        self.assertAlmostEqual(row_paper["DiscrepancyRatio"], 1.2)
        self.assertAlmostEqual(row_paper["EstimatedLeakageCostNGN"], 300.0)

        self.assertEqual(row_lam["Unit"], "pouches")
        self.assertEqual(row_lam["RecordedServiceQuantity"], 0)
        self.assertEqual(row_lam["UnaccountedUsage"], 2)
        self.assertEqual(row_lam["ZeroRecordedUsageFlag"], 1)
        self.assertTrue(np.isnan(row_lam["DiscrepancyRatio"]))

    def test_student_finance_real_data_overdue_rule(self) -> None:
        raw = pd.DataFrame(
            [
                {
                    "StudentID": "stu-1",
                    "Name": "Ada Lovelace",
                    "Course": "AI & Machine Learning",
                    "TotalFee": 150000,
                    "DepositPaid": 50000,
                    "Balance": 999999,
                    "DueDate": "2026-05-01",
                    "LastPaymentDate": None,
                    "InstallmentsPaid": 0,
                    "PreviousOverdueCount": 1,
                    "AccessEligible": "no",
                },
                {
                    "StudentID": "stu-2",
                    "Name": "Grace Hopper",
                    "Course": "Cybersecurity",
                    "TotalFee": 100000,
                    "DepositPaid": 100000,
                    "Balance": 0,
                    "DueDate": "2026-05-01",
                    "LastPaymentDate": "2026-04-20",
                    "InstallmentsPaid": 2,
                    "PreviousOverdueCount": 0,
                    "AccessEligible": "yes",
                },
            ]
        )
        cleaned, report = clean_student_finance(raw)
        self.assertEqual(report["repaired_balances"], 1)
        featured = engineer_student_finance_features(cleaned, reference_date="2026-05-25")

        self.assertEqual(featured.loc[0, "Balance"], 100000)
        self.assertEqual(featured.loc[0, "IsCurrentlyOverdue"], 1)
        self.assertEqual(featured.loc[0, "WillDefaultWithin30Days"], 1)
        self.assertEqual(featured.loc[0, "AvgInstallmentAmount"], 0.0)
        self.assertEqual(featured.loc[1, "IsCurrentlyOverdue"], 0)
        self.assertEqual(featured.loc[1, "WillDefaultWithin30Days"], 0)
        self.assertAlmostEqual(featured.loc[1, "DepositRatio"], 1.0)

    def test_processed_datasets_and_sklearn_pipelines(self) -> None:
        merged = pd.read_csv(PROJECT_ROOT / "data" / "processed" / "merged_daily_operations.csv")
        stu = pd.read_csv(PROJECT_ROOT / "data" / "processed" / "cleaned_student_finance.csv")

        self.assertEqual(len(merged), 600)
        self.assertEqual(len(stu), 350)
        self.assertEqual(int(merged["ZeroRecordedUsageFlag"].sum()), 4)
        self.assertEqual(int(merged["DiscrepancyRatio"].isna().sum()), 4)
        self.assertIn("WillDefaultWithin30Days", stu.columns)
        self.assertIn("IsCurrentlyOverdue", stu.columns)

        # Verify leak-free train/test preprocessing fit on Student Finance
        raw_stu = pd.read_csv(PROJECT_ROOT / "data" / "raw" / "student_finance.csv")
        X_train, X_test, y_train, y_test = train_test_split(
            raw_stu.drop(columns=["DefaultedWithin30Days"]),
            raw_stu["DefaultedWithin30Days"],
            test_size=0.2,
            stratify=raw_stu["DefaultedWithin30Days"],
            random_state=42,
        )
        full_pipe = build_student_full_preprocessing_pipeline()
        X_train_t = full_pipe.fit_transform(X_train, y_train)
        X_test_t = full_pipe.transform(X_test)
        self.assertEqual(X_train_t.shape[0], len(X_train))
        self.assertEqual(X_test_t.shape[0], len(X_test))
        self.assertEqual(X_train_t.shape[1], X_test_t.shape[1])
        self.assertFalse(np.isnan(X_train_t).any())
        self.assertFalse(np.isnan(X_test_t).any())

        # Anomaly preprocessor must impute the 4 undefined-ratio rows cleanly
        anom_prep = build_anomaly_preprocessor()
        X_anom = anom_prep.fit_transform(merged)
        self.assertEqual(X_anom.shape[0], 600)
        self.assertFalse(np.isnan(X_anom).any())

        clust_prep = build_student_clustering_preprocessor()
        X_clust = clust_prep.fit_transform(stu)
        self.assertEqual(X_clust.shape[0], 350)
        self.assertFalse(np.isnan(X_clust).any())


if __name__ == "__main__":
    unittest.main()
