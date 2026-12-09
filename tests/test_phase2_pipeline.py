"""Unit tests for Phase 2 cleaning, merging, feature engineering, and pipelines."""

from __future__ import annotations

import importlib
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
    StudentFeatureTransformer,
    build_anomaly_preprocessor,
    build_student_clustering_preprocessor,
    build_student_full_preprocessing_pipeline,
)


class TestPhase2Pipeline(unittest.TestCase):
    def test_generate_datasets_import_has_no_side_effect(self) -> None:
        raw_tx_path = PROJECT_ROOT / "data" / "raw" / "transactions.csv"
        mtime_before = raw_tx_path.stat().st_mtime_ns
        mod = importlib.import_module("src.data.generate_datasets")
        importlib.reload(mod)
        mtime_after = raw_tx_path.stat().st_mtime_ns
        self.assertEqual(mtime_before, mtime_after)
        self.assertTrue(callable(getattr(mod, "main", None)))

    def test_clean_transactions_and_inventory_preserve_mismatches(self) -> None:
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
        self.assertAlmostEqual(cleaned.loc[0, "TotalAmountMismatch"], 499.0)
        self.assertAlmostEqual(cleaned.loc[1, "TotalAmountMismatch"], 0.0)
        self.assertEqual(cleaned.loc[1, "PaymentMethod"], "Transfer")

        dirty_inv = pd.DataFrame(
            [
                {
                    "Date": "2026-01-05",
                    "ItemID": "ITM-01",
                    "ItemName": "A4 Paper (Sheets)",
                    "StartingStock": 1000,
                    "UsedQuantity": 100,
                    "RemainingStock": 880,  # 20 sheets discrepancy vs expected 900
                    "UnitCost": 15.0,
                    "RestockedQuantity": 0,
                }
            ]
        )
        cleaned_inv, inv_rep = clean_inventory_logs(dirty_inv)
        self.assertEqual(inv_rep["repaired_remaining_stock"], 1)
        self.assertEqual(cleaned_inv.loc[0, "RemainingStock"], 900)
        self.assertAlmostEqual(cleaned_inv.loc[0, "RemainingStockMismatch"], -20.0)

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

    def test_missing_reference_date_raises_value_error(self) -> None:
        raw_no_obs = pd.DataFrame(
            [
                {
                    "StudentID": "STU-1",
                    "Name": "Test Student",
                    "Course": "Cybersecurity",
                    "TotalFee": 100000,
                    "DepositPaid": 50000,
                    "Balance": 50000,
                    "DueDate": "2026-06-01",
                    "LastPaymentDate": "2026-05-01",
                    "InstallmentsPaid": 1,
                    "PreviousOverdueCount": 0,
                    "AccessEligible": "Yes",
                }
            ]
        )
        cleaned, _ = clean_student_finance(raw_no_obs)
        with self.assertRaises(ValueError):
            engineer_student_finance_features(cleaned)

        transformer = StudentFeatureTransformer()
        with self.assertRaises(ValueError):
            transformer.transform(cleaned)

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
        self.assertIn("RemainingStockMismatch", merged.columns)
        self.assertEqual(int(merged["ZeroRecordedUsageFlag"].sum()), 4)
        self.assertEqual(int(merged["DiscrepancyRatio"].isna().sum()), 4)
        self.assertIn("WillDefaultWithin30Days", stu.columns)
        self.assertIn("IsCurrentlyOverdue", stu.columns)

        # Verify leak-free train/test preprocessing fit on Student Finance (full & reduced sets)
        raw_stu = pd.read_csv(PROJECT_ROOT / "data" / "raw" / "student_finance.csv")
        X_train, X_test, y_train, y_test = train_test_split(
            raw_stu.drop(columns=["DefaultedWithin30Days"]),
            raw_stu["DefaultedWithin30Days"],
            test_size=0.2,
            stratify=raw_stu["DefaultedWithin30Days"],
            random_state=42,
        )
        for fs in ("full", "reduced", "two_feature"):
            for inc_due in (True, False):
                pipe = build_student_full_preprocessing_pipeline(
                    feature_set=fs, include_days_until_due=inc_due
                )
                Xt_tr = pipe.fit_transform(X_train, y_train)
                Xt_te = pipe.transform(X_test)
                self.assertEqual(Xt_tr.shape[0], len(X_train))
                self.assertEqual(Xt_te.shape[0], len(X_test))
                self.assertEqual(Xt_tr.shape[1], Xt_te.shape[1])
                if fs == "two_feature":
                    self.assertEqual(Xt_tr.shape[1], 2)
                self.assertFalse(np.isnan(Xt_tr).any())
                self.assertFalse(np.isnan(Xt_te).any())

        # Anomaly preprocessor (9 numeric + 5 one-hot ItemID + missing indicator for DiscrepancyRatio)
        anom_prep = build_anomaly_preprocessor(use_ngn_features=False)
        X_anom = anom_prep.fit_transform(merged)
        self.assertEqual(X_anom.shape[0], 600)
        self.assertFalse(np.isnan(X_anom).any())

        anom_ngn_prep = build_anomaly_preprocessor(use_ngn_features=True)
        X_anom_ngn = anom_ngn_prep.fit_transform(merged)
        self.assertEqual(X_anom_ngn.shape[0], 600)
        self.assertFalse(np.isnan(X_anom_ngn).any())

        # Clustering preprocessor includes HasMadePayment + add_indicator=True (without DepositRatio)
        clust_prep = build_student_clustering_preprocessor()
        X_clust = clust_prep.fit_transform(stu)
        self.assertEqual(X_clust.shape, (350, 6))
        self.assertFalse(np.isnan(X_clust).any())


if __name__ == "__main__":
    unittest.main()
