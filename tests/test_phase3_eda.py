"""Unit tests for Phase 3 EDA calculations, statistical tests, and chart exports."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import unittest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.phase3_eda import (
    REPORT_DIR,
    compute_operational_questions,
    load_processed_datasets,
    run_phase3,
)


class TestPhase3EDA(unittest.TestCase):
    def test_operational_questions_and_charts(self) -> None:
        tx, merged, stu = load_processed_datasets()
        eda = compute_operational_questions(tx, merged, stu)

        self.assertEqual(len(eda["daily_rev"]), 120)
        self.assertEqual(len(eda["dow_summary"]), 6)
        self.assertEqual(len(eda["service_summary"]), 5)
        self.assertEqual(len(eda["item_discrepancy"]), 5)
        self.assertEqual(eda["cohort_30d"]["n"], 234)
        self.assertEqual(eda["cohort_30d"]["default_count"], 108)
        self.assertLess(eda["cohort_30d"]["tests"]["prior_overdue_p"], 0.05)
        self.assertGreater(eda["weekday_tests"]["kruskal_p"], 0.05)
        self.assertGreater(eda["hourly_uniform_test"]["p"], 0.05)

        # Computed truncation audit & normal-day variation checks
        trunc = eda["toner_truncation_audit"]
        self.assertGreater(trunc["total_truncation_diff_ngn"], 16000.0)
        self.assertEqual(trunc["normal_outside_0_to_3_count"], 0)
        self.assertEqual(trunc["normal_unaccounted_min"], 0)
        self.assertEqual(trunc["normal_unaccounted_max"], 3)

        # Split between routine variation (SyntheticAnomaly=0) and 12 anomalies (=1)
        split = eda["anomaly_cost_split"]
        self.assertEqual(split["routine_variation_rows"], 588)
        self.assertEqual(split["injected_anomaly_rows"], 12)
        self.assertAlmostEqual(
            split["routine_variation_cost_ngn"] + split["injected_anomaly_cost_ngn"],
            180800.0,
        )

        # Theoretical oracle AUC ceiling check
        oracle = eda["oracle_ceiling"]
        self.assertGreater(oracle["oracle_auc_all_350"], 0.75)
        self.assertLess(oracle["oracle_auc_due_30d"], 0.70)

        self.assertAlmostEqual(float(eda["service_summary"]["TotalRevenue"].sum()), 6627430.0)
        self.assertAlmostEqual(float(eda["item_discrepancy"]["EstimatedLeakageCostNGN"].sum()), 180800.0)

        summary = run_phase3()
        self.assertEqual(len(summary["charts_generated"]), 6)
        for rel_path in summary["charts_generated"]:
            chart_file = PROJECT_ROOT / rel_path
            self.assertTrue(chart_file.exists(), f"Missing chart: {chart_file}")
            self.assertGreater(chart_file.stat().st_size, 10_000)

        summary_file = REPORT_DIR / "phase3_eda_summary.json"
        self.assertTrue(summary_file.exists())
        parsed = json.loads(summary_file.read_text(encoding="utf-8"))
        self.assertEqual(parsed["currency"], "NGN")
        self.assertEqual(parsed["student_finance_highlights"]["due_within_30d_cohort"]["n"], 234)


if __name__ == "__main__":
    unittest.main()
