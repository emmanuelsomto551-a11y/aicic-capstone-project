"""Unit tests for Phase 4: leakage guards, oracle ceiling, CV sanity, anomaly rule facts,
forecast chronology / lag rules, segmentation and model-artifact round trips.

Artifacts are written to temporary folders, so running the tests never touches models/ or charts/.
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models import anomaly_detection as ad
from src.models import evaluation as ev
from src.models import forecasting as fc
from src.models import segmentation as sg
from src.models import student_risk as sr
from src.models.model_utils import (
    FORBIDDEN_PREDICTOR_COLUMNS,
    STUDENT_RAW_INPUT_COLUMNS,
    assert_no_forbidden_columns,
    load_artifact,
    load_student_frame,
    split_student_xy,
    student_cohort,
)
from src.models.run_phase4 import run_phase4

warnings.filterwarnings("ignore")


class TestLeakageGuards(unittest.TestCase):
    def test_guard_raises_on_forbidden_columns(self) -> None:
        for bad in ("AccessEligible", "DefaultedWithin30Days", "WillDefaultWithin30Days", "IsCurrentlyOverdue", "TotalPaid", "SyntheticAnomaly"):
            with self.assertRaises(AssertionError):
                assert_no_forbidden_columns(["TotalFee", bad])

    def test_no_model_sees_forbidden_columns(self) -> None:
        assert_no_forbidden_columns(STUDENT_RAW_INPUT_COLUMNS)
        for spec in sr.candidate_specs():
            assert_no_forbidden_columns(sr.predictor_columns(spec), spec.key)
        assert_no_forbidden_columns(sg.SEGMENT_FEATURES)
        assert_no_forbidden_columns(ad.EXTENDED_FEATURES)
        X, _ = split_student_xy(student_cohort(load_student_frame()))
        self.assertEqual(sorted(X.columns), sorted(STUDENT_RAW_INPUT_COLUMNS))
        self.assertFalse(set(X.columns) & FORBIDDEN_PREDICTOR_COLUMNS)


class TestStudentRisk(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.stu = load_student_frame()
        cls.cohort = student_cohort(cls.stu)
        cls.X, cls.y = split_student_xy(cls.cohort)

    def test_oracle_reproduces_phase3_ceilings(self) -> None:
        o = ev.oracle_auc(self.stu, self.cohort)
        self.assertAlmostEqual(o["oracle_auc_all_350"], 0.8090, places=3)
        self.assertAlmostEqual(o["oracle_auc_due_30d"], 0.6332, places=3)
        self.assertEqual(len(self.cohort), 234)
        self.assertEqual(int(self.y.sum()), 108)

    def test_two_feature_model_tracks_oracle_and_dummy_is_chance(self) -> None:
        specs = {s.key: s for s in sr.candidate_specs(include_xgboost=False)}
        res = ev.cross_validate_classifier(sr.make_estimator(specs["logreg_2feat"]), self.X, self.y, n_repeats=2)
        auc = res["summary"]["roc_auc"]["mean"]
        oracle = ev.oracle_auc(self.stu, self.cohort)["oracle_auc_due_30d"]
        self.assertGreater(auc, 0.5)
        self.assertLess(auc, oracle + 0.07, "AUC far above the generator ceiling suggests leakage")
        dummy = ev.cross_validate_classifier(sr.make_estimator(specs["dummy"]), self.X, self.y, n_repeats=1)
        self.assertAlmostEqual(dummy["summary"]["roc_auc"]["mean"], 0.5, places=6)

    def test_shuffled_labels_fall_to_chance(self) -> None:
        spec = next(s for s in sr.candidate_specs() if s.key == "logreg__reduced__nodud")
        out = ev.shuffled_label_check(sr.make_estimator(spec), self.X, self.y, n_shuffles=3)
        self.assertTrue(0.40 <= out["shuffled_auc_mean"] <= 0.62, out)

    def test_dud_cliff_in_reference_population(self) -> None:
        """On all 350 students DaysUntilDue hands the model the 30-day cliff for free."""
        X, y = split_student_xy(self.stu)
        by = {s.key: s for s in sr.candidate_specs(include_xgboost=False)}
        with_dud = ev.cross_validate_classifier(sr.make_estimator(by["rf__reduced__dud"]), X, y, n_repeats=1)["summary"]["roc_auc"]["mean"]
        no_dud = ev.cross_validate_classifier(sr.make_estimator(by["rf__reduced__nodud"]), X, y, n_repeats=1)["summary"]["roc_auc"]["mean"]
        self.assertGreater(with_dud, no_dud + 0.10)

    def test_artifact_round_trip_and_metadata(self) -> None:
        keys = ["dummy", "logreg_2feat", "logreg_l1__reduced__nodud", "logreg__reduced__nodud"]
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            out = sr.run_student_risk(n_repeats=1, models_dir=tmp / "m", charts_dir=tmp / "c", report_dir=tmp / "r", candidate_keys=keys)
            model, meta = load_artifact(sr.ARTIFACT_NAME, tmp / "m")
            proba = model.predict_proba(self.X.head(5))[:, 1]
            self.assertEqual(proba.shape, (5,))
            self.assertTrue(((proba >= 0) & (proba <= 1)).all())
            self.assertEqual(meta["horizon_days"], 30)
            self.assertEqual(meta["required_input_columns"], STUDENT_RAW_INPUT_COLUMNS)
            assert_no_forbidden_columns(meta["predictor_columns"])
            self.assertIn("ReferenceDate", meta["required_input_columns"])
            self.assertTrue((tmp / "c" / "overdue_model_comparison.png").exists())
            self.assertTrue((tmp / "r" / "student_risk_cv_results.csv").exists())
            self.assertFalse(out["checks"]["leakage_warning"])
            self.assertTrue(out["checks"]["shuffled_auc_near_chance"])
            kept = out["l1_selected_features"]["kept_features"]
            self.assertIn("num__PreviousOverdueCount", kept)

    def test_missing_reference_date_is_an_error_not_a_silent_today(self) -> None:
        spec = next(s for s in sr.candidate_specs() if s.key == "logreg_2feat")
        model = sr.make_estimator(spec).fit(self.X, self.y)
        broken = self.X.head(3).drop(columns=["ReferenceDate"])
        with self.assertRaises(ValueError):
            model.predict_proba(broken)


class TestAnomalyDetection(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = tempfile.TemporaryDirectory()
        t = Path(cls.tmp.name)
        cls.out = ad.run_anomaly_detection(n_seeds=2, models_dir=t / "m", charts_dir=t / "c", report_dir=t / "r")
        cls.t = t

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tmp.cleanup()

    def test_rule_baseline_confusion_is_computed_from_data(self) -> None:
        rc = self.out["rule_confusion"]
        self.assertEqual(rc["tp"] + rc["fn"], 12)
        self.assertEqual((rc["tp"], rc["fp"], rc["fn"]), (12, 0, 0))
        self.assertLessEqual(self.out["normal_unaccounted_range"][1], 3)
        self.assertGreaterEqual(self.out["anomaly_unaccounted_range"][0], 30)

    def test_ratio_rule_is_weak_because_of_small_denominators(self) -> None:
        rp = self.out["rule_pct_confusion"]
        self.assertGreater(rp["fp"], 20)

    def test_isolation_forest_finds_injected_anomalies(self) -> None:
        m = self.out["final_model_metrics"]
        self.assertGreaterEqual(m["recall"], 0.75)
        self.assertGreaterEqual(m["precision_at_k"], 0.75)
        self.assertEqual(m["n_flagged"], 12)  # contamination 0.02 x 600

    def test_artifact_scores_single_records_and_rejects_unknown_items(self) -> None:
        art, meta = load_artifact(ad.ARTIFACT_NAME, self.t / "m")
        rows = pd.DataFrame(
            [
                {"ItemID": "ITM-01", "UsedQuantity": 740, "RecordedServiceQuantity": 738, "UnitCost": 15.0},
                {"ItemID": "ITM-01", "UsedQuantity": 840, "RecordedServiceQuantity": 740, "UnitCost": 15.0},
            ]
        )
        scored = ad.score_item_days(art, rows)
        self.assertEqual(list(scored["IsAnomaly"]), [0, 1])
        self.assertGreater(scored.loc[1, "AnomalyScore"], scored.loc[0, "AnomalyScore"])
        self.assertAlmostEqual(scored.loc[1, "EstimatedDiscrepancyCostNGN"], 1500.0)
        with self.assertRaises(ValueError):
            ad.score_item_days(art, rows.assign(ItemID="ITM-99"))
        self.assertIn("not proof", meta["flag_meaning"])

    def test_synthetic_label_never_in_features(self) -> None:
        self.assertNotIn("SyntheticAnomaly", ad.CORE_FEATURES + ad.EXTENDED_FEATURES)
        self.assertEqual(ad.REQUIRED_INPUT_COLUMNS, ["ItemID", "UsedQuantity", "RecordedServiceQuantity", "UnitCost"])


class TestForecasting(unittest.TestCase):
    def test_fold_origins_are_chronological_and_complete(self) -> None:
        self.assertEqual(fc.expanding_window_origins(120), [64, 78, 92, 106])

    def test_backtest_never_trains_on_the_future(self) -> None:
        series = fc.load_series("revenue")
        seen = []

        def spy(train, future):
            seen.append((train.index.max(), future.min(), len(future)))
            return np.full(len(future), train.mean())

        metrics, _ = fc.backtest(series, {"spy": spy})
        self.assertEqual(len(seen), 4)
        for train_end, test_start, n in seen:
            self.assertLess(train_end, test_start)
            self.assertEqual(n, 14)
        self.assertTrue((metrics["error"] == "").all())

    def test_lag_features_never_touch_the_forecast_window(self) -> None:
        values = np.arange(100, dtype=float)
        ext = np.concatenate([values, np.full(14, np.nan)])
        fut_pos = np.arange(100, 114)
        ok = fc.lag_features(ext, fut_pos, lag=14)  # lag >= horizon -> only known values
        self.assertFalse(ok.isna().any().any())
        bad = fc.lag_features(ext, fut_pos, lag=7)  # lag < horizon -> would read unknown future slots
        self.assertTrue(bad.isna().any().any())

    def test_sundays_are_skipped(self) -> None:
        days = fc.next_operating_days(pd.Timestamp("2026-05-23"), 14)  # a Saturday
        self.assertEqual(len(days), 14)
        self.assertTrue((days.dayofweek != 6).all())
        self.assertEqual(days[0], pd.Timestamp("2026-05-25"))

    def test_baselines_run_and_artifact_serves_forecasts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            out = fc.run_forecasting(models_dir=tmp / "m", charts_dir=tmp / "c", report_dir=tmp / "r", include_prophet=False)
            table = out["backtest_revenue"]
            self.assertTrue({"global_mean", "seasonal_naive", "moving_average_6", "rf_calendar_lag"} <= set(table["model"]))
            self.assertTrue(table["mae_mean"].notna().all())
            art, meta = load_artifact(fc.ARTIFACT_NAME, tmp / "m")
            for method in ("global_mean", "moving_average_6", "seasonal_naive"):
                f = fc.forecast_from_artifact(art, 30, method)
                self.assertEqual(len(f), 30)
                self.assertTrue(np.isfinite(f["forecast"]).all())
            self.assertTrue((tmp / "c" / "prophet_sales_forecast.png").exists())

    @unittest.skipIf(fc.Prophet is None, "prophet is not installed")
    def test_prophet_forecast_shape(self) -> None:
        series = fc.load_series("revenue")
        pred = fc.fc_prophet(series.iloc[:100], series.index[100:114])
        self.assertEqual(pred.shape, (14,))
        self.assertTrue(np.isfinite(pred).all())


class TestSegmentation(unittest.TestCase):
    def test_features_and_artifact(self) -> None:
        self.assertNotIn("DepositRatio", sg.SEGMENT_FEATURES)  # exact complement of BalanceRatio
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            out = sg.run_segmentation(n_boot=3, models_dir=tmp / "m", charts_dir=tmp / "c", report_dir=tmp / "r")
            self.assertTrue(3 <= out["k_star"] <= 8)
            prof = out["profile"]
            self.assertEqual(int(prof["n_students"].sum()), 350)
            self.assertEqual(int(prof["cohort_n"].sum()), 234)
            pipe, meta = load_artifact(sg.ARTIFACT_NAME, tmp / "m")
            stu = load_student_frame()
            labels = pipe.predict(stu)
            self.assertEqual(len(labels), 350)
            self.assertEqual(sorted(set(labels)), list(range(out["k_star"])))
            self.assertEqual(meta["dropped_features"].keys(), {"DepositRatio"})
            self.assertTrue((tmp / "c" / "student_clusters.png").exists())


class TestRunnerSummary(unittest.TestCase):
    def test_runner_writes_json_summary_and_models(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            summary = run_phase4(tasks=["anomaly", "segment", "forecast"], quick=True, models_dir=tmp / "m", charts_dir=tmp / "c", report_dir=tmp / "r")
            self.assertIn("anomaly_detection", summary)
            parsed = json.loads((tmp / "r" / "phase4_model_summary.json").read_text(encoding="utf-8"))
            self.assertIn("libraries", parsed)
            self.assertIn("synthetic_data_notice", parsed)
            for name in ("inventory_isolation_forest", "sales_forecaster_prophet", "student_kmeans_cluster"):
                self.assertTrue((tmp / "m" / f"{name}.joblib").exists(), name)
                self.assertTrue((tmp / "m" / f"{name}.meta.json").exists(), name)


if __name__ == "__main__":
    unittest.main()
