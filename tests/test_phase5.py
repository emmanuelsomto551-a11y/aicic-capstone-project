"""Phase 5 tests.  Run:  python -m unittest tests.test_phase5 -v

Unit tests need no trained artifacts.  Integration tests are skipped automatically if the
Phase 4 artifacts or processed data are missing.
"""
import json
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src.models.anomaly_explanations import explain_record, short_item_name, unit_from_name
from src.models.explainability import oof_grouped_permutation
from src.models.model_utils import MODELS_DIR, PROCESSED_DIR
from src.models.phase5_common import (check_data_drift, find_estimator, find_key, psi,
                                      wilson_interval)
from src.models.retrain import (TASKS, decide_promotion, load_registry, next_version,
                                run_retrain, save_registry)

HAVE_DATA = (PROCESSED_DIR / "cleaned_student_finance.csv").exists() and \
            (PROCESSED_DIR / "merged_daily_operations.csv").exists()
HAVE_MODELS = all((MODELS_DIR / t["artifact"]).exists() for t in TASKS.values())


class TestPromotionRule(unittest.TestCase):
    def test_equal_is_promoted(self):
        self.assertTrue(decide_promotion(0.63, 0.63, True, 0.02)[0])

    def test_small_drop_within_margin_is_promoted(self):
        self.assertTrue(decide_promotion(0.62, 0.63, True, 0.02)[0])

    def test_large_drop_is_rejected(self):
        ok, reason = decide_promotion(0.55, 0.63, True, 0.02)
        self.assertFalse(ok)
        self.assertIn("worse", reason)

    def test_lower_is_better_relative_margin(self):
        self.assertTrue(decide_promotion(11500, 11000, False, 0.05, "relative")[0])    # +4.5%
        self.assertFalse(decide_promotion(12000, 11000, False, 0.05, "relative")[0])   # +9%

    def test_missing_candidate_metric_keeps_active(self):
        self.assertFalse(decide_promotion(float("nan"), 0.6, True, 0.02)[0])
        self.assertFalse(decide_promotion(None, 0.6, True, 0.02)[0])

    def test_no_active_metric_promotes(self):
        self.assertTrue(decide_promotion(0.5, None, True, 0.02)[0])


class TestVersioning(unittest.TestCase):
    def test_next_version_counts_same_day(self):
        d = datetime(2026, 12, 10, tzinfo=timezone.utc)
        self.assertEqual(next_version([], d), "v20261210-1")
        self.assertEqual(next_version(["v20261210-1"], d), "v20261210-2")
        self.assertEqual(next_version(["v20261209-5"], d), "v20261210-1")

    def test_registry_round_trip(self):
        with tempfile.TemporaryDirectory() as t:
            p = Path(t) / "registry.json"
            self.assertEqual(load_registry(p)["models"], {})
            save_registry({"schema_version": 1, "models": {"m": {"active_version": "v1"}}}, p)
            self.assertEqual(load_registry(p)["models"]["m"]["active_version"], "v1")

    def test_rejected_candidate_leaves_active_untouched(self):
        """Full retrain flow with fake trainer/evaluators: candidate is worse -> rejected."""
        with tempfile.TemporaryDirectory() as t:
            models = Path(t) / "models"
            models.mkdir()
            art = TASKS["student"]["artifact"]
            (models / art).write_text("active-bytes")

            def train(tasks, quick, save, models_dir, charts_dir, report_dir):
                Path(models_dir).mkdir(parents=True, exist_ok=True)
                (Path(models_dir) / art).write_text("candidate-bytes")

            scores = iter([0.64, 0.50])              # bootstrap evaluation, then candidate
            ev = {"student": lambda p: {"roc_auc_cv_mean": next(scores)}}
            rep = run_retrain(["student"], models_dir=models, registry_path=models / "registry.json",
                              train_fn=train, evaluators=ev, fingerprint="test", write_report=False)
            d = rep["decisions"]["overdue_classifier"]
            self.assertFalse(d["promoted"])
            self.assertEqual((models / art).read_text(), "active-bytes")
            reg = load_registry(models / "registry.json")["models"]["overdue_classifier"]
            self.assertEqual(reg["active_version"], "v%s-1" % datetime.now(timezone.utc).strftime("%Y%m%d"))
            self.assertEqual([v["status"] for v in reg["versions"]], ["active", "rejected"])

    def test_better_candidate_is_promoted_and_copied(self):
        with tempfile.TemporaryDirectory() as t:
            models = Path(t) / "models"
            models.mkdir()
            art = TASKS["student"]["artifact"]
            (models / art).write_text("active-bytes")

            def train(tasks, quick, save, models_dir, charts_dir, report_dir):
                Path(models_dir).mkdir(parents=True, exist_ok=True)
                (Path(models_dir) / art).write_text("candidate-bytes")

            scores = iter([0.60, 0.66])
            rep = run_retrain(["student"], models_dir=models, registry_path=models / "registry.json",
                              train_fn=train, evaluators={"student": lambda p: {"roc_auc_cv_mean": next(scores)}},
                              fingerprint="test", write_report=False)
            self.assertTrue(rep["decisions"]["overdue_classifier"]["promoted"])
            self.assertEqual((models / art).read_text(), "candidate-bytes")

    def test_dry_run_changes_nothing(self):
        with tempfile.TemporaryDirectory() as t:
            models = Path(t) / "models"
            models.mkdir()
            art = TASKS["student"]["artifact"]
            (models / art).write_text("active-bytes")

            def train(tasks, quick, save, models_dir, charts_dir, report_dir):
                Path(models_dir).mkdir(parents=True, exist_ok=True)
                (Path(models_dir) / art).write_text("candidate-bytes")

            scores = iter([0.60, 0.66])
            run_retrain(["student"], dry_run=True, models_dir=models, registry_path=models / "registry.json",
                        train_fn=train, evaluators={"student": lambda p: {"roc_auc_cv_mean": next(scores)}},
                        fingerprint="test", write_report=False)
            self.assertEqual((models / art).read_text(), "active-bytes")


class TestExplanations(unittest.TestCase):
    def test_unit_and_name_parsing(self):
        self.assertEqual(unit_from_name("A4 Paper (Sheets)"), "sheets")
        self.assertEqual(short_item_name("A4 Paper (Sheets)"), "A4 Paper")
        self.assertEqual(unit_from_name("Thing"), "units")

    def test_sentence_contains_the_required_facts(self):
        s = explain_record("2026-03-02", "A4 Paper (Sheets)", 450, 620, 15.0, 0.31)
        for needle in ("02 Mar 2026", "450", "620", "170", "NGN 2,550", "0.310", "not proof of theft"):
            self.assertIn(needle, s)

    def test_negative_gap_is_not_described_as_loss(self):
        s = explain_record("2026-03-02", "A4 Paper (Sheets)", 450, 400, 15.0)
        self.assertIn("fewer", s)
        self.assertNotIn("unaccounted for", s)


class TestHelpers(unittest.TestCase):
    def test_wilson_interval_contains_point_estimate(self):
        lo, hi = wilson_interval(5, 7)
        self.assertLess(lo, 5 / 7)
        self.assertGreater(hi, 5 / 7)
        self.assertTrue(np.isnan(wilson_interval(0, 0)[0]))

    def test_find_helpers(self):
        class M:
            def decision_function(self): ...
        art = {"a": {"b": [1, M()]}, "item_stats": {"x": 1}}
        self.assertIsInstance(find_estimator(art, "decision_function"), M)
        self.assertEqual(find_key(art, "item_stats"), {"x": 1})
        self.assertIsNone(find_estimator({"a": 1}, "predict"))


class TestGroupedPermutation(unittest.TestCase):
    def test_informative_group_beats_noise_group(self):
        from sklearn.linear_model import LogisticRegression
        rng = np.random.default_rng(0)
        n = 300
        X = pd.DataFrame({"signal": rng.normal(size=n), "noise": rng.normal(size=n)})
        y = (X["signal"] + 0.3 * rng.normal(size=n) > 0).astype(int)
        res = oof_grouped_permutation(LogisticRegression(), X, y,
                                      groups={"signal": ["signal"], "noise": ["noise"]},
                                      n_repeats=2, n_perm=5).set_index("group")
        self.assertGreater(res.loc["signal", "mean_auc_drop"], 0.2)
        self.assertLess(abs(res.loc["noise", "mean_auc_drop"]), 0.05)


class TestDrift(unittest.TestCase):
    def test_identical_data_has_zero_psi(self):
        x = pd.Series(np.random.default_rng(0).normal(size=500))
        self.assertAlmostEqual(psi(x, x), 0.0, places=6)

    def test_shifted_data_is_flagged(self):
        rng = np.random.default_rng(1)
        base = pd.DataFrame({"a": rng.normal(0, 1, 800), "b": rng.integers(0, 4, 800)})
        new = pd.DataFrame({"a": rng.normal(1.5, 1, 800), "b": rng.integers(0, 4, 800)})
        res = check_data_drift(base, new, ["a", "b", "missing"]).set_index("column")
        self.assertEqual(res.loc["a", "status"], "significant shift")
        self.assertEqual(res.loc["b", "status"], "stable")          # discrete column, same law
        self.assertEqual(res.loc["missing", "status"], "missing")
        self.assertLess(res.loc["a", "ks_p"], 0.001)

    def test_discrete_columns_use_one_bin_per_value(self):
        base = pd.Series([0] * 50 + [1] * 50)
        self.assertGreater(psi(base, pd.Series([0] * 95 + [1] * 5)), 0.25)


class _FakeEngineer:
    """Minimal stateless stand-in for StudentFeatureTransformer (test only)."""
    def fit(self, X, y=None): return self
    def transform(self, X):
        return pd.DataFrame({"PreviousOverdueCount": X["PreviousOverdueCount"].to_numpy(float),
                             "BalanceRatio": ((X["TotalFee"] - X["DepositPaid"]) / X["TotalFee"]).to_numpy()})
    def get_params(self, deep=True): return {}
    def set_params(self, **p): return self


class TestStudentExplainer(unittest.TestCase):
    def _pipe_and_row(self, due_days):
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler
        from sklearn.base import BaseEstimator, TransformerMixin
        from sklearn.compose import ColumnTransformer

        class Eng(_FakeEngineer, BaseEstimator, TransformerMixin):
            pass
        rng = np.random.default_rng(3)
        n = 200
        raw = pd.DataFrame({
            "TotalFee": 100000.0, "DepositPaid": rng.uniform(0, 100000, n).round(-3),
            "InstallmentsPaid": rng.integers(0, 4, n), "PreviousOverdueCount": rng.integers(0, 4, n),
            "DueDate": pd.Timestamp("2026-09-20"), "LastPaymentDate": pd.Timestamp("2026-08-01"),
            "Course": "AI", "ReferenceDate": pd.Timestamp("2026-09-01")})
        y = (rng.random(n) < 0.15 + 0.12 * raw["PreviousOverdueCount"]).astype(int)
        pipe = Pipeline([("features", Eng()),
                         ("prep", ColumnTransformer([("num", StandardScaler(),
                                                      ["PreviousOverdueCount", "BalanceRatio"])],
                                                    verbose_feature_names_out=False)),
                         ("clf", LogisticRegression())]).fit(raw, y)
        row = raw.iloc[0].copy()
        row["DueDate"] = row["ReferenceDate"] + pd.Timedelta(days=due_days)
        return pipe, row

    def test_outside_horizon_gives_no_probability(self):
        from src.models.explainability import explain_student_record
        pipe, row = self._pipe_and_row(45)
        out = explain_student_record(row, pipe)
        self.assertFalse(out["in_horizon"])
        self.assertIsNone(out["probability"])
        self.assertIn("outside the 30-day horizon", out["sentence"])

    def test_contributions_add_up_to_model_log_odds(self):
        from src.models.explainability import explain_student_record
        pipe, row = self._pipe_and_row(10)
        out = explain_student_record(row, pipe)
        self.assertTrue(out["in_horizon"])
        total = out["intercept"] + sum(c["contribution_log_odds"] for c in out["contributions"])
        self.assertAlmostEqual(total, out["log_odds"], places=9)
        self.assertAlmostEqual(1 / (1 + np.exp(-total)), out["probability"], places=9)
        self.assertEqual({c["feature"] for c in out["contributions"]}, {"PreviousOverdueCount", "BalanceRatio"})
        self.assertIn("staff should verify", out["sentence"])

    def test_forbidden_columns_are_rejected(self):
        from src.models.explainability import explain_student_record
        pipe, row = self._pipe_and_row(10)
        r = row.copy()
        r["AccessEligible"] = "Yes"       # extra column is ignored, never reaches the model
        out = explain_student_record(r, pipe)
        self.assertTrue(out["in_horizon"])


@unittest.skipUnless(HAVE_DATA and HAVE_MODELS, "Phase 4 data/artifacts not present")
class TestIntegration(unittest.TestCase):
    def test_anomaly_table_columns_and_disclaimer(self):
        from src.models.anomaly_explanations import build_explanation_table
        flagged, scored = build_explanation_table()
        self.assertGreater(len(flagged), 0)
        for c in ("Date", "ItemName", "RecordedServiceQuantity", "UsedQuantity", "UnaccountedUsage",
                  "EstimatedLossNGN", "AnomalyScore", "Explanation"):
            self.assertIn(c, flagged.columns)
        self.assertTrue(flagged["Explanation"].str.contains("not proof of theft").all())
        self.assertTrue((flagged["AnomalyScore"].diff().dropna() <= 1e-12).all())   # sorted desc
        self.assertEqual(len(scored), len(pd.read_csv(PROCESSED_DIR / "merged_daily_operations.csv")))

    def test_insights_have_four_separate_parts_and_no_banned_claims(self):
        from src.models.insights import run_insights
        ins = run_insights(save=False)["insights"]
        self.assertEqual(len(ins), 5)
        banned = ("Web Development is the riskiest", "Colour Toner is the top", "high-cash days leak more")
        for d in ins:
            for k in ("observation", "evidence", "recommendation", "caveat"):
                self.assertTrue(d[k])
            self.assertTrue(d["recommendation"].startswith("Management decision"))
            for b in banned:
                self.assertNotIn(b, " ".join(d.values()))

    def test_student_explainer_on_real_artifact(self):
        from src.models.explainability import explain_student_record
        from src.models.model_utils import (STUDENT_RAW_INPUT_COLUMNS, load_student_frame,
                                            student_cohort)
        row = student_cohort(load_student_frame()).iloc[0][STUDENT_RAW_INPUT_COLUMNS]
        out = explain_student_record(row)
        self.assertTrue(out["in_horizon"])
        self.assertTrue(0.0 <= out["probability"] <= 1.0)

    def test_drift_check_on_identical_folder_is_stable(self):
        from src.models.retrain import run_drift_check
        self.assertEqual(run_drift_check(PROCESSED_DIR)["worst_status"], "stable")

    def test_registry_matches_flat_files_if_present(self):
        reg_path = MODELS_DIR / "registry.json"
        if not reg_path.exists():
            self.skipTest("registry not created yet; run python -m src.models.retrain")
        reg = json.loads(reg_path.read_text())
        for name, e in reg["models"].items():
            self.assertTrue(e["active_version"])
            vdir = MODELS_DIR / next(v["path"] for v in e["versions"] if v["version"] == e["active_version"])
            self.assertEqual((vdir / e["artifact"]).read_bytes(), (MODELS_DIR / e["artifact"]).read_bytes())


if __name__ == "__main__":
    unittest.main()
