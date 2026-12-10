"""Phase 6 tests: auth, validation, predictions, background tasks, database. Run: python -m unittest tests.test_phase6_api -v"""
import datetime as dt
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

_TMP = tempfile.TemporaryDirectory()
os.environ.update({  # set BEFORE importing the app; the real .env / real database are never touched
    "JWT_SECRET_KEY": "test-secret-" + "k" * 40,
    "DATABASE_PATH": str(Path(_TMP.name) / "test.db"),
    "ADMIN_USERNAME": "admin_test", "ADMIN_PASSWORD": "admin-pass-123",
    "STAFF_USERNAME": "staff_test", "STAFF_PASSWORD": "staff-pass-123",
})

from fastapi.testclient import TestClient  # noqa: E402

from api import auth, config, db  # noqa: E402
from api.main import app  # noqa: E402

MODELS = config.PROJECT_ROOT / "models"
HAVE_MODELS = all((MODELS / f).exists() for f in (
    "overdue_classifier_pipeline.joblib", "inventory_isolation_forest.joblib", "sales_forecaster_prophet.joblib"))

IN_WINDOW = dict(total_fee=150000, deposit_paid=60000, installments_paid=2, previous_overdue_count=1,
                 due_date="2026-10-05", last_payment_date="2026-09-01", course="AI & Machine Learning",
                 reference_date="2026-09-20", student_id="STU-900", student_name="Test Student")


def tearDownModule():
    _TMP.cleanup()


class ApiTestCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ctx = TestClient(app)
        cls.client = cls.ctx.__enter__()  # runs the lifespan: creates tables and seed users
        cls.staff = cls._token("staff_test", "staff-pass-123")
        cls.admin = cls._token("admin_test", "admin-pass-123")

    @classmethod
    def tearDownClass(cls):
        cls.ctx.__exit__(None, None, None)

    @classmethod
    def _token(cls, user, pwd):
        r = cls.client.post("/token", data={"username": user, "password": pwd})
        assert r.status_code == 200, r.text
        return r.json()["access_token"]

    def h(self, token=None):
        return {"Authorization": f"Bearer {token or self.staff}"}


class TestAuth(ApiTestCase):
    def test_no_token_is_401(self):
        for method, path in (("get", "/forecast_sales"), ("post", "/predict_overdue"), ("post", "/detect_anomaly"),
                             ("get", "/students"), ("get", "/transactions")):
            r = getattr(self.client, method)(path)
            self.assertEqual(r.status_code, 401, path)

    def test_bad_and_tampered_tokens_are_401(self):
        self.assertEqual(self.client.get("/students", headers=self.h("not.a.jwt")).status_code, 401)
        tampered = self.staff[:-3] + ("AAA" if not self.staff.endswith("AAA") else "BBB")
        self.assertEqual(self.client.get("/students", headers=self.h(tampered)).status_code, 401)

    def test_expired_token_is_401(self):
        expired = auth.create_access_token("staff_test", "staff", expires_minutes=-1)
        self.assertEqual(self.client.get("/students", headers=self.h(expired)).status_code, 401)

    def test_wrong_password_is_401(self):
        r = self.client.post("/token", data={"username": "staff_test", "password": "wrong"})
        self.assertEqual(r.status_code, 401)

    def test_unknown_user_with_valid_signature_is_401(self):
        ghost = auth.create_access_token("ghost", "staff")
        self.assertEqual(self.client.get("/students", headers=self.h(ghost)).status_code, 401)

    def test_password_hash_roundtrip(self):
        stored = auth.hash_password("s3cret-pass", iterations=1000)
        self.assertTrue(auth.verify_password("s3cret-pass", stored))
        self.assertFalse(auth.verify_password("other", stored))
        self.assertNotIn("s3cret-pass", stored)

    def test_audit_log_is_admin_only(self):
        self.assertEqual(self.client.get("/audit_log", headers=self.h(self.staff)).status_code, 403)
        self.assertEqual(self.client.get("/audit_log", headers=self.h(self.admin)).status_code, 200)


class TestValidation(ApiTestCase):
    def test_risk_request_validation(self):
        bad = [
            {**IN_WINDOW, "deposit_paid": 999999},                 # deposit > fee
            {**IN_WINDOW, "total_fee": -5},                        # negative fee
            {**IN_WINDOW, "previous_overdue_count": -1},
            {**IN_WINDOW, "last_payment_date": "2026-12-01"},      # after reference date
            {**IN_WINDOW, "surprise_field": 1},                    # extra field forbidden
        ]
        for payload in bad:
            self.assertEqual(self.client.post("/predict_overdue", json=payload, headers=self.h()).status_code, 422)
        no_ref = {k: v for k, v in IN_WINDOW.items() if k != "reference_date"}
        self.assertEqual(self.client.post("/predict_overdue", json=no_ref, headers=self.h()).status_code, 422)

    def test_forecast_days_bounds(self):
        for d in (0, 31, -1):
            self.assertEqual(self.client.get("/forecast_sales", params={"days": d}, headers=self.h()).status_code, 422)

    def test_anomaly_request_validation(self):
        r = self.client.post("/detect_anomaly", headers=self.h(), json={
            "item_id": "ITM-01", "used_quantity": -3, "recorded_service_quantity": 10, "unit_cost": 15})
        self.assertEqual(r.status_code, 422)

    def test_inventory_used_cannot_exceed_available(self):
        r = self.client.post("/inventory_logs", headers=self.h(), json={
            "item_id": "T-1", "item_name": "Test item", "starting_stock": 10, "used_quantity": 50, "unit_cost": 5})
        self.assertEqual(r.status_code, 422)


class TestBusinessData(ApiTestCase):
    def test_transaction_total_is_computed_server_side(self):
        r = self.client.post("/transactions", headers=self.h(), json={
            "service_type": "Photocopying", "quantity": 10, "payment_method": "Cash", "date": "2026-09-01"})
        self.assertEqual(r.status_code, 201)
        self.assertEqual(r.json()["total_amount"], 300.0)
        s = self.client.get("/transactions/daily_summary", params={"date": "2026-09-01"}, headers=self.h()).json()
        self.assertEqual(s["cash_revenue"], 300.0)

    def test_unknown_service_rejected(self):
        r = self.client.post("/transactions", headers=self.h(), json={
            "service_type": "Free Money", "quantity": 1, "payment_method": "Cash"})
        self.assertEqual(r.status_code, 422)

    def test_stock_levels_and_duplicate_log(self):
        body = {"date": "2026-09-02", "item_id": "T-9", "item_name": "Test Pouches", "starting_stock": 100,
                "used_quantity": 10, "unit_cost": 80}
        self.assertEqual(self.client.post("/inventory_logs", headers=self.h(), json=body).status_code, 201)
        self.assertEqual(self.client.post("/inventory_logs", headers=self.h(), json=body).status_code, 409)
        levels = {x["item_id"]: x for x in self.client.get("/inventory/stock_levels", headers=self.h()).json()}
        self.assertEqual(levels["T-9"]["remaining_stock"], 90)

    def test_student_payment_flow(self):
        r = self.client.post("/students", headers=self.h(), json={
            "name": "Pay Tester", "course": "Data Analytics", "total_fee": 100000, "deposit_paid": 40000,
            "due_date": "2026-10-30"})
        self.assertEqual(r.status_code, 201)
        sid = r.json()["student_id"]
        over = self.client.post("/payments", headers=self.h(), json={"student_id": sid, "amount": 70000})
        self.assertEqual(over.status_code, 400)
        ok = self.client.post("/payments", headers=self.h(), json={"student_id": sid, "amount": 60000})
        self.assertEqual(ok.status_code, 201)
        self.assertEqual(ok.json()["new_balance"], 0)
        self.assertTrue(ok.json()["access_eligible"])  # stated policy: fully paid => eligible
        self.assertEqual(self.client.post("/payments", headers=self.h(),
                                          json={"student_id": "NOPE-1", "amount": 5}).status_code, 404)

    def test_search_is_injection_safe(self):
        r = self.client.get("/students", params={"search": "' OR 1=1 --"}, headers=self.h())
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json(), [])
        self.assertIn("students", [t for t in db.ALL_TABLES])  # table still exists
        self.assertGreaterEqual(db.count_rows("students"), 0)

    def test_chart_whitelist(self):
        self.assertEqual(self.client.get("/charts/..%2F.env", headers=self.h()).status_code, 404)
        self.assertEqual(self.client.get("/charts/secret.png", headers=self.h()).status_code, 404)


@unittest.skipUnless(HAVE_MODELS, "trained models not found in models/ (run Phase 4 first)")
class TestModelEndpoints(ApiTestCase):
    def test_in_window_prediction(self):
        r = self.client.post("/predict_overdue", json=IN_WINDOW, headers=self.h())
        self.assertEqual(r.status_code, 200, r.text)
        b = r.json()
        self.assertEqual(b["status"], "scored")
        self.assertTrue(0.0 <= b["probability"] <= 1.0)
        self.assertIn(b["risk_label"], {"Low", "Medium", "High"})
        self.assertTrue(b["within_horizon"])
        self.assertEqual(b["days_until_due"], 15)

    def test_outside_horizon_gets_no_probability(self):
        r = self.client.post("/predict_overdue", headers=self.h(),
                             json={**IN_WINDOW, "due_date": "2026-12-31"})
        b = r.json()
        self.assertEqual(r.status_code, 200)
        self.assertEqual(b["status"], "outside_horizon")
        self.assertIsNone(b["probability"])
        self.assertFalse(b["within_horizon"])

    def test_paid_up_student_not_scored(self):
        r = self.client.post("/predict_overdue", headers=self.h(),
                             json={**IN_WINDOW, "deposit_paid": 150000})
        self.assertEqual(r.json()["status"], "no_balance")

    def test_background_tasks_write_audit_and_reminder(self):
        with mock.patch.dict(os.environ, {"RISK_LOW_THRESHOLD": "0.00001", "RISK_HIGH_THRESHOLD": "0.0001"}):
            r = self.client.post("/predict_overdue", json=IN_WINDOW, headers=self.h())
        self.assertEqual(r.json()["risk_label"], "High")
        self.assertTrue(r.json()["reminder_queued"])
        actions = {a["action"] for a in self.client.get("/audit_log", headers=self.h(self.admin)).json()}
        self.assertIn("predict_overdue", actions)
        self.assertIn("reminder_simulated", actions)

    def _known_item(self):
        import joblib
        from src.models.phase5_common import find_key
        return sorted(find_key(joblib.load(MODELS / "inventory_isolation_forest.joblib"), "item_stats"))[0]

    def test_anomaly_detection(self):
        item = self._known_item()
        r = self.client.post("/detect_anomaly", headers=self.h(), json={
            "item_id": item, "used_quantity": 600, "recorded_service_quantity": 100, "unit_cost": 15})
        self.assertEqual(r.status_code, 200, r.text)
        b = r.json()
        self.assertEqual(b["unaccounted_usage"], 500)
        self.assertTrue(b["rule_flag"])
        self.assertIsInstance(b["anomaly_score"], float)
        self.assertIn("human check", b["explanation"])
        alerts = self.client.get("/anomaly_alerts", headers=self.h()).json()
        self.assertTrue(any(a["subject"] == item for a in alerts))

    def test_unknown_item_is_422(self):
        r = self.client.post("/detect_anomaly", headers=self.h(), json={
            "item_id": "ZZZ-99", "used_quantity": 10, "recorded_service_quantity": 5, "unit_cost": 15})
        self.assertEqual(r.status_code, 422)

    def test_forecast(self):
        r = self.client.get("/forecast_sales", params={"days": 14}, headers=self.h())
        self.assertEqual(r.status_code, 200, r.text)
        b = r.json()
        self.assertEqual(len(b["forecast"]), 14)
        dates = [p["date"] for p in b["forecast"]]
        self.assertEqual(dates, sorted(dates))
        self.assertTrue(all(p["predicted_revenue_ngn"] >= 0 for p in b["forecast"]))
        self.assertGreater(dt.date.fromisoformat(dates[0]), dt.date.fromisoformat(b["training_end_date"]))
        print(f"\n[forecast method in use: {b['method']}]")


if __name__ == "__main__":
    unittest.main()
