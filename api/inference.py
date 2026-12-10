"""Shared inference code: the ONLY place that loads models and builds model inputs.

The FastAPI app and the tests both call these functions, so training-time and serving-time logic cannot drift apart.
Calls into the Phase 4/5 code (src/...) are isolated in small adapters so a signature change is easy to fix.
"""
from __future__ import annotations

import logging
import sys
from functools import lru_cache
from typing import Any

import joblib
import numpy as np
import pandas as pd

from . import config

ROOT = config.PROJECT_ROOT
if str(ROOT) not in sys.path:  # lets joblib unpickle classes from src.features / src.models
    sys.path.insert(0, str(ROOT))

log = logging.getLogger("aicic.inference")
MODELS_DIR = ROOT / "models"
PROCESSED_DIR = ROOT / "data" / "processed"
HORIZON_DAYS = 30
RULE_THRESHOLD = 3.0  # Phase 4 rule baseline: UnaccountedUsage > 3

POLICY_NOTE = ("Lab-access recommendations follow a stated AICIC policy applied to the predicted risk band. "
               "They are not something the model learned (AccessEligible in the dataset is a fixed rule).")
RECOMMENDATIONS = {
    "Low": "Keep lab access active. Routine reminders only.",
    "Medium": "Keep lab access active and send a payment reminder before the due date.",
    "High": ("Flag for the finance officer: agree a payment plan before the due date and send a reminder now. "
             "Review lab access if the due date passes unpaid."),
}


class ModelUnavailable(RuntimeError):
    """A model artifact is missing or cannot be loaded."""


def _load(name: str) -> Any:
    path = MODELS_DIR / name
    if not path.exists():
        raise ModelUnavailable(f"models/{name} not found. Run `python -m src.models.run_phase4` first.")
    try:
        return joblib.load(path)
    except Exception as exc:  # unpickling can fail for many reasons (library versions, missing src package)
        raise ModelUnavailable(f"models/{name} could not be loaded: {exc}") from exc


def _find_estimator(obj: Any, method: str) -> Any:
    from src.models.phase5_common import find_estimator  # Phase 5 helper: digs through bundles/dicts
    est = find_estimator(obj, method)
    if est is None:
        raise ModelUnavailable(f"No estimator with .{method}() found inside the artifact")
    return est


@lru_cache(maxsize=1)
def load_student_model() -> Any:
    return _find_estimator(_load("overdue_classifier_pipeline.joblib"), "predict_proba")


@lru_cache(maxsize=1)
def load_anomaly_artifact() -> Any:
    return _load("inventory_isolation_forest.joblib")


@lru_cache(maxsize=1)
def load_forecast_artifact() -> Any:
    return _load("sales_forecaster_prophet.joblib")


def warm_up() -> dict[str, str]:
    """Try to load every model; report status instead of crashing the whole API."""
    status = {}
    for key, loader in (("overdue_classifier", load_student_model), ("inventory_anomaly", load_anomaly_artifact),
                        ("sales_forecaster", load_forecast_artifact)):
        try:
            loader()
            status[key] = "loaded"
        except Exception as exc:
            status[key] = f"unavailable: {exc}"
            log.warning("%s: %s", key, status[key])
    return status


# ====================================================================== student payment risk
def risk_label(probability: float) -> str:
    low, high = config.risk_thresholds()
    return "Low" if probability < low else "High" if probability >= high else "Medium"


def build_student_frame(p: dict[str, Any]) -> pd.DataFrame:
    """One raw-field row in exactly the STUDENT_RAW_INPUT_COLUMNS the deployed pipeline was trained on."""
    from src.models.model_utils import STUDENT_RAW_INPUT_COLUMNS, assert_no_forbidden_columns
    row = {
        "TotalFee": float(p["total_fee"]),
        "DepositPaid": float(p["deposit_paid"]),
        "InstallmentsPaid": int(p["installments_paid"]),
        "PreviousOverdueCount": int(p["previous_overdue_count"]),
        "DueDate": pd.Timestamp(p["due_date"]),
        "LastPaymentDate": pd.Timestamp(p["last_payment_date"]) if p.get("last_payment_date") else pd.NaT,
        "Course": p["course"],
        "ReferenceDate": pd.Timestamp(p["reference_date"]),
    }
    frame = pd.DataFrame([row])[STUDENT_RAW_INPUT_COLUMNS]
    assert_no_forbidden_columns(frame.columns, "API request")
    return frame


def predict_student(p: dict[str, Any]) -> dict[str, Any]:
    days_until_due = int((pd.Timestamp(p["due_date"]) - pd.Timestamp(p["reference_date"])).days)
    balance = float(p["total_fee"]) - float(p["deposit_paid"])
    base = {"days_until_due": days_until_due, "already_past_due": days_until_due < 0 and balance > 0,
            "policy_note": POLICY_NOTE}

    if balance <= 0:
        return {**base, "status": "no_balance", "probability": None, "risk_label": "Not scored",
                "within_horizon": days_until_due <= HORIZON_DAYS, "already_past_due": False,
                "lab_access_recommendation": "Keep lab access active: no outstanding balance.",
                "message": "No outstanding balance, so there is no default risk to predict."}
    if days_until_due > HORIZON_DAYS:
        return {**base, "status": "outside_horizon", "probability": None, "risk_label": "Not scored",
                "within_horizon": False,
                "lab_access_recommendation": "No prediction yet. Re-check when the due date is within 30 days.",
                "message": (f"Outside the {HORIZON_DAYS}-day horizon: the due date is {days_until_due} days away. "
                            "The model only predicts default within the next 30 days, so no probability is given.")}

    try:
        proba = float(load_student_model().predict_proba(build_student_frame(p))[0, 1])
    except ModelUnavailable:
        raise
    label = risk_label(proba)
    return {**base, "status": "scored", "probability": round(proba, 4), "risk_label": label,
            "within_horizon": True, "lab_access_recommendation": RECOMMENDATIONS[label],
            "message": f"Estimated {proba:.1%} chance of defaulting within 30 days ({label} risk)."}


# ====================================================================== inventory anomaly
def score_anomaly(item_id: str, used: float, recorded: float, unit_cost: float,
                  item_name: str | None = None, date: Any = None) -> dict[str, Any]:
    """Score ONE item-day. Raises ValueError for an item the detector was not fitted on."""
    from src.models.anomaly_explanations import score_item_days
    artifact = load_anomaly_artifact()
    when = pd.Timestamp(date) if date else pd.Timestamp.today().normalize()
    df = pd.DataFrame([{"Date": when, "ItemID": item_id, "ItemName": item_name or item_id,
                        "UsedQuantity": float(used), "RecordedServiceQuantity": float(recorded),
                        "UnitCost": float(unit_cost)}])
    scored = score_item_days(df, artifact)
    row = scored.iloc[0]
    gap = float(used) - float(recorded)
    score = float(row["AnomalyScore"])
    return {
        "item_id": item_id,
        "unaccounted_usage": round(gap, 4),
        "discrepancy_ratio": round(float(used) / float(recorded), 4) if recorded > 0 else None,
        "estimated_loss_ngn": round(max(gap, 0.0) * float(unit_cost), 2),
        "anomaly_score": round(score, 4),
        "anomaly_flag": bool(row["IsolationForestFlag"]),
        "rule_flag": gap > RULE_THRESHOLD,
        "explanation": _explain(when, item_id, item_name, recorded, used, unit_cost, score, row.get("ItemStats")),
    }


def _explain(when, item_id, item_name, recorded, used, unit_cost, score, stats) -> str:
    stats = stats if isinstance(stats, dict) else {}
    try:
        from src.models.anomaly_explanations import explain_record
        return explain_record(when, item_name or item_id, recorded, used, unit_cost, anomaly_score=score,
                              typical_gap=stats.get("median_unaccounted"), robust_scale=stats.get("robust_scale"))
    except Exception:  # never let narration break a valid prediction
        gap = used - recorded
        return (f"On {pd.Timestamp(when):%d %b %Y}, {item_name or item_id}: POS receipts account for {recorded:,.0f} "
                f"units but the stock log shows {used:,.0f} used (gap {gap:,.0f}). Anomaly score {score:.3f}. "
                "This is a prompt for a human check, not proof of theft.")


# ====================================================================== sales forecast
@lru_cache(maxsize=1)
def _revenue_history() -> pd.Series:
    tx = pd.read_csv(PROCESSED_DIR / "cleaned_transactions.csv", parse_dates=["Date"])
    return tx.groupby("Date")["TotalAmount"].sum().astype(float).sort_index()


def _training_end(artifact: Any) -> pd.Timestamp:
    from src.models.phase5_common import find_key
    val = find_key(artifact, ("train_end", "training_end_date", "train_end_date", "last_date", "last_train_date"))
    try:
        return pd.Timestamp(val) if val is not None else _revenue_history().index.max()
    except Exception:
        return _revenue_history().index.max()


def _normalise(res: Any, n: int, last_date: pd.Timestamp) -> list[tuple[pd.Timestamp, float]]:
    """Turn whatever forecast_from_artifact returned into [(date, value)] with exactly n entries."""
    from src.models.forecasting import next_operating_days
    if isinstance(res, dict):
        res = pd.DataFrame(res)
    if isinstance(res, pd.Series):
        dates = res.index if isinstance(res.index, pd.DatetimeIndex) else next_operating_days(last_date, len(res))
        pairs = list(zip(pd.to_datetime(dates), res.to_numpy(dtype=float)))
    elif isinstance(res, pd.DataFrame):
        date_col = next((c for c in ("ds", "Date", "date") if c in res.columns), None)
        val_col = next((c for c in ("yhat", "forecast", "Forecast", "prediction", "y_pred", "PredictedRevenue")
                        if c in res.columns), None)
        if val_col is None:
            num = res.select_dtypes("number").columns
            if not len(num):
                raise ValueError("no numeric forecast column")
            val_col = num[-1]
        dates = pd.to_datetime(res[date_col]) if date_col else next_operating_days(last_date, len(res))
        pairs = list(zip(pd.to_datetime(dates), res[val_col].to_numpy(dtype=float)))
    else:
        arr = np.asarray(res, dtype=float).ravel()
        pairs = list(zip(next_operating_days(last_date, len(arr)), arr))
    if len(pairs) < n:
        raise ValueError("forecast shorter than requested")
    return pairs[:n]


def forecast_sales(days: int) -> dict[str, Any]:
    """Revenue forecast for the next `days` operating days after the training end date."""
    from src.models import forecasting
    artifact = load_forecast_artifact()
    last_date = _training_end(artifact)
    method, pairs = "artifact", None
    fn = getattr(forecasting, "forecast_from_artifact", None)
    if fn is not None:
        for call in (lambda: fn(artifact, days), lambda: fn(artifact, horizon=days),
                     lambda: fn(artifact, n_days=days), lambda: fn(artifact, last_date, days)):
            try:
                raw_fc = call()
                if isinstance(raw_fc, pd.DataFrame) and "method" in raw_fc.columns and len(raw_fc):
                    method = str(raw_fc["method"].iloc[0])
                pairs = _normalise(raw_fc, days, last_date)
                break
            except TypeError:
                continue
            except Exception as exc:
                log.warning("forecast_from_artifact failed: %s", exc)
                break
    if pairs is None:  # fallback: Phase 4 found the global mean was the best method on this data
        method = "fallback_global_mean"
        level = float(_revenue_history().mean())
        pairs = [(d, level) for d in forecasting.next_operating_days(last_date, days)]
        log.warning("Using fallback global-mean forecast; check forecast_from_artifact's signature.")
    return {"method": method, "training_end_date": last_date.strftime("%Y-%m-%d"), "horizon_days": days,
            "forecast": [{"date": d.strftime("%Y-%m-%d"), "predicted_revenue_ngn": round(max(v, 0.0), 2)}
                         for d, v in pairs]}
