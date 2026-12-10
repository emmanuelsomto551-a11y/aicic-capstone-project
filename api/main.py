"""AICIC Operations API.  Run from the repo root:  uvicorn api.main:app --reload"""
from __future__ import annotations

import datetime as dt
import logging
import sqlite3
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import BackgroundTasks, Depends, FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.security import OAuth2PasswordRequestForm

from . import auth, config, db, inference, schemas

log = logging.getLogger("aicic.api")
CurrentUser = Annotated[dict, Depends(auth.get_current_user)]
ChartName = {"daily_revenue_trends.png", "inventory_discrepancy_anomalies.png", "inventory_anomaly_explained.png",
             "overdue_feature_importance.png", "prophet_sales_forecast.png", "student_clusters.png",
             "business_insights_overview.png"}
_model_status: dict[str, str] = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    config.jwt_secret()  # fail fast if the secret is missing/weak
    db.init_db()
    for username, password, role in config.seed_user_specs():
        if db.get_user(username) is None:
            db.create_user(username, auth.hash_password(password), role)
            log.info("Created %s account %r from .env", role, username)
    _model_status.update(inference.warm_up())
    yield


app = FastAPI(title="AICIC Operations & Finance Intelligence API", version="1.0.0", lifespan=lifespan)


# ------------------------------------------------------------------ background tasks
def simulate_reminder(username: str, who: str, probability: float) -> None:
    """Simulated fee-reminder alert for a high-risk student (no real SMS/email is sent)."""
    msg = f"[SIMULATED REMINDER] fee reminder queued for {who} (default risk {probability:.0%})"
    log.info(msg)
    db.write_audit(username, "reminder_simulated", msg)


def _service_unavailable(exc: Exception) -> HTTPException:
    return HTTPException(status_code=503, detail=str(exc))


# ------------------------------------------------------------------ public
@app.get("/health", response_model=schemas.Health, tags=["system"])
def health():
    return {"status": "ok", "models": _model_status}


@app.post("/token", response_model=schemas.Token, tags=["auth"])
def login(form: Annotated[OAuth2PasswordRequestForm, Depends()]):
    user = auth.authenticate_user(form.username, form.password)
    if user is None:
        db.write_audit(form.username[:50], "login_failed", "bad credentials")
        raise HTTPException(status_code=401, detail="Incorrect username or password",
                            headers={"WWW-Authenticate": "Bearer"})
    db.write_audit(user["username"], "login", "token issued")
    return {"access_token": auth.create_access_token(user["username"], user["role"]),
            "expires_in_minutes": config.token_expire_minutes(), "role": user["role"]}


# ------------------------------------------------------------------ ML endpoints
@app.post("/predict_overdue", response_model=schemas.StudentRiskResponse, tags=["models"])
def predict_overdue(req: schemas.StudentRiskRequest, background: BackgroundTasks, user: CurrentUser):
    try:
        result = inference.predict_student(req.model_dump())
    except inference.ModelUnavailable as exc:
        raise _service_unavailable(exc) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    high = result["risk_label"] == "High"
    result["reminder_queued"] = high
    result["prediction_id"] = db.insert_prediction(
        "overdue", req.student_id, high, result["probability"], req.model_dump(mode="json"), result, user["username"])
    background.add_task(db.write_audit, user["username"], "predict_overdue",
                        f"{req.student_id or 'ad-hoc'} -> {result['status']} {result['risk_label']}")
    if high:
        background.add_task(simulate_reminder, user["username"],
                            req.student_name or req.student_id or "unnamed student", result["probability"])
    return result


def _run_anomaly(req: schemas.AnomalyRequest, username: str) -> dict:
    result = inference.score_anomaly(req.item_id, req.used_quantity, req.recorded_service_quantity,
                                     req.unit_cost, req.item_name, req.date)
    flagged = result["anomaly_flag"] or result["rule_flag"]
    result["prediction_id"] = db.insert_prediction(
        "anomaly", req.item_id, flagged, result["anomaly_score"], req.model_dump(mode="json"), result, username)
    return result


@app.post("/detect_anomaly", response_model=schemas.AnomalyResponse, tags=["models"])
def detect_anomaly(req: schemas.AnomalyRequest, background: BackgroundTasks, user: CurrentUser):
    try:
        result = _run_anomaly(req, user["username"])
    except inference.ModelUnavailable as exc:
        raise _service_unavailable(exc) from exc
    except ValueError as exc:  # e.g. an ItemID the detector was never fitted on
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    background.add_task(db.write_audit, user["username"], "detect_anomaly",
                        f"{req.item_id} flag={result['anomaly_flag']} rule={result['rule_flag']}")
    return result


@app.get("/forecast_sales", response_model=schemas.ForecastResponse, tags=["models"])
def forecast_sales(user: CurrentUser, days: Annotated[int, Query(ge=1, le=30)] = 14):
    try:
        return inference.forecast_sales(days)
    except inference.ModelUnavailable as exc:
        raise _service_unavailable(exc) from exc


@app.get("/anomaly_alerts", response_model=list[schemas.AlertOut], tags=["models"])
def anomaly_alerts(user: CurrentUser, limit: Annotated[int, Query(ge=1, le=200)] = 50):
    return db.list_anomaly_alerts(limit)


# ------------------------------------------------------------------ business centre
@app.post("/transactions", response_model=schemas.TransactionOut, status_code=201, tags=["business centre"])
def create_transaction(req: schemas.TransactionCreate, user: CurrentUser):
    now = dt.datetime.now()
    price = req.unit_price if req.unit_price is not None else schemas.SERVICE_PRICES[req.service_type]
    rec = {"date": (req.date or now.date()).isoformat(), "time": (req.time or now.time()).strftime("%H:%M:%S"),
           "service_type": req.service_type, "quantity": req.quantity, "unit_price": price,
           "total_amount": round(req.quantity * price, 2), "payment_method": req.payment_method}
    row = db.insert_transaction(rec, user["username"])
    db.write_audit(user["username"], "create_transaction", row["transaction_id"])
    return row


@app.get("/transactions", response_model=list[schemas.TransactionOut], tags=["business centre"])
def get_transactions(user: CurrentUser, date: dt.date | None = None,
                     limit: Annotated[int, Query(ge=1, le=500)] = 100):
    return db.list_transactions(date.isoformat() if date else None, limit)


@app.get("/transactions/daily_summary", response_model=schemas.DailySummary, tags=["business centre"])
def transactions_daily_summary(user: CurrentUser, date: dt.date):
    return db.daily_summary(date.isoformat())


@app.post("/inventory_logs", response_model=schemas.InventoryLogResult, status_code=201, tags=["business centre"])
def create_inventory_log(req: schemas.InventoryLogCreate, user: CurrentUser):
    rec = req.model_dump()
    rec["date"] = (req.date or dt.date.today()).isoformat()
    rec["remaining_stock"] = req.starting_stock + req.restocked_quantity - req.used_quantity
    try:
        row = db.insert_inventory_log(rec, user["username"])
    except sqlite3.IntegrityError as exc:
        raise HTTPException(status_code=409, detail="A stock count for this item and date already exists") from exc
    db.write_audit(user["username"], "create_inventory_log", f"{row['item_id']} {row['date']}")
    out: dict = {"log": row, "anomaly": None, "anomaly_note": None}
    if req.recorded_service_quantity is None:
        out["anomaly_note"] = "No recorded service quantity supplied, so no anomaly check was run."
        return out
    try:
        out["anomaly"] = _run_anomaly(schemas.AnomalyRequest(
            item_id=req.item_id, item_name=req.item_name, used_quantity=req.used_quantity,
            recorded_service_quantity=req.recorded_service_quantity, unit_cost=req.unit_cost,
            date=dt.date.fromisoformat(rec["date"])), user["username"])
    except (inference.ModelUnavailable, ValueError) as exc:  # the stock log is saved either way
        out["anomaly_note"] = f"Log saved, but the anomaly check could not run: {exc}"
    return out


@app.get("/inventory_logs", response_model=list[schemas.InventoryLogOut], tags=["business centre"])
def get_inventory_logs(user: CurrentUser, item_id: str | None = None,
                       limit: Annotated[int, Query(ge=1, le=500)] = 100):
    return db.list_inventory_logs(item_id, limit)


@app.get("/inventory/stock_levels", response_model=list[schemas.StockLevel], tags=["business centre"])
def get_stock_levels(user: CurrentUser):
    return db.stock_levels()


# ------------------------------------------------------------------ student finance
@app.get("/students", response_model=list[schemas.StudentOut], tags=["student finance"])
def get_students(user: CurrentUser, search: Annotated[str | None, Query(max_length=60)] = None,
                 limit: Annotated[int, Query(ge=1, le=500)] = 100):
    return db.list_students(search, limit)


@app.get("/students/{student_id}", response_model=schemas.StudentOut, tags=["student finance"])
def get_student(student_id: str, user: CurrentUser):
    row = db.get_student(student_id)
    if row is None:
        raise HTTPException(status_code=404, detail="Student not found")
    return row


@app.post("/students", response_model=schemas.StudentOut, status_code=201, tags=["student finance"])
def create_student(req: schemas.StudentCreate, user: CurrentUser):
    rec = req.model_dump(mode="json")
    row = db.create_student(rec)
    db.write_audit(user["username"], "create_student", row["student_id"])
    return row


@app.post("/payments", response_model=schemas.PaymentOut, status_code=201, tags=["student finance"])
def create_payment(req: schemas.PaymentCreate, user: CurrentUser):
    try:
        out = db.record_payment(req.student_id, req.amount, (req.payment_date or dt.date.today()).isoformat(),
                                user["username"])
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    db.write_audit(user["username"], "record_payment", f"{req.student_id} {req.amount:,.2f}")
    return out


# ------------------------------------------------------------------ analytics / admin
@app.get("/analytics/revenue_trend", response_model=list[schemas.RevenuePoint], tags=["analytics"])
def revenue_trend(user: CurrentUser, days: Annotated[int, Query(ge=1, le=365)] = 60):
    return db.revenue_trend(days)


@app.get("/charts/{name}", tags=["analytics"])
def get_chart(name: str, user: CurrentUser):
    if name not in ChartName:  # whitelist, so no path traversal is possible
        raise HTTPException(status_code=404, detail="Unknown chart")
    path = config.PROJECT_ROOT / "charts" / name
    if not path.is_file():
        raise HTTPException(status_code=404, detail=f"charts/{name} has not been generated yet")
    return FileResponse(path, media_type="image/png")


@app.get("/audit_log", response_model=list[schemas.AuditOut], tags=["admin"])
def audit_log(admin: Annotated[dict, Depends(auth.require_admin)],
              limit: Annotated[int, Query(ge=1, le=500)] = 100):
    return db.list_audit(limit)
