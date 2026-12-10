"""Pydantic request/response models. Requests reject unknown fields and impossible values."""
from __future__ import annotations

import datetime as dt
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

ServiceType = Literal["Printing (B&W)", "Printing (Color)", "Photocopying", "Spiral Binding", "Lamination"]
PaymentMethod = Literal["Cash", "Transfer"]
# List prices from the Phase 1 generator; used only when the client does not send a unit price.
SERVICE_PRICES: dict[str, float] = {
    "Printing (B&W)": 50.0, "Printing (Color)": 150.0, "Photocopying": 30.0,
    "Spiral Binding": 500.0, "Lamination": 200.0,
}
DISCLAIMER = "Model output is decision support for a human check, not proof. Based on synthetic demonstration data."


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


# ------------------------------------------------------------------ auth
class Token(BaseModel):
    access_token: str
    token_type: str = "bearer"
    expires_in_minutes: int
    role: str


# ------------------------------------------------------------------ transactions
class TransactionCreate(StrictModel):
    service_type: ServiceType
    quantity: int = Field(gt=0, le=100_000)
    unit_price: float | None = Field(default=None, ge=0)
    payment_method: PaymentMethod
    date: dt.date | None = None
    time: dt.time | None = None


class TransactionOut(BaseModel):
    transaction_id: str
    date: str
    time: str
    service_type: str
    quantity: int
    unit_price: float
    total_amount: float
    payment_method: str
    created_by: str | None = None


class ServiceVolume(BaseModel):
    service_type: str
    quantity: float
    revenue: float


class DailySummary(BaseModel):
    date: str
    services: list[ServiceVolume]
    total_revenue: float
    cash_revenue: float
    transfer_revenue: float


class RevenuePoint(BaseModel):
    date: str
    revenue: float
    transactions: int


# ------------------------------------------------------------------ anomaly detection
class AnomalyRequest(StrictModel):
    item_id: str = Field(pattern=r"^[A-Za-z0-9_-]{1,20}$")
    used_quantity: float = Field(ge=0)
    recorded_service_quantity: float = Field(ge=0, description="Consumable units implied by the day's POS receipts")
    unit_cost: float = Field(gt=0)
    item_name: str | None = Field(default=None, max_length=80)
    date: dt.date | None = None


class AnomalyResponse(BaseModel):
    item_id: str
    unaccounted_usage: float
    discrepancy_ratio: float | None
    estimated_loss_ngn: float
    anomaly_score: float
    anomaly_flag: bool
    rule_flag: bool
    explanation: str
    prediction_id: int | None = None
    disclaimer: str = DISCLAIMER


class InventoryLogCreate(StrictModel):
    date: dt.date | None = None
    item_id: str = Field(pattern=r"^[A-Za-z0-9_-]{1,20}$")
    item_name: str = Field(min_length=2, max_length=80)
    starting_stock: float = Field(ge=0)
    restocked_quantity: float = Field(default=0, ge=0)
    used_quantity: float = Field(ge=0)
    unit_cost: float = Field(gt=0)
    recorded_service_quantity: float | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def used_not_more_than_available(self):
        if self.used_quantity > self.starting_stock + self.restocked_quantity:
            raise ValueError("used_quantity cannot exceed starting_stock + restocked_quantity")
        return self


class InventoryLogOut(BaseModel):
    date: str
    item_id: str
    item_name: str
    starting_stock: float
    restocked_quantity: float
    used_quantity: float
    remaining_stock: float
    unit_cost: float
    recorded_service_quantity: float | None = None


class InventoryLogResult(BaseModel):
    log: InventoryLogOut
    anomaly: AnomalyResponse | None = None
    anomaly_note: str | None = None


class StockLevel(BaseModel):
    item_id: str
    item_name: str
    date: str
    remaining_stock: float
    unit_cost: float


class AlertOut(BaseModel):
    id: int
    created_at: str
    subject: str | None
    score: float | None
    requested_by: str | None
    detail: dict[str, Any]


# ------------------------------------------------------------------ students / payments
class StudentCreate(StrictModel):
    name: str = Field(min_length=2, max_length=80)
    course: str = Field(min_length=2, max_length=80)
    total_fee: float = Field(gt=0)
    deposit_paid: float = Field(ge=0)
    due_date: dt.date
    last_payment_date: dt.date | None = None
    installments_paid: int = Field(default=0, ge=0)
    previous_overdue_count: int = Field(default=0, ge=0)
    access_eligible: bool = False

    @model_validator(mode="after")
    def deposit_within_fee(self):
        if self.deposit_paid > self.total_fee:
            raise ValueError("deposit_paid cannot exceed total_fee")
        return self


class StudentOut(BaseModel):
    student_id: str
    name: str
    course: str
    total_fee: float
    deposit_paid: float
    balance: float
    due_date: str
    last_payment_date: str | None
    installments_paid: int
    previous_overdue_count: int
    access_eligible: bool


class PaymentCreate(StrictModel):
    student_id: str = Field(pattern=r"^[A-Za-z0-9_-]{1,20}$")
    amount: float = Field(gt=0)
    payment_date: dt.date | None = None


class PaymentOut(BaseModel):
    id: int
    student_id: str
    amount: float
    payment_date: str
    recorded_by: str
    new_balance: float
    installments_paid: int
    access_eligible: bool


class StudentRiskRequest(StrictModel):
    total_fee: float = Field(gt=0)
    deposit_paid: float = Field(ge=0)
    installments_paid: int = Field(ge=0)
    previous_overdue_count: int = Field(ge=0)
    due_date: dt.date
    last_payment_date: dt.date | None = None
    course: str = Field(min_length=2, max_length=80)
    reference_date: dt.date = Field(description="As-of date for the prediction. Required: there is no hidden today().")
    student_id: str | None = Field(default=None, pattern=r"^[A-Za-z0-9_-]{1,20}$")
    student_name: str | None = Field(default=None, max_length=80)

    @model_validator(mode="after")
    def consistent_dates_and_money(self):
        if self.deposit_paid > self.total_fee:
            raise ValueError("deposit_paid cannot exceed total_fee")
        if self.last_payment_date and self.last_payment_date > self.reference_date:
            raise ValueError("last_payment_date cannot be after reference_date")
        return self


class StudentRiskResponse(BaseModel):
    status: Literal["scored", "outside_horizon", "no_balance"]
    probability: float | None
    risk_label: str
    within_horizon: bool
    days_until_due: int
    already_past_due: bool
    lab_access_recommendation: str
    message: str
    reminder_queued: bool = False
    prediction_id: int | None = None
    policy_note: str
    disclaimer: str = DISCLAIMER


# ------------------------------------------------------------------ forecasting / misc
class ForecastPoint(BaseModel):
    date: str
    predicted_revenue_ngn: float


class ForecastResponse(BaseModel):
    method: str
    training_end_date: str
    horizon_days: int
    forecast: list[ForecastPoint]
    notice: str = DISCLAIMER


class AuditOut(BaseModel):
    id: int
    ts: str
    username: str | None
    action: str
    detail: str | None


class Health(BaseModel):
    status: str
    models: dict[str, str]
