"""AICIC staff dashboard.  Run from the repo root:  streamlit run app/dashboard.py
Every piece of data goes through the FastAPI backend with the JWT; this file never touches the database or models."""
from __future__ import annotations

import datetime as dt
import os
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parents[1] / ".env")
except ImportError:
    _env_file = Path(__file__).resolve().parents[1] / ".env"
    if _env_file.is_file():
        for _line in _env_file.read_text(encoding="utf-8").splitlines():
            _s = _line.strip()
            if _s and not _s.startswith("#") and "=" in _s:
                _k, _v = _s.split("=", 1)
                os.environ.setdefault(_k.strip(), _v.strip().strip('"').strip("'"))

API = os.environ.get("API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")
SERVICES = ["Printing (B&W)", "Printing (Color)", "Photocopying", "Spiral Binding", "Lamination"]
st.set_page_config(page_title="AICIC Operations", page_icon="📊", layout="wide")


# ----------------------------------------------------------------------------- API helpers
def logout() -> None:
    for k in ("token", "username", "role"):
        st.session_state.pop(k, None)


def call(method: str, path: str, **kwargs):
    """Authenticated request. Returns the Response, or None if the API is unreachable."""
    headers = {"Authorization": f"Bearer {st.session_state['token']}"}
    try:
        resp = requests.request(method, f"{API}{path}", headers=headers, timeout=30, **kwargs)
    except requests.RequestException as exc:
        st.error(f"Cannot reach the API at {API}. Is uvicorn running? ({exc.__class__.__name__})")
        return None
    if resp.status_code == 401:
        logout()
        st.warning("Your session expired. Please sign in again.")
        st.rerun()
    return resp


def explain_error(resp) -> str:
    try:
        detail = resp.json().get("detail", resp.text)
    except ValueError:
        return resp.text
    if isinstance(detail, list):  # FastAPI validation errors
        return "; ".join(f"{'.'.join(str(p) for p in e['loc'][1:])}: {e['msg']}" for e in detail)
    return str(detail)


def get_json(path: str, **params):
    r = call("GET", path, params=params)
    if r is None:
        return None
    if r.ok:
        return r.json()
    st.error(explain_error(r))
    return None


def post_json(path: str, payload: dict):
    r = call("POST", path, json=payload)
    if r is None:
        return None
    if r.ok:
        return r.json()
    st.error(f"{r.status_code}: {explain_error(r)}")
    return None


def ngn(x: float) -> str:
    return f"NGN {x:,.0f}"


# ----------------------------------------------------------------------------- login
def login_screen() -> None:
    st.title("AICIC Operations & Finance Intelligence")
    st.caption("Staff sign-in. All figures come from synthetic demonstration data.")
    with st.form("login"):
        user = st.text_input("Username")
        pwd = st.text_input("Password", type="password")
        if st.form_submit_button("Sign in"):
            try:
                r = requests.post(f"{API}/token", data={"username": user, "password": pwd}, timeout=15)
            except requests.RequestException:
                st.error(f"Cannot reach the API at {API}. Start it with: uvicorn api.main:app --reload")
                return
            if r.ok:
                body = r.json()
                st.session_state.update(token=body["access_token"], username=user, role=body["role"])
                st.rerun()
            else:
                st.error("Incorrect username or password.")


# ----------------------------------------------------------------------------- tab 1
def tab_business() -> None:
    left, right = st.columns(2)
    with left:
        st.subheader("Record a transaction")
        with st.form("txn", clear_on_submit=True):
            service = st.selectbox("Service", SERVICES)
            qty = st.number_input("Quantity", min_value=1, value=1, step=1)
            method = st.radio("Payment method", ["Cash", "Transfer"], horizontal=True)
            if st.form_submit_button("Save transaction"):
                out = post_json("/transactions", {"service_type": service, "quantity": int(qty),
                                                  "payment_method": method})
                if out:
                    st.success(f"Saved {out['transaction_id']}: {ngn(out['total_amount'])} ({out['payment_method']})")

    levels = get_json("/inventory/stock_levels") or []
    with right:
        st.subheader("Log a daily stock count")
        if not levels:
            st.info("No inventory yet. Run `python -m api.seed` first.")
        else:
            labels = {f"{x['item_id']} - {x['item_name']}": x for x in levels}
            with st.form("stock"):
                pick = labels[st.selectbox("Item", list(labels))]
                day = st.date_input("Date", value=dt.date.today())
                starting = st.number_input("Starting stock", min_value=0.0, value=float(pick["remaining_stock"]))
                restocked = st.number_input("Restocked today", min_value=0.0, value=0.0)
                used = st.number_input("Used today (physical count)", min_value=0.0, value=0.0)
                recorded = st.number_input("Units implied by POS receipts today", min_value=0.0, value=0.0,
                                           help="Use the daily POS summary below to work this out.")
                check = st.checkbox("Run anomaly check", value=True)
                if st.form_submit_button("Save stock count"):
                    out = post_json("/inventory_logs", {
                        "date": day.isoformat(), "item_id": pick["item_id"], "item_name": pick["item_name"],
                        "starting_stock": starting, "restocked_quantity": restocked, "used_quantity": used,
                        "unit_cost": pick["unit_cost"], "recorded_service_quantity": recorded if check else None})
                    if out:
                        st.success(f"Saved. Remaining stock: {out['log']['remaining_stock']:,.0f}")
                        a = out.get("anomaly")
                        if a and (a["anomaly_flag"] or a["rule_flag"]):
                            st.error(a["explanation"])
                        elif a:
                            st.info(f"No anomaly flagged (score {a['anomaly_score']:.3f}).")
                        if out.get("anomaly_note"):
                            st.warning(out["anomaly_note"])

    st.divider()
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Daily POS summary")
        day = st.date_input("Summary date", value=dt.date.today(), key="sumdate")
        s = get_json("/transactions/daily_summary", date=day.isoformat())
        if s and s["services"]:
            st.dataframe(pd.DataFrame(s["services"]))
            st.caption(f"Total {ngn(s['total_revenue'])} | Cash {ngn(s['cash_revenue'])} | "
                       f"Transfer {ngn(s['transfer_revenue'])}")
        elif s:
            st.caption("No transactions on this date.")
    with c2:
        st.subheader("Live stock levels")
        if levels:
            st.dataframe(pd.DataFrame(levels))

    st.subheader("Anomaly alerts")
    alerts = get_json("/anomaly_alerts", limit=25) or []
    if not alerts:
        st.caption("No flagged item-days yet.")
    for a in alerts[:10]:
        d = a["detail"]
        st.warning(f"**{a['subject']}** | gap {d['unaccounted_usage']:,.0f} units | est. loss "
                   f"{ngn(d['estimated_loss_ngn'])} | score {d['anomaly_score']:.3f}\n\n{d['explanation']}")
    st.caption("A flag is a prompt for a human check, not proof of theft.")


# ----------------------------------------------------------------------------- tab 2
def tab_students() -> None:
    term = st.text_input("Search students (name, ID or course)")
    students = get_json("/students", search=term or None, limit=100) or []
    if not students:
        st.info("No students found.")
        return
    st.dataframe(pd.DataFrame(students))
    options = {f"{s['student_id']} - {s['name']}": s for s in students}
    stu = options[st.selectbox("Select a student", list(options))]

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total fee", ngn(stu["total_fee"]))
    m2.metric("Paid", ngn(stu["deposit_paid"]))
    m3.metric("Balance", ngn(stu["balance"]))
    m4.metric("Due date", stu["due_date"])
    if stu["access_eligible"]:
        st.success("Lab access: ELIGIBLE")
    else:
        st.error("Lab access: NOT ELIGIBLE")

    left, right = st.columns(2)
    with left:
        st.subheader("Record a payment")
        with st.form("pay"):
            amount = st.number_input("Amount (NGN)", min_value=0.0, value=0.0, step=1000.0)
            pdate = st.date_input("Payment date", value=dt.date.today())
            if st.form_submit_button("Record payment"):
                out = post_json("/payments", {"student_id": stu["student_id"], "amount": amount,
                                              "payment_date": pdate.isoformat()})
                if out:
                    st.success(f"Recorded. New balance {ngn(out['new_balance'])}. "
                               f"Lab access: {'eligible' if out['access_eligible'] else 'not eligible'}.")
                    st.caption("Reload the search to refresh the ledger above.")
    with right:
        st.subheader("Overdue risk predictor")
        with st.form("risk"):
            ref = st.date_input("Reference date (as-of date for the prediction)", value=dt.date.today())
            fee = st.number_input("Total fee", min_value=1.0, value=float(stu["total_fee"]))
            dep = st.number_input("Deposit paid", min_value=0.0, value=float(stu["deposit_paid"]))
            inst = st.number_input("Installments paid", min_value=0, value=int(stu["installments_paid"]))
            prev = st.number_input("Previous overdue count", min_value=0, value=int(stu["previous_overdue_count"]))
            due = st.date_input("Due date", value=dt.date.fromisoformat(stu["due_date"]))
            if st.form_submit_button("Predict"):
                payload = {"total_fee": fee, "deposit_paid": dep, "installments_paid": int(inst),
                           "previous_overdue_count": int(prev), "due_date": due.isoformat(),
                           "last_payment_date": stu["last_payment_date"], "course": stu["course"],
                           "reference_date": ref.isoformat(), "student_id": stu["student_id"],
                           "student_name": stu["name"]}
                out = post_json("/predict_overdue", payload)
                if out:
                    if out["probability"] is None:
                        st.info(out["message"])
                    else:
                        st.metric("Default probability (30 days)", f"{out['probability']:.1%}", out["risk_label"])
                        st.write(out["message"])
                        if out["reminder_queued"]:
                            st.warning("High risk: a simulated fee reminder was queued.")
                    st.write("**Recommendation:** " + out["lab_access_recommendation"])
                    st.caption(out["policy_note"])


# ----------------------------------------------------------------------------- tab 3
def show_chart(name: str, caption: str) -> None:
    r = call("GET", f"/charts/{name}")
    if r is not None and r.ok:
        st.image(r.content, caption=caption)
    elif r is not None:
        st.caption(f"{name}: {explain_error(r)}")


def tab_analytics() -> None:
    st.subheader("Revenue trend")
    trend = get_json("/analytics/revenue_trend", days=90)
    if trend:
        df = pd.DataFrame(trend)
        df["date"] = pd.to_datetime(df["date"])
        st.line_chart(df.set_index("date")["revenue"])

    st.subheader("Sales forecast")
    days = st.slider("Days to forecast", 1, 30, 14)
    fc = get_json("/forecast_sales", days=days)
    if fc:
        fdf = pd.DataFrame(fc["forecast"])
        fdf["date"] = pd.to_datetime(fdf["date"])
        st.line_chart(fdf.set_index("date")["predicted_revenue_ngn"])
        st.caption(f"Method: {fc['method']} | training ended {fc['training_end_date']}. {fc['notice']}")
    show_chart("prophet_sales_forecast.png", "Prophet vs baselines (Phase 4)")

    a, b = st.columns(2)
    with a:
        st.subheader("Student risk drivers")
        show_chart("overdue_feature_importance.png", "Feature importance (Phase 5)")
    with b:
        st.subheader("Student payment clusters")
        show_chart("student_clusters.png", "K-Means segments (Phase 4)")
    st.caption("All charts describe synthetic demonstration data, not real AICIC students, stock or sales.")


# ----------------------------------------------------------------------------- main
if "token" not in st.session_state:
    login_screen()
else:
    with st.sidebar:
        st.write(f"Signed in as **{st.session_state['username']}** ({st.session_state['role']})")
        if st.button("Sign out"):
            logout()
            st.rerun()
    st.title("AICIC Operations & Finance Intelligence")
    t1, t2, t3 = st.tabs(["Business Centre POS & Inventory", "Student Finance & Lab Access",
                          "Executive Analytics & Forecasts"])
    with t1:
        tab_business()
    with t2:
        tab_students()
    with t3:
        tab_analytics()
