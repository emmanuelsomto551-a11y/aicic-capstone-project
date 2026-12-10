"""Load the processed Phase 2 CSVs into SQLite.   python -m api.seed [--reset]"""
from __future__ import annotations

import argparse

import pandas as pd

from . import config, db

PROCESSED = config.PROJECT_ROOT / "data" / "processed"


def _date(v) -> str | None:
    return None if pd.isna(v) else pd.Timestamp(v).strftime("%Y-%m-%d")


def _time(v) -> str:
    return "00:00:00" if pd.isna(v) else str(v).split()[-1][:8]


def _yes(v) -> int:
    return int(str(v).strip().lower() in {"yes", "true", "1", "y"})


def seed_transactions(conn) -> int:
    df = pd.read_csv(PROCESSED / "cleaned_transactions.csv")
    now = pd.Timestamp.now().isoformat(timespec="seconds")
    rows = [(str(r.TransactionID), _date(r.Date), _time(getattr(r, "Time", None)), str(r.ServiceType),
             int(r.Quantity), float(r.UnitPrice), float(r.TotalAmount), str(r.PaymentMethod), "seed", now)
            for r in df.itertuples(index=False)]
    cur = conn.executemany(
        """INSERT OR IGNORE INTO transactions (transaction_id, date, time, service_type, quantity, unit_price,
           total_amount, payment_method, created_by, created_at) VALUES (?,?,?,?,?,?,?,?,?,?)""", rows)
    return cur.rowcount


def seed_inventory(conn) -> int:
    df = pd.read_csv(PROCESSED / "cleaned_inventory_logs.csv")
    now = pd.Timestamp.now().isoformat(timespec="seconds")
    restock = "RestockedQuantity" in df.columns
    rows = [(_date(r.Date), str(r.ItemID), str(r.ItemName), float(r.StartingStock),
             float(r.RestockedQuantity) if restock else 0.0, float(r.UsedQuantity), float(r.RemainingStock),
             float(r.UnitCost), "seed", now) for r in df.itertuples(index=False)]
    cur = conn.executemany(
        """INSERT OR IGNORE INTO inventory_logs (date, item_id, item_name, starting_stock, restocked_quantity,
           used_quantity, remaining_stock, unit_cost, created_by, created_at) VALUES (?,?,?,?,?,?,?,?,?,?)""", rows)
    return cur.rowcount


def seed_students(conn) -> int:
    df = pd.read_csv(PROCESSED / "cleaned_student_finance.csv")
    rows = [(str(r.StudentID), str(r.Name), str(r.Course), float(r.TotalFee), float(r.DepositPaid),
             float(r.Balance), _date(r.DueDate), _date(r.LastPaymentDate), int(r.InstallmentsPaid),
             int(r.PreviousOverdueCount), _yes(r.AccessEligible)) for r in df.itertuples(index=False)]
    cur = conn.executemany(
        """INSERT OR IGNORE INTO students (student_id, name, course, total_fee, deposit_paid, balance, due_date,
           last_payment_date, installments_paid, previous_overdue_count, access_eligible)
           VALUES (?,?,?,?,?,?,?,?,?,?,?)""", rows)
    return cur.rowcount


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--reset", action="store_true", help="empty the data tables first (users are kept)")
    args = ap.parse_args()
    db.init_db()
    with db.session() as conn:
        if args.reset:
            for table in ("payments", "predictions", "audit_log", "transactions", "inventory_logs", "students"):
                conn.execute(f"DELETE FROM {table}")  # fixed, hard-coded table names
        print("transactions  inserted:", seed_transactions(conn))
        print("inventory     inserted:", seed_inventory(conn))
        print("students      inserted:", seed_students(conn))
    print("Database:", config.database_path())


if __name__ == "__main__":
    main()
