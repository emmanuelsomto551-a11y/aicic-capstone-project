"""SQLite persistence layer. Every statement is parameterised (no string-built SQL with user input)."""
from __future__ import annotations

import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime
from typing import Any, Iterator

from . import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    username TEXT NOT NULL UNIQUE,
    password_hash TEXT NOT NULL,
    role TEXT NOT NULL CHECK (role IN ('admin','staff')),
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS transactions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    transaction_id TEXT NOT NULL UNIQUE,
    date TEXT NOT NULL,
    time TEXT NOT NULL,
    service_type TEXT NOT NULL,
    quantity INTEGER NOT NULL CHECK (quantity > 0),
    unit_price REAL NOT NULL CHECK (unit_price >= 0),
    total_amount REAL NOT NULL CHECK (total_amount >= 0),
    payment_method TEXT NOT NULL,
    created_by TEXT,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_transactions_date ON transactions(date);
CREATE TABLE IF NOT EXISTS inventory_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    date TEXT NOT NULL,
    item_id TEXT NOT NULL,
    item_name TEXT NOT NULL,
    starting_stock REAL NOT NULL CHECK (starting_stock >= 0),
    restocked_quantity REAL NOT NULL DEFAULT 0 CHECK (restocked_quantity >= 0),
    used_quantity REAL NOT NULL CHECK (used_quantity >= 0),
    remaining_stock REAL NOT NULL CHECK (remaining_stock >= 0),
    unit_cost REAL NOT NULL CHECK (unit_cost > 0),
    recorded_service_quantity REAL,
    created_by TEXT,
    created_at TEXT NOT NULL,
    UNIQUE (date, item_id)
);
CREATE TABLE IF NOT EXISTS students (
    student_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    course TEXT NOT NULL,
    total_fee REAL NOT NULL CHECK (total_fee > 0),
    deposit_paid REAL NOT NULL CHECK (deposit_paid >= 0),
    balance REAL NOT NULL CHECK (balance >= 0),
    due_date TEXT NOT NULL,
    last_payment_date TEXT,
    installments_paid INTEGER NOT NULL DEFAULT 0,
    previous_overdue_count INTEGER NOT NULL DEFAULT 0,
    access_eligible INTEGER NOT NULL DEFAULT 0 CHECK (access_eligible IN (0,1))
);
CREATE TABLE IF NOT EXISTS payments (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    student_id TEXT NOT NULL REFERENCES students(student_id),
    amount REAL NOT NULL CHECK (amount > 0),
    payment_date TEXT NOT NULL,
    recorded_by TEXT,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    kind TEXT NOT NULL,
    subject TEXT,
    flagged INTEGER NOT NULL DEFAULT 0,
    score REAL,
    input_json TEXT NOT NULL,
    output_json TEXT NOT NULL,
    requested_by TEXT,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS audit_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    username TEXT,
    action TEXT NOT NULL,
    detail TEXT
);
"""

DATA_TABLES = ["transactions", "inventory_logs", "students", "payments", "predictions", "audit_log"]
ALL_TABLES = ["users"] + DATA_TABLES


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def connect() -> sqlite3.Connection:
    path = config.database_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, timeout=10)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


@contextmanager
def session() -> Iterator[sqlite3.Connection]:
    """One connection per operation: commit on success, roll back on any error."""
    conn = connect()
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def _rows(cur: sqlite3.Cursor) -> list[dict[str, Any]]:
    return [dict(r) for r in cur.fetchall()]


def init_db() -> None:
    with session() as conn:
        conn.executescript(SCHEMA)


def count_rows(table: str) -> int:
    if table not in ALL_TABLES:  # table names cannot be parameterised, so whitelist them
        raise ValueError("unknown table")
    with session() as conn:
        return int(conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])


# ---------------------------------------------------------------- users / audit
def get_user(username: str) -> dict[str, Any] | None:
    with session() as conn:
        row = conn.execute("SELECT * FROM users WHERE username = ?", (username,)).fetchone()
        return dict(row) if row else None


def create_user(username: str, password_hash: str, role: str) -> None:
    with session() as conn:
        conn.execute(
            "INSERT INTO users (username, password_hash, role, created_at) VALUES (?, ?, ?, ?)",
            (username, password_hash, role, _now()),
        )


def write_audit(username: str | None, action: str, detail: str = "") -> None:
    with session() as conn:
        conn.execute(
            "INSERT INTO audit_log (ts, username, action, detail) VALUES (?, ?, ?, ?)",
            (_now(), username, action, detail[:500]),
        )


def list_audit(limit: int = 100) -> list[dict[str, Any]]:
    with session() as conn:
        return _rows(conn.execute("SELECT * FROM audit_log ORDER BY id DESC LIMIT ?", (limit,)))


# ---------------------------------------------------------------- transactions
def insert_transaction(rec: dict[str, Any], user: str) -> dict[str, Any]:
    txn_id = f"TXN-{uuid.uuid4().hex[:8].upper()}"
    with session() as conn:
        conn.execute(
            """INSERT INTO transactions (transaction_id, date, time, service_type, quantity, unit_price,
               total_amount, payment_method, created_by, created_at) VALUES (?,?,?,?,?,?,?,?,?,?)""",
            (txn_id, rec["date"], rec["time"], rec["service_type"], rec["quantity"], rec["unit_price"],
             rec["total_amount"], rec["payment_method"], user, _now()),
        )
        return dict(conn.execute("SELECT * FROM transactions WHERE transaction_id = ?", (txn_id,)).fetchone())


def list_transactions(date: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
    sql, params = "SELECT * FROM transactions", []
    if date:
        sql += " WHERE date = ?"
        params.append(date)
    sql += " ORDER BY date DESC, time DESC, id DESC LIMIT ?"
    params.append(limit)
    with session() as conn:
        return _rows(conn.execute(sql, params))


def daily_summary(date: str) -> dict[str, Any]:
    with session() as conn:
        by_service = _rows(conn.execute(
            """SELECT service_type, SUM(quantity) AS quantity, SUM(total_amount) AS revenue
               FROM transactions WHERE date = ? GROUP BY service_type ORDER BY service_type""", (date,)))
        by_method = {r["payment_method"]: r["revenue"] for r in _rows(conn.execute(
            "SELECT payment_method, SUM(total_amount) AS revenue FROM transactions WHERE date = ? "
            "GROUP BY payment_method", (date,)))}
    return {
        "date": date,
        "services": by_service,
        "total_revenue": float(sum(s["revenue"] for s in by_service)),
        "cash_revenue": float(by_method.get("Cash", 0.0)),
        "transfer_revenue": float(by_method.get("Transfer", 0.0)),
    }


def revenue_trend(days: int = 60) -> list[dict[str, Any]]:
    with session() as conn:
        rows = _rows(conn.execute(
            """SELECT date, SUM(total_amount) AS revenue, COUNT(*) AS transactions
               FROM transactions GROUP BY date ORDER BY date DESC LIMIT ?""", (days,)))
    return list(reversed(rows))


# ---------------------------------------------------------------- inventory
def insert_inventory_log(rec: dict[str, Any], user: str) -> dict[str, Any]:
    with session() as conn:
        cur = conn.execute(
            """INSERT INTO inventory_logs (date, item_id, item_name, starting_stock, restocked_quantity,
               used_quantity, remaining_stock, unit_cost, recorded_service_quantity, created_by, created_at)
               VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
            (rec["date"], rec["item_id"], rec["item_name"], rec["starting_stock"], rec["restocked_quantity"],
             rec["used_quantity"], rec["remaining_stock"], rec["unit_cost"], rec["recorded_service_quantity"],
             user, _now()),
        )
        return dict(conn.execute("SELECT * FROM inventory_logs WHERE id = ?", (cur.lastrowid,)).fetchone())


def list_inventory_logs(item_id: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
    sql, params = "SELECT * FROM inventory_logs", []
    if item_id:
        sql += " WHERE item_id = ?"
        params.append(item_id)
    sql += " ORDER BY date DESC, item_id LIMIT ?"
    params.append(limit)
    with session() as conn:
        return _rows(conn.execute(sql, params))


def stock_levels() -> list[dict[str, Any]]:
    """Latest count per item."""
    with session() as conn:
        return _rows(conn.execute(
            """SELECT i.item_id, i.item_name, i.date, i.remaining_stock, i.unit_cost
               FROM inventory_logs i
               JOIN (SELECT item_id, MAX(date) AS d FROM inventory_logs GROUP BY item_id) m
                 ON i.item_id = m.item_id AND i.date = m.d
               ORDER BY i.item_id"""))


# ---------------------------------------------------------------- students / payments
def list_students(search: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
    sql, params = "SELECT * FROM students", []
    if search:
        like = "%" + search.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%"
        sql += (" WHERE name LIKE ? ESCAPE '\\' OR student_id LIKE ? ESCAPE '\\' "
                "OR course LIKE ? ESCAPE '\\'")
        params += [like, like, like]
    sql += " ORDER BY student_id LIMIT ?"
    params.append(limit)
    with session() as conn:
        return _rows(conn.execute(sql, params))


def get_student(student_id: str) -> dict[str, Any] | None:
    with session() as conn:
        row = conn.execute("SELECT * FROM students WHERE student_id = ?", (student_id,)).fetchone()
        return dict(row) if row else None


def create_student(rec: dict[str, Any]) -> dict[str, Any]:
    with session() as conn:
        conn.execute("BEGIN IMMEDIATE")  # lock so two staff cannot get the same new ID
        n = (conn.execute("SELECT MAX(CAST(SUBSTR(student_id, 5) AS INTEGER)) FROM students").fetchone()[0] or 0) + 1
        sid = f"STU-{n:03d}"
        conn.execute(
            """INSERT INTO students (student_id, name, course, total_fee, deposit_paid, balance, due_date,
               last_payment_date, installments_paid, previous_overdue_count, access_eligible)
               VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
            (sid, rec["name"], rec["course"], rec["total_fee"], rec["deposit_paid"],
             round(rec["total_fee"] - rec["deposit_paid"], 2), rec["due_date"], rec["last_payment_date"],
             rec["installments_paid"], rec["previous_overdue_count"], int(rec["access_eligible"])),
        )
        return dict(conn.execute("SELECT * FROM students WHERE student_id = ?", (sid,)).fetchone())


def record_payment(student_id: str, amount: float, payment_date: str, user: str) -> dict[str, Any]:
    """Atomically log a payment and update the student's ledger. Raises LookupError / ValueError."""
    with session() as conn:
        conn.execute("BEGIN IMMEDIATE")
        stu = conn.execute("SELECT * FROM students WHERE student_id = ?", (student_id,)).fetchone()
        if stu is None:
            raise LookupError(f"Student {student_id} not found")
        if amount > stu["balance"] + 1e-6:
            raise ValueError(f"Payment of {amount:,.2f} exceeds the outstanding balance of {stu['balance']:,.2f}")
        deposit = stu["deposit_paid"] + amount
        balance = round(stu["total_fee"] - deposit, 2)
        # Stated policy: a fully paid account is lab-eligible. Otherwise the stored status is unchanged.
        access = 1 if balance <= 0 else stu["access_eligible"]
        conn.execute(
            """UPDATE students SET deposit_paid = ?, balance = ?, installments_paid = installments_paid + 1,
               last_payment_date = ?, access_eligible = ? WHERE student_id = ?""",
            (deposit, balance, payment_date, access, student_id),
        )
        cur = conn.execute(
            "INSERT INTO payments (student_id, amount, payment_date, recorded_by, created_at) VALUES (?,?,?,?,?)",
            (student_id, amount, payment_date, user, _now()),
        )
        return {"id": cur.lastrowid, "student_id": student_id, "amount": amount, "payment_date": payment_date,
                "recorded_by": user, "new_balance": balance, "access_eligible": bool(access),
                "installments_paid": stu["installments_paid"] + 1}


# ---------------------------------------------------------------- predictions / alerts
def insert_prediction(kind: str, subject: str | None, flagged: bool, score: float | None,
                      inputs: dict, outputs: dict, user: str) -> int:
    with session() as conn:
        cur = conn.execute(
            """INSERT INTO predictions (kind, subject, flagged, score, input_json, output_json, requested_by, created_at)
               VALUES (?,?,?,?,?,?,?,?)""",
            (kind, subject, int(flagged), score, json.dumps(inputs, default=str), json.dumps(outputs, default=str),
             user, _now()),
        )
        return int(cur.lastrowid)


def list_anomaly_alerts(limit: int = 50) -> list[dict[str, Any]]:
    with session() as conn:
        rows = _rows(conn.execute(
            "SELECT * FROM predictions WHERE kind = 'anomaly' AND flagged = 1 ORDER BY id DESC LIMIT ?", (limit,)))
    for r in rows:
        r["detail"] = json.loads(r.pop("output_json"))
        r.pop("input_json", None)
    return rows
