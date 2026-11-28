from pathlib import Path
import json
import pandas as pd

# Project root: this file is stored in <project>/src/data/
PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
REPORT_DIR = PROJECT_ROOT / "reports" / "phase1"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

FILES = {
    "transactions": RAW_DIR / "transactions.csv",
    "inventory": RAW_DIR / "inventory_logs.csv",
    "student_finance": RAW_DIR / "student_finance.csv",
}

REQUIRED = {
    "transactions": [
        "TransactionID", "Date", "Time", "ServiceType", "Quantity",
        "UnitPrice", "TotalAmount", "PaymentMethod"
    ],
    "inventory": [
        "Date", "ItemID", "ItemName", "StartingStock", "UsedQuantity",
        "RemainingStock", "UnitCost"
    ],
    "student_finance": [
        "StudentID", "Name", "Course", "TotalFee", "DepositPaid", "Balance",
        "DueDate", "LastPaymentDate", "InstallmentsPaid",
        "PreviousOverdueCount", "AccessEligible"
    ],
}

EXPECTED_ROWS = {"transactions": 3000, "inventory": 600, "student_finance": 350}

def main():
    frames = {}
    all_checks = []

    print("=" * 72)
    print("AICIC CAPSTONE — PHASE 1 DATA INSPECTION")
    print("=" * 72)

    for name, path in FILES.items():
        if not path.exists():
            raise FileNotFoundError(
                f"Missing {path}. Run src/data/generate_datasets.py first."
            )
        df = pd.read_csv(path)
        frames[name] = df

        missing_columns = [c for c in REQUIRED[name] if c not in df.columns]
        row_ok = len(df) == EXPECTED_ROWS[name]
        columns_ok = not missing_columns

        print(f"\n{name.upper()} DATASET")
        print("-" * 72)
        print(f"File: {path.relative_to(PROJECT_ROOT)}")
        print(f"Shape: {df.shape[0]} rows × {df.shape[1]} columns")
        print(f"Expected rows: {EXPECTED_ROWS[name]} | Correct: {row_ok}")
        print(f"Required columns present: {columns_ok}")
        if missing_columns:
            print("Missing required columns:", missing_columns)
        print("\nColumn data types:")
        print(df.dtypes.to_string())
        print("\nFirst five rows:")
        print(df.head().to_string(index=False))
        print("\nDescriptive statistics (numeric and categorical):")
        print(df.describe(include="all").transpose().to_string())
        print("\nMissing values by column:")
        print(df.isna().sum().to_string())
        print(f"\nExact duplicate rows: {df.duplicated().sum()}")

        all_checks.append({
            "dataset": name,
            "check": "expected_row_count",
            "passed": row_ok,
            "details": f"Observed {len(df)}; expected {EXPECTED_ROWS[name]}"
        })
        all_checks.append({
            "dataset": name,
            "check": "required_columns",
            "passed": columns_ok,
            "details": "All required columns present" if columns_ok else str(missing_columns)
        })
        all_checks.append({
            "dataset": name,
            "check": "no_missing_values",
            "passed": bool(df.isna().sum().sum() == 0),
            "details": f"{int(df.isna().sum().sum())} missing cells"
        })
        all_checks.append({
            "dataset": name,
            "check": "no_duplicate_rows",
            "passed": bool(df.duplicated().sum() == 0),
            "details": f"{int(df.duplicated().sum())} duplicate rows"
        })

    t = frames["transactions"]
    i = frames["inventory"]
    s = frames["student_finance"]

    # Transactions: identity and arithmetic checks
    checks = [
        ("transactions", "unique_transaction_ids",
         t["TransactionID"].is_unique, f"{t['TransactionID'].nunique()} unique IDs"),
        ("transactions", "nonnegative_quantity_price_amount",
         bool((t[["Quantity", "UnitPrice", "TotalAmount"]] >= 0).all().all()),
         "Quantity, UnitPrice and TotalAmount must be nonnegative"),
        ("transactions", "total_amount_equals_quantity_times_price",
         bool(((t["Quantity"] * t["UnitPrice"] - t["TotalAmount"]).abs() < 0.011).all()),
         "Checks TotalAmount = Quantity × UnitPrice"),
        ("inventory", "unique_item_per_date",
         bool(not i.duplicated(["Date", "ItemID"]).any()),
         "Each item should occur at most once per date"),
        ("inventory", "nonnegative_stock_and_usage",
         bool((i[["StartingStock", "UsedQuantity", "RemainingStock", "UnitCost"]] >= 0).all().all()),
         "Stock, usage and unit cost must be nonnegative"),
    ]

    if "RestockedQuantity" in i.columns:
        checks.append((
            "inventory", "stock_balance_with_restocking",
            bool(((i["StartingStock"] + i["RestockedQuantity"] - i["UsedQuantity"]
                   - i["RemainingStock"]).abs() < 0.011).all()),
            "StartingStock + RestockedQuantity - UsedQuantity = RemainingStock"
        ))
        checks.append((
            "inventory", "nonnegative_restock_quantity",
            bool((i["RestockedQuantity"] >= 0).all()),
            "RestockedQuantity must be nonnegative"
        ))
    else:
        checks.append((
            "inventory", "stock_balance_without_restocking",
            bool(((i["StartingStock"] - i["UsedQuantity"]
                   - i["RemainingStock"]).abs() < 0.011).all()),
            "StartingStock - UsedQuantity = RemainingStock"
        ))

    checks.extend([
        ("student_finance", "unique_student_ids",
         s["StudentID"].is_unique, f"{s['StudentID'].nunique()} unique IDs"),
        ("student_finance", "balance_equals_fee_less_deposit",
         bool(((s["TotalFee"] - s["DepositPaid"] - s["Balance"]).abs() < 0.011).all()),
         "Balance = TotalFee - DepositPaid"),
        ("student_finance", "deposit_within_total_fee",
         bool(((s["DepositPaid"] >= 0) & (s["DepositPaid"] <= s["TotalFee"])).all()),
         "DepositPaid must be between zero and TotalFee"),
    ])

    for dataset, check, passed, details in checks:
        all_checks.append({
            "dataset": dataset, "check": check,
            "passed": bool(passed), "details": details
        })

    # Extra simulation labels are deliberately not required by the source brief.
    if "DefaultedWithin30Days" in s.columns:
        valid = set(s["DefaultedWithin30Days"].dropna().unique()).issubset({0, 1})
        all_checks.append({
            "dataset": "student_finance",
            "check": "simulated_default_label_is_binary",
            "passed": bool(valid),
            "details": "Synthetic future outcome label; never use as a predictor"
        })
    if "SyntheticAnomaly" in i.columns:
        valid = set(i["SyntheticAnomaly"].dropna().unique()).issubset({0, 1})
        all_checks.append({
            "dataset": "inventory",
            "check": "synthetic_anomaly_label_is_binary",
            "passed": bool(valid),
            "details": "Evaluation-only simulation label; never use as an input feature"
        })

    checks_df = pd.DataFrame(all_checks)
    checks_path = REPORT_DIR / "phase1_validation_checks.csv"
    checks_df.to_csv(checks_path, index=False)

    print("\n" + "=" * 72)
    print("VALIDATION SUMMARY")
    print("=" * 72)
    print(checks_df.to_string(index=False))
    failed = checks_df.loc[~checks_df["passed"]]
    print(f"\nPassed: {len(checks_df) - len(failed)} / {len(checks_df)}")
    print(f"Failed: {len(failed)}")
    print(f"Validation report saved to: {checks_path}")

    summary = {
        "project": "AICIC Integrated Operations: Business Centre & Student Finance Intelligence System",
        "phase": "Phase 1 — Data Sourcing, Simulation & Inspection",
        "synthetic_data": True,
        "record_counts": {name: int(len(df)) for name, df in frames.items()},
        "validation_passed": int(checks_df["passed"].sum()),
        "validation_failed": int((~checks_df["passed"]).sum()),
    }
    (REPORT_DIR / "phase1_summary.json").write_text(
        json.dumps(summary, indent=4), encoding="utf-8"
    )
    print(f"Summary saved to: {REPORT_DIR / 'phase1_summary.json'}")

if __name__ == "__main__":
    main()
