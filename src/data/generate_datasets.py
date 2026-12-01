from pathlib import Path
import numpy as np
import pandas as pd
from faker import Faker
import random


# --------------------------------------------------
# 1. PROJECT CONFIGURATION
# --------------------------------------------------

SEED = 42

def main() -> None:
    """Generate synthetic demonstration datasets and write CSVs to data/raw/."""
    random.seed(SEED)
    np.random.seed(SEED)

    fake = Faker()
    Faker.seed(SEED)

    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    print("Generating synthetic AICIC demonstration datasets...")

    # --------------------------------------------------
    # 2. TRANSACTION DATASET
    # --------------------------------------------------

    operating_days = pd.date_range(
        start="2026-01-05",
        periods=140,
        freq="D",
    )

    # The Business Centre operates Monday to Saturday.
    operating_days = [
        date for date in operating_days
        if date.day_of_week != 6
    ]

    services = {
        "Printing (B&W)": 50,
        "Printing (Color)": 150,
        "Photocopying": 30,
        "Spiral Binding": 500,
        "Lamination": 200,
    }

    payment_methods = ["Cash", "Transfer"]

    transactions = []

    for transaction_number in range(3000):

        transaction_date = random.choice(operating_days)

        service = random.choice(list(services.keys()))

        if service == "Printing (B&W)":
            quantity = random.randint(1, 100)

        elif service == "Printing (Color)":
            quantity = random.randint(1, 50)

        elif service == "Photocopying":
            quantity = random.randint(1, 150)

        elif service == "Spiral Binding":
            quantity = random.randint(1, 5)

        else:
            quantity = random.randint(1, 10)

        unit_price = services[service]

        total_amount = quantity * unit_price

        transaction_time = (
            pd.Timestamp("08:00:00")
            + pd.Timedelta(
                seconds=random.randint(0, 9 * 60 * 60)
            )
        )

        transactions.append({
            "TransactionID": f"TXN-{1001 + transaction_number}",
            "Date": transaction_date.date(),
            "Time": transaction_time.time(),
            "ServiceType": service,
            "Quantity": quantity,
            "UnitPrice": unit_price,
            "TotalAmount": total_amount,
            "PaymentMethod": random.choice(payment_methods),
        })

    transactions_df = pd.DataFrame(transactions)

    transactions_df.to_csv(
        RAW_DATA_DIR / "transactions.csv",
        index=False,
    )

    print("Transactions dataset generated.")

    # --------------------------------------------------
    # 3. INVENTORY DATASET
    # --------------------------------------------------

    inventory_items = {
        "ITM-01": {
            "name": "A4 Paper (Sheets)",
            "unit_cost": 15.0,
            "initial_stock": 10000,
        },
        "ITM-02": {
            "name": "Black Toner (Grams)",
            "unit_cost": 120.0,
            "initial_stock": 5000,
        },
        "ITM-03": {
            "name": "Colour Toner (Grams)",
            "unit_cost": 150.0,
            "initial_stock": 3000,
        },
        "ITM-04": {
            "name": "Binding Covers & Rings",
            "unit_cost": 150.0,
            "initial_stock": 500,
        },
        "ITM-05": {
            "name": "Lamination Pouches",
            "unit_cost": 80.0,
            "initial_stock": 1000,
        },
    }

    inventory_records = []

    current_stock = {
        item_id: details["initial_stock"]
        for item_id, details in inventory_items.items()
    }

    # Select specific item-days for controlled anomalies.
    anomaly_candidates = [
        (date, item_id)
        for date in operating_days
        for item_id in inventory_items
    ]

    anomaly_events = set(
        random.sample(anomaly_candidates, 12)
    )

    for date in operating_days:

        daily_transactions = transactions_df[
            transactions_df["Date"] == date.date()
        ]

        service_quantities = (
            daily_transactions
            .groupby("ServiceType")["Quantity"]
            .sum()
            .to_dict()
        )

        # Estimate expected inventory consumption from POS activity.
        # NOTE: ITM-02 and ITM-03 truncate daily toner estimates with int().
        # merge_operations.py applies the exact same daily int() truncation so
        # rounding bias cancels in UnaccountedUsage; change both together for
        # continuous real-world toner measurements.
        expected_usage = {
            "ITM-01": (
                service_quantities.get("Printing (B&W)", 0)
                + service_quantities.get("Printing (Color)", 0)
                + service_quantities.get("Photocopying", 0)
            ),

            "ITM-02": int(
                service_quantities.get("Printing (B&W)", 0) * 0.04
            ),

            "ITM-03": int(
                service_quantities.get("Printing (Color)", 0) * 0.06
            ),

            "ITM-04": service_quantities.get("Spiral Binding", 0),

            "ITM-05": service_quantities.get("Lamination", 0),
        }

        for item_id, details in inventory_items.items():

            expected = expected_usage[item_id]

            # Add normal operational variation.
            normal_extra_usage = random.randint(0, 3)

            used_quantity = expected + normal_extra_usage

            synthetic_anomaly = (
                (date, item_id) in anomaly_events
            )

            # Introduce controlled excess usage on selected item-days.
            if synthetic_anomaly:
                used_quantity += random.randint(30, 100)

            starting_stock = current_stock[item_id]

            # Restock when the projected stock is insufficient.
            restocked_quantity = 0

            if starting_stock - used_quantity < 200:
                restocked_quantity = max(
                    500,
                    used_quantity + 500 - starting_stock,
                )

            available_stock = starting_stock + restocked_quantity

            remaining_stock = available_stock - used_quantity

            inventory_records.append({
                "Date": date.date(),
                "ItemID": item_id,
                "ItemName": details["name"],
                "StartingStock": starting_stock,
                "UsedQuantity": used_quantity,
                "RemainingStock": remaining_stock,
                "UnitCost": details["unit_cost"],
                "RestockedQuantity": restocked_quantity,
                "SyntheticAnomaly": int(synthetic_anomaly),
            })

            current_stock[item_id] = remaining_stock

    inventory_df = pd.DataFrame(inventory_records)

    inventory_df.to_csv(
        RAW_DATA_DIR / "inventory_logs.csv",
        index=False,
    )

    print("Inventory dataset generated.")

    # --------------------------------------------------
    # 4. STUDENT FINANCE DATASET
    # --------------------------------------------------

    courses = [
        "AI & Machine Learning",
        "Data Analytics",
        "Web Development",
        "UI/UX Design",
        "Cybersecurity",
        "Software Engineering",
    ]

    observation_date = pd.Timestamp("2026-05-25")

    students = []

    for student_number in range(350):

        total_fee = random.choice([
            100000,
            120000,
            130000,
            150000,
            180000,
        ])

        # Amount paid so far.
        deposit_paid = random.randint(
            0,
            total_fee,
        )

        balance = total_fee - deposit_paid

        installments_paid = (
            0 if deposit_paid == 0
            else random.randint(1, 5)
        )

        previous_overdue_count = random.choices(
            [0, 1, 2, 3, 4],
            weights=[45, 25, 15, 10, 5],
        )[0]

        # All due dates are in the future relative to observation.
        days_until_due = random.randint(1, 45)

        due_date = (
            observation_date
            + pd.Timedelta(days=days_until_due)
        )

        if installments_paid == 0:
            last_payment_date = pd.NaT
        else:
            last_payment_date = (
                observation_date
                - pd.Timedelta(
                    days=random.randint(1, 60)
                )
            )

        # Synthetic access rule for demonstration only.
        access_eligible = (
            "Yes"
            if deposit_paid / total_fee >= 0.5
            and previous_overdue_count <= 1
            else "No"
        )

        # ------------------------------------------------
        # Simulate future payment behaviour.
        # This information is used ONLY to create the label.
        # ------------------------------------------------

        defaulted_within_30_days = 0

        if balance > 0 and days_until_due <= 30:

            risk_score = (
                0.15
                + (previous_overdue_count * 0.12)
                + ((balance / total_fee) * 0.35)
            )

            risk_score = min(risk_score, 0.95)

            # Simulate whether the student pays the outstanding
            # balance by the end of the 30-day prediction window.
            payment_probability = 1 - risk_score

            future_payment = random.random() < payment_probability

            if not future_payment:
                defaulted_within_30_days = 1

        students.append({
            "StudentID": f"STU-{student_number + 1:04d}",
            "Name": fake.name(),
            "Course": random.choice(courses),
            "TotalFee": total_fee,
            "DepositPaid": deposit_paid,
            "Balance": balance,
            "DueDate": due_date.date(),
            "LastPaymentDate": (
                last_payment_date.date()
                if pd.notna(last_payment_date)
                else None
            ),
            "InstallmentsPaid": installments_paid,
            "PreviousOverdueCount": previous_overdue_count,
            "AccessEligible": access_eligible,
            "TotalPaid": deposit_paid,
            "ObservationDate": observation_date.date(),
            "DefaultedWithin30Days": defaulted_within_30_days,
        })

    students_df = pd.DataFrame(students)

    students_df.to_csv(
        RAW_DATA_DIR / "student_finance.csv",
        index=False,
    )

    print("Student finance dataset generated.")

    # --------------------------------------------------
    # 5. GENERATION SUMMARY
    # --------------------------------------------------

    print("\nDATA GENERATION COMPLETED")
    print("--------------------------------")

    print(f"Transactions: {len(transactions_df):,} records")
    print(f"Inventory logs: {len(inventory_df):,} records")
    print(f"Student finance: {len(students_df):,} records")
    print("\nFiles saved in:")
    print(RAW_DATA_DIR)


if __name__ == "__main__":
    main()