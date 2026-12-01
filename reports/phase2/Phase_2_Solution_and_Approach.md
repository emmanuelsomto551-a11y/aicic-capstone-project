# AICIC Integrated Operations: Business Centre & Student Finance Intelligence System
## Phase 2 — Data Cleaning, Merging & Feature Engineering: Solution & Approach Guide

**Project Location:** `C:\Users\emman\Documents\CODING\AICIC\CAPSTONE PROJECT`  
**Phase Status:** Completed & Verified (`6/6` Phase 2 tests passing; `7/7` full suite passing; pipeline and Jupyter notebook executed end-to-end)

> **Synthetic-Data & Currency Disclosure:** All datasets processed here (`data/raw/*.csv`) are **synthetic demonstration records** generated in Phase 1, not actual AICIC business transactions, physical stock losses, or real student records. All monetary amounts are in **Nigerian Naira (NGN)** and all discrepancy/default estimates reflect synthetic generator parameters and assumed conversion factors rather than observed AICIC losses.

---

## 1. Engineering Approach & Design Principles

Phase 2 transforms the three raw CSV datasets from Phase 1 into clean, reconciled, and feature-engineered datasets ready for Exploratory Data Analysis (Phase 3), Machine Learning modeling (Phase 4), Model Retraining (Phase 5), and FastAPI/Streamlit serving (Phase 6–7).

1. **Real-Data-Ready Defensive Cleaning with Preserved Mismatch Signals:** Although Phase 1 synthetic CSVs passed validation checks with zero missing values or duplicates, real AICIC operational uploads will contain casing differences, whitespace, duplicate IDs, negative values, or arithmetic tampering/shrinkage. Instead of silently overwriting mismatches, Phase 2 records **`TotalAmountMismatch`** and **`RemainingStockMismatch`** before reconciling totals.
2. **Separation of Raw vs. Processed Data & Safe Imports:** Raw CSVs in `data/raw/` are never overwritten (`data/processed/` holds outputs), and `src/data/generate_datasets.py` is wrapped in `main()` under `if __name__ == "__main__":` so importing it has zero side effects.
3. **Reusable Python Modules & Strict Reference-Date Guard:** All logic lives in `src/data/` and `src/features/` so notebooks, tests, retraining jobs, and FastAPI share identical code paths. Silent `date.today()` fallbacks were removed from `engineer_student_finance_features()` and `StudentFeatureTransformer` — both now raise `ValueError` unless an explicit `reference_date` or non-null `ObservationDate` column is supplied (live API inference will pass `reference_date=date.today().isoformat()` explicitly).
4. **Zero Data Leakage & Clear Target Semantics:** The prediction target is named `WillDefaultWithin30Days` (predicting future 30-day default), distinct from `IsCurrentlyOverdue` (snapshot overdue status). Target-leaking fields (`DefaultedWithin30Days`, `AccessEligible`, `IsCurrentlyOverdue`), duplicate amount alias `TotalPaid` (`TotalPaid == DepositPaid`), and evaluation-only flags (`SyntheticAnomaly`) are excluded from predictors. Scikit-Learn pipelines are returned **unfitted** and fitted strictly on training folds.

---

## 2. Phase 2 Architecture & Created Files

| File Path | Role |
|---|---|
| `src/__init__.py`, `src/data/__init__.py`, `src/features/__init__.py` | Python package initializers for clean imports across scripts, tests, and notebooks |
| `src/data/generate_datasets.py` | Guarded under `main()` with matching daily `int()` toner truncation documented alongside `merge_operations.py` |
| `src/data/clean_datasets.py` | Reusable cleaning functions (`clean_transactions`, `clean_inventory_logs`, `clean_student_finance`) preserving `TotalAmountMismatch` & `RemainingStockMismatch` |
| `src/data/merge_operations.py` | Aggregates POS transactions by `Date`, merges with `inventory_logs`, maps `CONSUMABLE_FACTORS` & `CONSUMABLE_UNITS`, and computes discrepancy features |
| `src/features/engineer_features.py` | Engineers transaction calendar features and leak-free student features + `WillDefaultWithin30Days` with explicit reference-date enforcement (`ValueError` if missing) |
| `src/features/pipelines.py` | Custom `StudentFeatureTransformer` and unfitted `ColumnTransformer` / `Pipeline` factories (`full` & `reduced` feature sets, `include_days_until_due`, `ANOMALY_NGN_FEATURES`, missingness indicators, `HasMadePayment`) |
| `src/data/run_phase2_pipeline.py` | End-to-end runner writing `data/processed/*.csv` and `reports/phase2/phase2_summary.json` |
| `notebooks/Phase_2_Data_Cleaning_Merging_Features.ipynb` | Executed walkthrough notebook (`67,348` bytes) documenting cleaning, conversion assumptions, `full`/`reduced` pipelines, and reconciliation |
| `tests/test_phase2_pipeline.py` | `unittest` suite (`6/6` tests passing) verifying mismatch preservation, `main()` guard, missing-date `ValueError`, zero-POS ratios, and `full`/`reduced` pipelines |
| `reports/phase2/phase2_summary.json` | Machine-readable Phase 2 cleaning, item-level reconciliation, routine vs. anomaly NGN split, and feature summary |

---

## 3. Step-by-Step Solution Details

### 3.1 Deliberate Data Cleaning & Mismatch Preservation (`src/data/clean_datasets.py`)

- **Transactions (`clean_transactions`):** Standardizes `TransactionID`, `ServiceType`, and `PaymentMethod`; parses `Date` and normalizes `Time` (`HH:MM:SS`) + `Hour`; drops missing critical fields or `Quantity <= 0` / `UnitPrice < 0`; deduplicates `TransactionID`; computes **`TotalAmountMismatch = raw_total - computed_total`** before reconciling `TotalAmount = Quantity * UnitPrice`.
- **Inventory Logs (`clean_inventory_logs`):** Normalizes `ItemID` and `ItemName`; defaults missing `RestockedQuantity` to `0`; drops negative stock/cost rows; deduplicates `(Date, ItemID)`; computes **`RemainingStockMismatch = raw_remaining - expected_remaining`** before reconciling `RemainingStock = StartingStock + RestockedQuantity - UsedQuantity`.
- **Student Finance (`clean_student_finance`):** Normalizes `StudentID`, `Name`, `Course`, and `AccessEligible`; parses `DueDate`, `LastPaymentDate` (`NaT` preserved when `InstallmentsPaid == 0`), and `ObservationDate`; enforces `TotalFee > 0` and `0 <= DepositPaid <= TotalFee`; repairs `Balance = TotalFee - DepositPaid`.
- **Calendar Features (`engineer_transaction_time_features`):** Adds `DayOfWeek`, `DayOfWeekNum`, `WeekNumber`, `Month`, and `IsSaturday` (no `DayName`, `IsWeekend`, or `TimeOfDayBucket`).

**Observed Cleaning Audit on Phase 1 Raw Data:** `transactions.csv` (`3,000 → 3,000 × 15`), `inventory_logs.csv` (`600 → 600 × 10`), and `student_finance.csv` (`350 → 350 × 24`) passed with `0` dropped rows, `0` duplicates, and `0` arithmetic repairs.

---

### 3.2 Merging POS Transactions & Inventory Logs (`src/data/merge_operations.py`)

Reconciliation bridges 3,000 walk-in POS receipts and 600 `(Date, ItemID)` stock audits across 120 operating days:

1. **Daily POS Aggregation:** Groups transactions by `Date` (`TotalRevenue = NGN 6,627,430.00`: `NGN 3,338,270.00` Cash vs. `NGN 3,289,160.00` Transfer), `CashRevenueShare`, and pivoted service volumes.
2. **Assumed Conversion Factors (`CONSUMABLE_FACTORS`) & Symmetric Toner Truncation:**
   - `ITM-01` (A4 Paper — `sheets`): `1.0` per B&W print, Color print, or Photocopy.
   - `ITM-02` (Black Toner — `grams`): `0.04` g per B&W page (`Photocopying` uses A4 paper only, matching `generate_datasets.py`).
   - `ITM-03` (Colour Toner — `grams`): `0.06` g per Color page.
   - `ITM-04` (`sets`): `1.0` per Spiral Binding; `ITM-05` (`pouches`): `1.0` per Lamination.
   - **Truncation Alignment:** Both `generate_datasets.py` and `compute_recorded_service_quantity()` apply daily `int()` truncation to expected toner grams. Changing only one side creates ~`NGN 16,460.40` of artificial discrepancy bias, whereas symmetric truncation keeps all normal days strictly within `[0, 3]`.
3. **Excess Cost Decomposition (`NGN 180,800.00`) & Zero-Recorded Handling:**
   - `(UnaccountedUsage < 0).sum() == 0`, so net and clipped NGN totals match (`NGN 180,800.00`).
   - Grouping by `SyntheticAnomaly` splits that total into **`NGN 95,440.00` (`52.8%`, `588` rows)** from routine `0–3` unit operational variation (not leakage) vs. **`NGN 85,360.00` (`47.2%`, `12` rows)** from injected synthetic anomalies.
   - `DiscrepancyRatio` is `UsedQuantity / RecordedServiceQuantity` when positive, `1.0` when `0/0`, and `NaN` with `ZeroRecordedUsageFlag = 1` when `RecordedServiceQuantity == 0` and `UsedQuantity > 0` (`4` item-days). Small-denominator ratios (`33.00`, `12.88`) must always be paired with `UnaccountedUsage` and NGN cost.

**Item-Level Reconciliation (`merged_daily_operations.csv`: `600 × 35`, unit-cost weighting + random anomaly placement):**

| ItemID | Item Name | Unit | Days | Recorded | Used | Unaccounted | Est. Excess Cost (NGN) | Max Defined Ratio | Zero-POS Flags |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `ITM-01` | A4 Paper | `sheets` | 120 | 88,403 | 88,639 | 236 | NGN 3,540.00 | 1.10 | 0 |
| `ITM-02` | Black Toner | `grams` | 120 | 1,035 | 1,313 | 278 | NGN 33,360.00 | 5.84 | 0 |
| `ITM-03` | Colour Toner | `grams` | 120 | 825 | 1,240 | 415 | NGN 62,250.00 | 12.88 | 3 |
| `ITM-04` | Binding Covers & Rings | `sets` | 120 | 1,956 | 2,263 | 307 | NGN 46,050.00 | 4.90 | 0 |
| `ITM-05` | Lamination Pouches | `pouches` | 120 | 3,388 | 3,833 | 445 | NGN 35,600.00 | 33.00 | 1 |
| **Total (Financial)** | **All 5 Consumables** | **NGN** | **600** | — | — | *(Heterogeneous units)* | **NGN 180,800.00** | **33.00** | **4** |

*Note: Higher NGN totals on `ITM-03` (`NGN 62,250.00`) and `ITM-04` (`NGN 46,050.00`) demonstrate unit-cost weighting (`NGN 150.00/g`, `NGN 150.00/set`) combined with where the 12 random anomalies landed—not an operational priority claim.*

---

### 3.3 Student Finance Features & Leak-Free Pipelines (`src/features/`)

The raw `student_finance.csv` contains 14 columns (`PreviousOverdueCount` present; `TotalPaid` verified an exact alias of `DepositPaid` with `total_paid_equals_deposit_paid = True` and excluded from features). Relative to `ObservationDate = 2026-05-25`:
- `IsCurrentlyOverdue = (ReferenceDate > DueDate) & (Balance > 0)` → `0` students at snapshot (`DaysUntilDue` spans `1–45` days).
- `WillDefaultWithin30Days` → mapped from `DefaultedWithin30Days` (`108` defaults / `30.86%`).
- **Pre-Modeling Pipeline Configurations (`src/features/pipelines.py`):**
  - `build_student_full_preprocessing_pipeline(feature_set="full", include_days_until_due=True)` scales **`12` numeric features** + `Course` one-hot (`280 × 18` train / `70 × 18` test, `0` NaNs); `feature_set="reduced"` removes collinear/duplicate columns (`DepositRatio`, `DepositPaid`, `Balance`, `HasPriorOverdue`), yielding **`8` numeric features** + `Course` (`280 × 14` train / `70 × 14` test). Both support `include_days_until_due=False` for Phase 4 window ablation.
  - `build_anomaly_preprocessor()` adds `SimpleImputer(strategy="median", add_indicator=True)` alongside `ANOMALY_NUMERIC_FEATURES` (plus optional `use_ngn_features=True` for `ANOMALY_NGN_FEATURES`), encoding `(600, 16)` matrices (`9` numeric + `2` missingness indicators + `5` one-hot `ItemID`, `0` NaNs).
  - `build_student_clustering_preprocessor()` includes `HasMadePayment` with `SimpleImputer(strategy="median", add_indicator=True)` (`350 × 7`) so real zero-installment students (`NaN` `DaysSinceLastPayment`) stay distinguishable from median payers.

---

## 4. Verification Summary

- **Automated Tests (`python -m unittest discover -s tests -v`):** `7/7` tests passed (`6/6` in `tests/test_phase2_pipeline.py` + `1/1` in `tests/test_phase3_eda.py`).
- **Notebook (`notebooks/Phase_2_Data_Cleaning_Merging_Features.ipynb`):** Executed cleanly top-to-bottom (`67,348` bytes).
- **Processed CSVs:** `cleaned_transactions.csv` (`3,000 × 15`), `cleaned_inventory_logs.csv` (`600 × 10`), `merged_daily_operations.csv` (`600 × 35`), `cleaned_student_finance.csv` (`350 × 24`).
