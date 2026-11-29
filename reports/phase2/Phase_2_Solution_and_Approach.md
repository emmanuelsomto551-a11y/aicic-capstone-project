# AICIC Integrated Operations: Business Centre & Student Finance Intelligence System
## Phase 2 — Data Cleaning, Merging & Feature Engineering: Solution & Approach Guide

**Project Location:** `C:\Users\emman\Documents\CODING\AICIC\CAPSTONE PROJECT`  
**Phase Status:** Completed & Verified (`4/4` unit tests passing; pipeline and Jupyter notebook executed end-to-end)

> **Synthetic-Data & Currency Disclosure:** All datasets processed here (`data/raw/*.csv`) are **synthetic demonstration records** generated in Phase 1, not actual AICIC business transactions, physical stock losses, or real student records. All monetary amounts are in **Nigerian Naira (NGN)** and all leakage/default estimates reflect synthetic model assumptions rather than observed AICIC losses.

---

## 1. Engineering Approach & Design Principles

Phase 2 transforms the three raw CSV datasets from Phase 1 into clean, reconciled, and feature-engineered datasets ready for Exploratory Data Analysis (Phase 3), Machine Learning modeling (Phase 4), Model Retraining (Phase 5), and FastAPI/Streamlit serving (Phase 6–7).

1. **Real-Data-Ready Defensive Cleaning:** Although the Phase 1 synthetic CSVs passed 24/24 validation checks with zero missing values or duplicates, real AICIC operational uploads and manual staff entries will contain inconsistent casing, whitespace, duplicate IDs, negative quantities, or missing payment dates. Every cleaning rule handles dirty real-world inputs explicitly.
2. **Separation of Raw vs. Processed Data:** Raw CSVs in `data/raw/` are never overwritten. All cleaned, merged, and engineered outputs are written to `data/processed/`.
3. **Reusable Python Modules (Not Notebook-Only Code):** All logic lives in modular Python packages under `src/data/` and `src/features/`, so the Jupyter notebook, automated tests, future retraining scripts, and the FastAPI backend share identical code paths.
4. **Zero Data Leakage & Clear Target Semantics:** The prediction target is explicitly named `WillDefaultWithin30Days` (predicting future 30-day default), distinct from `IsCurrentlyOverdue` (snapshot status where `ReferenceDate > DueDate` and `Balance > 0`). Target-leaking fields (`DefaultedWithin30Days`, `AccessEligible`, `IsCurrentlyOverdue`) and evaluation-only flags (`SyntheticAnomaly`) are excluded from predictors. Scikit-Learn transformers are returned **unfitted** and fitted only on training splits.

---

## 2. Phase 2 Architecture & Created Files

| File Path | Role |
|---|---|
| `src/__init__.py`, `src/data/__init__.py`, `src/features/__init__.py` | Python package initializers for clean imports across scripts, tests, and notebooks |
| `src/data/clean_datasets.py` | Reusable cleaning functions: `clean_transactions`, `clean_inventory_logs`, `clean_student_finance` |
| `src/data/merge_operations.py` | Aggregates POS transactions by `Date`, merges with `inventory_logs`, maps `CONSUMABLE_FACTORS` & `CONSUMABLE_UNITS`, and computes discrepancy features |
| `src/features/engineer_features.py` | Engineers calendar/time features for transactions and leak-free predictive features + `WillDefaultWithin30Days` target for student finance |
| `src/features/pipelines.py` | Custom `StudentFeatureTransformer` and unfitted `ColumnTransformer` / `Pipeline` factories |
| `src/data/run_phase2_pipeline.py` | End-to-end runner writing `data/processed/*.csv` and `reports/phase2/phase2_summary.json` |
| `notebooks/Phase_2_Data_Cleaning_Merging_Features.ipynb` | Executed walkthrough notebook documenting cleaning rules, conversion assumptions, zero-POS handling, merge tables, and 80/20 leak-free pipeline fit |
| `tests/test_phase2_pipeline.py` | `unittest` suite (`4/4` tests passing) covering dirty inputs, zero-recorded-quantity ratio handling, real-data `IsCurrentlyOverdue` fallback, and pipeline outputs |
| `reports/phase2/phase2_summary.json` | Machine-readable Phase 2 cleaning, item-level reconciliation (NGN), and feature summary |

---

## 3. Step-by-Step Solution Details

### 3.1 Deliberate Data Cleaning (`src/data/clean_datasets.py`)

- **Transactions (`clean_transactions`):** Standardizes `TransactionID`, `ServiceType` (e.g., `" printing (b&w) "` → `"Printing (B&W)"`), and `PaymentMethod` (`"cash"` → `"Cash"`, `"bank transfer"` → `"Transfer"`). Parses `Date` and normalizes `Time` to `HH:MM:SS` while extracting `Hour`. Drops missing critical fields or rows with `Quantity <= 0` or `UnitPrice < 0`, deduplicates `TransactionID`, and reconciles `TotalAmount = Quantity * UnitPrice`.
- **Inventory Logs (`clean_inventory_logs`):** Normalizes `ItemID` and `ItemName`, parses `Date`, defaults missing `RestockedQuantity` to `0`, drops negative stock/cost rows, deduplicates `(Date, ItemID)`, and reconciles `RemainingStock = StartingStock + RestockedQuantity - UsedQuantity`.
- **Student Finance (`clean_student_finance`):** Normalizes `StudentID`, `Name`, `Course`, and `AccessEligible` (`Yes`/`No`), parses `DueDate`, `LastPaymentDate` (preserving `NaT` when `InstallmentsPaid == 0`), and `ObservationDate`, enforces `TotalFee > 0` and `0 <= DepositPaid <= TotalFee`, deduplicates `StudentID`, and repairs `Balance = TotalFee - DepositPaid`.

**Observed Cleaning Audit on Phase 1 Raw Data:** `transactions.csv` (`3,000 → 3,000`), `inventory_logs.csv` (`600 → 600`), and `student_finance.csv` (`350 → 350`) passed with `0` dropped rows, `0` duplicates, and `0` arithmetic repairs.

---

### 3.2 Merging POS Transactions & Inventory Logs (`src/data/merge_operations.py`)

Because `transactions.csv` logs walk-in receipts (3,000 rows) and `inventory_logs.csv` logs end-of-day stock audits per `(Date, ItemID)` (600 rows = 120 operating days × 5 items), reconciliation runs in three stages:

1. **Daily POS Aggregation:** Groups transactions by `Date` to compute daily revenue (`TotalRevenue = NGN 6,627,430.00`: `NGN 3,338,270.00` Cash vs. `NGN 3,289,160.00` Transfer), `CashRevenueShare`, and pivoted daily service volumes (`PrintingBWQty`, `PrintingColorQty`, `PhotocopyingQty`, `SpiralBindingQty`, `LaminationQty`).
2. **Left Merge on `Date` & Consumable Conversion Assumptions (`CONSUMABLE_FACTORS`):**
   - `ITM-01` (A4 Paper — `sheets`): `1.0` sheet per B&W print, Color print, or Photocopy (assumes single-sided 1:1 usage before spoilage).
   - `ITM-02` (Black Toner — `grams`): `0.04` g per B&W page (assumed synthetic yield of ~25 pages/gram, or ~2,500 pages per 100g cartridge).
   - `ITM-03` (Colour Toner — `grams`): `0.06` g per Color page (higher assumed ink/toner coverage per colour page).
   - `ITM-04` (Binding Covers & Rings — `sets`): `1.0` set per Spiral Binding service.
   - `ITM-05` (Lamination Pouches — `pouches`): `1.0` pouch per Lamination service.
   - *Note:* `CONSUMABLE_FACTORS` is stored as a configurable mapping so AICIC can calibrate yields to actual campus machines.
3. **Discrepancy Features & Zero-Recorded Handling:**
   - `UnaccountedUsage = UsedQuantity - RecordedServiceQuantity` (analyzed per item in its own physical unit—never summed into a mixed-unit physical total across sheets, grams, sets, and pouches).
   - `DiscrepancyRatio`:
     - `RecordedServiceQuantity > 0` → `UsedQuantity / RecordedServiceQuantity` (true mathematical ratio).
     - `RecordedServiceQuantity == 0` and `UsedQuantity == 0` → `1.0` (zero-usage match).
     - `RecordedServiceQuantity == 0` and `UsedQuantity > 0` (4 item-days) → **`NaN`** (mathematically undefined denominator, rather than fabricating a ratio) and **`ZeroRecordedUsageFlag = 1`** flags those special-case rows.
   - `EstimatedLeakageCostNGN = max(UnaccountedUsage, 0) * UnitCost` (common **NGN** financial unit across all 5 consumables).

**Observed Item-Level Reconciliation (`merged_daily_operations.csv`: 600 rows × 34 cols, synthetic estimates):**

| ItemID | Item Name | Unit | Days | Recorded | Used | Unaccounted | Est. Leakage Cost (NGN) | Max Defined Ratio | Zero-POS Flags |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `ITM-01` | A4 Paper | `sheets` | 120 | 88,403 | 88,639 | 236 | NGN 3,540.00 | 1.10 | 0 |
| `ITM-02` | Black Toner | `grams` | 120 | 1,035 | 1,313 | 278 | NGN 33,360.00 | 5.84 | 0 |
| `ITM-03` | Colour Toner | `grams` | 120 | 825 | 1,240 | 415 | NGN 62,250.00 | 12.88 | 3 |
| `ITM-04` | Binding Covers & Rings | `sets` | 120 | 1,956 | 2,263 | 307 | NGN 46,050.00 | 4.90 | 0 |
| `ITM-05` | Lamination Pouches | `pouches` | 120 | 3,388 | 3,833 | 445 | NGN 35,600.00 | 33.00 | 1 |
| **Total (Financial)** | **All 5 Consumables** | **NGN** | **600** | — | — | *(Heterogeneous units)* | **NGN 180,800.00** | **33.00** | **4** |

---

### 3.3 Student Finance Features & Target Clarification (`src/features/engineer_features.py`)

Relative to `ReferenceDate` (`ObservationDate = 2026-05-25` in Phase 1 data):
- Engineered features: `Balance` (`NGN`), `DepositRatio` (mean `0.5109`), `BalanceRatio`, `DaysUntilDue` (`1`–`45` days), `DaysSinceLastPayment`, `AvgInstallmentAmount` (`NGN`), `HasPriorOverdue`, and `HasMadePayment`.
- **Target Semantics (`WillDefaultWithin30Days` vs. `IsCurrentlyOverdue`):**
  - `IsCurrentlyOverdue = (ReferenceDate > DueDate) & (Balance > 0)` → **`0` students** at `ObservationDate`, because all simulated due dates are 1–45 days in the future.
  - `WillDefaultWithin30Days` → mapped from simulated `DefaultedWithin30Days` (**`108` / `30.86%`** future defaults vs. `242` / `69.14%` non-defaults). Naming the target `WillDefaultWithin30Days` accurately reflects what the model predicts (future 30-day default risk before the deadline arrives).

---

### 3.4 Leak-Free Scikit-Learn Pipelines (`src/features/pipelines.py`)

- `build_student_full_preprocessing_pipeline()` chains `StudentFeatureTransformer` and a `ColumnTransformer` (`SimpleImputer(strategy="median")` + `StandardScaler()` on `12` numeric features; mode imputation + `OneHotEncoder(handle_unknown="ignore")` on `Course`). Verified on an 80/20 stratified split: `280 × 18` train, `70 × 18` test, `0` NaNs.
- `build_anomaly_preprocessor()` includes `ZeroRecordedUsageFlag` and imputes the 4 undefined `DiscrepancyRatio` (`NaN`) rows cleanly (`600 × 14`, `0` NaNs).
- `build_student_clustering_preprocessor()` scales 6 behavioral payment features (`350 × 6`).

---

## 4. Verification Summary

- **Automated Tests (`tests/test_phase2_pipeline.py`):** `4/4` tests passed in `0.555s`.
- **Notebook (`notebooks/Phase_2_Data_Cleaning_Merging_Features.ipynb`):** Executed cleanly top-to-bottom (`65,304` bytes).
- **Processed CSVs:** `cleaned_transactions.csv` (`3,000 × 14`), `cleaned_inventory_logs.csv` (`600 × 9`), `merged_daily_operations.csv` (`600 × 34`), `cleaned_student_finance.csv` (`350 × 24`).
