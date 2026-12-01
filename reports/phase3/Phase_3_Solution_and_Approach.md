# AICIC Integrated Operations: Business Centre & Student Finance Intelligence System
## Phase 3 — Exploratory Data Analysis & Visualization: Solution & Approach Guide

**Project Location:** `C:\Users\emman\Documents\CODING\AICIC\CAPSTONE PROJECT`  
**Phase Status:** Completed & Verified (`7/7` full test suite passing; 9 operational questions + SciPy tests; 6 charts exported to `charts/`)

> **Synthetic-Data & Currency Disclosure:** All findings, metrics, and visualizations in this report come from the Phase 1–2 **synthetic demonstration datasets** and assumed `CONSUMABLE_FACTORS` conversion rules—not observed AICIC operational revenue, stock losses, or real student records. Monetary values are expressed in **Nigerian Naira (NGN)**, and Phase 5 insights must frame results strictly as properties of the simulation unless validated against live AICIC data.

---

## 1. Statistical Rigor & Pre-Modeling Guardrails

Phase 3 combines Pandas aggregations (`groupby()`, `pivot_table()`, `pd.cut()`, `value_counts()`, weekly resampling) with **`scipy.stats` hypothesis tests** (`chi2_contingency`, `chisquare`, Kruskal-Wallis, one-way ANOVA, point-biserial correlation) so Phase 4 and Phase 5 never mistake random sampling noise or definitional leakage for real behavior:

1. **Definitional 30-Day Window (`DaysUntilDue <= 30`):** By rule, `WillDefaultWithin30Days` is `0` whenever `DaysUntilDue > 30` (`0/116`), compared to `108/234` (`46.15%`) within `<=30` days. Because `0/116` is built into the target rather than discovered behaviorally, Q8 and Q9 analyze the **`n = 234` due-within-30-days cohort**, and Phase 4 will evaluate models both with and without `DaysUntilDue` (including the theoretical generator oracle ceiling of **`ROC-AUC = 0.8090`** across all `350` vs. **`0.6332`** inside `n = 234`).
2. **Hypothesis Testing Separates Construction Noise from Real Risk Signal:**
   - **No pattern, by construction:** Hourly volume (`08:00` count `369` vs. `313–340`; `chi2 = 6.588, p = 0.5817`), weekday revenue (`Friday NGN 58,127` vs. `Thursday NGN 51,232.50`; `Kruskal H = 5.299, p = 0.3805`, `ANOVA F = 0.796, p = 0.5547`), and course default rates (`chi2 = 3.200, p = 0.6692` on `n = 234`; `p = 0.3323` on `n = 350`) reflect uniform simulation sampling rather than operational patterns.
   - **Deposit Ratio (real generator weight, underpowered univariately):** Although the generator's risk formula assigns `0.35` weight to `BalanceRatio = 1 - DepositRatio`, univariate tests show no statistically significant association in this sample (`chi2 = 1.806, p = 0.6136` across bands; point-biserial `r = -0.0981, p = 0.1348` on `n = 234`), plausibly within sampling variance at `~60` students per band.
   - **Primary Observable Signal:** **`PreviousOverdueCount`** (`chi2 = 13.319, p = 0.0098` on `n = 234`; `p = 0.0418` on `n = 350`) is the clearest statistically significant univariate risk driver (`33.98%` at `0` prior overdues rising to `70.59%` at `3` and `63.64%` at `4`).
3. **Computed Toner Truncation Audit (`NGN 16,460.40`):** Comparing exact fractional usage against daily `int()` truncation yields `1,096.12 g - 1,035 g = 61.12 g` (**`NGN 7,334.40`**) for `ITM-02` and `885.84 g - 825 g = 60.84 g` (**`NGN 9,126.00`**) for `ITM-03`, totaling **`NGN 16,460.40`**. However, `generate_datasets.py` and `merge_operations.py` both truncate symmetrically: normal-day `UnaccountedUsage` stays strictly in `[0, 3]` with **`0` rows outside `[0, 3]`**, so both sides would need to change together if continuous toner telemetry is added later.
4. **Routine Noise vs. Injected Anomalies (`NGN 95,440` vs. `NGN 85,360`):** Splitting `NGN 180,800.00` by `SyntheticAnomaly` shows **`NGN 95,440.00` (`52.8%`, `588` rows)** is normal operational variation (`0–3` units—not leakage), while **`NGN 85,360.00` (`47.2%`, `12` rows)** comes from the 12 injected spikes. Higher NGN totals for `ITM-03` (`NGN 62,250.00`) and `ITM-04` (`NGN 46,050.00`) reflect unit-cost weighting plus random anomaly placement—not an operational priority finding.

---

## 2. Business Centre Performance & Reconciliation (Q1 – Q7)

| ServiceType | Transactions | Total Quantity | Total Revenue (NGN) | Avg Ticket (NGN) | Revenue Share |
|---|---:|---:|---:|---:|---:|
| `Printing (Color)` | 584 | 14,764 | NGN 2,214,600.00 | NGN 3,792.12 | 33.42% |
| `Photocopying` | 600 | 46,236 | NGN 1,387,080.00 | NGN 2,311.80 | 20.93% |
| `Printing (B&W)` | 552 | 27,403 | NGN 1,370,150.00 | NGN 2,482.16 | 20.67% |
| `Spiral Binding` | 646 | 1,956 | NGN 978,000.00 | NGN 1,513.93 | 14.76% |
| `Lamination` | 618 | 3,388 | NGN 677,600.00 | NGN 1,096.44 | 10.22% |
| **Total** | **3,000** | **93,747** | **NGN 6,627,430.00** | **NGN 2,209.14** | **100.00%** |

- **Q1–Q4 (Trends, Hours & Weekdays):** Revenue averages `NGN 55,228.58/day` (`120` operating days), led by `Printing (Color)` (`33.42%`). Hourly and weekday differences exhibit **no pattern, by construction** (`hourly p = 0.5817`, `Kruskal p = 0.3805`, `ANOVA p = 0.5547`). Because Sundays are excluded (Mon–Sat schedule) and weekly seasonality is minimal, Phase 4 Prophet forecasting will use operating-day lag features and benchmark directly against moving-average and seasonal-naive baselines.
- **Q5–Q7 (Payment Mix, Discrepancy & Cash Share):** `Cash` (`50.37%`, `NGN 3,338,270.00`) and `Transfer` (`49.63%`, `NGN 3,289,160.00`) split revenue evenly. Comparing cash-share bands via **normal-day medians** (`NGN 775` / `NGN 800` / `NGN 870`, excluding `11` anomaly days so spikes do not skew bands) confirms **no cash–leakage relationship** (`all-days r = -0.0184`, `Spearman rho = +0.1006`, `normal-days r = +0.1549`). Low-cost item anomalies (e.g., `2026-03-25` A4 Paper `NGN 660`) demonstrate why Phase 4 Isolation Forest must operate at **`(Date, ItemID)` item-day granularity (`600` rows, `contamination = 12/600 = 0.02`)** and be benchmarked against a simple rule (`UnaccountedUsage > 3`).

---

## 3. Student Finance Drivers & Phase 4 Modeling Plan (Q8 – Q9)

Evaluating behavioral risk on the **`n = 234` due-within-30-days cohort** (`108` defaults / `46.15%`):
- **`PreviousOverdueCount` (`chi2 = 13.319, p = 0.0098`):** Default rates climb from **`33.98%` (`35/103`)** at `0` prior overdues to **`50.91%` (`28/55`)** at `1`, **`54.17%` (`26/48`)** at `2`, and **`70.59%` (`12/17`)** at `3` (`63.64%` / `7/11` at `4`).
- **`DepositRatio` (`chi2 = 1.806, p = 0.6136`, `r = -0.0981, p = 0.1348`):** Shows a directional decline (`52.46%` at `0–25%` → `40.98%` at `75–100%`) consistent with `0.35 * BalanceRatio` in the generator, though underpowered univariately at `~60` students per band.
- **`Course` (`chi2 = 3.200, p = 0.6692`):** No pattern by construction across the six courses (`36.11%–54.76%`).
- **Pre-Modeling Phase 4 Commitments:**
  1. Compare `full` vs. `reduced` feature sets with `RepeatedStratifiedKFold`, testing both with and without `DaysUntilDue` and benchmarking against the theoretical oracle AUC ceilings (`0.8090` all `350`; `0.6332` `due <= 30d`).
  2. Train item-day Isolation Forest (`contamination=0.02`, standard vs. NGN-weighted features) and compare directly to `UnaccountedUsage > 3`.
  3. Benchmark Prophet and supervised operating-day lag forecasters against moving-average / seasonal-naive baselines without calendar Sunday gaps.
  4. Fit K-Means student segmentation with `HasMadePayment` + `add_indicator=True` on missing values.

---

## 4. Verification & Project Defence Q&A

- **Tests (`python -m unittest discover -s tests -v`):** **`7/7` tests passed**.
- **Notebook:** `notebooks/Phase_3_Exploratory_Data_Analysis.ipynb` executed cleanly (`1,480,754` bytes), exporting 6 charts to `charts/`.
- **Q1 (Why does Colour Toner have NGN 62,250 excess cost, and is it a real operational finding?):** That NGN figure reflects two simulation mechanics—high unit cost weighting (`NGN 150.00/g`) and random placement of the 12 synthetic anomalies—across a dataset where 52.8% (`NGN 95,440.00`) is routine `0–3` unit variation. It demonstrates financial aggregation in NGN without mixing physical units, not a real operational priority claim.
- **Q2 (Why avoid claiming a cash-leakage link or course-based risk profile?):** Statistical tests show `r = -0.0184` for cash share and `p = 0.6692` for courses (`p = 0.3805` for weekdays, `p = 0.5817` for hours)—all uniform by construction. The only statistically significant univariate driver in the sample is `PreviousOverdueCount` (`p = 0.0098`).
