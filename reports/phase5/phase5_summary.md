# Phase 5 summary - Explainability and business interpretation

_All results describe the Phase 1 synthetic demonstration data, not real AICIC students, stock or sales._

## 5.1 Classifier explainability

- **PASS**: PreviousOverdueCount and the balance ratio are the top two groups (top two by permutation drop: ['PreviousOverdueCount', 'Balance ratio (TotalFee + DepositPaid)'])
- **PASS**: Course is indistinguishable from zero (|mean drop| < 1 SD) (mean drop -0.0015, SD 0.0403)
- **PASS**: InstallmentsPaid is indistinguishable from zero (|mean drop| < 1 SD) (mean drop -0.0104, SD 0.0611)
- **PASS**: Deployed logistic coefficient is larger for prior overdues than for balance ratio (coef prev=+0.4722, balance=+0.2250; generator-implied weight ratio (prev/balance, standardised) = 1.37; model ratio = 2.10)

Chart: `charts/overdue_feature_importance.png`. Notes: `reports/phase5/explainability_notes.md`.

## 5.2 Anomaly explanations

12 of 600 item-days flagged, covering NGN 85,360 (47%) of NGN 180,800 estimated unaccounted cost. An anomaly flag is a prompt for a human check, not proof of theft or misconduct.

Files: `reports/phase5/anomaly_explanations.csv|md`, `charts/inventory_anomaly_explained.png`.

## 5.3 Retraining and versioning

- `overdue_classifier`: promoted = True - not worse than active by more than the margin: 0.6352 vs active 0.6352 (allowed drop 0.0200)
- `inventory_isolation_forest`: promoted = True - not worse than active by more than the margin: 1.0000 vs active 1.0000 (allowed drop 0.1000)
- `sales_forecaster`: promoted = True - not worse than active by more than the margin: 11067.0942 vs active 11067.0942 (allowed rise 553.3547)
- `student_kmeans_cluster`: promoted = True - not worse than active by more than the margin: 0.2079 vs active 0.2079 (allowed drop 0.0200)

This is a demonstration on synthetic data. Registry: `models/registry.json`.

## 5.4 Business insights

1. **Prior overdue history is the clearest default signal** - In the 234 students due within 30 days, the default rate rises with prior overdue history: 34% (n = 103) with 0 prior overdues versus 64% (n = 11) with 4. The rank correlation is rho = 0.23 (p < 0.001).
2. **Default risk only exists inside the 30-day window** - 234 of 350 students are due within 30 days and carry all 108 recorded defaults (46% of that cohort). The other 116 students have 0 defaults. This is by definition: the target is 'default within 30 days', so it cannot occur for later due dates. 0 student(s) in the cohort have no balance and cannot default.
3. **Unaccounted usage is split between a few spikes and a steady background** - Across 600 item-days over 120 operating days, units used beyond recorded sales cost about NGN 180,800. 12 flagged item-days account for NGN 85,360 (47%); the remaining NGN 95,440 (about NGN 795 per day) is routine day-to-day variation spread over every item-day.
4. **Cash share shows no link to stock discrepancies** - Over 120 operating days, daily cash share of revenue averaged 50%. No relationship was detected (Spearman rho = 0.10, p = 0.274; high- versus low-cash days, Mann-Whitney p = 0.692). The 11 days with at least one flagged item had a mean cash share of 51% versus 50% on other days.
5. **Revenue is flat across the week** - Daily revenue averaged NGN 55,229 (SD NGN 12,205, coefficient of variation 22%) over 120 operating days. Weekday means do not differ significantly (Kruskal-Wallis p = 0.380). A weekly seasonal model has little to learn from a pattern like this.

Full text: `reports/phase5/business_insights.md`.