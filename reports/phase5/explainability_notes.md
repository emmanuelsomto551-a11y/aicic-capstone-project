# Phase 5.1 - Classifier explainability notes

_All results describe the Phase 1 synthetic demonstration data, not real AICIC students, stock or sales._

## Generator consistency checks

- **PASS** - PreviousOverdueCount and the balance ratio are the top two groups. top two by permutation drop: ['PreviousOverdueCount', 'Balance ratio (TotalFee + DepositPaid)']
- **PASS** - Course is indistinguishable from zero (|mean drop| < 1 SD). mean drop -0.0015, SD 0.0403
- **PASS** - InstallmentsPaid is indistinguishable from zero (|mean drop| < 1 SD). mean drop -0.0104, SD 0.0611
- **PASS** - Deployed logistic coefficient is larger for prior overdues than for balance ratio. coef prev=+0.4722, balance=+0.2250; generator-implied weight ratio (prev/balance, standardised) = 1.37; model ratio = 2.10

## Deployed logistic regression (standardised)

| feature | coef | odds_ratio_per_1sd | abs_coef |
|---|---|---|---|
| num__PreviousOverdueCount | 0.4722 | 1.6036 | 0.4722 |
| num__BalanceRatio | 0.225 | 1.2523 | 0.225 |

## Random Forest - permutation importance (held-out folds)

| group | mean_auc_drop | sd |
|---|---|---|
| PreviousOverdueCount | 0.0613 | 0.0708 |
| Balance ratio (TotalFee + DepositPaid) | 0.0052 | 0.0815 |
| Course | -0.0015 | 0.0403 |
| InstallmentsPaid | -0.0104 | 0.0611 |
| Dates (DueDate, LastPaymentDate) | -0.0212 | 0.0353 |

## Random Forest - impurity importance (top 10, in-sample)

| feature | importance |
|---|---|
| AvgInstallmentAmount | 0.2239 |
| BalanceRatio | 0.1812 |
| DaysSinceLastPayment | 0.1766 |
| PreviousOverdueCount | 0.1537 |
| TotalFee | 0.0823 |
| InstallmentsPaid | 0.0749 |
| Course_Web Development | 0.0251 |
| Course_Software Engineering | 0.024 |
| Course_UI/UX Design | 0.0165 |
| Course_Cybersecurity | 0.0163 |

## How to read this

- Permutation importance is measured on data the model was not trained on; impurity importance is not, and favours continuous features.
- With n = 234 and a CV spread of about 0.07 AUC, trust the top two groups and the 'near zero' groups; do not read the order of small bars.
- The deployed model has two inputs by design, so Course and InstallmentsPaid have zero weight in it by construction. That check is only informative for the Random Forest and the full logistic regression.