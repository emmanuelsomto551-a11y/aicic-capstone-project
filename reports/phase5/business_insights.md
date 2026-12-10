# Phase 5.4 - Business insights

_All results describe the Phase 1 synthetic demonstration data, not real AICIC students, stock or sales._

Each insight separates what the data shows from what management might do about it.

## 1. Prior overdue history is the clearest default signal

**What the data shows.** In the 234 students due within 30 days, the default rate rises with prior overdue history: 34% (n = 103) with 0 prior overdues versus 64% (n = 11) with 4. The rank correlation is rho = 0.23 (p < 0.001).

**Supporting evidence.** Table insight1_default_by_prior_overdue.csv; panel A of business_insights_overview.png; importance ranking in overdue_feature_importance.png.

**Recommendation.** Management decision: send fee reminders first to students with one or more prior overdues who have an outstanding balance and are due within 30 days.

**Caveat.** The generator builds default risk from prior overdues, so this recovers a property of the simulation rather than discovering it in real behaviour. Groups with few students have wide intervals (see ci_low/ci_high).

## 2. Default risk only exists inside the 30-day window

**What the data shows.** 234 of 350 students are due within 30 days and carry all 108 recorded defaults (46% of that cohort). The other 116 students have 0 defaults. This is by definition: the target is 'default within 30 days', so it cannot occur for later due dates. 0 student(s) in the cohort have no balance and cannot default.

**Supporting evidence.** Table insight2_horizon_split.csv; the gap between the all-350 and cohort oracle AUCs reported in Phase 3/4.

**Recommendation.** Management decision: time reminders to the 30 days before each due date, and run the risk predictor weekly on students entering that window. Report 'outside the 30-day horizon' rather than a probability for students due later.

**Caveat.** A model evaluated on all 350 students looks far better than it is (the later-due students are trivially negative). Only the cohort result is a fair estimate.

## 3. Unaccounted usage is split between a few spikes and a steady background

**What the data shows.** Across 600 item-days over 120 operating days, units used beyond recorded sales cost about NGN 180,800. 12 flagged item-days account for NGN 85,360 (47%); the remaining NGN 95,440 (about NGN 795 per day) is routine day-to-day variation spread over every item-day.

**Supporting evidence.** Table insight3_loss_concentration.csv; anomaly_explanations.csv and inventory_anomaly_explained.png.

**Recommendation.** Management decision: (a) review flagged item-days against that day's page-counter readings and cash book; (b) set per-item alert thresholds rather than one global number; (c) log starting and closing printer page-counter readings so routine variation can be separated from real loss.

**Caveat.** Costs are unit cost times unexplained units under the generator's consumption rules, and a flag is a prompt for a human check, not proof of theft. The split reflects how the simulation was built.

## 4. Cash share shows no link to stock discrepancies

**What the data shows.** Over 120 operating days, daily cash share of revenue averaged 50%. No relationship was detected (Spearman rho = 0.10, p = 0.274; high- versus low-cash days, Mann-Whitney p = 0.692). The 11 days with at least one flagged item had a mean cash share of 51% versus 50% on other days.

**Supporting evidence.** Table insight4_cash_vs_discrepancy.csv; panel C of business_insights_overview.png.

**Recommendation.** Management decision: do not add cash-specific controls on this evidence. Keep the cash-share monitor running and re-test the question once real transaction and stock data are available.

**Caveat.** A null result in simulated data says nothing about real staff behaviour; it only says the monitor found no pattern here.

## 5. Revenue is flat across the week

**What the data shows.** Daily revenue averaged NGN 55,229 (SD NGN 12,205, coefficient of variation 22%) over 120 operating days. Weekday means do not differ significantly (Kruskal-Wallis p = 0.380). A weekly seasonal model has little to learn from a pattern like this.

**Supporting evidence.** Table insight5_revenue_by_weekday.csv; panel D of business_insights_overview.png; daily_revenue_trends.png and prophet_sales_forecast.png.

**Recommendation.** Management decision: plan staffing and stock against the flat daily average, with a margin for day-to-day spread; there is no evidence yet for weekday-specific plans. Re-test when more weeks of real data exist.

**Caveat.** Simulated sales may lack structure that real campus demand has (exam periods, registration weeks, month-end), so this finding should be re-tested on real data.
