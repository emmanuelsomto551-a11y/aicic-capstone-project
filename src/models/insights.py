"""Phase 5.4 - Five evidence-based business insights.

Every number in the text is computed here from the processed data, so the report cannot
drift from the repo.  Each insight has four separate parts, as the brief requires:
  observation     what the data directly shows
  evidence        which table/chart supports it
  recommendation  a management decision (NOT a model output)
  caveat          what the data cannot tell us

All findings concern the Phase 1 synthetic simulation.
"""
from __future__ import annotations

import json
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from .anomaly_explanations import build_explanation_table
from .model_utils import (
    CHARTS_DIR,
    load_merged_operations,
    load_student_frame,
    load_transactions,
    student_cohort,
)
from .phase5_common import (
    INSIGHT_TABLE_DIR,
    PHASE5_REPORT_DIR,
    SYNTHETIC_NOTICE,
    df_to_md,
    ensure_phase5_dirs,
    to_jsonable,
    wilson_interval,
)

TARGET = "WillDefaultWithin30Days"
ALPHA = 0.05
CHART_NAME = "business_insights_overview.png"


def _p(p: float) -> str:
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"


# --------------------------------------------------------------------------- 1
def insight_prior_overdue(stu: pd.DataFrame) -> tuple[dict[str, Any], pd.DataFrame]:
    coh = student_cohort(stu)
    g = coh.groupby("PreviousOverdueCount")[TARGET].agg(n="count", defaults="sum", rate="mean").reset_index()
    ci = [wilson_interval(int(r.defaults), int(r.n)) for r in g.itertuples()]
    g["ci_low"], g["ci_high"] = [c[0] for c in ci], [c[1] for c in ci]
    rho, p = stats.spearmanr(coh["PreviousOverdueCount"], coh[TARGET])
    first, last = g.iloc[0], g.iloc[-1]
    trend = "rises" if last.rate > first.rate else "does not rise"
    sig = (f"The rank correlation is rho = {rho:.2f} ({_p(p)})."
           if p < ALPHA else
           f"The rank correlation (rho = {rho:.2f}, {_p(p)}) is not significant at the 5% level, "
           "so the trend should be treated as suggestive.")
    obs = (f"In the {len(coh)} students due within 30 days, the default rate {trend} with prior "
           f"overdue history: {first.rate:.0%} (n = {int(first.n)}) with {int(first.PreviousOverdueCount)} "
           f"prior overdues versus {last.rate:.0%} (n = {int(last.n)}) with "
           f"{int(last.PreviousOverdueCount)}. {sig}")
    return {
        "title": ("Prior overdue history is the clearest default signal" if p < ALPHA
                  else "Prior overdue history points to higher default risk, but the trend is only suggestive"),
        "observation": obs,
        "evidence": "Table insight1_default_by_prior_overdue.csv; panel A of business_insights_overview.png; "
                    "importance ranking in overdue_feature_importance.png.",
        "recommendation": "Management decision: send fee reminders first to students with one or more prior "
                          "overdues who have an outstanding balance and are due within 30 days"
                          + ("." if p < ALPHA else " (a triage rule, since the trend is only suggestive at this sample size)."),
        "caveat": "The generator builds default risk from prior overdues, so this recovers a property of the "
                  "simulation rather than discovering it in real behaviour. Groups with few students have "
                  "wide intervals (see ci_low/ci_high).",
    }, g


# --------------------------------------------------------------------------- 2
def insight_horizon(stu: pd.DataFrame) -> tuple[dict[str, Any], pd.DataFrame]:
    coh = student_cohort(stu)
    outside = stu[stu["DaysUntilDue"] > 30]
    tbl = pd.DataFrame([
        {"group": "Due within 30 days", "students": len(coh), "defaults": int(coh[TARGET].sum()),
         "default_rate": float(coh[TARGET].mean()),
         "with_zero_balance": int((coh["Balance"] <= 0).sum())},
        {"group": "Due after 30 days", "students": len(outside), "defaults": int(outside[TARGET].sum()),
         "default_rate": float(outside[TARGET].mean()) if len(outside) else float("nan"),
         "with_zero_balance": int((outside["Balance"] <= 0).sum())},
    ])
    obs = (f"{len(coh)} of {len(stu)} students are due within 30 days and carry all "
           f"{int(coh[TARGET].sum())} recorded defaults ({coh[TARGET].mean():.0%} of that cohort). The other "
           f"{len(outside)} students have {int(outside[TARGET].sum())} defaults. This is by definition: the "
           f"target is 'default within 30 days', so it cannot occur for later due dates. "
           f"{int((coh['Balance'] <= 0).sum())} student(s) in the cohort have no balance and cannot default.")
    return {
        "title": "Default risk only exists inside the 30-day window",
        "observation": obs,
        "evidence": "Table insight2_horizon_split.csv; the gap between the all-350 and cohort oracle AUCs "
                    "reported in Phase 3/4.",
        "recommendation": "Management decision: time reminders to the 30 days before each due date, and run "
                          "the risk predictor weekly on students entering that window. Report 'outside the "
                          "30-day horizon' rather than a probability for students due later.",
        "caveat": "A model evaluated on all 350 students looks far better than it is (the later-due students "
                  "are trivially negative). Only the cohort result is a fair estimate.",
    }, tbl


# --------------------------------------------------------------------------- 3
def insight_loss_concentration(scored: pd.DataFrame, flagged: pd.DataFrame) -> tuple[dict[str, Any], pd.DataFrame]:
    total = float(scored["EstimatedLossNGN"].sum())
    fl = float(flagged["EstimatedLossNGN"].sum())
    n_days = int(pd.to_datetime(scored["Date"]).nunique())
    routine = total - fl
    tbl = pd.DataFrame([
        {"bucket": f"{len(flagged)} flagged item-days", "est_loss_ngn": fl, "share": fl / total if total else np.nan},
        {"bucket": "all other item-days (routine variation)", "est_loss_ngn": routine,
         "share": routine / total if total else np.nan},
    ])
    obs = (f"Across {len(scored)} item-days over {n_days} operating days, units used beyond recorded sales "
           f"cost about NGN {total:,.0f}. {len(flagged)} flagged item-days account for NGN {fl:,.0f} "
           f"({fl / total:.0%}); the remaining NGN {routine:,.0f} (about NGN {routine / n_days:,.0f} per day) "
           f"is routine day-to-day variation spread over every item-day.")
    return {
        "title": "Unaccounted usage is split between a few spikes and a steady background",
        "observation": obs,
        "evidence": "Table insight3_loss_concentration.csv; anomaly_explanations.csv and "
                    "inventory_anomaly_explained.png.",
        "recommendation": "Management decision: (a) review flagged item-days against that day's page-counter "
                          "readings and cash book; (b) set per-item alert thresholds rather than one global "
                          "number; (c) log starting and closing printer page-counter readings so routine "
                          "variation can be separated from real loss.",
        "caveat": "Costs are unit cost times unexplained units under the generator's consumption rules, and a "
                  "flag is a prompt for a human check, not proof of theft. The split reflects how the "
                  "simulation was built.",
    }, tbl


# --------------------------------------------------------------------------- 4
def insight_cash_share(scored: pd.DataFrame, tx: pd.DataFrame) -> tuple[dict[str, Any], pd.DataFrame]:
    t = tx.copy()
    t["Date"] = pd.to_datetime(t["Date"])
    cash = (t.assign(is_cash=t["PaymentMethod"].astype(str).str.strip().str.lower().eq("cash"))
             .assign(cash_amt=lambda d: d["TotalAmount"] * d["is_cash"])
             .groupby("Date").agg(cash=("cash_amt", "sum"), total=("TotalAmount", "sum")))
    cash["CashShare"] = cash["cash"] / cash["total"]
    s = scored.copy()
    s["Date"] = pd.to_datetime(s["Date"])
    daily = s.groupby("Date").agg(daily_unaccounted_ngn=("EstimatedLossNGN", "sum"),
                                  any_flag=("IsolationForestFlag", "max")).join(cash[["CashShare"]], how="inner")
    rho, p = stats.spearmanr(daily["CashShare"], daily["daily_unaccounted_ngn"])
    hi = daily["CashShare"] >= daily["CashShare"].median()
    mw = stats.mannwhitneyu(daily.loc[hi, "daily_unaccounted_ngn"], daily.loc[~hi, "daily_unaccounted_ngn"])
    flagged_days = daily[daily["any_flag"]]
    if p < ALPHA:
        finding = (f"A relationship was detected (rho = {rho:.2f}, {_p(p)}).")
        rec = ("Management decision: because higher-cash days show larger gaps in this data, add a "
               "cash-versus-receipt check on high-cash days, and confirm on real data first.")
    else:
        finding = (f"No relationship was detected (Spearman rho = {rho:.2f}, {_p(p)}; high- versus "
                   f"low-cash days, Mann-Whitney {_p(mw.pvalue)}).")
        rec = ("Management decision: do not add cash-specific controls on this evidence. Keep the "
               "cash-share monitor running and re-test the question once real transaction and stock data "
               "are available.")
    obs = (f"Over {len(daily)} operating days, daily cash share of revenue averaged "
           f"{daily['CashShare'].mean():.0%}. {finding} The {len(flagged_days)} days with at least one flagged "
           f"item had a mean cash share of {flagged_days['CashShare'].mean():.0%} versus "
           f"{daily.loc[~daily['any_flag'], 'CashShare'].mean():.0%} on other days.")
    tbl = daily.reset_index()
    return {
        "title": "Cash share shows no link to stock discrepancies" if p >= ALPHA
                 else "Cash share is associated with stock discrepancies",
        "observation": obs,
        "evidence": "Table insight4_cash_vs_discrepancy.csv; panel C of business_insights_overview.png.",
        "recommendation": rec,
        "caveat": "A null result in simulated data says nothing about real staff behaviour; it only says "
                  "the monitor found no pattern here.",
    }, tbl


# --------------------------------------------------------------------------- 5
def insight_revenue(tx: pd.DataFrame) -> tuple[dict[str, Any], pd.DataFrame]:
    t = tx.copy()
    t["Date"] = pd.to_datetime(t["Date"])
    daily = t.groupby("Date")["TotalAmount"].sum().rename("revenue").to_frame()
    daily["weekday"] = daily.index.day_name()
    order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"]
    tbl = (daily.groupby("weekday")["revenue"].agg(days="count", mean="mean", sd="std")
                .reindex([d for d in order if d in set(daily["weekday"])]).reset_index())
    groups = [g["revenue"].to_numpy() for _, g in daily.groupby("weekday") if len(g) > 1]
    h, p = stats.kruskal(*groups)
    cv = daily["revenue"].std() / daily["revenue"].mean()
    if p < ALPHA:
        finding = f"Weekday means differ (Kruskal-Wallis {_p(p)})."
        rec = ("Management decision: consider weekday-specific staffing or stock plans, after confirming "
               "the pattern on real data.")
    else:
        finding = f"Weekday means do not differ significantly (Kruskal-Wallis {_p(p)})."
        rec = ("Management decision: plan staffing and stock against the flat daily average, with a margin "
               "for day-to-day spread; there is no evidence yet for weekday-specific plans. Re-test when "
               "more weeks of real data exist.")
    obs = (f"Daily revenue averaged NGN {daily['revenue'].mean():,.0f} (SD NGN {daily['revenue'].std():,.0f}, "
           f"coefficient of variation {cv:.0%}) over {len(daily)} operating days. {finding}"
           + (" A weekly seasonal model has little to learn from a pattern like this." if p >= ALPHA else ""))
    return {
        "title": "Revenue is flat across the week" if p >= ALPHA else "Revenue differs across weekdays",
        "observation": obs,
        "evidence": "Table insight5_revenue_by_weekday.csv; panel D of business_insights_overview.png; "
                    "daily_revenue_trends.png and prophet_sales_forecast.png.",
        "recommendation": rec,
        "caveat": "Simulated sales may lack structure that real campus demand has (exam periods, registration "
                  "weeks, month-end), so this finding should be re-tested on real data.",
    }, tbl


# --------------------------------------------------------------------------- chart
def plot_overview(t1: pd.DataFrame, t3: pd.DataFrame, t4: pd.DataFrame, daily_rev: pd.DataFrame, path) -> None:
    fig, ax = plt.subplots(2, 2, figsize=(14, 10))
    a = ax[0, 0]
    a.bar(t1["PreviousOverdueCount"].astype(str), t1["rate"], color="#2a6f97",
          yerr=[t1["rate"] - t1["ci_low"], t1["ci_high"] - t1["rate"]], capsize=4)
    for i, r in enumerate(t1.itertuples()):
        a.text(i, 0.02, f"n={int(r.n)}", ha="center", color="white", fontsize=9)
    a.set_ylim(0, 1); a.set_xlabel("Previous overdue count"); a.set_ylabel("Default rate within 30 days")
    a.set_title("A. Default rate by prior overdues (due-window cohort, 95% CI)")

    b = ax[0, 1]
    b.bar(["Flagged item-days", "Routine variation"], t3["est_loss_ngn"], color=["#b5483a", "#8d99ae"])
    for i, v in enumerate(t3["est_loss_ngn"]):
        b.text(i, v, f"NGN {v:,.0f}", ha="center", va="bottom")
    b.set_ylabel("Estimated cost of unaccounted units (NGN)")
    b.set_title("B. Where the unaccounted-usage cost sits")

    c = ax[1, 0]
    c.scatter(t4["CashShare"], t4["daily_unaccounted_ngn"], s=14, alpha=0.6, color="#2a6f97")
    c.set_xlabel("Daily cash share of revenue"); c.set_ylabel("Daily unaccounted cost (NGN)")
    c.set_title("C. Cash share vs daily discrepancy cost")

    d = ax[1, 1]
    order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"]
    present = [w for w in order if w in set(daily_rev["weekday"])]
    data = [daily_rev.loc[daily_rev["weekday"] == w, "revenue"] for w in present]
    d.boxplot(data)                                   # no labels kwarg: renamed across matplotlib versions
    d.set_xticks(range(1, len(present) + 1))
    d.set_xticklabels([w[:3] for w in present])
    d.set_xlabel("Weekday"); d.set_ylabel("Daily revenue (NGN)")
    d.set_title("D. Daily revenue by weekday")
    fig.suptitle("Business insights overview (synthetic data)", fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(path, dpi=300)
    plt.close(fig)


# --------------------------------------------------------------------------- runner
def render_markdown(insights: list[dict[str, Any]]) -> str:
    out = ["# Phase 5.4 - Business insights", "", f"_{SYNTHETIC_NOTICE}_", "",
           "Each insight separates what the data shows from what management might do about it.", ""]
    for i, d in enumerate(insights, 1):
        out += [f"## {i}. {d['title']}", "",
                f"**What the data shows.** {d['observation']}", "",
                f"**Supporting evidence.** {d['evidence']}", "",
                f"**Recommendation.** {d['recommendation']}", "",
                f"**Caveat.** {d['caveat']}", ""]
    return "\n".join(out)


def run_insights(save: bool = True) -> dict[str, Any]:
    ensure_phase5_dirs()
    stu = load_student_frame()
    tx = load_transactions()
    flagged, scored = build_explanation_table()

    i1, t1 = insight_prior_overdue(stu)
    i2, t2 = insight_horizon(stu)
    i3, t3 = insight_loss_concentration(scored, flagged)
    i4, t4 = insight_cash_share(scored, tx)
    i5, t5 = insight_revenue(tx)
    insights = [i1, i2, i3, i4, i5]

    if save:
        for name, t in (("insight1_default_by_prior_overdue", t1), ("insight2_horizon_split", t2),
                        ("insight3_loss_concentration", t3), ("insight4_cash_vs_discrepancy", t4),
                        ("insight5_revenue_by_weekday", t5)):
            t.to_csv(INSIGHT_TABLE_DIR / f"{name}.csv", index=False)
        tx2 = tx.copy(); tx2["Date"] = pd.to_datetime(tx2["Date"])
        dr = tx2.groupby("Date")["TotalAmount"].sum().rename("revenue").to_frame()
        dr["weekday"] = dr.index.day_name()
        plot_overview(t1, t3, t4, dr, CHARTS_DIR / CHART_NAME)
        (PHASE5_REPORT_DIR / "business_insights.json").write_text(
            json.dumps(to_jsonable({"synthetic_data_notice": SYNTHETIC_NOTICE, "insights": insights}), indent=2),
            encoding="utf-8")
        (PHASE5_REPORT_DIR / "business_insights.md").write_text(render_markdown(insights), encoding="utf-8")
    return {"insights": insights, "tables": {"t1": t1, "t2": t2, "t3": t3, "t4": t4, "t5": t5}}


if __name__ == "__main__":
    print(render_markdown(run_insights()["insights"]))
