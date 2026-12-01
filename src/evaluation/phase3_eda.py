"""Phase 3: Exploratory Data Analysis & Publication-Quality Visualizations.

Answers nine operational questions across the Business Centre and Student Finance
processed datasets using Pandas aggregations and SciPy hypothesis tests, and
saves six publication-quality charts (300 DPI PNG) to `charts/`.
"""

from __future__ import annotations

import gc
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from scipy import stats
import seaborn as sns
from sklearn.metrics import roc_auc_score


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
CHARTS_DIR = PROJECT_ROOT / "charts"
REPORT_DIR = PROJECT_ROOT / "reports" / "phase3"

DAY_ORDER = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"]


def _configure_plot_style() -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update(
        {
            "figure.dpi": 100,
            "savefig.dpi": 200,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 9,
        }
    )


def load_processed_datasets() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load the three Phase 2 processed datasets with parsed dates."""
    tx = pd.read_csv(PROCESSED_DIR / "cleaned_transactions.csv", parse_dates=["Date"])
    merged = pd.read_csv(PROCESSED_DIR / "merged_daily_operations.csv", parse_dates=["Date"])
    stu = pd.read_csv(
        PROCESSED_DIR / "cleaned_student_finance.csv",
        parse_dates=["DueDate", "LastPaymentDate", "ReferenceDate"],
    )
    return tx, merged, stu


def compute_operational_questions(
    tx: pd.DataFrame, merged: pd.DataFrame, stu: pd.DataFrame
) -> dict[str, Any]:
    """Compute Pandas summaries and hypothesis tests answering 9 operational questions."""
    # Q1: Daily & weekly revenue trends by ServiceType
    daily_rev = (
        tx.groupby("Date", as_index=False)
        .agg(TotalRevenue=("TotalAmount", "sum"), Transactions=("TransactionID", "count"))
        .sort_values("Date")
    )
    daily_rev["Rolling7dRevenue"] = daily_rev["TotalRevenue"].rolling(7, min_periods=1).mean()

    tx_iso = tx.copy()
    tx_iso["YearWeek"] = tx_iso["Date"].dt.to_period("W-SUN").apply(lambda p: p.start_time)
    weekly_service_rev = (
        tx_iso.pivot_table(
            index="YearWeek",
            columns="ServiceType",
            values="TotalAmount",
            aggfunc="sum",
            fill_value=0.0,
        )
        .sort_index()
    )

    # Q2: Day-of-week revenue and significance test
    dow_summary = (
        tx.groupby("DayOfWeek", as_index=False)
        .agg(
            OperatingDays=("Date", "nunique"),
            Transactions=("TransactionID", "count"),
            TotalRevenue=("TotalAmount", "sum"),
        )
    )
    dow_summary["AvgDailyRevenue"] = dow_summary["TotalRevenue"] / dow_summary["OperatingDays"]
    dow_summary["DayOrder"] = dow_summary["DayOfWeek"].map({d: i for i, d in enumerate(DAY_ORDER)})
    dow_summary = dow_summary.sort_values("DayOrder").drop(columns=["DayOrder"]).reset_index(drop=True)

    daily_by_dow = tx.groupby(["Date", "DayOfWeek"], as_index=False)["TotalAmount"].sum()
    dow_groups = [grp["TotalAmount"].values for _, grp in daily_by_dow.groupby("DayOfWeek")]
    weekday_kw_stat, weekday_kw_p = stats.kruskal(*dow_groups)
    weekday_anova_f, weekday_anova_p = stats.f_oneway(*dow_groups)

    # Q3: Peak operating hours & uniformity check
    hourly_summary = (
        tx.groupby("Hour", as_index=False)
        .agg(
            Transactions=("TransactionID", "count"),
            TotalRevenue=("TotalAmount", "sum"),
            TotalQuantity=("Quantity", "sum"),
        )
        .sort_values("Hour")
    )
    hourly_chi2, hourly_uniform_p = stats.chisquare(hourly_summary["Transactions"].values)

    # Q4: ServiceType value counts, revenue share, and average ticket size
    service_summary = (
        tx.groupby("ServiceType", as_index=False)
        .agg(
            Transactions=("TransactionID", "count"),
            TotalQuantity=("Quantity", "sum"),
            TotalRevenue=("TotalAmount", "sum"),
            AvgTicketNGN=("TotalAmount", "mean"),
        )
        .sort_values("TotalRevenue", ascending=False)
        .reset_index(drop=True)
    )
    service_summary["RevenueSharePct"] = (
        service_summary["TotalRevenue"] / service_summary["TotalRevenue"].sum()
    ) * 100.0

    # Q5: Cash vs Transfer payment split
    payment_summary = (
        tx.groupby("PaymentMethod", as_index=False)
        .agg(
            Transactions=("TransactionID", "count"),
            TotalRevenue=("TotalAmount", "sum"),
            AvgTicketNGN=("TotalAmount", "mean"),
        )
        .sort_values("TotalRevenue", ascending=False)
    )
    payment_summary["RevenueSharePct"] = (
        payment_summary["TotalRevenue"] / payment_summary["TotalRevenue"].sum()
    ) * 100.0

    # Q6: Item-level & daily inventory discrepancies + toner truncation audit
    item_discrepancy = (
        merged.groupby(["ItemID", "ItemName", "Unit"], as_index=False)
        .agg(
            Days=("Date", "count"),
            TotalRecorded=("RecordedServiceQuantity", "sum"),
            TotalUsed=("UsedQuantity", "sum"),
            TotalUnaccounted=("UnaccountedUsage", "sum"),
            EstimatedLeakageCostNGN=("EstimatedLeakageCostNGN", "sum"),
            MaxDefinedRatio=("DiscrepancyRatio", "max"),
            ZeroRecordedFlags=("ZeroRecordedUsageFlag", "sum"),
        )
        .sort_values("EstimatedLeakageCostNGN", ascending=False)
        .reset_index(drop=True)
    )

    bw_pages = int(tx.loc[tx["ServiceType"] == "Printing (B&W)", "Quantity"].sum())
    color_pages = int(tx.loc[tx["ServiceType"] == "Printing (Color)", "Quantity"].sum())
    itm02_exact_g = float(bw_pages * 0.04)
    itm02_trunc_g = int(merged.loc[merged["ItemID"] == "ITM-02", "RecordedServiceQuantity"].sum())
    itm02_unit_cost = float(merged.loc[merged["ItemID"] == "ITM-02", "UnitCost"].iloc[0])
    itm03_exact_g = float(color_pages * 0.06)
    itm03_trunc_g = int(merged.loc[merged["ItemID"] == "ITM-03", "RecordedServiceQuantity"].sum())
    itm03_unit_cost = float(merged.loc[merged["ItemID"] == "ITM-03", "UnitCost"].iloc[0])

    itm02_trunc_cost = (itm02_exact_g - itm02_trunc_g) * itm02_unit_cost
    itm03_trunc_cost = (itm03_exact_g - itm03_trunc_g) * itm03_unit_cost
    normal_rows = merged[merged["SyntheticAnomaly"] == 0]
    anom_rows = merged[merged["SyntheticAnomaly"] == 1]

    toner_truncation_audit = {
        "itm02_exact_grams": itm02_exact_g,
        "itm02_daily_int_grams": itm02_trunc_g,
        "itm02_truncation_diff_ngn": float(itm02_trunc_cost),
        "itm03_exact_grams": itm03_exact_g,
        "itm03_daily_int_grams": itm03_trunc_g,
        "itm03_truncation_diff_ngn": float(itm03_trunc_cost),
        "total_truncation_diff_ngn": float(itm02_trunc_cost + itm03_trunc_cost),
        "normal_unaccounted_min": int(normal_rows["UnaccountedUsage"].min()),
        "normal_unaccounted_max": int(normal_rows["UnaccountedUsage"].max()),
        "normal_outside_0_to_3_count": int(
            ((normal_rows["UnaccountedUsage"] < 0) | (normal_rows["UnaccountedUsage"] > 3)).sum()
        ),
        "explanation": (
            "Both generate_datasets.py and merge_operations.py apply int() daily truncation "
            "to expected toner usage. Normal-day UnaccountedUsage remains strictly within [0, 3], "
            "showing truncation cancels; changing only one side would create ~NGN 16,460.40 of bias."
        ),
    }

    anomaly_cost_split = {
        "routine_variation_rows": int(len(normal_rows)),
        "routine_variation_cost_ngn": float(normal_rows["EstimatedLeakageCostNGN"].sum()),
        "injected_anomaly_rows": int(len(anom_rows)),
        "injected_anomaly_cost_ngn": float(anom_rows["EstimatedLeakageCostNGN"].sum()),
        "total_excess_cost_ngn": float(merged["EstimatedLeakageCostNGN"].sum()),
    }

    daily_discrepancy = (
        merged.groupby("Date", as_index=False)
        .agg(
            DailyLeakageCostNGN=("EstimatedLeakageCostNGN", "sum"),
            CashRevenueShare=("CashRevenueShare", "first"),
            TotalRevenue=("TotalRevenue", "first"),
            TotalTransactions=("TotalTransactions", "first"),
            HasSyntheticAnomaly=("SyntheticAnomaly", "max"),
        )
        .sort_values("Date")
    )
    top_leakage_days = daily_discrepancy.sort_values(
        "DailyLeakageCostNGN", ascending=False
    ).head(10)

    # Q7: Correlation between CashRevenueShare and daily leakage (all days vs normal days only)
    cash_corr_pearson = float(
        daily_discrepancy["CashRevenueShare"].corr(daily_discrepancy["DailyLeakageCostNGN"])
    )
    cash_corr_spearman = float(
        daily_discrepancy["CashRevenueShare"].corr(
            daily_discrepancy["DailyLeakageCostNGN"], method="spearman"
        )
    )
    normal_only = daily_discrepancy[daily_discrepancy["HasSyntheticAnomaly"] == 0].copy()
    cash_corr_normal_pearson = float(
        normal_only["CashRevenueShare"].corr(normal_only["DailyLeakageCostNGN"])
    )

    daily_discrepancy["CashBand"] = pd.cut(
        daily_discrepancy["CashRevenueShare"],
        bins=[0.0, 0.45, 0.55, 1.0],
        labels=["Low Cash (<45%)", "Balanced (45-55%)", "High Cash (>55%)"],
        include_lowest=True,
    )
    cash_band_summary = (
        daily_discrepancy.groupby("CashBand", observed=False, as_index=False)
        .agg(
            Days=("Date", "count"),
            MeanLeakageNGN=("DailyLeakageCostNGN", "mean"),
            MedianLeakageNGN=("DailyLeakageCostNGN", "median"),
            AnomalyDays=("HasSyntheticAnomaly", "sum"),
        )
    )

    normal_only["CashBand"] = pd.cut(
        normal_only["CashRevenueShare"],
        bins=[0.0, 0.45, 0.55, 1.0],
        labels=["Low Cash (<45%)", "Balanced (45-55%)", "High Cash (>55%)"],
        include_lowest=True,
    )
    cash_band_normal_summary = (
        normal_only.groupby("CashBand", observed=False, as_index=False)
        .agg(
            NormalDays=("Date", "count"),
            MeanLeakageNGN=("DailyLeakageCostNGN", "mean"),
            MedianLeakageNGN=("DailyLeakageCostNGN", "median"),
        )
    )

    # Q8 & Q9: Student finance on ALL 350 AND on the <=30d eligible cohort (n=234)
    # Note: DaysUntilDue <= 30 is built into the target definition (0/116 >30d default by rule).
    stu_30d = stu[stu["DaysUntilDue"] <= 30].copy()

    def _student_cohort_stats(df: pd.DataFrame) -> dict[str, Any]:
        df_tmp = df.copy()
        df_tmp["DepositBand"] = pd.cut(
            df_tmp["DepositRatio"],
            bins=[0.0, 0.25, 0.50, 0.75, 1.0],
            labels=["0-25%", "25-50%", "50-75%", "75-100%"],
            include_lowest=True,
        )
        course_tbl = (
            df_tmp.groupby("Course", as_index=False)
            .agg(
                Students=("StudentID", "count"),
                DefaultCount=("WillDefaultWithin30Days", "sum"),
                DefaultRate=("WillDefaultWithin30Days", "mean"),
                MeanBalanceNGN=("Balance", "mean"),
                MeanDepositRatio=("DepositRatio", "mean"),
            )
            .sort_values("DefaultRate", ascending=False)
            .reset_index(drop=True)
        )
        dep_tbl = (
            df_tmp.groupby("DepositBand", observed=False, as_index=False)
            .agg(
                Students=("StudentID", "count"),
                DefaultCount=("WillDefaultWithin30Days", "sum"),
                DefaultRate=("WillDefaultWithin30Days", "mean"),
                MeanBalanceNGN=("Balance", "mean"),
            )
        )
        prior_tbl = (
            df_tmp.groupby("PreviousOverdueCount", as_index=False)
            .agg(
                Students=("StudentID", "count"),
                DefaultCount=("WillDefaultWithin30Days", "sum"),
                DefaultRate=("WillDefaultWithin30Days", "mean"),
            )
            .sort_values("PreviousOverdueCount")
        )
        c_chi2, c_p, _, _ = stats.chi2_contingency(
            pd.crosstab(df_tmp["Course"], df_tmp["WillDefaultWithin30Days"])
        )
        d_chi2, d_p, _, _ = stats.chi2_contingency(
            pd.crosstab(df_tmp["DepositBand"], df_tmp["WillDefaultWithin30Days"])
        )
        p_chi2, p_p, _, _ = stats.chi2_contingency(
            pd.crosstab(df_tmp["PreviousOverdueCount"], df_tmp["WillDefaultWithin30Days"])
        )
        r_dep, r_dep_p = stats.pointbiserialr(
            df_tmp["DepositRatio"], df_tmp["WillDefaultWithin30Days"]
        )
        return {
            "n": int(len(df_tmp)),
            "default_count": int(df_tmp["WillDefaultWithin30Days"].sum()),
            "default_rate": float(df_tmp["WillDefaultWithin30Days"].mean()),
            "course_summary": course_tbl,
            "deposit_band_summary": dep_tbl,
            "prior_overdue_summary": prior_tbl,
            "tests": {
                "course_chi2": float(c_chi2),
                "course_p": float(c_p),
                "deposit_band_chi2": float(d_chi2),
                "deposit_band_p": float(d_p),
                "deposit_ratio_pointbiserial_r": float(r_dep),
                "deposit_ratio_pointbiserial_p": float(r_dep_p),
                "prior_overdue_chi2": float(p_chi2),
                "prior_overdue_p": float(p_p),
            },
        }

    all_stu_stats = _student_cohort_stats(stu)
    cohort_30d_stats = _student_cohort_stats(stu_30d)

    stu_win = stu.copy()
    stu_win["DueWindow"] = np.where(
        stu_win["DaysUntilDue"] <= 30, "Within 30 Days (<=30d)", "Beyond 30 Days (>30d)"
    )
    due_window_summary = stu_win.groupby("DueWindow", as_index=False).agg(
        Students=("StudentID", "count"),
        DefaultCount=("WillDefaultWithin30Days", "sum"),
        DefaultRate=("WillDefaultWithin30Days", "mean"),
    )

    # Theoretical oracle ceiling from generator's risk_score formula (Phase 4 leakage benchmark)
    oracle_risk_all = np.where(
        (stu["Balance"] > 0) & (stu["DaysUntilDue"] <= 30),
        np.minimum(0.15 + stu["PreviousOverdueCount"] * 0.12 + stu["BalanceRatio"] * 0.35, 0.95),
        0.0,
    )
    oracle_risk_30d = np.where(
        stu_30d["Balance"] > 0,
        np.minimum(
            0.15 + stu_30d["PreviousOverdueCount"] * 0.12 + stu_30d["BalanceRatio"] * 0.35,
            0.95,
        ),
        0.0,
    )
    oracle_ceiling = {
        "oracle_auc_all_350": float(roc_auc_score(stu["WillDefaultWithin30Days"], oracle_risk_all)),
        "oracle_auc_due_30d": float(roc_auc_score(stu_30d["WillDefaultWithin30Days"], oracle_risk_30d)),
    }

    return {
        "daily_rev": daily_rev,
        "weekly_service_rev": weekly_service_rev,
        "dow_summary": dow_summary,
        "weekday_tests": {
            "kruskal_h": float(weekday_kw_stat),
            "kruskal_p": float(weekday_kw_p),
            "anova_f": float(weekday_anova_f),
            "anova_p": float(weekday_anova_p),
        },
        "hourly_summary": hourly_summary,
        "hourly_uniform_test": {
            "chi2": float(hourly_chi2),
            "p": float(hourly_uniform_p),
        },
        "service_summary": service_summary,
        "payment_summary": payment_summary,
        "item_discrepancy": item_discrepancy,
        "toner_truncation_audit": toner_truncation_audit,
        "anomaly_cost_split": anomaly_cost_split,
        "daily_discrepancy": daily_discrepancy,
        "top_leakage_days": top_leakage_days,
        "cash_corr_pearson": cash_corr_pearson,
        "cash_corr_spearman": cash_corr_spearman,
        "cash_corr_normal_pearson": cash_corr_normal_pearson,
        "cash_band_summary": cash_band_summary,
        "cash_band_normal_summary": cash_band_normal_summary,
        "course_summary": all_stu_stats["course_summary"],
        "deposit_band_summary": all_stu_stats["deposit_band_summary"],
        "prior_overdue_summary": all_stu_stats["prior_overdue_summary"],
        "all_student_tests": all_stu_stats["tests"],
        "cohort_30d": cohort_30d_stats,
        "due_window_summary": due_window_summary,
        "oracle_ceiling": oracle_ceiling,
    }


def generate_phase3_charts(
    tx: pd.DataFrame, merged: pd.DataFrame, stu: pd.DataFrame, eda: dict[str, Any]
) -> list[Path]:
    """Generate and save 6 publication-quality PNG charts into `charts/`."""
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    _configure_plot_style()
    saved_paths: list[Path] = []

    ngn_fmt = mticker.FuncFormatter(lambda x, _: f"NGN {x:,.0f}")
    ngn_k_fmt = mticker.FuncFormatter(lambda x, _: f"NGN {x / 1000:,.0f}k" if x > 0 else "NGN 0")

    # 1. Daily & Weekly Revenue Trends
    fig, axes = plt.subplots(2, 1, figsize=(12, 8))
    daily_rev = eda["daily_rev"]
    axes[0].plot(
        daily_rev["Date"],
        daily_rev["TotalRevenue"],
        color="#93c5fd",
        linewidth=1.3,
        label="Daily Revenue",
    )
    axes[0].plot(
        daily_rev["Date"],
        daily_rev["Rolling7dRevenue"],
        color="#1e3a8a",
        linewidth=2.3,
        label="7-Day Rolling Average",
    )
    axes[0].set_title("Daily Business Centre Revenue & 7-Day Trend (Synthetic Data)")
    axes[0].set_ylabel("Revenue (NGN)")
    axes[0].yaxis.set_major_formatter(ngn_fmt)
    axes[0].legend(loc="upper right")

    weekly = eda["weekly_service_rev"].copy()
    weekly.index = weekly.index.strftime("%b %d")
    weekly.plot(kind="bar", stacked=True, ax=axes[1], colormap="tab10", width=0.78)
    axes[1].set_title("Weekly Revenue Composition by Service Type")
    axes[1].set_xlabel("Week Starting Date (2026)")
    axes[1].set_ylabel("Weekly Revenue (NGN)")
    axes[1].yaxis.set_major_formatter(ngn_fmt)
    axes[1].tick_params(axis="x", rotation=45)
    axes[1].legend(title="Service Type", bbox_to_anchor=(1.01, 1), loc="upper left")

    fig.tight_layout()
    out1 = CHARTS_DIR / "daily_revenue_trends.png"
    fig.savefig(out1, bbox_inches="tight")
    plt.close(fig)
    gc.collect()
    saved_paths.append(out1)

    # 2. Operating Hours & Weekday Revenue (annotated with hypothesis-test p-values)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    hourly = eda["hourly_summary"]
    bars = axes[0].bar(hourly["Hour"].astype(str) + ":00", hourly["Transactions"], color="#2563eb")
    peak_idx = int(hourly["Transactions"].idxmax())
    bars[peak_idx].set_color("#1e3a8a")
    p_h = eda["hourly_uniform_test"]["p"]
    axes[0].set_title(f"Transactions by Operating Hour (Uniform test p = {p_h:.2f})")
    axes[0].set_xlabel("Hour of Day")
    axes[0].set_ylabel("Transaction Count")
    axes[0].tick_params(axis="x", rotation=45)
    axes[0].set_ylim(0, hourly["Transactions"].max() * 1.15)
    for rect in bars:
        h = rect.get_height()
        axes[0].text(rect.get_x() + rect.get_width() / 2, h + 4, f"{int(h)}", ha="center", va="bottom", fontsize=8)

    dow = eda["dow_summary"]
    p_w = eda["weekday_tests"]["kruskal_p"]
    sns.barplot(
        data=dow,
        x="DayOfWeek",
        y="AvgDailyRevenue",
        hue="DayOfWeek",
        legend=False,
        palette="Blues_d",
        ax=axes[1],
    )
    axes[1].set_title(f"Average Daily Revenue by Weekday (Kruskal p = {p_w:.2f})")
    axes[1].set_xlabel("Day of Week")
    axes[1].set_ylabel("Average Daily Revenue (NGN)")
    axes[1].yaxis.set_major_formatter(ngn_fmt)
    axes[1].tick_params(axis="x", rotation=20)

    fig.tight_layout()
    out2 = CHARTS_DIR / "peak_operating_hours.png"
    fig.savefig(out2, bbox_inches="tight")
    plt.close(fig)
    gc.collect()
    saved_paths.append(out2)

    # 3. Inventory Discrepancies & Estimated Leakage Cost
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    daily_disc = eda["daily_discrepancy"]
    normal_days = daily_disc[daily_disc["HasSyntheticAnomaly"] == 0]
    anom_days = daily_disc[daily_disc["HasSyntheticAnomaly"] == 1]

    axes[0].plot(daily_disc["Date"], daily_disc["DailyLeakageCostNGN"], color="#64748b", linewidth=1.1, label="Daily Est. Leakage")
    axes[0].scatter(anom_days["Date"], anom_days["DailyLeakageCostNGN"], color="#dc2626", zorder=5, s=45, label="Days w/ Synthetic Anomaly")
    axes[0].set_title("Daily Estimated Consumable Leakage Cost (NGN)")
    axes[0].set_xlabel("Date")
    axes[0].set_ylabel("Estimated Leakage Cost (NGN)")
    axes[0].yaxis.set_major_formatter(ngn_fmt)
    axes[0].tick_params(axis="x", rotation=30)
    axes[0].legend()

    item_disc = eda["item_discrepancy"].sort_values("EstimatedLeakageCostNGN", ascending=True)
    y_pos = np.arange(len(item_disc))
    axes[1].barh(y_pos, item_disc["EstimatedLeakageCostNGN"], color="#1d4ed8")
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels(item_disc["ItemName"])
    axes[1].set_title("Simulated Leakage Cost by Item (with Native Unaccounted Units)")
    axes[1].set_xlabel("Estimated Leakage Cost (NGN)")
    axes[1].xaxis.set_major_locator(mticker.MaxNLocator(5))
    axes[1].xaxis.set_major_formatter(ngn_k_fmt)
    for idx, (_, row) in enumerate(item_disc.iterrows()):
        axes[1].text(
            row["EstimatedLeakageCostNGN"] + 800,
            idx,
            f"NGN {row['EstimatedLeakageCostNGN']:,.0f} ({int(row['TotalUnaccounted'])} {row['Unit']})",
            va="center",
            fontsize=8.2,
        )
    axes[1].set_xlim(0, item_disc["EstimatedLeakageCostNGN"].max() * 1.48)

    fig.tight_layout()
    out3 = CHARTS_DIR / "inventory_discrepancy_anomalies.png"
    fig.savefig(out3, bbox_inches="tight")
    plt.close(fig)
    gc.collect()
    saved_paths.append(out3)

    # 4. Cash Share vs. Inventory Discrepancy (using medians on normal days to avoid spike distortion)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].scatter(
        normal_days["CashRevenueShare"] * 100,
        normal_days["DailyLeakageCostNGN"],
        color="#3b82f6",
        alpha=0.75,
        label=f"Normal Days (n={len(normal_days)})",
    )
    axes[0].scatter(
        anom_days["CashRevenueShare"] * 100,
        anom_days["DailyLeakageCostNGN"],
        color="#dc2626",
        s=55,
        label=f"Synthetic Anomaly Days (n={len(anom_days)})",
    )
    axes[0].set_title(
        f"Daily Cash Share vs. Leakage (All r={eda['cash_corr_pearson']:.3f}; Normal r={eda['cash_corr_normal_pearson']:.3f})"
    )
    axes[0].set_xlabel("Daily Cash Revenue Share (%)")
    axes[0].set_ylabel("Daily Estimated Leakage (NGN)")
    axes[0].yaxis.set_major_formatter(ngn_fmt)
    axes[0].legend()

    band_norm = eda["cash_band_normal_summary"]
    band_colors = ["#1e3a8a", "#0f766e", "#16a34a"]
    x_pos = np.arange(len(band_norm))
    axes[1].bar(x_pos, band_norm["MedianLeakageNGN"], color=band_colors, width=0.58)
    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels(band_norm["CashBand"])
    axes[1].set_title("Median Daily Leakage Across Cash Bands (Normal Days Only)")
    axes[1].set_xlabel("Daily Cash Share Band")
    axes[1].set_ylabel("Median Estimated Leakage (NGN)")
    axes[1].yaxis.set_major_formatter(ngn_fmt)
    axes[1].set_ylim(0, band_norm["MedianLeakageNGN"].max() * 1.25)
    for idx, (_, row) in enumerate(band_norm.iterrows()):
        axes[1].text(
            idx,
            row["MedianLeakageNGN"] + 20,
            f"NGN {row['MedianLeakageNGN']:,.0f} (n={int(row['NormalDays'])}d)",
            ha="center",
            fontsize=8.5,
        )

    fig.tight_layout()
    out4 = CHARTS_DIR / "cash_share_vs_discrepancy.png"
    fig.savefig(out4, bbox_inches="tight")
    plt.close(fig)
    gc.collect()
    saved_paths.append(out4)

    # 5. Student Fee Balances & Course Rates (clean legend title, <=30d cohort highlighted)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    stu_plot = stu.copy()
    stu_plot["Outcome"] = stu_plot["WillDefaultWithin30Days"].map(
        {0: "No Default (0)", 1: "Defaulted <=30d (1)"}
    )
    sns.histplot(
        data=stu_plot,
        x="Balance",
        hue="Outcome",
        bins=18,
        multiple="stack",
        palette={"No Default (0)": "#3b82f6", "Defaulted <=30d (1)": "#dc2626"},
        ax=axes[0],
    )
    leg = axes[0].get_legend()
    if leg is not None:
        leg.set_title("30-Day Default Outcome")
    axes[0].set_title("Student Outstanding Balance Distribution by 30-Day Outcome")
    axes[0].set_xlabel("Outstanding Balance (NGN)")
    axes[0].set_ylabel("Student Count")
    axes[0].xaxis.set_major_formatter(ngn_fmt)
    axes[0].tick_params(axis="x", rotation=20)

    c30 = eda["cohort_30d"]["course_summary"].sort_values("DefaultRate", ascending=True)
    n_c30 = eda["cohort_30d"]["n"]
    p_c30 = eda["cohort_30d"]["tests"]["course_p"]
    y_c = np.arange(len(c30))
    axes[1].barh(y_c, c30["DefaultRate"] * 100, color="#0f766e")
    axes[1].set_yticks(y_c)
    axes[1].set_yticklabels(c30["Course"])
    axes[1].set_title(f"30-Day Default Rate by Course (Due <=30d, n={n_c30}, p={p_c30:.2f})")
    axes[1].set_xlabel("30-Day Default Rate (%)")
    axes[1].set_xlim(0, 70)
    for idx, (_, row) in enumerate(c30.iterrows()):
        axes[1].text(
            row["DefaultRate"] * 100 + 1.0,
            idx,
            f"{row['DefaultRate']*100:.1f}% ({int(row['DefaultCount'])}/{int(row['Students'])})",
            va="center",
            fontsize=8.3,
        )

    fig.tight_layout()
    out5 = CHARTS_DIR / "student_finance_balance_and_courses.png"
    fig.savefig(out5, bbox_inches="tight")
    plt.close(fig)
    gc.collect()
    saved_paths.append(out5)

    # 6. Deposit Ratio & Prior Overdue History on Due <=30d Eligible Cohort
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    dep_30 = eda["cohort_30d"]["deposit_band_summary"]
    n_dep30 = int(dep_30["Students"].sum())
    p_dep30 = eda["cohort_30d"]["tests"]["deposit_band_p"]
    dep_colors = ["#dc2626", "#f97316", "#eab308", "#16a34a"]
    x_dep = np.arange(len(dep_30))
    axes[0].bar(x_dep, dep_30["DefaultRate"] * 100, color=dep_colors, width=0.58)
    axes[0].set_xticks(x_dep)
    axes[0].set_xticklabels(dep_30["DepositBand"])
    axes[0].set_title(f"Default Rate by Deposit Band (Due <=30d, n={n_dep30}, p={p_dep30:.2f})")
    axes[0].set_xlabel("Deposit Ratio Band (DepositPaid / TotalFee)")
    axes[0].set_ylabel("30-Day Default Rate (%)")
    axes[0].set_ylim(0, 82)
    for idx, (_, row) in enumerate(dep_30.iterrows()):
        axes[0].text(
            idx,
            row["DefaultRate"] * 100 + 1.5,
            f"{row['DefaultRate']*100:.1f}%\n(n={int(row['Students'])})",
            ha="center",
            fontsize=8.5,
        )

    prior_30 = eda["cohort_30d"]["prior_overdue_summary"]
    p_pr30 = eda["cohort_30d"]["tests"]["prior_overdue_p"]
    prior_colors = sns.color_palette("Reds", len(prior_30))
    x_prior = np.arange(len(prior_30))
    axes[1].bar(x_prior, prior_30["DefaultRate"] * 100, color=prior_colors, width=0.62)
    axes[1].set_xticks(x_prior)
    axes[1].set_xticklabels(prior_30["PreviousOverdueCount"].astype(str))
    axes[1].set_title(f"Default Rate by Prior Overdue Count (Due <=30d, p={p_pr30:.4f})")
    axes[1].set_xlabel("Previous Overdue Count")
    axes[1].set_ylabel("30-Day Default Rate (%)")
    axes[1].set_ylim(0, 82)
    for idx, (_, row) in enumerate(prior_30.iterrows()):
        axes[1].text(
            idx,
            row["DefaultRate"] * 100 + 1.5,
            f"{row['DefaultRate']*100:.1f}%\n(n={int(row['Students'])})",
            ha="center",
            fontsize=8.5,
        )

    fig.tight_layout()
    out6 = CHARTS_DIR / "student_deposit_vs_default_risk.png"
    fig.savefig(out6, bbox_inches="tight")
    plt.close(fig)
    gc.collect()
    saved_paths.append(out6)

    return saved_paths


def run_phase3() -> dict[str, Any]:
    """Execute Phase 3 EDA calculations, chart exports, and JSON summary."""
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    tx, merged, stu = load_processed_datasets()
    eda = compute_operational_questions(tx, merged, stu)
    chart_paths = generate_phase3_charts(tx, merged, stu, eda)

    peak_hour_row = eda["hourly_summary"].sort_values("Transactions", ascending=False).iloc[0]
    best_dow_row = eda["dow_summary"].sort_values("TotalRevenue", ascending=False).iloc[0]
    top_service_row = eda["service_summary"].iloc[0]

    summary = {
        "phase": "Phase 3 — Exploratory Data Analysis & Visualization",
        "synthetic_data_notice": (
            "All EDA findings and charts reflect Phase 1–2 synthetic demonstration datasets "
            "and assumed conversion factors, not observed AICIC operational performance."
        ),
        "currency": "NGN",
        "business_centre_highlights": {
            "total_revenue_ngn": float(tx["TotalAmount"].sum()),
            "operating_days": int(tx["Date"].nunique()),
            "mean_daily_revenue_ngn": float(eda["daily_rev"]["TotalRevenue"].mean()),
            "top_service_by_revenue": str(top_service_row["ServiceType"]),
            "top_service_revenue_ngn": float(top_service_row["TotalRevenue"]),
            "top_service_share_pct": float(top_service_row["RevenueSharePct"]),
            "peak_operating_hour": int(peak_hour_row["Hour"]),
            "peak_hour_transactions": int(peak_hour_row["Transactions"]),
            "hourly_uniform_test": eda["hourly_uniform_test"],
            "highest_revenue_weekday": str(best_dow_row["DayOfWeek"]),
            "highest_weekday_total_revenue_ngn": float(best_dow_row["TotalRevenue"]),
            "weekday_tests": eda["weekday_tests"],
            "cash_vs_transfer": eda["payment_summary"].to_dict(orient="records"),
            "cash_share_leakage_pearson_r": eda["cash_corr_pearson"],
            "cash_share_leakage_spearman_rho": eda["cash_corr_spearman"],
            "cash_share_normal_days_pearson_r": eda["cash_corr_normal_pearson"],
            "cash_band_normal_summary": eda["cash_band_normal_summary"].to_dict(orient="records"),
            "toner_truncation_audit": eda["toner_truncation_audit"],
            "anomaly_cost_split": eda["anomaly_cost_split"],
            "total_simulated_excess_cost_ngn": float(merged["EstimatedLeakageCostNGN"].sum()),
        },
        "student_finance_highlights": {
            "overall_30d_default_rate": float(stu["WillDefaultWithin30Days"].mean()),
            "definitional_window_note": (
                "Target WillDefaultWithin30Days is 0 by definition when DaysUntilDue > 30 (0/116). "
                "Behavioral drivers are therefore also evaluated on the n=234 due<=30d cohort."
            ),
            "oracle_ceiling": eda["oracle_ceiling"],
            "all_students_tests": eda["all_student_tests"],
            "course_summary_all": eda["course_summary"].to_dict(orient="records"),
            "deposit_band_summary_all": eda["deposit_band_summary"].to_dict(orient="records"),
            "prior_overdue_summary_all": eda["prior_overdue_summary"].to_dict(orient="records"),
            "due_window_summary": eda["due_window_summary"].to_dict(orient="records"),
            "due_within_30d_cohort": {
                "n": eda["cohort_30d"]["n"],
                "default_count": eda["cohort_30d"]["default_count"],
                "default_rate": eda["cohort_30d"]["default_rate"],
                "tests": eda["cohort_30d"]["tests"],
                "course_summary": eda["cohort_30d"]["course_summary"].to_dict(orient="records"),
                "deposit_band_summary": eda["cohort_30d"]["deposit_band_summary"].to_dict(orient="records"),
                "prior_overdue_summary": eda["cohort_30d"]["prior_overdue_summary"].to_dict(orient="records"),
            },
        },
        "charts_generated": [str(p.relative_to(PROJECT_ROOT)).replace("\\", "/") for p in chart_paths],
    }

    (REPORT_DIR / "phase3_eda_summary.json").write_text(
        json.dumps(summary, indent=4), encoding="utf-8"
    )
    return summary


if __name__ == "__main__":
    out = run_phase3()
    print(json.dumps(out, indent=2))
