"""Task 3 - Demand forecasting (time series) on operating days (Monday-Saturday).

Rules this module enforces
--------------------------
* Time-ordered validation only: expanding window, train = first T days, test = next 14 operating days.
* A forecast may use only information available at the forecast origin. Lag features are therefore at
  least as old as the horizon (`lag >= len(future)`), asserted in the tests.
* Prophet is a model to EVALUATE, not one we expect to win. Phase 3 found no significant weekday effect
  (Kruskal p = 0.38), so a moving average or seasonal-naive baseline may well be competitive.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression

from .model_utils import (
    CHARTS_DIR,
    MODELS_DIR,
    RANDOM_STATE,
    REPORT_DIR,
    ensure_dirs,
    load_merged_operations,
    load_transactions,
    save_artifact,
)

try:  # Prophet is optional at import time; the pipeline reports clearly if it is missing
    from prophet import Prophet

    logging.getLogger("cmdstanpy").setLevel(logging.WARNING)
    logging.getLogger("prophet").setLevel(logging.WARNING)
except Exception:  # pragma: no cover - depends on the local environment
    Prophet = None

ARTIFACT_NAME = "sales_forecaster_prophet.joblib"
OPERATING_WEEKDAYS = [0, 1, 2, 3, 4, 5]  # Monday-Saturday
INITIAL_TRAIN = 64
HORIZON = 14
STEP = 14
MA_WINDOW = 6


# --------------------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------------------
def load_series(target: str = "revenue", processed_dir: Path | None = None) -> pd.Series:
    """Daily series indexed by operating date. target: 'revenue' (NGN) or 'paper' (A4 sheets used)."""
    if target == "revenue":
        tx = load_transactions(processed_dir)
        s = tx.groupby("Date")["TotalAmount"].sum().astype(float)
    elif target == "paper":
        m = load_merged_operations(processed_dir)
        s = m.loc[m["ItemID"] == "ITM-01"].set_index("Date")["UsedQuantity"].astype(float)
    else:
        raise ValueError(f"Unknown target {target!r}")
    return s.sort_index().rename(target)


def next_operating_days(last_date: pd.Timestamp, n: int) -> pd.DatetimeIndex:
    """The next `n` Monday-Saturday dates after `last_date` (Sundays are skipped)."""
    days, d = [], pd.Timestamp(last_date)
    while len(days) < n:
        d = d + pd.Timedelta(days=1)
        if d.dayofweek in OPERATING_WEEKDAYS:
            days.append(d)
    return pd.DatetimeIndex(days)


# --------------------------------------------------------------------------------------
# Forecasters: f(train: Series, future_dates: DatetimeIndex) -> np.ndarray
# --------------------------------------------------------------------------------------
def fc_global_mean(train: pd.Series, future: pd.DatetimeIndex) -> np.ndarray:
    return np.full(len(future), float(train.mean()))


def fc_last_value(train: pd.Series, future: pd.DatetimeIndex) -> np.ndarray:
    return np.full(len(future), float(train.iloc[-1]))


def fc_moving_average(train: pd.Series, future: pd.DatetimeIndex, window: int = MA_WINDOW) -> np.ndarray:
    return np.full(len(future), float(train.iloc[-window:].mean()))


def fc_seasonal_naive(train: pd.Series, future: pd.DatetimeIndex) -> np.ndarray:
    """Same weekday, most recent occurrence in the training data."""
    last_by_weekday = {int(d.dayofweek): float(v) for d, v in train.items()}  # later dates overwrite earlier
    return np.array([last_by_weekday[int(d.dayofweek)] for d in future])


def _calendar_frame(dates: pd.DatetimeIndex, origin: pd.Timestamp) -> pd.DataFrame:
    dow = pd.Categorical(dates.dayofweek, categories=OPERATING_WEEKDAYS)
    frame = pd.get_dummies(dow, prefix="dow", drop_first=True).astype(float)
    frame.index = range(len(dates))
    frame["trend_days"] = np.asarray((dates - origin).days, dtype=float)
    return frame


def fc_linear_calendar(train: pd.Series, future: pd.DatetimeIndex) -> np.ndarray:
    """Linear regression on weekday dummies + a linear trend."""
    origin = train.index[0]
    model = LinearRegression().fit(_calendar_frame(train.index, origin), train.values)
    return model.predict(_calendar_frame(future, origin))


def _rf_calendar_features(dates: pd.DatetimeIndex) -> pd.DataFrame:
    return pd.DataFrame({"dow": dates.dayofweek, "day_of_month": dates.day, "week_of_year": dates.isocalendar().week.astype(int).to_numpy()})


def fc_rf_calendar(train: pd.Series, future: pd.DatetimeIndex) -> np.ndarray:
    """Random forest on calendar features only (all known in advance -> no leakage possible)."""
    rf = RandomForestRegressor(n_estimators=300, min_samples_leaf=5, max_depth=4, random_state=RANDOM_STATE, n_jobs=1)
    rf.fit(_rf_calendar_features(train.index), train.values)
    return rf.predict(_rf_calendar_features(future))


def lag_features(values: np.ndarray, positions: np.ndarray, lag: int, window: int = MA_WINDOW) -> pd.DataFrame:
    """Lag features for rows at `positions`: y[p-lag] and the mean of the `window` values ending at p-lag.
    Every value used is at least `lag` steps old, so with lag >= horizon nothing from the forecast window leaks."""
    lag1 = values[positions - lag]
    roll = np.array([values[p - lag - window + 1 : p - lag + 1].mean() for p in positions])
    return pd.DataFrame({"lag": lag1, "roll_mean": roll})


def fc_rf_lag(train: pd.Series, future: pd.DatetimeIndex) -> np.ndarray:
    """Random forest with calendar + lag features; lag = len(future) so every lag is known at the origin."""
    lag = len(future)
    values = train.to_numpy(dtype=float)
    T = len(values)
    first = lag + MA_WINDOW - 1
    if T - first < 20:
        raise ValueError("Not enough history for lag features at this horizon")
    train_pos = np.arange(first, T)
    X_tr = pd.concat([_rf_calendar_features(train.index[train_pos])[["dow"]].reset_index(drop=True), lag_features(values, train_pos, lag).reset_index(drop=True)], axis=1)
    rf = RandomForestRegressor(n_estimators=300, min_samples_leaf=5, max_depth=4, random_state=RANDOM_STATE, n_jobs=1).fit(X_tr, values[train_pos])
    fut_pos = np.arange(T, T + len(future))
    ext = np.concatenate([values, np.full(len(future), np.nan)])  # future slots are never read (index <= T-1)
    X_fu = pd.concat([_rf_calendar_features(future)[["dow"]].reset_index(drop=True), lag_features(ext, fut_pos, lag).reset_index(drop=True)], axis=1)
    assert not X_fu.isna().any().any(), "lag feature referenced the forecast window"
    return rf.predict(X_fu)


def fc_prophet(train: pd.Series, future: pd.DatetimeIndex, uncertainty: bool = False) -> np.ndarray:
    """Prophet with weekly seasonality only (about 20 weeks of data -> no yearly term, no holidays)."""
    if Prophet is None:
        raise RuntimeError("prophet is not installed")
    model = Prophet(weekly_seasonality=True, yearly_seasonality=False, daily_seasonality=False, uncertainty_samples=1000 if uncertainty else 0)
    model.fit(pd.DataFrame({"ds": train.index, "y": train.values}))
    return model.predict(pd.DataFrame({"ds": future}))["yhat"].to_numpy()


def build_forecasters(include_prophet: bool = True) -> dict[str, Callable[[pd.Series, pd.DatetimeIndex], np.ndarray]]:
    fcs: dict[str, Callable] = {
        "global_mean": fc_global_mean,
        "last_value": fc_last_value,
        f"moving_average_{MA_WINDOW}": fc_moving_average,
        "seasonal_naive": fc_seasonal_naive,
        "linear_calendar": fc_linear_calendar,
        "rf_calendar": fc_rf_calendar,
        "rf_calendar_lag": fc_rf_lag,
    }
    if include_prophet and Prophet is not None:
        fcs["prophet"] = fc_prophet
    return fcs


# --------------------------------------------------------------------------------------
# Backtest
# --------------------------------------------------------------------------------------
def expanding_window_origins(n: int, initial_train: int = INITIAL_TRAIN, horizon: int = HORIZON, step: int = STEP) -> list[int]:
    """Training-set sizes T for each fold; the fold tests days T .. T+horizon-1."""
    return list(range(initial_train, n - horizon + 1, step))


def backtest(series: pd.Series, forecasters: dict[str, Callable], initial_train: int = INITIAL_TRAIN, horizon: int = HORIZON, step: int = STEP) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Expanding-window backtest. Returns (per-fold metrics, per-day predictions)."""
    metric_rows, pred_rows = [], []
    for fold, T in enumerate(expanding_window_origins(len(series), initial_train, horizon, step)):
        train, test = series.iloc[:T], series.iloc[T : T + horizon]
        assert train.index.max() < test.index.min(), "backtest folds must be chronological"
        for name, fn in forecasters.items():
            try:
                pred = np.asarray(fn(train, test.index), dtype=float)
            except Exception as exc:  # keep the run alive; record the failure
                metric_rows.append({"fold": fold, "model": name, "mae": np.nan, "rmse": np.nan, "error": str(exc)[:120]})
                continue
            err = test.values - pred
            metric_rows.append({"fold": fold, "model": name, "mae": float(np.mean(np.abs(err))), "rmse": float(np.sqrt(np.mean(err**2))), "train_days": T, "test_start": test.index[0], "test_end": test.index[-1], "error": ""})
            for d, actual, p in zip(test.index, test.values, pred):
                pred_rows.append({"fold": fold, "model": name, "date": d, "actual": float(actual), "pred": float(p)})
    return pd.DataFrame(metric_rows), pd.DataFrame(pred_rows)


def summarize_backtest(metrics: pd.DataFrame) -> pd.DataFrame:
    ok = metrics[metrics["error"] == ""]
    summ = ok.groupby("model").agg(mae_mean=("mae", "mean"), mae_std=("mae", "std"), rmse_mean=("rmse", "mean"), rmse_std=("rmse", "std"), folds=("fold", "nunique")).reset_index()
    ref = float(summ.loc[summ.model == "global_mean", "mae_mean"].iloc[0]) if (summ.model == "global_mean").any() else np.nan
    summ["mae_vs_global_mean"] = summ["mae_mean"] / ref
    return summ.sort_values("mae_mean").reset_index(drop=True)


# --------------------------------------------------------------------------------------
# Final model + serving helper
# --------------------------------------------------------------------------------------
def weekday_effects_from_prophet(model: Any, level: float) -> dict[str, float]:
    """Prophet's fitted weekly component per weekday, as a percentage of the average level."""
    ref = pd.date_range("2026-01-05", periods=6, freq="D")  # Mon..Sat
    comp = model.predict(pd.DataFrame({"ds": ref}))
    names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat"]
    return {n: float(w / level * 100.0) for n, w in zip(names, comp["weekly"].to_numpy())}


def forecast_from_artifact(artifact: dict[str, Any], n_days: int = 14, method: str | None = None) -> pd.DataFrame:
    """Forecast the next `n_days` operating days from a saved artifact (used by the Phase 6 API)."""
    method = method or artifact["default_method"]
    last = pd.Timestamp(artifact["train_end"])
    dates = next_operating_days(last, n_days)
    if method == "prophet":
        from prophet.serialize import model_from_json

        model = model_from_json(artifact["prophet_json"])
        out = model.predict(pd.DataFrame({"ds": dates}))
        return pd.DataFrame({"date": dates, "forecast": out["yhat"].to_numpy(), "lower": out["yhat_lower"].to_numpy(), "upper": out["yhat_upper"].to_numpy(), "method": "prophet"})
    base = artifact["baselines"]
    if method == "global_mean":
        vals = np.full(n_days, base["global_mean"])
    elif method.startswith("moving_average"):
        vals = np.full(n_days, base["moving_average"])
    elif method == "seasonal_naive":
        vals = np.array([base["seasonal_naive"][str(int(d.dayofweek))] for d in dates])
    else:
        raise ValueError(f"Unsupported method {method!r}")
    return pd.DataFrame({"date": dates, "forecast": vals, "lower": np.nan, "upper": np.nan, "method": method})


def run_forecasting(
    models_dir: Path | None = None,
    charts_dir: Path | None = None,
    report_dir: Path | None = None,
    processed_dir: Path | None = None,
    save: bool = True,
    include_prophet: bool = True,
) -> dict[str, Any]:
    models_dir = Path(models_dir or MODELS_DIR)
    charts_dir = Path(charts_dir or CHARTS_DIR)
    report_dir = Path(report_dir or REPORT_DIR)
    ensure_dirs(models_dir, charts_dir, report_dir)

    forecasters = build_forecasters(include_prophet)
    out: dict[str, Any] = {"task": "demand_forecasting", "prophet_available": Prophet is not None, "folds": len(expanding_window_origins(120))}
    tables: dict[str, pd.DataFrame] = {}
    preds: dict[str, pd.DataFrame] = {}
    for target in ("revenue", "paper"):
        series = load_series(target, processed_dir)
        metrics, pred = backtest(series, forecasters)
        tables[target] = summarize_backtest(metrics)
        preds[target] = pred
        metrics.to_csv(report_dir / f"forecast_backtest_folds_{target}.csv", index=False)
        tables[target].to_csv(report_dir / f"forecast_backtest_summary_{target}.csv", index=False)
    out["backtest_revenue"] = tables["revenue"]
    out["backtest_paper"] = tables["paper"]

    # ---- final fit on all revenue days ---------------------------------------------------
    rev = load_series("revenue", processed_dir)
    best = str(tables["revenue"].iloc[0]["model"])
    weekly_effects, prophet_json, prophet_fc = None, None, None
    if Prophet is not None and include_prophet:
        from prophet.serialize import model_to_json

        pm = Prophet(weekly_seasonality=True, yearly_seasonality=False, daily_seasonality=False)
        pm.fit(pd.DataFrame({"ds": rev.index, "y": rev.values}))
        prophet_json = model_to_json(pm)
        weekly_effects = weekday_effects_from_prophet(pm, float(rev.mean()))
        fut = next_operating_days(rev.index[-1], HORIZON)
        pf = pm.predict(pd.DataFrame({"ds": fut}))
        prophet_fc = pd.DataFrame({"date": fut, "forecast": pf["yhat"].to_numpy(), "lower": pf["yhat_lower"].to_numpy(), "upper": pf["yhat_upper"].to_numpy()})

    servable = {"global_mean", f"moving_average_{MA_WINDOW}", "seasonal_naive"} | ({"prophet"} if prophet_json else set())
    served = tables["revenue"][tables["revenue"].model.isin(servable)]
    default_method = str(served.iloc[0]["model"])
    artifact = {
        "kind": "sales_forecaster",
        "target": "daily_revenue_ngn",
        "train_start": str(rev.index[0].date()),
        "train_end": str(rev.index[-1].date()),
        "n_train_days": int(len(rev)),
        "operating_days": "Monday-Saturday (Sundays skipped)",
        "default_method": default_method,
        "baselines": {
            "global_mean": float(rev.mean()),
            "moving_average": float(rev.iloc[-MA_WINDOW:].mean()),
            "seasonal_naive": {str(int(d.dayofweek)): float(v) for d, v in rev.items()},
        },
        "prophet_json": prophet_json,
        "backtest_summary": tables["revenue"].to_dict(orient="records"),
    }
    # keep only the last value per weekday for seasonal naive (dict comprehension above already overwrites earlier days)
    meta = {
        "task": "demand_forecasting",
        "target": "daily_revenue_ngn",
        "validation": f"expanding window: initial {INITIAL_TRAIN} operating days, horizon {HORIZON}, step {STEP} ({out['folds']} folds)",
        "default_method": default_method,
        "best_by_backtest_mae": best,
        "prophet_included": bool(prophet_json),
        "prophet_weekly_effects_pct_of_mean": weekly_effects,
        "note": "Phase 3: weekday revenue differences were not significant (Kruskal p=0.38); baselines can be competitive.",
        "backtest_summary": tables["revenue"].to_dict(orient="records"),
    }
    if save:
        save_artifact(artifact, ARTIFACT_NAME, meta, models_dir)
    final_default = forecast_from_artifact(artifact, HORIZON) if default_method != "prophet" else prophet_fc.assign(method="prophet")

    out.update(
        {
            "best_by_backtest": best,
            "default_method": default_method,
            "prophet_weekly_effects_pct": weekly_effects,
            "prophet_forecast": prophet_fc,
            "default_forecast": final_default,
            "charts": plot_forecast_charts(rev, tables, prophet_fc, weekly_effects, final_default, charts_dir),
            "artifact": str(models_dir / ARTIFACT_NAME) if save else None,
        }
    )
    return out


# --------------------------------------------------------------------------------------
# Charts
# --------------------------------------------------------------------------------------
def plot_forecast_charts(rev, tables, prophet_fc, weekly_effects, default_fc, charts_dir: Path) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    paths = []
    # 1) Prophet / default forecast chart (brief: charts/prophet_sales_forecast.png)
    fig, axes = plt.subplots(1, 2, figsize=(15, 5), gridspec_kw={"width_ratios": [2.2, 1]})
    hist = rev.iloc[-60:]
    axes[0].plot(hist.index, hist.values, color="#64748b", lw=1.2, label="Actual daily revenue")
    axes[0].axhline(rev.mean(), color="#94a3b8", ls=":", label=f"Overall mean (NGN {rev.mean():,.0f})")
    ma_dates = next_operating_days(rev.index[-1], HORIZON)
    axes[0].plot(ma_dates, np.full(HORIZON, rev.iloc[-MA_WINDOW:].mean()), color="#16a34a", lw=2, label=f"{MA_WINDOW}-day moving average")
    method_label = str(default_fc["method"].iloc[0]) if default_fc is not None and len(default_fc) else ""
    if default_fc is not None and method_label not in ("prophet", f"moving_average_{MA_WINDOW}"):
        axes[0].plot(default_fc["date"], default_fc["forecast"], color="#0f172a", lw=2.2, label=f"Best in backtest: {method_label}")
    if prophet_fc is not None:
        axes[0].plot(prophet_fc["date"], prophet_fc["forecast"], color="#1d4ed8", lw=2.2, label="Prophet forecast")
        axes[0].fill_between(prophet_fc["date"], prophet_fc["lower"], prophet_fc["upper"], color="#1d4ed8", alpha=0.15, label="Prophet 80% interval")
        title = "Next 14 operating days: Prophet vs moving average (synthetic data)"
    else:
        title = "Next 14 operating days: baseline forecasts (Prophet not installed)"
    axes[0].set_title(title, fontsize=11, fontweight="bold")
    axes[0].set_ylabel("Daily revenue (NGN)")
    axes[0].yaxis.set_major_formatter(lambda x, _: f"{x:,.0f}")
    axes[0].tick_params(axis="x", rotation=30)
    axes[0].legend(fontsize=8, loc="upper left")

    if weekly_effects:
        names = list(weekly_effects)
        vals = [weekly_effects[n] for n in names]
        axes[1].bar(names, vals, color=["#1d4ed8" if v >= 0 else "#dc2626" for v in vals])
        axes[1].axhline(0, color="#0f172a", lw=0.8)
        axes[1].set_ylabel("Weekly effect (% of mean revenue)")
        axes[1].set_title("Prophet's fitted weekly component\n(Phase 3 Kruskal p = 0.38: no significant weekday effect)", fontsize=9, fontweight="bold")
    else:
        axes[1].text(0.5, 0.5, "Prophet not installed:\nweekly component unavailable", ha="center", va="center")
        axes[1].set_axis_off()
    fig.tight_layout()
    p1 = charts_dir / "prophet_sales_forecast.png"
    fig.savefig(p1, dpi=200, bbox_inches="tight")
    plt.close(fig)
    paths.append(str(p1))

    # 2) Backtest comparison
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, key, label in ((axes[0], "revenue", "Daily revenue (NGN)"), (axes[1], "paper", "A4 paper used (sheets)")):
        t = tables[key].iloc[::-1].reset_index(drop=True)
        ax.barh(t["model"], t["mae_mean"], xerr=t["mae_std"], color="#1d4ed8", ecolor="#334155", capsize=3)
        ax.set_xlabel("MAE over 4 backtest folds (mean +/- SD)")
        ax.set_title(f"Backtest: {label}", fontsize=10, fontweight="bold")
    fig.suptitle("Forecast models compared with time-ordered validation (lower is better)", fontsize=11)
    fig.tight_layout()
    p2 = charts_dir / "forecast_backtest_comparison.png"
    fig.savefig(p2, dpi=200, bbox_inches="tight")
    plt.close(fig)
    paths.append(str(p2))
    return paths
