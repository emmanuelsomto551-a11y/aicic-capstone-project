"""Shared helpers for Phase 5 (explainability, anomaly explanations, versioning, insights).

Everything that depends on the *internal layout* of Phase 4 artifacts lives here, so if
your artifact structure differs from what is assumed, this is the one file to adapt.
"""
from __future__ import annotations

import importlib.metadata as md
import math
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

from .model_utils import CHARTS_DIR, MODELS_DIR, REPORT_DIR

PHASE5_REPORT_DIR = REPORT_DIR.parent / "phase5"
INSIGHT_TABLE_DIR = PHASE5_REPORT_DIR / "insight_tables"

SYNTHETIC_NOTICE = (
    "All results describe the Phase 1 synthetic demonstration data, "
    "not real AICIC students, stock or sales."
)
NOT_PROOF_NOTICE = (
    "An anomaly flag is a prompt for a human check, not proof of theft or misconduct."
)


def ensure_phase5_dirs() -> None:
    for d in (PHASE5_REPORT_DIR, INSIGHT_TABLE_DIR, CHARTS_DIR):
        Path(d).mkdir(parents=True, exist_ok=True)


# --------------------------------------------------------------------------- artifacts
def find_estimator(obj: Any, method: str, _depth: int = 0) -> Any | None:
    """Return the first object inside `obj` (itself, or nested in dict/list/tuple)
    that has the given method, e.g. 'predict_proba' or 'decision_function'."""
    if _depth > 6:
        return None
    if hasattr(obj, method):
        return obj
    if isinstance(obj, dict):
        for v in obj.values():
            r = find_estimator(v, method, _depth + 1)
            if r is not None:
                return r
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            r = find_estimator(v, method, _depth + 1)
            if r is not None:
                return r
    return None


def find_key(obj: Any, keys: Iterable[str] | str, _depth: int = 0) -> Any | None:
    """Recursively look for any of `keys` in nested dicts and return its value."""
    keys = (keys,) if isinstance(keys, str) else tuple(keys)
    if _depth > 6 or not isinstance(obj, dict):
        return None
    for k in keys:
        if k in obj:
            return obj[k]
    for v in obj.values():
        r = find_key(v, keys, _depth + 1)
        if r is not None:
            return r
    return None


def feature_names_after(pipe: Any, n_expected: int, X: pd.DataFrame | None = None) -> list[str]:
    """Names of the columns the final estimator sees; generic names if unavailable.

    Tries (1) pipe[:-1].get_feature_names_out(); (2) if the step before the final
    estimator is a ColumnTransformer and X is given, pushes X through the earlier steps
    and asks the ColumnTransformer for its names."""
    try:
        names = [str(n) for n in pipe[:-1].get_feature_names_out()]
        if len(names) == n_expected:
            return names
    except Exception:
        pass
    if X is not None and len(pipe.steps) >= 2:
        try:
            upstream = X
            for _, step in pipe.steps[:-2]:      # step by step: slicing trips check_is_fitted
                upstream = step.transform(upstream)
            prev_step = pipe.steps[-2][1]
            # Unwrap nested preprocessing Pipeline (e.g. feature_engineering -> column_transformer)
            while hasattr(prev_step, "steps") and len(prev_step.steps) >= 2:
                for _, sub in prev_step.steps[:-1]:
                    upstream = sub.transform(upstream)
                prev_step = prev_step.steps[-1][1]
            names = [str(n) for n in prev_step.get_feature_names_out(
                list(upstream.columns) if hasattr(upstream, "columns") else None)]
            if len(names) == n_expected:
                return names
        except Exception:
            pass
    return [f"feature_{i}" for i in range(n_expected)]


def library_versions() -> dict[str, str]:
    out = {}
    for pkg in ("scikit-learn", "pandas", "numpy", "scipy", "joblib", "prophet", "xgboost",
                "matplotlib"):
        try:
            out[pkg] = md.version(pkg)
        except md.PackageNotFoundError:
            pass
    return out


# --------------------------------------------------------------------------- statistics
def wilson_interval(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a proportion k/n (sensible for small n)."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def to_jsonable(o: Any) -> Any:
    if isinstance(o, dict):
        return {str(k): to_jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, set)):
        return [to_jsonable(v) for v in o]
    if isinstance(o, pd.DataFrame):
        return to_jsonable(o.to_dict("records"))
    if isinstance(o, (pd.Timestamp,)):
        return o.isoformat()
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        f = float(o)
        return None if (math.isnan(f) or math.isinf(f)) else f
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, Path):
        return str(o)
    return o


def df_to_md(df: pd.DataFrame, index: bool = False) -> str:
    """Tiny markdown table writer (avoids the optional `tabulate` dependency)."""
    d = df.reset_index() if index else df
    cols = [str(c) for c in d.columns]
    rows = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in d.iterrows():
        rows.append("| " + " | ".join("" if (isinstance(v, float) and math.isnan(v)) else str(v)
                                       for v in r.tolist()) + " |")
    return "\n".join(rows)


# --------------------------------------------------------------------------- data drift
PSI_STABLE, PSI_MODERATE = 0.10, 0.25     # common rule-of-thumb bands


def psi(baseline: pd.Series, incoming: pd.Series, bins: int = 10, eps: float = 1e-4) -> float:
    """Population Stability Index of `incoming` against `baseline`.

    Bins come from the BASELINE only (quantile edges; one bin per value when the column has
    10 or fewer distinct values, e.g. PreviousOverdueCount).  PSI = sum((a - e) * ln(a / e)).
    Rule of thumb: < 0.10 stable, 0.10-0.25 moderate shift, > 0.25 significant shift."""
    b = pd.to_numeric(baseline, errors="coerce").dropna().to_numpy(float)
    n = pd.to_numeric(incoming, errors="coerce").dropna().to_numpy(float)
    if len(b) == 0 or len(n) == 0:
        return float("nan")
    if len(np.unique(b)) <= bins:
        cats = np.union1d(np.unique(b), np.unique(n))
        e = np.array([(b == c).mean() for c in cats])
        a = np.array([(n == c).mean() for c in cats])
    else:
        edges = np.unique(np.quantile(b, np.linspace(0, 1, bins + 1)))
        edges[0], edges[-1] = -np.inf, np.inf
        e = np.histogram(b, edges)[0] / len(b)
        a = np.histogram(n, edges)[0] / len(n)
    e, a = np.clip(e, eps, None), np.clip(a, eps, None)
    return float(np.sum((a - e) * np.log(a / e)))


def check_data_drift(baseline: pd.DataFrame, incoming: pd.DataFrame,
                     columns: list[str]) -> pd.DataFrame:
    """PSI plus a two-sample Kolmogorov-Smirnov test for each monitored column.

    Advisory only: drift is reported next to the promotion decision, it does not block it.
    With small samples the KS p-value is noisy; read PSI and KS together."""
    from scipy import stats
    rows = []
    for c in columns:
        if c not in baseline.columns or c not in incoming.columns:
            rows.append({"column": c, "psi": float("nan"), "ks_stat": float("nan"),
                         "ks_p": float("nan"), "status": "missing"})
            continue
        v = psi(baseline[c], incoming[c])
        b = pd.to_numeric(baseline[c], errors="coerce").dropna()
        n = pd.to_numeric(incoming[c], errors="coerce").dropna()
        ks = stats.ks_2samp(b, n) if len(b) and len(n) else None
        status = ("unknown" if v != v else "stable" if v < PSI_STABLE
                  else "moderate shift" if v < PSI_MODERATE else "significant shift")
        rows.append({"column": c, "psi": v, "ks_stat": float(ks.statistic) if ks else float("nan"),
                     "ks_p": float(ks.pvalue) if ks else float("nan"), "status": status})
    return pd.DataFrame(rows)
