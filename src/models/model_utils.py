"""Shared Phase 4 helpers: paths, seeds, leakage guards, data loading, model + metadata persistence.

Everything that more than one modelling task needs lives here so the four task modules
(student_risk, anomaly_detection, forecasting, segmentation) stay short and focused.
"""

from __future__ import annotations

import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import joblib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
CHARTS_DIR = PROJECT_ROOT / "charts"
REPORT_DIR = PROJECT_ROOT / "reports" / "phase4"

RANDOM_STATE = 42
STUDENT_HORIZON_DAYS = 30  # the "within 30 days" prediction horizon of the student target

# Columns that must NEVER reach a predictor matrix (labels, snapshot status, policy outputs, duplicates).
FORBIDDEN_PREDICTOR_COLUMNS = frozenset(
    {
        "DefaultedWithin30Days",
        "WillDefaultWithin30Days",
        "IsCurrentlyOverdue",
        "AccessEligible",
        "TotalPaid",
        "SyntheticAnomaly",
    }
)

# The ONLY raw student columns the deployed pipeline reads. This is also the input contract
# for the Phase 6 API: send these fields (plus a ReferenceDate) and nothing else.
STUDENT_RAW_INPUT_COLUMNS = [
    "TotalFee",
    "DepositPaid",
    "InstallmentsPaid",
    "PreviousOverdueCount",
    "DueDate",
    "LastPaymentDate",
    "Course",
    "ReferenceDate",
]


# --------------------------------------------------------------------------------------
# Leakage guard
# --------------------------------------------------------------------------------------
def assert_no_forbidden_columns(columns: Iterable[str], context: str = "") -> None:
    """Raise AssertionError if any label / leaking column appears in `columns`."""
    bad = sorted(set(columns) & FORBIDDEN_PREDICTOR_COLUMNS)
    if bad:
        where = f" ({context})" if context else ""
        raise AssertionError(f"Forbidden columns found in predictors{where}: {bad}")


# --------------------------------------------------------------------------------------
# Data loading
# --------------------------------------------------------------------------------------
def load_student_frame(processed_dir: Path | None = None) -> pd.DataFrame:
    """Load cleaned_student_finance.csv with parsed dates."""
    path = (processed_dir or PROCESSED_DIR) / "cleaned_student_finance.csv"
    return pd.read_csv(path, parse_dates=["DueDate", "LastPaymentDate", "ReferenceDate"])


def student_cohort(stu: pd.DataFrame, horizon_days: int = STUDENT_HORIZON_DAYS) -> pd.DataFrame:
    """Students whose due date falls within the horizon (the only ones the target is defined for)."""
    return stu[stu["DaysUntilDue"] <= horizon_days].reset_index(drop=True)


def split_student_xy(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Return (X, y) where X holds ONLY the raw input columns the pipeline needs."""
    assert_no_forbidden_columns(STUDENT_RAW_INPUT_COLUMNS, "STUDENT_RAW_INPUT_COLUMNS")
    X = df[STUDENT_RAW_INPUT_COLUMNS].copy()
    y = df["WillDefaultWithin30Days"].astype(int).copy()
    return X, y


def load_merged_operations(processed_dir: Path | None = None) -> pd.DataFrame:
    path = (processed_dir or PROCESSED_DIR) / "merged_daily_operations.csv"
    return pd.read_csv(path, parse_dates=["Date"])


def load_transactions(processed_dir: Path | None = None) -> pd.DataFrame:
    path = (processed_dir or PROCESSED_DIR) / "cleaned_transactions.csv"
    return pd.read_csv(path, parse_dates=["Date"])


# --------------------------------------------------------------------------------------
# JSON + metadata
# --------------------------------------------------------------------------------------
def to_jsonable(obj: Any) -> Any:
    """Recursively convert numpy / pandas objects into plain JSON-serialisable Python."""
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, pd.DataFrame):
        return to_jsonable(obj.to_dict(orient="records"))
    if isinstance(obj, pd.Series):
        return to_jsonable(obj.to_dict())
    if isinstance(obj, (pd.Timestamp, datetime)):
        return obj.isoformat()
    if isinstance(obj, np.ndarray):
        return to_jsonable(obj.tolist())
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        value = float(obj)
        return None if np.isnan(value) else value
    if isinstance(obj, float):
        return None if np.isnan(obj) else obj
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


def library_versions() -> dict[str, str]:
    """Versions that matter for reloading a pickled model later."""
    import scipy
    import sklearn

    versions = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
        "scikit-learn": sklearn.__version__,
        "joblib": joblib.__version__,
    }
    for module_name in ("xgboost", "prophet"):
        try:
            module = __import__(module_name)
            versions[module_name] = getattr(module, "__version__", "unknown")
        except Exception:  # not installed / failed to import
            versions[module_name] = "not installed"
    return versions


def save_artifact(
    obj: Any,
    filename: str,
    metadata: dict[str, Any],
    models_dir: Path | None = None,
    model_version: str = "phase4-v1",
) -> Path:
    """Save `obj` with joblib and write `<stem>.meta.json` next to it."""
    out_dir = Path(models_dir or MODELS_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = out_dir / filename
    joblib.dump(obj, model_path)

    meta = {
        "artifact": filename,
        "model_version": model_version,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "random_state": RANDOM_STATE,
        "libraries": library_versions(),
        "synthetic_data_notice": (
            "Trained on Phase 1 synthetic demonstration data; scores describe the simulation, "
            "not real AICIC students, stock losses or sales."
        ),
        **metadata,
    }
    meta_path = out_dir / (Path(filename).stem + ".meta.json")
    meta_path.write_text(json.dumps(to_jsonable(meta), indent=2), encoding="utf-8")
    return model_path


def load_artifact(filename: str, models_dir: Path | None = None) -> tuple[Any, dict[str, Any]]:
    """Load a saved model and its metadata JSON."""
    out_dir = Path(models_dir or MODELS_DIR)
    obj = joblib.load(out_dir / filename)
    meta_path = out_dir / (Path(filename).stem + ".meta.json")
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    return obj, meta


def ensure_dirs(*dirs: Path) -> None:
    for d in dirs:
        Path(d).mkdir(parents=True, exist_ok=True)
