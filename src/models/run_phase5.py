"""Run all of Phase 5:  python -m src.models.run_phase5  [--quick] [--skip-retrain]"""
from __future__ import annotations

import argparse
import json
import time
from typing import Any

from .anomaly_explanations import run_anomaly_explanations
from .explainability import run_explainability
from .insights import run_insights
from .phase5_common import (PHASE5_REPORT_DIR, SYNTHETIC_NOTICE, df_to_md,
                            ensure_phase5_dirs, library_versions, to_jsonable)


def run_phase5(quick: bool = False, skip_retrain: bool = False) -> dict[str, Any]:
    ensure_phase5_dirs()
    t0 = time.time()
    summary: dict[str, Any] = {"phase": "Phase 5 - Explainability and business interpretation",
                               "synthetic_data_notice": SYNTHETIC_NOTICE, "libraries": library_versions()}

    ex = run_explainability(n_repeats=2 if quick else 4, n_perm=5 if quick else 10)
    summary["explainability"] = {"generator_checks": ex["generator_checks"],
                                 "perm_rf": ex["perm_rf"], "coef_deployed": ex["coef_deployed"]}

    an = run_anomaly_explanations()
    summary["anomaly_explanations"] = an["summary"]

    if not skip_retrain:
        from .retrain import run_retrain
        summary["retrain"] = run_retrain(quick=quick)
    elif (PHASE5_REPORT_DIR / "retrain_report.json").exists():
        summary["retrain"] = json.loads(
            (PHASE5_REPORT_DIR / "retrain_report.json").read_text(encoding="utf-8")
        )
        summary["retrain_from_cached_report"] = True

    ins = run_insights()
    summary["insights"] = [{"title": i["title"], "observation": i["observation"]} for i in ins["insights"]]
    summary["seconds"] = round(time.time() - t0, 1)

    (PHASE5_REPORT_DIR / "phase5_summary.json").write_text(
        json.dumps(to_jsonable(summary), indent=2), encoding="utf-8")
    write_summary_md(summary)
    return summary


def write_summary_md(s: dict[str, Any]) -> None:
    L = ["# Phase 5 summary - Explainability and business interpretation", "", f"_{SYNTHETIC_NOTICE}_", "",
         "## 5.1 Classifier explainability", ""]
    for c in s["explainability"]["generator_checks"]:
        L.append(f"- **{'PASS' if c['holds'] else 'INVESTIGATE'}**: {c['claim']} ({c['detail']})")
    L += ["", "Chart: `charts/overdue_feature_importance.png`. Notes: `reports/phase5/explainability_notes.md`.", "",
          "## 5.2 Anomaly explanations", ""]
    a = s["anomaly_explanations"]
    L.append(f"{a['n_flagged']} of {a['n_item_days']} item-days flagged, covering NGN "
             f"{a['estimated_loss_flagged_ngn']:,.0f} ({a['flagged_share_of_loss']:.0%}) of NGN "
             f"{a['estimated_loss_all_item_days_ngn']:,.0f} estimated unaccounted cost. {a['disclaimer']}")
    L += ["", "Files: `reports/phase5/anomaly_explanations.csv|md`, `charts/inventory_anomaly_explained.png`.", "",
          "## 5.3 Retraining and versioning", ""]
    if "retrain" in s:
        for m, d in s["retrain"]["decisions"].items():
            L.append(f"- `{m}`: promoted = {d['promoted']} - {d['reason']}")
        L.append("\nThis is a demonstration on synthetic data. Registry: `models/registry.json`.")
    else:
        L.append("Skipped in this run.")
    L += ["", "## 5.4 Business insights", ""]
    for i, d in enumerate(s["insights"], 1):
        L.append(f"{i}. **{d['title']}** - {d['observation']}")
    L.append("\nFull text: `reports/phase5/business_insights.md`.")
    (PHASE5_REPORT_DIR / "phase5_summary.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--skip-retrain", action="store_true")
    a = ap.parse_args()
    run_phase5(quick=a.quick, skip_retrain=a.skip_retrain)
    print("Phase 5 complete. See reports/phase5/phase5_summary.md")
