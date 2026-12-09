"""Task 4 - Student payment-behaviour segmentation (unsupervised K-Means).

* DepositRatio is dropped: it equals 1 - BalanceRatio, so keeping both would count the same information twice in
  every distance calculation.
* The default label is NEVER used for clustering. It is only used afterwards to profile each cluster,
  and only inside the 234-student cohort (outside it the label is 0 by definition).
* k is chosen with the elbow (inertia), silhouette, Davies-Bouldin and a bootstrap stability check. The brief's
  baseline is k=2, so the "tuned" model is the best-silhouette k in 3..8. Cluster names come from the
  observed profiles, not from names invented beforehand.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import adjusted_rand_score, calinski_harabasz_score, davies_bouldin_score, silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .model_utils import (
    CHARTS_DIR,
    MODELS_DIR,
    RANDOM_STATE,
    REPORT_DIR,
    assert_no_forbidden_columns,
    ensure_dirs,
    load_student_frame,
    save_artifact,
    student_cohort,
)

ARTIFACT_NAME = "student_kmeans_cluster.joblib"
SEGMENT_FEATURES = [
    "BalanceRatio",
    "InstallmentsPaid",
    "PreviousOverdueCount",
    "AvgInstallmentAmount",
    "DaysSinceLastPayment",
    "HasMadePayment",
]
PRETTY = {
    "BalanceRatio": "balance",
    "InstallmentsPaid": "instalments paid",
    "PreviousOverdueCount": "prior overdues",
    "AvgInstallmentAmount": "instalment size",
    "DaysSinceLastPayment": "days since last payment",
    "HasMadePayment": "has paid",
}
K_RANGE = list(range(2, 9))
SIL_TOLERANCE = 0.05  # silhouettes this close are treated as indistinguishable (all are weak, 0.21-0.24)


def build_preprocessor() -> ColumnTransformer:
    """Median impute (HasMadePayment already marks never-paid students) then standardise."""
    num = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
    return ColumnTransformer([("num", num, SEGMENT_FEATURES)], remainder="drop")


def build_pipeline(k: int, random_state: int = RANDOM_STATE) -> Pipeline:
    return Pipeline([("prep", build_preprocessor()), ("kmeans", KMeans(n_clusters=k, n_init=20, random_state=random_state))])


def evaluate_k_range(Xs: np.ndarray, k_values: list[int], n_boot: int, random_state: int = RANDOM_STATE) -> pd.DataFrame:
    """Elbow / silhouette / Davies-Bouldin / Calinski-Harabasz and bootstrap stability (ARI) for each k."""
    rng = np.random.default_rng(random_state)
    rows = []
    for k in k_values:
        km = KMeans(n_clusters=k, n_init=20, random_state=random_state).fit(Xs)
        labels = km.labels_
        aris = []
        for _ in range(n_boot):
            idx = rng.integers(0, len(Xs), len(Xs))
            kb = KMeans(n_clusters=k, n_init=5, random_state=int(rng.integers(0, 10_000))).fit(Xs[idx])
            aris.append(adjusted_rand_score(labels, kb.predict(Xs)))
        rows.append(
            {
                "k": k,
                "inertia": float(km.inertia_),
                "silhouette": float(silhouette_score(Xs, labels)),
                "davies_bouldin": float(davies_bouldin_score(Xs, labels)),
                "calinski_harabasz": float(calinski_harabasz_score(Xs, labels)),
                "stability_ari": float(np.mean(aris)),
                "min_cluster_size": int(np.bincount(labels).min()),
            }
        )
    return pd.DataFrame(rows)


def name_clusters(profile: pd.DataFrame, overall_mean: pd.Series, overall_std: pd.Series) -> dict[int, str]:
    """Name each cluster from its two most distinctive features (|z| of cluster mean vs overall)."""
    names: dict[int, str] = {}
    for cid, row in profile.iterrows():
        z = ((row[SEGMENT_FEATURES] - overall_mean[SEGMENT_FEATURES]) / overall_std[SEGMENT_FEATURES].replace(0, np.nan)).dropna()
        top = z.reindex(z.abs().sort_values(ascending=False).index).head(2)
        parts = [f"{'high' if v > 0 else 'low'} {PRETTY[f]}" for f, v in top.items() if abs(v) >= 0.4]
        names[int(cid)] = (", ".join(parts) if parts else "mid-range on every feature").capitalize()
    return names


def profile_clusters(stu: pd.DataFrame, labels: np.ndarray) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Cluster sizes, feature means (original units) and default rates INSIDE the 234 cohort."""
    d = stu.copy()
    d["cluster"] = labels
    prof = d.groupby("cluster")[SEGMENT_FEATURES].mean()
    prof.insert(0, "n_students", d.groupby("cluster").size())
    coh = d[d["DaysUntilDue"] <= 30]
    g = coh.groupby("cluster")["WillDefaultWithin30Days"].agg(["count", "sum", "mean"])
    prof["cohort_n"] = g["count"].reindex(prof.index).fillna(0).astype(int)
    prof["cohort_defaults"] = g["sum"].reindex(prof.index).fillna(0).astype(int)
    prof["cohort_default_rate"] = g["mean"].reindex(prof.index)
    ct = pd.crosstab(coh["cluster"], coh["WillDefaultWithin30Days"])
    chi2, p, _, _ = stats.chi2_contingency(ct) if ct.shape[1] == 2 and ct.shape[0] > 1 else (np.nan, np.nan, 0, None)
    return prof, {"chi2": float(chi2), "p": float(p), "note": "Do default rates differ across clusters (234 cohort)?"}


def run_segmentation(
    n_boot: int = 30,
    models_dir: Path | None = None,
    charts_dir: Path | None = None,
    report_dir: Path | None = None,
    processed_dir: Path | None = None,
    save: bool = True,
) -> dict[str, Any]:
    models_dir = Path(models_dir or MODELS_DIR)
    charts_dir = Path(charts_dir or CHARTS_DIR)
    report_dir = Path(report_dir or REPORT_DIR)
    ensure_dirs(models_dir, charts_dir, report_dir)

    stu = load_student_frame(processed_dir)
    assert_no_forbidden_columns(SEGMENT_FEATURES, "segmentation features")
    assert "DepositRatio" not in SEGMENT_FEATURES  # exact complement of BalanceRatio
    prep = build_preprocessor().fit(stu)
    Xs = prep.transform(stu)

    table = evaluate_k_range(Xs, K_RANGE, n_boot)
    # Silhouettes differ by only ~0.03 across k, so "max silhouette" would just chase noise (and pick k=8).
    # Rule: among k=3..8 within SIL_TOLERANCE of the best silhouette, take the most stable (bootstrap ARI), ties -> smaller k.
    cand = table[table["k"] >= 3]
    eligible = cand[cand["silhouette"] >= cand["silhouette"].max() - SIL_TOLERANCE]
    tuned = eligible.sort_values(["stability_ari", "k"], ascending=[False, True]).iloc[0]
    k_star = int(tuned["k"])
    best_overall_k = int(table.sort_values("silhouette", ascending=False).iloc[0]["k"])

    def fit_k(k: int):
        pipe = build_pipeline(k).fit(stu)
        labels = pipe.named_steps["kmeans"].labels_
        prof, test = profile_clusters(stu, labels)
        names = name_clusters(prof, stu[SEGMENT_FEATURES].mean(), stu[SEGMENT_FEATURES].std())
        prof.insert(0, "name", [names[int(i)] for i in prof.index])
        return pipe, labels, prof, test

    base_pipe, base_labels, base_prof, base_test = fit_k(2)
    pipe, labels, prof, cluster_test = fit_k(k_star)

    constant_features = [f for f in SEGMENT_FEATURES if stu[f].nunique() <= 1]
    sil_star = float(tuned["silhouette"])
    strength = "weak (no clear cluster structure)" if sil_star < 0.26 else "reasonable"

    meta = {
        "task": "student_segmentation",
        "features": SEGMENT_FEATURES,
        "dropped_features": {"DepositRatio": "exact complement of BalanceRatio (1 - BalanceRatio)"},
        "k": k_star,
        "k_selection": "most stable k (bootstrap ARI) among k=3..8 whose silhouette is within 0.05 of the best; k=2 is the brief's baseline",
        "silhouette": sil_star,
        "structure_strength": strength,
        "cluster_names": {int(i): str(n) for i, n in prof["name"].items()},
        "cluster_profile": prof.reset_index().to_dict(orient="records"),
        "default_rate_across_clusters_test": cluster_test,
        "constant_features_in_this_dataset": constant_features,
        "label_use": "WillDefaultWithin30Days used only to profile clusters (234 cohort), never to fit them.",
    }
    if save:
        save_artifact(pipe, ARTIFACT_NAME, meta, models_dir)

    table.to_csv(report_dir / "segmentation_k_selection.csv", index=False)
    prof.reset_index().to_csv(report_dir / "segmentation_cluster_profiles.csv", index=False)
    charts = plot_segmentation_charts(table, k_star, stu, Xs, labels, prof, charts_dir)

    return {
        "task": "student_segmentation",
        "k_table": table,
        "k_star": k_star,
        "best_overall_k": best_overall_k,
        "silhouette_star": sil_star,
        "structure_strength": strength,
        "baseline_k2": {"silhouette": float(table.loc[table.k == 2, "silhouette"].iloc[0]), "profile": base_prof, "default_rate_test": base_test},
        "profile": prof,
        "default_rate_across_clusters_test": cluster_test,
        "constant_features": constant_features,
        "charts": charts,
        "artifact": str(models_dir / ARTIFACT_NAME) if save else None,
    }


def plot_segmentation_charts(table, k_star, stu, Xs, labels, prof, charts_dir: Path) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    paths = []
    fig, axes = plt.subplots(1, 4, figsize=(18, 4))
    axes[0].plot(table["k"], table["inertia"], "o-", color="#1d4ed8"); axes[0].set_title("Elbow: inertia", fontweight="bold")
    axes[1].plot(table["k"], table["silhouette"], "o-", color="#16a34a"); axes[1].axhline(0.25, color="#dc2626", ls="--", lw=1, label="0.25 (weak/none below)")
    axes[1].set_title("Silhouette (higher = better)", fontweight="bold"); axes[1].legend(fontsize=8)
    axes[2].plot(table["k"], table["davies_bouldin"], "o-", color="#f59e0b"); axes[2].set_title("Davies-Bouldin (lower = better)", fontweight="bold")
    axes[3].plot(table["k"], table["stability_ari"], "o-", color="#7c3aed"); axes[3].set_title("Bootstrap stability (ARI)", fontweight="bold")
    for ax in axes:
        ax.axvline(k_star, color="#0f172a", ls=":", lw=1); ax.set_xlabel("k (clusters)")
    fig.suptitle(f"Choosing k for student segmentation (chosen k = {k_star}; synthetic data)", fontsize=11)
    fig.tight_layout()
    p1 = charts_dir / "cluster_selection.png"; fig.savefig(p1, dpi=200, bbox_inches="tight"); plt.close(fig); paths.append(str(p1))

    pcs = PCA(n_components=2, random_state=RANDOM_STATE).fit(Xs)
    Z = pcs.transform(Xs)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2), gridspec_kw={"width_ratios": [1.5, 1]})
    cmap = plt.get_cmap("tab10")
    for cid in sorted(set(labels)):
        m = labels == cid
        axes[0].scatter(Z[m, 0], Z[m, 1], s=22, color=cmap(int(cid)), alpha=0.75, label=f"C{cid}: {prof.loc[cid, 'name']} (n={int(m.sum())})")
    axes[0].set_xlabel(f"PC1 ({pcs.explained_variance_ratio_[0] * 100:.0f}% of variance)")
    axes[0].set_ylabel(f"PC2 ({pcs.explained_variance_ratio_[1] * 100:.0f}% of variance)")
    axes[0].set_title("Student clusters in 2-D PCA space", fontsize=11, fontweight="bold")
    axes[0].legend(fontsize=7, loc="best")
    rates = prof["cohort_default_rate"] * 100
    axes[1].bar([f"C{i}" for i in prof.index], rates, color=[cmap(int(i)) for i in prof.index])
    base = stu.loc[stu["DaysUntilDue"] <= 30, "WillDefaultWithin30Days"].mean() * 100
    axes[1].axhline(base, color="#0f172a", ls="--", lw=1, label=f"Cohort average ({base:.1f}%)")
    for x, (r, n) in enumerate(zip(rates, prof["cohort_n"])):
        axes[1].text(x, r + 1, f"{r:.0f}%\n(n={int(n)})", ha="center", fontsize=8)
    axes[1].set_ylim(0, max(rates.max() * 1.35, base * 1.35)); axes[1].set_ylabel("30-day default rate (%)"); axes[1].legend(fontsize=8)
    axes[1].set_title("Default rate by cluster (due <= 30d cohort)", fontsize=10, fontweight="bold")
    fig.tight_layout()
    p2 = charts_dir / "student_clusters.png"; fig.savefig(p2, dpi=200, bbox_inches="tight"); plt.close(fig); paths.append(str(p2))
    return paths
