#!/usr/bin/env python3
"""Newer clustering variants for the housing market segmentation project.

Runs two models that go beyond the four base models in this repo, on the same
prepared feature matrix and with the same metrics, rules and conventions:

  1. Bayesian Gaussian Mixture (sklearn BayesianGaussianMixture) with
     weight_concentration_prior_type='dirichlet_process'
  2. HDBSCAN (sklearn.cluster.HDBSCAN when the installed scikit-learn has it,
     otherwise the hdbscan package)

Rules copied from the existing notebooks:
  - data comes from data/clean/prepared_features.csv, already prepared
  - a setting is allowed when it has at least 2 clusters, every cluster has at
    least 1% of the units, less than 50% of the units are noise, and the
    silhouette is not NaN
  - among the allowed settings, the one with the highest silhouette wins
  - scores are computed on the units that are not noise
  - random seeds: 42 for the main fit, 21 / 84 / 168 for the stability check

Outputs
  results/newer_models_results.csv   every setting that was tried
  results/models_comparison.csv      one row per model appended, existing rows kept
  results/bayesian_gmm_labels.csv    row_id + clusters of every BGMM setting
  results/hdbscan_labels.csv         row_id + clusters of every HDBSCAN setting
  results/bayesian_gmm_info.json     chosen setting and data hashes, used by the GUI
  results/hdbscan_info.json          chosen setting and data hashes, used by the GUI

Run from the repo root:

    python src/newer_models.py

Needs: pandas, numpy, scikit-learn. HDBSCAN needs scikit-learn 1.3 or newer, or the hdbscan package.
"""

from __future__ import annotations

import hashlib
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.mixture import BayesianGaussianMixture

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

ROOT = Path(__file__).resolve().parents[1]
FEATURES_FILE = ROOT / "data" / "clean" / "prepared_features.csv"
CLEANED_FILE = ROOT / "data" / "clean" / "cleaned_data.csv"
RESULTS_DIR = ROOT / "results"
COMPARISON_FILE = RESULTS_DIR / "models_comparison.csv"
NEW_RESULTS_FILE = RESULTS_DIR / "newer_models_results.csv"
KMEANS_SCORES_FILE = RESULTS_DIR / "kmeans_scores.csv"

SEED = 42
STABILITY_SEEDS = (21, 84, 168)
MIN_SHARE = 0.01
MAX_NOISE = 0.5

BGMM_COMPONENTS = (4, 6, 8, 10)
BGMM_COVARIANCE = "diag"
BGMM_REG_COVAR = 1e-5
BGMM_N_INIT = 2
BGMM_MAX_ITER = 300

HDBSCAN_MIN_CLUSTER_SIZES = (60, 100, 200)
HDBSCAN_MIN_SAMPLES = (None, 30)

COMPARISON_COLUMNS = [
    "model",
    "chosen_setting",
    "label_column",
    "n_clusters",
    "noise_ratio",
    "smallest_cluster",
    "silhouette",
    "davies_bouldin",
    "calinski_harabasz",
    "scored_on",
    "status",
]

NEW_MODEL_NAMES = ("Bayesian GMM", "HDBSCAN")

RESULTS_COLUMNS = [
    "model",
    "setting",
    "params",
    "n_clusters",
    "noise_ratio",
    "smallest_share",
    "smallest_cluster",
    "silhouette",
    "davies_bouldin",
    "calinski_harabasz",
    "stability_ari_min",
    "label_column",
]


def fail(message: str) -> None:
    print("\nERROR: " + message, file=sys.stderr)
    sys.exit(1)


def load_features() -> tuple[pd.Series, np.ndarray, list[str]]:
    """Load the prepared matrix exactly as it stands. No cleaning, no scaling."""
    if not FEATURES_FILE.exists():
        fail(
            "cannot find data/clean/prepared_features.csv. Run this script from the repo root, "
            "with the prepared matrix from notebooks/data_preprocessing.ipynb in place."
        )

    frame = pd.read_csv(FEATURES_FILE)
    if "row_id" not in frame.columns:
        fail(
            "data/clean/prepared_features.csv has no 'row_id' column. The file must be the one "
            "saved by notebooks/data_preprocessing.ipynb. Columns found: "
            + ", ".join(map(str, frame.columns[:10]))
            + (" ..." if frame.shape[1] > 10 else "")
        )

    row_id = frame["row_id"].astype(int)
    features = frame.drop(columns=["row_id"])
    if features.shape[1] == 0:
        fail("data/clean/prepared_features.csv has no feature columns, only row_id.")

    non_numeric = [c for c in features.columns if not pd.api.types.is_numeric_dtype(features[c])]
    if non_numeric:
        fail(
            "these feature columns are not numeric, so the matrix is not the prepared one: "
            + ", ".join(non_numeric[:10])
        )

    values = features.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        fail("the feature matrix contains NaN or infinite values. Re-run notebooks/data_preprocessing.ipynb.")

    print(f"Loaded {FEATURES_FILE.relative_to(ROOT)}: {values.shape[0]} units, {values.shape[1]} features")
    return row_id, values, list(features.columns)


def cluster_stats(values: np.ndarray, labels: np.ndarray) -> dict:
    """Cluster count, sizes and the three metrics, computed on the non-noise units."""
    labels = np.asarray(labels)
    kept = labels != -1
    clusters, sizes = np.unique(labels[kept], return_counts=True)

    stats = {
        "n_clusters": int(len(clusters)),
        "noise_ratio": float(1 - kept.mean()),
        "smallest_share": float(sizes.min() / len(labels)) if len(sizes) else 0.0,
        "smallest_cluster": int(sizes.min()) if len(sizes) else 0,
        "silhouette": np.nan,
        "davies_bouldin": np.nan,
        "calinski_harabasz": np.nan,
    }
    if len(clusters) >= 2 and kept.sum() > len(clusters):
        stats["silhouette"] = float(silhouette_score(values[kept], labels[kept]))
        stats["davies_bouldin"] = float(davies_bouldin_score(values[kept], labels[kept]))
        stats["calinski_harabasz"] = float(calinski_harabasz_score(values[kept], labels[kept]))
    return stats


def is_allowed(stats: dict) -> bool:
    return (
        stats["n_clusters"] >= 2
        and stats["smallest_share"] >= MIN_SHARE
        and stats["noise_ratio"] < MAX_NOISE
        and not np.isnan(stats["silhouette"])
    )


def stability_ari(fit_predict, values: np.ndarray) -> float:
    """Lowest pairwise ARI between the three seed runs."""
    label_sets = [fit_predict(seed) for seed in STABILITY_SEEDS]
    scores = [
        adjusted_rand_score(label_sets[i], label_sets[j])
        for i in range(len(label_sets))
        for j in range(i + 1, len(label_sets))
    ]
    return float(min(scores))


def run_bayesian_gmm(values: np.ndarray) -> tuple[pd.DataFrame, dict, dict, str]:
    rows = []
    all_labels = {}
    best = None

    for n_components in BGMM_COMPONENTS:
        def fit(seed: int, n=n_components) -> np.ndarray:
            model = BayesianGaussianMixture(
                n_components=n,
                covariance_type=BGMM_COVARIANCE,
                weight_concentration_prior_type="dirichlet_process",
                reg_covar=BGMM_REG_COVAR,
                n_init=BGMM_N_INIT,
                max_iter=BGMM_MAX_ITER,
                random_state=seed,
            )
            return model.fit_predict(values)

        labels = fit(SEED)
        stats = cluster_stats(values, labels)
        stats["stability_ari_min"] = stability_ari(fit, values) if stats["n_clusters"] >= 2 else np.nan
        stats["model"] = "Bayesian GMM"
        stats["setting"] = f"components={n_components}, dirichlet_process"
        stats["params"] = f"n_components={n_components}"
        stats["label_column"] = f"bgmm_components_{n_components}"
        all_labels[stats["label_column"]] = labels
        rows.append(stats)

        if is_allowed(stats) and (best is None or stats["silhouette"] > best["silhouette"]):
            best = stats

    table = pd.DataFrame(rows)
    if best is None:
        print("WARNING: no Bayesian GMM setting passed the rules; nothing to add for this model.")
        return table, {}, all_labels, ""

    return table, best, all_labels, best["label_column"]


def hdbscan_backend():
    try:
        from sklearn.cluster import HDBSCAN as SklearnHDBSCAN

        return SklearnHDBSCAN, "sklearn.cluster.HDBSCAN (scikit-learn >= 1.3)"
    except ImportError:
        pass
    try:
        import hdbscan as hdbscan_package

        return hdbscan_package.HDBSCAN, "hdbscan package"
    except ImportError:
        fail(
            "HDBSCAN is not available. Install one of these and run again:\n"
            "    python -m pip install --upgrade scikit-learn      (needs scikit-learn >= 1.3)\n"
            "    python -m pip install hdbscan"
        )


def run_hdbscan(values: np.ndarray) -> tuple[pd.DataFrame, dict, dict, str]:
    hdbscan_class, backend = hdbscan_backend()
    print(f"HDBSCAN backend: {backend}")

    rows = []
    all_labels = {}
    best = None
    for min_cluster_size in HDBSCAN_MIN_CLUSTER_SIZES:
        for min_samples in HDBSCAN_MIN_SAMPLES:
            model = hdbscan_class(min_cluster_size=min_cluster_size, min_samples=min_samples)
            labels = model.fit_predict(values)
            stats = cluster_stats(values, labels)
            # HDBSCAN has no random initialisation, so a seed check would return 1.0 by construction.
            stats["stability_ari_min"] = np.nan
            stats["model"] = "HDBSCAN"
            stats["setting"] = f"min_cluster_size={min_cluster_size}, min_samples={min_samples}"
            stats["params"] = f"min_cluster_size={min_cluster_size}, min_samples={min_samples}"
            stats["label_column"] = f"hdbscan_mcs_{min_cluster_size}_ms_{min_samples or 'auto'}"
            all_labels[stats["label_column"]] = labels
            rows.append(stats)

            if is_allowed(stats) and (best is None or stats["silhouette"] > best["silhouette"]):
                best = stats

    table = pd.DataFrame(rows)
    if best is None:
        print("WARNING: no HDBSCAN setting passed the rules; nothing to add for this model.")
        return table, {}, all_labels, ""

    return table, best, all_labels, best["label_column"]


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def write_labels(name: str, model: str, row_id: pd.Series, labels: dict, column: str) -> None:
    """Save the clusters of every setting, and the chosen one with the data hashes for the GUI."""
    frame = pd.DataFrame({"row_id": row_id.to_numpy(), **labels})
    path = RESULTS_DIR / f"{name}_labels.csv"
    frame.to_csv(path, index=False)
    info = {
        "model": model,
        "status": "final",
        "chosen": column or None,
        "features_hash": file_hash(FEATURES_FILE),
        "cleaned_hash": file_hash(CLEANED_FILE),
    }
    (RESULTS_DIR / f"{name}_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"Wrote {path.relative_to(ROOT)} ({len(frame)} rows, {len(labels)} settings, chosen {column or 'none'})")


def save_tried_tables(tables: list[pd.DataFrame]) -> pd.DataFrame:
    """Write every setting that was tried to results/newer_models_results.csv."""
    tried = pd.concat([t for t in tables if not t.empty], ignore_index=True)
    if tried.empty:
        return tried
    tried = tried[RESULTS_COLUMNS]
    tried = tried.sort_values(["model", "silhouette"], ascending=[True, False], na_position="last")
    tried.to_csv(NEW_RESULTS_FILE, index=False)
    print(f"Wrote {NEW_RESULTS_FILE.relative_to(ROOT)} ({len(tried)} settings tried)")
    return tried


def append_to_comparison(new_rows: list[dict]) -> None:
    if not new_rows:
        return
    if not COMPARISON_FILE.exists():
        fail(f"cannot find {COMPARISON_FILE.relative_to(ROOT)}; it is needed to append the new rows.")

    existing = pd.read_csv(COMPARISON_FILE)
    missing = [c for c in COMPARISON_COLUMNS if c not in existing.columns]
    if missing:
        fail(
            "results/models_comparison.csv is missing these columns: "
            + ", ".join(missing)
            + ". Fix the file or restore it from git before running this script."
        )

    # Running the script twice must not duplicate rows.
    existing = existing[~existing["model"].isin(NEW_MODEL_NAMES)]
    combined = pd.concat([existing, pd.DataFrame(new_rows)[COMPARISON_COLUMNS]], ignore_index=True)
    combined = combined.astype({'n_clusters': 'Int64', 'smallest_cluster': 'Int64'})
    combined.to_csv(COMPARISON_FILE, index=False)
    print(f"Updated {COMPARISON_FILE.relative_to(ROOT)}: {len(existing)} existing rows + {len(new_rows)} new rows")


def kmeans_baseline() -> dict | None:
    if not KMEANS_SCORES_FILE.exists():
        return None
    table = pd.read_csv(KMEANS_SCORES_FILE)
    row = table[table["k"] == 2]
    if row.empty:
        return None
    row = row.iloc[0]
    return {
        "silhouette": float(row["silhouette"]),
        "davies_bouldin": float(row["davies_bouldin"]),
        "calinski_harabasz": float(row["calinski_harabasz"]),
    }


def comparison_table_baseline() -> dict | None:
    """The K-Means row as it appears in results/models_comparison.csv, when it differs."""
    if not COMPARISON_FILE.exists():
        return None
    table = pd.read_csv(COMPARISON_FILE)
    row = table[table["model"] == "K-Means"]
    if row.empty:
        return None
    row = row.iloc[0]
    return {
        "silhouette": float(row["silhouette"]),
        "davies_bouldin": float(row["davies_bouldin"]),
        "calinski_harabasz": float(row["calinski_harabasz"]),
    }


def verdict(chosen: dict, baseline: dict | None) -> str:
    if baseline is None:
        return "K-Means k=2 baseline not found in results/kmeans_scores.csv, so no comparison"
    better = 0
    if chosen["silhouette"] > baseline["silhouette"]:
        better += 1
    if chosen["davies_bouldin"] < baseline["davies_bouldin"]:
        better += 1
    if chosen["calinski_harabasz"] > baseline["calinski_harabasz"]:
        better += 1
    if better == 3:
        return "beats K-Means k=2 on all three metrics"
    if better == 0:
        return "does not beat K-Means k=2 on any of the three metrics"
    return f"beats K-Means k=2 on {better} of the 3 metrics, not on all three"


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    row_id, values, _ = load_features()
    baseline = kmeans_baseline()
    if baseline is None:
        print("WARNING: results/kmeans_scores.csv with k=2 not found; the comparison line will say so.")

    all_rows = []
    comparison_rows = []
    chosen_summary = []

    bgmm_table, bgmm_chosen, bgmm_labels, bgmm_column = run_bayesian_gmm(values)
    all_rows.append(bgmm_table)
    write_labels("bayesian_gmm", "Bayesian GMM", row_id, bgmm_labels, bgmm_column)
    if bgmm_chosen:
        comparison_rows.append(
            {
                "model": "Bayesian GMM",
                "chosen_setting": f"components = {bgmm_chosen['n_clusters']} (dirichlet process)",
                "label_column": bgmm_column,
                "n_clusters": bgmm_chosen["n_clusters"],
                "noise_ratio": bgmm_chosen["noise_ratio"],
                "smallest_cluster": bgmm_chosen["smallest_cluster"],
                "silhouette": bgmm_chosen["silhouette"],
                "davies_bouldin": bgmm_chosen["davies_bouldin"],
                "calinski_harabasz": bgmm_chosen["calinski_harabasz"],
                "scored_on": "all units",
                "status": "final",
            }
        )
        chosen_summary.append(("Bayesian GMM", bgmm_chosen))

    hdbscan_table, hdbscan_chosen, hdbscan_labels, hdbscan_column = run_hdbscan(values)
    all_rows.append(hdbscan_table)
    write_labels("hdbscan", "HDBSCAN", row_id, hdbscan_labels, hdbscan_column)
    if hdbscan_chosen:
        comparison_rows.append(
            {
                "model": "HDBSCAN",
                "chosen_setting": hdbscan_chosen["setting"],
                "label_column": hdbscan_column,
                "n_clusters": hdbscan_chosen["n_clusters"],
                "noise_ratio": hdbscan_chosen["noise_ratio"],
                "smallest_cluster": hdbscan_chosen["smallest_cluster"],
                "silhouette": hdbscan_chosen["silhouette"],
                "davies_bouldin": hdbscan_chosen["davies_bouldin"],
                "calinski_harabasz": hdbscan_chosen["calinski_harabasz"],
                "scored_on": "units that are not noise",
                "status": "final",
            }
        )
        chosen_summary.append(("HDBSCAN", hdbscan_chosen))

    save_tried_tables(all_rows)

    append_to_comparison(comparison_rows)

    print()
    print("Chosen setting per new model")
    header = f"{'model':<14} {'setting':<44} {'clusters':>8} {'noise %':>8} {'silhouette':>10} {'DB':>7} {'CH':>9} {'stability':>9}"
    print(header)
    print("-" * len(header))
    for name, chosen in chosen_summary:
        stability = "n/a" if np.isnan(chosen.get("stability_ari_min", np.nan)) else f"{chosen['stability_ari_min']:.3f}"
        print(
            f"{name:<14} {chosen['setting']:<44} {chosen['n_clusters']:>8d} "
            f"{chosen['noise_ratio'] * 100:>7.1f}% {chosen['silhouette']:>10.3f} "
            f"{chosen['davies_bouldin']:>7.3f} {chosen['calinski_harabasz']:>9.1f} {stability:>9}"
        )

    if baseline is not None:
        print()
        print(
            f"K-Means k=2 baseline (results/kmeans_scores.csv): silhouette {baseline['silhouette']:.3f}, "
            f"DB {baseline['davies_bouldin']:.3f}, CH {baseline['calinski_harabasz']:.1f}"
        )
        table_row = comparison_table_baseline()
        if table_row is not None and abs(table_row["silhouette"] - baseline["silhouette"]) > 0.001:
            print(
                f"Note: results/models_comparison.csv lists K-Means k=2 with silhouette "
                f"{table_row['silhouette']:.3f}, DB {table_row['davies_bouldin']:.3f}, CH "
                f"{table_row['calinski_harabasz']:.1f}. The line above uses results/kmeans_scores.csv, "
                "the file results/final_model.json quotes."
            )

    print()
    for name, chosen in chosen_summary:
        print(f"{name}: {verdict(chosen, baseline)}.")


if __name__ == "__main__":
    main()
