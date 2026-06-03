from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from config import (
    ForecastingConfig,
    LayeringConfig,
    PipelineConfig,
    PreprocessingConfig,
    SegmentationConfig,
    WindowConfig,
)
from contracts import RunSpec
from pipeline import build_plot_payloads, run_from_dataframe
from preprocessing import build_customer_base, prepare_transactions, split_transactions


DEFAULT_DATA_PATH = PROJECT_ROOT / "dataset" / "CDNOW_master.txt"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "cdnow_temp"


def main() -> None:
    parser = argparse.ArgumentParser(description="Temporary CDNOW pipeline run and visualization.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--calib-end", default="1997-12-31")
    parser.add_argument("--horizon-days", type=int, default=181)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")

    raw = load_cdnow(args.data)
    cfg = PipelineConfig(
        window=WindowConfig(calib_end=args.calib_end, horizon_days=args.horizon_days),
        preprocessing=PreprocessingConfig(),
        layering=LayeringConfig(),
        segmentation=SegmentationConfig(candidate_k=(2, 3, 4), min_customers_to_cluster=80, min_cluster_size=20),
        forecasting=ForecastingConfig(
            min_customers_per_layer_bg=200,
            min_repeat_customers_per_layer_gg=80,
            maxiter=250,
        ),
    )
    spec = RunSpec(name="cdnow_hybrid_stratified", segmentation_strategy="hybrid_rfmc", forecast_mode="stratified")

    txn = prepare_transactions(raw, cfg.preprocessing)
    split = split_transactions(txn, cfg.window)
    base = build_customer_base(
        split.calib_txn,
        split.calib_end,
        cfg.preprocessing.eps,
        window_cfg=cfg.window,
        calib_start=split.calib_start,
    )
    run = run_from_dataframe(raw, spec, cfg)
    full = (
        base.merge(run.result_df, on="customer_id", how="inner", validate="one_to_one")
        .merge(run.truth_df, on="customer_id", how="inner", validate="one_to_one")
    )

    run.result_df.to_csv(args.out / "cdnow_result.csv", index=False)
    run.truth_df.to_csv(args.out / "cdnow_truth.csv", index=False)
    full.to_csv(args.out / "cdnow_full_for_plots.csv", index=False)
    pd.DataFrame([_flat_metrics(run.metrics)]).to_csv(args.out / "cdnow_metrics.csv", index=False)

    plot_payloads = build_plot_payloads(run)
    pd.DataFrame(plot_payloads["topk_lift"].data).to_csv(args.out / "topk_lift_payload.csv", index=False)

    plot_layer_distribution(full, args.out / "01_layer_distribution.png")
    plot_layer_behavior(full, args.out / "02_layer_vs_behavior_boxplot.png")
    plot_cluster_pca(full, args.out / "03_cluster_pca.png")
    plot_forecast_vs_actual(full, args.out / "04_forecast_vs_actual.png")
    plot_lift_curve(pd.DataFrame(plot_payloads["topk_lift"].data), args.out / "05_lift_curve.png")

    print("CDNOW temporary visualization complete")
    print(f"raw_transactions={len(raw):,}")
    print(f"calibration_customers={len(base):,}")
    print(f"holdout_transactions={len(split.holdout_txn):,}")
    print(f"outputs={args.out}")
    print(
        {
            key: run.metrics.get(key)
            for key in [
                "MAE_orders",
                "RMSE_orders",
                "MAE_revenue",
                "RMSE_revenue",
                "Lift@10%",
                "silhouette",
                "segment_revenue_separation",
            ]
        }
    )


def load_cdnow(path: Path) -> pd.DataFrame:
    raw = pd.read_csv(
        path,
        sep=r"\s+",
        names=["customer_id", "order_date", "cd_quantity", "order_amount"],
        dtype={"customer_id": str, "order_date": str, "cd_quantity": int, "order_amount": float},
        engine="python",
    )
    return pd.DataFrame(
        {
            "customer_id": raw["customer_id"].str.strip(),
            "order_time": pd.to_datetime(raw["order_date"], format="%Y%m%d"),
            "order_amount": raw["order_amount"].astype(float),
        }
    )


def plot_layer_distribution(df: pd.DataFrame, path: Path) -> None:
    counts = df.groupby("layer", sort=False).size().reset_index(name="n_customers")
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.barplot(data=counts, x="layer", y="n_customers", hue="layer", palette="Set2", legend=False, ax=ax)
    ax.set_title("Layer Distribution")
    ax.set_xlabel("Layer")
    ax.set_ylabel("Customers")
    _annotate_bars(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_layer_behavior(df: pd.DataFrame, path: Path) -> None:
    behavior = df.melt(
        id_vars=["customer_id", "layer"],
        value_vars=["A", "R", "F", "M", "rho", "C"],
        var_name="metric",
        value_name="value",
    )
    behavior["plot_value"] = np.where(
        behavior["metric"].isin(["F", "M"]),
        np.log1p(behavior["value"].astype(float)),
        behavior["value"].astype(float),
    )
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, metric in zip(axes.ravel(), ["A", "R", "F", "M", "rho", "C"], strict=True):
        subset = behavior.loc[behavior["metric"] == metric]
        sns.boxplot(data=subset, x="layer", y="plot_value", hue="layer", palette="Set2", legend=False, ax=ax)
        ax.set_title(f"Layer vs {metric}" + (" (log1p)" if metric in {"F", "M"} else ""))
        ax.set_xlabel("")
        ax.set_ylabel("Value")
        ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_cluster_pca(df: pd.DataFrame, path: Path) -> None:
    features = pd.DataFrame(
        {
            "neg_log_R": -np.log1p(df["R"].astype(float).clip(lower=0.0)),
            "log_F": np.log1p(df["F"].astype(float).clip(lower=0.0)),
            "log_M": np.log1p(df["M"].astype(float).clip(lower=0.0)),
            "C": df["C"].astype(float).clip(lower=0.0, upper=1.0),
        }
    )
    x = StandardScaler().fit_transform(features)
    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(x)
    plot_df = df[["segment", "layer"]].copy()
    plot_df["PC1"] = coords[:, 0]
    plot_df["PC2"] = coords[:, 1]

    if len(plot_df) > 8_000:
        plot_df = plot_df.sample(8_000, random_state=42)

    fig, ax = plt.subplots(figsize=(9, 7))
    sns.scatterplot(
        data=plot_df,
        x="PC1",
        y="PC2",
        hue="segment",
        style="layer",
        s=16,
        alpha=0.65,
        linewidth=0,
        ax=ax,
    )
    ax.set_title("Cluster PCA Projection")
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), title="Segment")
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_forecast_vs_actual(df: pd.DataFrame, path: Path) -> None:
    plot_df = df.copy()
    if len(plot_df) > 10_000:
        plot_df = plot_df.sample(10_000, random_state=42)
    plot_df["expected_revenue_plot"] = np.log1p(plot_df["expected_revenue_h"])
    plot_df["actual_revenue_plot"] = np.log1p(plot_df["actual_revenue_h"])

    fig, ax = plt.subplots(figsize=(7, 7))
    sns.scatterplot(
        data=plot_df,
        x="expected_revenue_plot",
        y="actual_revenue_plot",
        hue="layer",
        alpha=0.6,
        s=18,
        linewidth=0,
        ax=ax,
    )
    max_value = max(plot_df["expected_revenue_plot"].max(), plot_df["actual_revenue_plot"].max())
    ax.plot([0, max_value], [0, max_value], color="black", linestyle="--", linewidth=1)
    ax.set_title("Forecast vs Actual Revenue")
    ax.set_xlabel("log1p(Expected revenue)")
    ax.set_ylabel("log1p(Actual revenue)")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_lift_curve(lift_df: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.lineplot(data=lift_df, x="k", y="lift", marker="o", ax=ax)
    ax.axhline(1.0, color="black", linestyle="--", linewidth=1)
    ax.set_title("Top-k Lift Curve")
    ax.set_xlabel("Top customer fraction")
    ax.set_ylabel("Lift")
    ax.set_ylim(bottom=0)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def _annotate_bars(ax: plt.Axes) -> None:
    for container in ax.containers:
        ax.bar_label(container, fmt="%.0f", padding=3)


def _flat_metrics(metrics: dict[str, object]) -> dict[str, object]:
    scalar_metrics = {}
    for key, value in metrics.items():
        if isinstance(value, (str, int, float, np.integer, np.floating)) or value is None:
            scalar_metrics[key] = value
    return scalar_metrics


if __name__ == "__main__":
    main()
