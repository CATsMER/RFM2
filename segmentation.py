from __future__ import annotations

from typing import Any, Self

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from config import SegmentationConfig
from contracts import (
    BASE_COLS,
    LAYER_COLS,
    LAYER_VALUES,
    SEGMENT_COLS,
    SEGMENTATION_STRATEGIES,
    RunSpec,
    SegmentOutput,
    assert_has_columns,
    assert_schema,
)


class Segmenter:
    def __init__(self, cfg: SegmentationConfig | None = None) -> None:
        self.cfg = cfg or SegmentationConfig()
        self.artifacts_: dict[str, dict[str, Any]] | None = None
        self.strategy_: str | None = None

    def fit(self, base_df: pd.DataFrame, layer_df: pd.DataFrame, spec: RunSpec) -> Self:
        _assert_inputs(base_df, layer_df)
        _assert_strategy(spec.segmentation_strategy)

        merged = _merge_base_layer(base_df, layer_df)
        artifacts: dict[str, dict[str, Any]] = {}

        for layer in LAYER_VALUES:
            layer_data = merged.loc[merged["layer"] == layer].copy()
            if layer_data.empty:
                artifacts[layer] = self._single_segment_artifact(layer, self._mode_for_layer(layer, spec))
                continue

            mode = self._mode_for_layer(layer, spec)
            artifact = self._fit_layer(layer, layer_data, mode)
            artifacts[layer] = artifact

        self.strategy_ = spec.segmentation_strategy
        self.artifacts_ = artifacts
        return self

    def transform(self, base_df: pd.DataFrame, layer_df: pd.DataFrame) -> SegmentOutput:
        _assert_inputs(base_df, layer_df)
        if self.artifacts_ is None:
            raise RuntimeError("Segmenter must be fitted before transform")

        merged = _merge_base_layer(base_df, layer_df)
        output_parts: list[pd.DataFrame] = []
        diagnostic_rows: list[dict[str, object]] = []

        for layer in LAYER_VALUES:
            layer_data = merged.loc[merged["layer"] == layer].copy()
            artifact = self.artifacts_.get(layer)
            if layer_data.empty:
                continue
            if artifact is None:
                artifact = self._single_segment_artifact(layer, "RFM")

            labels = self._predict_layer(layer_data, artifact)
            stable_ids = labels.astype(int)
            segment = np.where(
                artifact["is_clustered"],
                [f"{layer}_seg_{cluster_id:02d}" for cluster_id in stable_ids],
                f"{layer}_single",
            )
            output_parts.append(
                pd.DataFrame(
                    {
                        "customer_id": layer_data["customer_id"].to_numpy(),
                        "cluster_id": stable_ids,
                        "segment": segment,
                        "segment_mode": artifact["mode"],
                    }
                )
            )
            counts = pd.Series(stable_ids).value_counts()
            diagnostic_rows.append(
                {
                    "layer": layer,
                    "segment_mode": artifact["mode"],
                    "is_clustered": bool(artifact["is_clustered"]),
                    "k_selected": int(artifact["k"]),
                    "n_customers": int(len(layer_data)),
                    "silhouette": artifact.get("silhouette"),
                    "min_cluster_size": int(counts.min()) if not counts.empty else 0,
                    "skip_reason": artifact.get("skip_reason"),
                }
            )

        segment_df = pd.concat(output_parts, ignore_index=True) if output_parts else pd.DataFrame(columns=SEGMENT_COLS)
        segment_df = segment_df.loc[:, SEGMENT_COLS]
        assert_schema(segment_df, SEGMENT_COLS, "segment_df", unique_customer=True)

        diagnostics = pd.DataFrame(diagnostic_rows)
        return SegmentOutput(data=segment_df, diagnostics=diagnostics, artifacts=dict(self.artifacts_))

    def fit_transform(self, base_df: pd.DataFrame, layer_df: pd.DataFrame, spec: RunSpec) -> SegmentOutput:
        return self.fit(base_df, layer_df, spec).transform(base_df, layer_df)

    def _fit_layer(self, layer: str, layer_data: pd.DataFrame, mode: str) -> dict[str, Any]:
        n_customers = int(len(layer_data))
        if n_customers < self.cfg.min_customers_to_cluster:
            artifact = self._single_segment_artifact(layer, mode)
            artifact["skip_reason"] = "too_few_customers"
            return artifact

        raw_features = _build_raw_features(layer_data, mode)
        selected_cols = _non_constant_columns(raw_features, self.cfg.eps)
        if not selected_cols:
            artifact = self._single_segment_artifact(layer, mode)
            artifact["skip_reason"] = "constant_features"
            return artifact

        scaler = StandardScaler()
        x_scaled = scaler.fit_transform(raw_features.loc[:, selected_cols])
        choice = self._choose_k(x_scaled)
        if choice is None:
            artifact = self._single_segment_artifact(layer, mode)
            artifact["skip_reason"] = "no_valid_k"
            return artifact

        k, kmeans, labels, score = choice
        stable_label_map = _canonicalize_cluster_ids(kmeans.cluster_centers_)
        stable_labels = np.array([stable_label_map[int(label)] for label in labels], dtype=int)
        min_cluster_size = int(pd.Series(stable_labels).value_counts().min())

        return {
            "layer": layer,
            "mode": mode,
            "feature_cols": selected_cols,
            "scaler": scaler,
            "kmeans": kmeans,
            "k": int(k),
            "cluster_map": stable_label_map,
            "is_clustered": True,
            "silhouette": float(score),
            "min_cluster_size": min_cluster_size,
            "skip_reason": None,
        }

    def _choose_k(self, x_scaled: np.ndarray) -> tuple[int, KMeans, np.ndarray, float] | None:
        n_customers = int(x_scaled.shape[0])
        valid_k = [
            int(k)
            for k in sorted(set(self.cfg.candidate_k))
            if 2 <= int(k) < n_customers and n_customers // int(k) >= self.cfg.min_cluster_size
        ]
        best: tuple[int, KMeans, np.ndarray, float] | None = None

        for k in valid_k:
            model = KMeans(
                n_clusters=k,
                random_state=self.cfg.random_state,
                n_init=self.cfg.n_init,
                max_iter=self.cfg.max_iter,
            )
            labels = model.fit_predict(x_scaled)
            counts = np.bincount(labels, minlength=k)
            if counts.min() < self.cfg.min_cluster_size:
                continue
            if len(np.unique(labels)) < 2:
                continue
            score = float(silhouette_score(x_scaled, labels))
            if best is None or score > best[3] + self.cfg.eps or (abs(score - best[3]) <= self.cfg.eps and k < best[0]):
                best = (k, model, labels, score)

        return best

    def _predict_layer(self, layer_data: pd.DataFrame, artifact: dict[str, Any]) -> np.ndarray:
        if not artifact["is_clustered"]:
            return np.ones(len(layer_data), dtype=int)

        raw_features = _build_raw_features(layer_data, artifact["mode"])
        selected_cols = artifact["feature_cols"]
        scaler: StandardScaler = artifact["scaler"]
        kmeans: KMeans = artifact["kmeans"]
        x_scaled = scaler.transform(raw_features.loc[:, selected_cols])
        raw_labels = kmeans.predict(x_scaled)
        return np.array([artifact["cluster_map"][int(label)] for label in raw_labels], dtype=int)

    def _mode_for_layer(self, layer: str, spec: RunSpec) -> str:
        if spec.segmentation_strategy == "rfm_baseline":
            return "RFM"
        if spec.segmentation_strategy == "hybrid_rfmc":
            return "RFM" if layer == "new" else "RFMC"
        raise ValueError(f"Unsupported segmentation_strategy: {spec.segmentation_strategy}")

    def _single_segment_artifact(self, layer: str, mode: str) -> dict[str, Any]:
        return {
            "layer": layer,
            "mode": mode,
            "feature_cols": [],
            "scaler": None,
            "kmeans": None,
            "k": 1,
            "cluster_map": {0: 1},
            "is_clustered": False,
            "silhouette": np.nan,
            "min_cluster_size": 0,
            "skip_reason": "single_segment",
        }


def _assert_inputs(base_df: pd.DataFrame, layer_df: pd.DataFrame) -> None:
    assert_schema(base_df, BASE_COLS, "base_df", unique_customer=True)
    assert_schema(layer_df, LAYER_COLS, "layer_df", unique_customer=True)
    assert_has_columns(base_df, ["customer_id", "R", "F", "M", "C"], "base_df")


def _assert_strategy(strategy: str) -> None:
    if strategy not in SEGMENTATION_STRATEGIES:
        raise ValueError(f"segmentation_strategy must be one of {SEGMENTATION_STRATEGIES}; got {strategy!r}")


def _merge_base_layer(base_df: pd.DataFrame, layer_df: pd.DataFrame) -> pd.DataFrame:
    return base_df.merge(layer_df[["customer_id", "layer"]], on="customer_id", how="inner", validate="one_to_one")


def _build_raw_features(df: pd.DataFrame, mode: str) -> pd.DataFrame:
    features = pd.DataFrame(index=df.index)
    features["neg_log_R"] = -np.log1p(df["R"].astype(float).clip(lower=0.0))
    features["log_F"] = np.log1p(df["F"].astype(float).clip(lower=0.0))
    features["log_M"] = np.log1p(df["M"].astype(float).clip(lower=0.0))
    if mode == "RFMC":
        features["C"] = df["C"].astype(float).clip(lower=0.0, upper=1.0)
    elif mode != "RFM":
        raise ValueError(f"Unsupported segment mode: {mode}")
    return features


def _non_constant_columns(features: pd.DataFrame, eps: float) -> list[str]:
    std = features.std(axis=0, ddof=0)
    return [col for col in features.columns if float(std[col]) > eps]


def _canonicalize_cluster_ids(centers: np.ndarray) -> dict[int, int]:
    strengths = centers.mean(axis=1)
    order = np.argsort(-strengths, kind="mergesort")
    return {int(raw_label): int(position + 1) for position, raw_label in enumerate(order)}
