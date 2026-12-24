"""Shared helper to export LightGBM models into compact, exact-parity JSON for browser TypeScript evaluation."""

from __future__ import annotations

import math
from typing import Any

import numpy as np


def _convert_node(node: dict[str, Any]) -> Any:
    """Recursively convert a LightGBM tree_structure dict into a compact JSON node.

    Leaf node: float rounded to 7 decimals.
    Split node: [split_feature, threshold, left_node, right_node, default_left_int]
    """
    if "leaf_value" in node:
        return round(float(node["leaf_value"]), 7)
    dtype = node.get("decision_type", "<=")
    if dtype != "<=":
        raise ValueError(f"Unsupported LightGBM decision_type for browser export: {dtype}")
    feat = int(node["split_feature"])
    thr = float(node["threshold"])
    default_left = 1 if node.get("default_left", True) else 0
    return [
        feat,
        round(thr, 7),
        _convert_node(node["left_child"]),
        _convert_node(node["right_child"]),
        default_left,
    ]


def eval_compact_tree(node: Any, x: np.ndarray) -> float:
    while isinstance(node, list):
        feat, thr, left, right, default_left = node
        val = x[feat]
        if math.isnan(val):
            node = left if default_left else right
        elif val <= thr:
            node = left
        else:
            node = right
    return float(node)


def eval_compact_model(trees: list[Any], X: np.ndarray, num_class: int) -> np.ndarray:
    n = X.shape[0]
    if num_class == 1:
        out = np.zeros(n, dtype=np.float64)
        for i in range(n):
            row = X[i]
            s = 0.0
            for t in trees:
                s += eval_compact_tree(t, row)
            out[i] = s
        return out
    out = np.zeros((n, num_class), dtype=np.float64)
    for i in range(n):
        row = X[i]
        for ti, t in enumerate(trees):
            out[i, ti % num_class] += eval_compact_tree(t, row)
    return out


def export_lgbm_compact(
    booster: Any,
    feature_names: list[str],
    num_class: int,
    X_verify: np.ndarray,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    dump = booster.dump_model()
    trees = [_convert_node(ti["tree_structure"]) for ti in dump["tree_info"]]
    # Sanity check exact numerical parity against LightGBM C++ raw_score prediction
    lgb_raw = np.asarray(booster.predict(X_verify, raw_score=True), dtype=np.float64)
    compact_raw = eval_compact_model(trees, np.asarray(X_verify, dtype=np.float64), num_class)
    max_diff = float(np.max(np.abs(lgb_raw - compact_raw)))
    if max_diff > 1e-4:
        raise RuntimeError(f"Compact LightGBM export parity mismatch! max_diff={max_diff:.6f}")

    payload: dict[str, Any] = {
        "model_type": "lightgbm_compact",
        "num_class": num_class,
        "feature_names": feature_names,
        "num_trees": len(trees),
        "trees": trees,
        "python_export_max_raw_diff": max_diff,
    }
    if extra:
        payload.update(extra)
    return payload
