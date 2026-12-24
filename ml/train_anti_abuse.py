"""Train, validate, analyze, and export Model 3: Sponsor-Pool Anti-Abuse & Bot Filter.

Uses a clearly documented synthetic behavioral benchmark (25,000 sessions, 5-fold
StratifiedGroupKFold by behavioral cluster_id) including hard-negative viral legitimate spikes.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lgbm_export import export_lgbm_compact

ROOT = Path(__file__).resolve().parents[1]
ART_DIR = ROOT / "artifacts"
MODELS_DIR = ART_DIR / "models"

FEATURE_NAMES = [
    "events_per_min_ip",
    "events_per_hour_device",
    "median_dwell_sec",
    "interaction_entropy",
    "photo_phash_dup_count",
    "referral_reciprocity_ratio",
    "account_age_days",
    "subnet_fanout_1h",
    "checkout_abandon_ratio",
    "viewport_anomaly",
    "hour_burst_zscore",
    "campaign_concentration",
    "scroll_depth_pct",
    "pointer_jitter_score",
]


def _clip(a: np.ndarray, lo: float, hi: float) -> np.ndarray:
    return np.clip(a, lo, hi)


def generate_synthetic_benchmark(n_samples: int = 25000, seed: int = 42) -> pd.DataFrame:
    """Generate realistic multi-archetype fundraising session telemetry with cluster IDs."""
    rng = np.random.default_rng(seed)

    # Archetypes: legitimate (82%), viral legitimate spike (5%, hard negative),
    # headless click farm (5%), subnet/device fanout (3%), dup photo farmer (2.5%), referral ring (2.5%)
    archetypes = [
        ("legitimate", 0, int(n_samples * 0.82)),
        ("viral_legit", 0, int(n_samples * 0.05)),
        ("click_farm", 1, int(n_samples * 0.05)),
        ("subnet_bot", 1, int(n_samples * 0.03)),
        ("photo_farmer", 1, int(n_samples * 0.025)),
        ("referral_ring", 1, n_samples - int(n_samples * 0.82) - int(n_samples * 0.05) * 2 - int(n_samples * 0.03) - int(n_samples * 0.025)),
    ]

    dfs = []
    cluster_offset = 0
    for name, label, k in archetypes:
        if name == "legitimate":
            n_clusters = max(400, k // 25)
            cid = rng.integers(0, n_clusters, size=k) + cluster_offset
            events_per_min_ip = _clip(rng.gamma(1.6, 1.3, k), 0.1, 35.0)
            events_per_hour_device = _clip(rng.gamma(2.0, 2.6, k), 0.2, 55.0)
            median_dwell_sec = _clip(rng.lognormal(3.3, 0.78, k), 2.0, 600.0)
            interaction_entropy = _clip(rng.normal(2.25, 0.62, k), 0.3, 4.0)
            photo_phash_dup_count = rng.choice([0, 1, 2, 3, 4], size=k, p=[0.78, 0.12, 0.06, 0.025, 0.015]).astype(float)
            referral_reciprocity_ratio = _clip(rng.beta(1.5, 6.0, k), 0.0, 0.95)
            account_age_days = _clip(rng.exponential(120.0, k), 0.2, 1800.0)
            subnet_fanout_1h = _clip(rng.poisson(3.2, k).astype(float), 0.0, 30.0)
            checkout_abandon_ratio = _clip(rng.beta(2.2, 3.2, k), 0.0, 1.0)
            viewport_anomaly = rng.binomial(1, 0.09, size=k).astype(float)
            hour_burst_zscore = _clip(rng.normal(0.35, 1.15, k), -2.0, 7.0)
            campaign_concentration = _clip(rng.beta(2.5, 3.5, k), 0.05, 1.0)
            scroll_depth_pct = _clip(rng.normal(58.0, 22.0, k), 5.0, 100.0)
            pointer_jitter_score = _clip(rng.normal(0.62, 0.18, k), 0.05, 1.0)
        elif name == "viral_legit":
            # Hard negatives: popular TikTok/Instagram post creates bursts, high concentration,
            # younger accounts, AND occasional shared campus/office WiFi subnet fanout!
            n_clusters = max(40, k // 20)
            cid = rng.integers(0, n_clusters, size=k) + cluster_offset
            events_per_min_ip = _clip(rng.gamma(3.0, 2.2, k), 0.3, 40.0)
            events_per_hour_device = _clip(rng.gamma(2.8, 2.8, k), 0.5, 50.0)
            median_dwell_sec = _clip(rng.lognormal(3.05, 0.72, k), 2.5, 420.0)
            interaction_entropy = _clip(rng.normal(2.1, 0.58, k), 0.4, 3.8)
            photo_phash_dup_count = rng.choice([0, 1, 2, 3], size=k, p=[0.70, 0.16, 0.09, 0.05]).astype(float)
            referral_reciprocity_ratio = _clip(rng.beta(2.2, 4.5, k), 0.0, 0.92)
            account_age_days = _clip(rng.exponential(28.0, k), 0.1, 900.0)
            subnet_fanout_1h = _clip(rng.poisson(8.5, k).astype(float), 1.0, 38.0)
            checkout_abandon_ratio = _clip(rng.beta(2.8, 2.8, k), 0.0, 1.0)
            viewport_anomaly = rng.binomial(1, 0.14, size=k).astype(float)
            hour_burst_zscore = _clip(rng.normal(3.2, 1.25, k), 0.2, 9.0)
            campaign_concentration = _clip(rng.beta(5.0, 2.0, k), 0.15, 1.0)
            scroll_depth_pct = _clip(rng.normal(52.0, 22.0, k), 6.0, 100.0)
            pointer_jitter_score = _clip(rng.normal(0.58, 0.19, k), 0.05, 1.0)
        elif name == "click_farm":
            # Mix of blatant and throttled residential-proxy click bots
            n_clusters = max(35, k // 25)
            cid = rng.integers(0, n_clusters, size=k) + cluster_offset
            stealth = rng.binomial(1, 0.35, size=k)
            events_per_min_ip = _clip(rng.gamma(3.4, 2.1, k) * (1 - 0.45 * stealth), 0.5, 60.0)
            events_per_hour_device = _clip(rng.gamma(3.8, 3.6, k) * (1 - 0.4 * stealth), 0.8, 110.0)
            median_dwell_sec = _clip(rng.lognormal(1.8 + 0.9 * stealth, 0.75, k), 0.6, 180.0)
            interaction_entropy = _clip(rng.normal(1.4 + 0.5 * stealth, 0.55, k), 0.2, 3.4)
            photo_phash_dup_count = rng.choice([0, 1, 2, 3, 5], size=k, p=[0.62, 0.17, 0.10, 0.06, 0.05]).astype(float)
            referral_reciprocity_ratio = _clip(rng.beta(2.0, 4.5, k), 0.0, 0.95)
            account_age_days = _clip(rng.exponential(18.0 + 30.0 * stealth, k), 0.05, 400.0)
            subnet_fanout_1h = _clip(rng.poisson(9.5, k).astype(float), 1.0, 50.0)
            checkout_abandon_ratio = _clip(rng.beta(3.6, 2.2, k), 0.05, 1.0)
            viewport_anomaly = rng.binomial(1, 0.42, size=k).astype(float)
            hour_burst_zscore = _clip(rng.normal(2.6 - 1.1 * stealth, 1.5, k), -1.0, 9.0)
            campaign_concentration = _clip(rng.beta(4.6, 2.2, k), 0.15, 1.0)
            scroll_depth_pct = _clip(rng.normal(28.0 + 18.0 * stealth, 19.0, k), 0.0, 95.0)
            pointer_jitter_score = _clip(rng.normal(0.32 + 0.18 * stealth, 0.18, k), 0.02, 0.92)
        elif name == "subnet_bot":
            n_clusters = max(25, k // 20)
            cid = rng.integers(0, n_clusters, size=k) + cluster_offset
            events_per_min_ip = _clip(rng.gamma(2.5, 1.5, k), 0.4, 35.0)
            events_per_hour_device = _clip(rng.gamma(2.8, 2.5, k), 0.6, 60.0)
            median_dwell_sec = _clip(rng.lognormal(2.5, 0.78, k), 1.0, 200.0)
            interaction_entropy = _clip(rng.normal(1.85, 0.56, k), 0.3, 3.6)
            photo_phash_dup_count = rng.choice([0, 1, 2, 3], size=k, p=[0.68, 0.17, 0.10, 0.05]).astype(float)
            referral_reciprocity_ratio = _clip(rng.beta(2.4, 4.0, k), 0.0, 0.92)
            account_age_days = _clip(rng.exponential(28.0, k), 0.1, 450.0)
            subnet_fanout_1h = _clip(rng.poisson(14.5, k).astype(float), 2.0, 60.0)
            checkout_abandon_ratio = _clip(rng.beta(3.2, 2.4, k), 0.05, 1.0)
            viewport_anomaly = rng.binomial(1, 0.25, size=k).astype(float)
            hour_burst_zscore = _clip(rng.normal(2.2, 1.35, k), -1.0, 8.5)
            campaign_concentration = _clip(rng.beta(4.2, 2.5, k), 0.15, 1.0)
            scroll_depth_pct = _clip(rng.normal(40.0, 20.0, k), 2.0, 98.0)
            pointer_jitter_score = _clip(rng.normal(0.45, 0.19, k), 0.03, 0.95)
        elif name == "photo_farmer":
            # Sneaky: human-like browsing, sometimes only 2-3 dup photos
            n_clusters = max(25, k // 18)
            cid = rng.integers(0, n_clusters, size=k) + cluster_offset
            events_per_min_ip = _clip(rng.gamma(1.9, 1.1, k), 0.2, 22.0)
            events_per_hour_device = _clip(rng.gamma(2.4, 2.2, k), 0.4, 40.0)
            median_dwell_sec = _clip(rng.lognormal(3.15, 0.68, k), 3.0, 320.0)
            interaction_entropy = _clip(rng.normal(2.12, 0.55, k), 0.5, 3.8)
            photo_phash_dup_count = _clip(rng.poisson(2.7, k).astype(float) + rng.binomial(1, 0.65, k), 0.0, 14.0)
            referral_reciprocity_ratio = _clip(rng.beta(2.2, 4.8, k), 0.0, 0.92)
            account_age_days = _clip(rng.exponential(38.0, k), 0.2, 500.0)
            subnet_fanout_1h = _clip(rng.poisson(4.2, k).astype(float), 0.0, 28.0)
            checkout_abandon_ratio = _clip(rng.beta(2.8, 3.0, k), 0.0, 1.0)
            viewport_anomaly = rng.binomial(1, 0.13, size=k).astype(float)
            hour_burst_zscore = _clip(rng.normal(1.1, 1.1, k), -1.5, 6.0)
            campaign_concentration = _clip(rng.beta(3.8, 2.6, k), 0.1, 1.0)
            scroll_depth_pct = _clip(rng.normal(52.0, 20.0, k), 5.0, 100.0)
            pointer_jitter_score = _clip(rng.normal(0.56, 0.18, k), 0.08, 0.98)
        else:  # referral_ring
            n_clusters = max(25, k // 18)
            cid = rng.integers(0, n_clusters, size=k) + cluster_offset
            events_per_min_ip = _clip(rng.gamma(2.0, 1.3, k), 0.2, 24.0)
            events_per_hour_device = _clip(rng.gamma(2.6, 2.5, k), 0.4, 44.0)
            median_dwell_sec = _clip(rng.lognormal(2.9, 0.72, k), 2.0, 280.0)
            interaction_entropy = _clip(rng.normal(2.0, 0.54, k), 0.4, 3.6)
            photo_phash_dup_count = rng.choice([0, 1, 2, 3], size=k, p=[0.62, 0.20, 0.12, 0.06]).astype(float)
            referral_reciprocity_ratio = _clip(rng.beta(4.6, 2.4, k), 0.10, 1.0)
            account_age_days = _clip(rng.exponential(32.0, k), 0.1, 450.0)
            subnet_fanout_1h = _clip(rng.poisson(5.5, k).astype(float), 0.0, 32.0)
            checkout_abandon_ratio = _clip(rng.beta(3.0, 2.8, k), 0.05, 1.0)
            viewport_anomaly = rng.binomial(1, 0.16, size=k).astype(float)
            hour_burst_zscore = _clip(rng.normal(1.5, 1.2, k), -1.2, 7.0)
            campaign_concentration = _clip(rng.beta(4.4, 2.2, k), 0.15, 1.0)
            scroll_depth_pct = _clip(rng.normal(46.0, 20.0, k), 5.0, 100.0)
            pointer_jitter_score = _clip(rng.normal(0.53, 0.18, k), 0.08, 0.96)

        cluster_offset += n_clusters
        part = pd.DataFrame(
            {
                "events_per_min_ip": events_per_min_ip,
                "events_per_hour_device": events_per_hour_device,
                "median_dwell_sec": median_dwell_sec,
                "interaction_entropy": interaction_entropy,
                "photo_phash_dup_count": photo_phash_dup_count,
                "referral_reciprocity_ratio": referral_reciprocity_ratio,
                "account_age_days": account_age_days,
                "subnet_fanout_1h": subnet_fanout_1h,
                "checkout_abandon_ratio": checkout_abandon_ratio,
                "viewport_anomaly": viewport_anomaly,
                "hour_burst_zscore": hour_burst_zscore,
                "campaign_concentration": campaign_concentration,
                "scroll_depth_pct": scroll_depth_pct,
                "pointer_jitter_score": pointer_jitter_score,
                "archetype": name,
                "is_fraud": label,
                "cluster_id": cid,
            }
        )
        dfs.append(part)

    df = pd.concat(dfs, ignore_index=True).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return df


def recall_at_fpr(y_true: np.ndarray, y_score: np.ndarray, max_fpr: float = 0.01) -> float:
    fpr, tpr, _ = roc_curve(y_true, y_score)
    idx = np.where(fpr <= max_fpr)[0]
    return float(tpr[idx[-1]]) if len(idx) else 0.0


def static_rule_score(df: pd.DataFrame) -> np.ndarray:
    """Baseline static threshold rule (typical naive rate limiter)."""
    flags = (
        (df["events_per_min_ip"] > 8.0).astype(float) * 0.4
        + (df["events_per_hour_device"] > 18.0).astype(float) * 0.3
        + (df["hour_burst_zscore"] > 3.0).astype(float) * 0.3
    )
    return np.clip(flags.to_numpy(), 0.0, 1.0)


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    df = generate_synthetic_benchmark(n_samples=25000, seed=42)
    X = df[FEATURE_NAMES].to_numpy(dtype=np.float64)
    y = df["is_fraud"].to_numpy(dtype=np.int32)
    groups = df["cluster_id"].to_numpy()

    sgkf = StratifiedGroupKFold(n_splits=5)
    oof_rule = static_rule_score(df)
    oof_lr = np.zeros(len(df), dtype=np.float64)
    oof_lgb = np.zeros(len(df), dtype=np.float64)

    lgb_params = {
        "objective": "binary",
        "metric": "average_precision",
        "learning_rate": 0.06,
        "num_leaves": 15,
        "max_depth": 4,
        "min_child_samples": 40,
        "subsample": 0.85,
        "colsample_bytree": 0.85,
        "reg_alpha": 0.5,
        "reg_lambda": 1.0,
        "seed": 42,
        "verbose": -1,
        "n_jobs": -1,
    }

    for fold, (tr_idx, va_idx) in enumerate(sgkf.split(X, y, groups)):
        lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500, C=1.0))
        lr.fit(X[tr_idx], y[tr_idx])
        oof_lr[va_idx] = lr.predict_proba(X[va_idx])[:, 1]

        dtr = lgb.Dataset(X[tr_idx], label=y[tr_idx], feature_name=FEATURE_NAMES)
        dva = lgb.Dataset(X[va_idx], label=y[va_idx], feature_name=FEATURE_NAMES, reference=dtr)
        booster = lgb.train(
            lgb_params,
            dtr,
            num_boost_round=80,
            valid_sets=[dva],
            callbacks=[],
        )
        oof_lgb[va_idx] = booster.predict(X[va_idx])

    def summarize(name: str, scores: np.ndarray) -> dict:
        pred_50 = (scores >= 0.5).astype(int)
        return {
            "name": name,
            "pr_auc": round(float(average_precision_score(y, scores)), 4),
            "roc_auc": round(float(roc_auc_score(y, scores)), 4),
            "recall_at_1pct_fpr": round(recall_at_fpr(y, scores, 0.01), 4),
            "f1_at_0_5": round(float(f1_score(y, pred_50)), 4),
        }

    m_rule = summarize("Static Rate-Limit Rule", oof_rule)
    m_lr = summarize("Logistic Regression", oof_lr)
    m_lgb = summarize("Compact LightGBM (80 trees)", oof_lgb)

    # Triage band breakdown on OOF LightGBM: ALLOW (<0.35), CHALLENGE (0.35..0.70), BLOCK (>=0.70)
    allow_mask = oof_lgb < 0.35
    challenge_mask = (oof_lgb >= 0.35) & (oof_lgb < 0.70)
    block_mask = oof_lgb >= 0.70
    viral_mask = (df["archetype"] == "viral_legit").to_numpy()
    viral_fp_rate_rule = float((oof_rule[viral_mask] >= 0.5).mean())
    viral_block_rate_lgb = float((oof_lgb[viral_mask] >= 0.70).mean())

    # Sponsor budget simulation per 10,000 matched actions ($0.50 match per verified action)
    match_per_action_usd = 0.50
    scale = 10000.0 / len(df)
    fraud_leaked_rule = float(((y == 1) & (oof_rule < 0.5)).sum()) * scale
    fraud_leaked_lgb_block = float(((y == 1) & (oof_lgb < 0.70)).sum()) * scale
    fraud_leaked_lgb_strict = float(((y == 1) & (oof_lgb < 0.35)).sum()) * scale
    total_fraud_actions = float((y == 1).sum()) * scale

    cm_block = confusion_matrix(y, (oof_lgb >= 0.70).astype(int)).tolist()

    # Archetype detection rates
    by_archetype = {}
    for arch in df["archetype"].unique():
        mask = (df["archetype"] == arch).to_numpy()
        by_archetype[arch] = {
            "count": int(mask.sum()),
            "is_fraud": int(y[mask][0]),
            "mean_score": round(float(oof_lgb[mask].mean()), 4),
            "allow_pct": round(float((oof_lgb[mask] < 0.35).mean() * 100), 1),
            "challenge_pct": round(float(((oof_lgb[mask] >= 0.35) & (oof_lgb[mask] < 0.70)).mean() * 100), 1),
            "block_pct": round(float((oof_lgb[mask] >= 0.70).mean() * 100), 1),
        }

    # Train final full model for browser deployment
    dfull = lgb.Dataset(X, label=y, feature_name=FEATURE_NAMES)
    final_booster = lgb.train(lgb_params, dfull, num_boost_round=80)

    # Feature importance
    gain_imp = final_booster.feature_importance(importance_type="gain")
    gain_sum = max(float(gain_imp.sum()), 1e-9)
    feature_importance = sorted(
        [
            {"feature": f, "gain_pct": round(float(g / gain_sum * 100), 2)}
            for f, g in zip(FEATURE_NAMES, gain_imp)
        ],
        key=lambda d: d["gain_pct"],
        reverse=True,
    )

    # Verify & export compact JSON
    ref_indices = np.linspace(0, len(df) - 1, 20, dtype=int)
    X_ref = X[ref_indices]
    model_json = export_lgbm_compact(
        final_booster,
        FEATURE_NAMES,
        num_class=1,
        X_verify=X_ref,
        extra={
            "thresholds": {"allow_max": 0.35, "block_min": 0.70},
            "feature_importance": feature_importance,
        },
    )
    model_path = MODELS_DIR / "anti_abuse_model.json"
    model_path.write_text(json.dumps(model_json, separators=(",", ":")), encoding="utf-8")

    ref_probs = final_booster.predict(X_ref)
    ref_payload = {
        "feature_names": FEATURE_NAMES,
        "rows": [
            {
                "features": [round(float(v), 6) for v in X_ref[i]],
                "expected_prob": float(ref_probs[i]),
                "archetype": str(df.iloc[ref_indices[i]]["archetype"]),
            }
            for i in range(len(ref_indices))
        ],
    }
    (MODELS_DIR / "anti_abuse_parity_ref.json").write_text(json.dumps(ref_payload, indent=2), encoding="utf-8")

    # Compact PR curve points for plotting
    prec, rec, _ = precision_recall_curve(y, oof_lgb)
    step = max(1, len(prec) // 80)
    prec_lr, rec_lr, _ = precision_recall_curve(y, oof_lr)
    step_lr = max(1, len(prec_lr) // 80)

    metrics = {
        "dataset": {
            "name": "Synthetic Multi-Archetype Fundraising Session Benchmark",
            "total_sessions": int(len(df)),
            "fraud_rate": round(float(y.mean()), 4),
            "cv_scheme": "5-fold StratifiedGroupKFold by behavioral cluster_id",
            "clearly_disclosed_synthetic": True,
        },
        "models": [m_rule, m_lr, m_lgb],
        "triage": {
            "thresholds": {"allow_max": 0.35, "block_min": 0.70},
            "allow_count": int(allow_mask.sum()),
            "challenge_count": int(challenge_mask.sum()),
            "block_count": int(block_mask.sum()),
            "confusion_matrix_block_0_70": cm_block,
            "viral_legit_false_block_rule_pct": round(viral_fp_rate_rule * 100, 2),
            "viral_legit_false_block_lgb_pct": round(viral_block_rate_lgb * 100, 2),
        },
        "budget_simulation_per_10k_actions": {
            "match_per_action_usd": match_per_action_usd,
            "total_fraud_exposure_usd": round(total_fraud_actions * match_per_action_usd, 2),
            "leaked_static_rule_usd": round(fraud_leaked_rule * match_per_action_usd, 2),
            "leaked_lgb_block_only_usd": round(fraud_leaked_lgb_block * match_per_action_usd, 2),
            "leaked_lgb_block_plus_challenge_usd": round(fraud_leaked_lgb_strict * match_per_action_usd, 2),
            "saved_vs_no_filter_usd": round((total_fraud_actions - fraud_leaked_lgb_strict) * match_per_action_usd, 2),
            "saved_vs_static_rule_usd": round((fraud_leaked_rule - fraud_leaked_lgb_strict) * match_per_action_usd, 2),
        },
        "by_archetype": by_archetype,
        "feature_importance": feature_importance,
        "artifact": {
            "path": "artifacts/models/anti_abuse_model.json",
            "size_kb": round(model_path.stat().st_size / 1024, 1),
            "python_export_max_raw_diff": model_json["python_export_max_raw_diff"],
        },
        "pr_curves": {
            "lgb_precision": [round(float(v), 4) for v in prec[::step]],
            "lgb_recall": [round(float(v), 4) for v in rec[::step]],
            "lr_precision": [round(float(v), 4) for v in prec_lr[::step_lr]],
            "lr_recall": [round(float(v), 4) for v in rec_lr[::step_lr]],
        },
    }
    (ART_DIR / "anti_abuse_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print("=== Model 3: Anti-Abuse & Bot Filter (5-fold Cluster GroupKFold) ===")
    for m in metrics["models"]:
        print(f"  {m['name']:30s} | PR-AUC={m['pr_auc']:.4f} | ROC-AUC={m['roc_auc']:.4f} | Rec@1%FPR={m['recall_at_1pct_fpr']:.4f} | F1={m['f1_at_0_5']:.4f}")
    print(f"  Viral Legit False-Block: rule={viral_fp_rate_rule*100:.1f}% vs LGBM={viral_block_rate_lgb*100:.1f}%")
    print(f"  Exported {model_path.name}: {metrics['artifact']['size_kb']} KB (parity diff={metrics['artifact']['python_export_max_raw_diff']:.2e})")


if __name__ == "__main__":
    main()
