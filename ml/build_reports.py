"""Aggregate verified CV metrics into artifacts/metrics_summary.json and build publication plots."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ART_DIR = ROOT / "artifacts"
PLOTS_DIR = ART_DIR / "plots"

# Consistent brand palette
PRIMARY = "#0f766e"   # deep teal
ACCENT = "#ea580c"    # warm coral/orange
SLATE = "#334155"
MUTED = "#94a3b8"
BG = "#ffffff"


def style_ax(ax: plt.Axes) -> None:
    ax.set_facecolor(BG)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#cbd5e1")
    ax.spines["bottom"].set_color("#cbd5e1")
    ax.grid(axis="y", linestyle="--", alpha=0.4, color="#cbd5e1")


def compute_unit_economics() -> dict:
    # Zero-server static hosting + browser inference architecture
    # Conservative assumptions for 1,000 Monthly Active Users (MAU)
    hosting_cdn_usd = 0.00      # Cloudflare Pages / GitHub Pages free tier (bandwidth <= 100GB)
    paid_domain_amort_usd = 0.20  # $12/yr domain amortized across 5k MAU
    llm_api_usd = 0.00          # Zero LLM/GPU inference calls
    payment_fee_pct = 0.025     # ~2.5% blended FPX/DuitNow/Card fee (FPX is typically RM 1.00 flat)
    avg_donation_usd = 5.00     # ~$5 / RM 22 typical micro-donation / supporter card unlock
    studio_conv_rate = 0.045    # 4.5% of MAU unlock HD card & donate
    radar_conv_rate = 0.025     # 2.5% of MAU micro-sponsor an urgent rescue pet
    sponsor_match_per_verified_action_usd = 0.10
    verified_actions_per_mau = 1.5

    direct_donations_usd = 1000 * (studio_conv_rate + radar_conv_rate) * avg_donation_usd
    sponsor_match_usd = 1000 * verified_actions_per_mau * sponsor_match_per_verified_action_usd
    gross_raised_usd = direct_donations_usd + sponsor_match_usd
    payment_fees_usd = direct_donations_usd * payment_fee_pct
    infra_cost_usd = hosting_cdn_usd + paid_domain_amort_usd + llm_api_usd
    total_cost_usd = infra_cost_usd + payment_fees_usd
    net_to_animals_usd = gross_raised_usd - total_cost_usd
    return {
        "mau_basis": 1000,
        "hosting_cdn_usd": round(hosting_cdn_usd, 2),
        "domain_amortized_usd": round(paid_domain_amort_usd, 2),
        "ml_inference_usd": round(llm_api_usd, 2),
        "infra_cost_per_1k_mau_usd": round(infra_cost_usd, 2),
        "payment_processing_fees_usd": round(payment_fees_usd, 2),
        "total_cost_per_1k_mau_usd": round(total_cost_usd, 2),
        "direct_donations_usd": round(direct_donations_usd, 2),
        "sponsor_match_usd": round(sponsor_match_usd, 2),
        "gross_raised_per_1k_mau_usd": round(gross_raised_usd, 2),
        "net_to_animals_usd": round(net_to_animals_usd, 2),
        "roi_multiple_vs_infra": round(gross_raised_usd / max(infra_cost_usd, 0.01), 0),
        "net_margin_pct": round(100.0 * net_to_animals_usd / max(gross_raised_usd, 1e-6), 1),
        "assumptions": {
            "studio_conversion_pct": studio_conv_rate * 100,
            "radar_conversion_pct": radar_conv_rate * 100,
            "avg_donation_usd": avg_donation_usd,
            "payment_fee_pct": payment_fee_pct * 100,
            "sponsor_match_per_verified_action_usd": sponsor_match_per_verified_action_usd,
            "verified_actions_per_mau": verified_actions_per_mau,
        },
        "cost_comparison_vs_cloud_llm": [
            {"architecture": "FurFund AI (Static + Browser ONNX/TS)", "cost_per_1k_mau_usd": 0.20},
            {"architecture": "Serverless CPU Vision API", "cost_per_1k_mau_usd": 14.50},
            {"architecture": "GPU Container (Always-on T4)", "cost_per_1k_mau_usd": 65.00},
            {"architecture": "Commercial VLM API Chain", "cost_per_1k_mau_usd": 120.00},
        ],
    }


def make_plots(paw: dict, ado: dict, ab: dict, ue: dict) -> None:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11.5, "axes.titleweight": "bold"})

    # 1. Pawpularity comparison + crop lift
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=160)
    names = [m["name"].replace("Frozen EfficientNet-B0 + Multi-Task Ridge/LogReg (5-fold OOF)", "EfficientNet-B0\nRidge/LogReg (5-fold)").replace("Multi-Task mobilenetv3_large_100 (5-fold OOF)", "Multi-Task MobileNetV3\n(5-fold OOF)").replace("Handcrafted CV + Meta (LightGBM)", "Handcrafted CV+Meta\n(LightGBM)").replace("12-Flag Metadata (LightGBM)", "12-Flag Meta\n(LightGBM)").replace("12-Flag Metadata (Ridge)", "12-Flag Meta\n(Ridge)").replace("Constant Mean Baseline", "Constant Mean\nBaseline") for m in paw["models"]]
    vals = [m["oof_rmse"] for m in paw["models"]]
    colors = [MUTED, MUTED, "#64748b", "#0d9488", ACCENT]
    y_pos = np.arange(len(names))
    axes[0].barh(y_pos, vals, color=colors[: len(vals)], height=0.6)
    axes[0].set_yticks(y_pos, names, fontsize=8.8)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("5-Fold OOF RMSE (lower is better)")
    axes[0].set_title("Model 1: Pawpularity Prediction Benchmarks")
    lo = min(vals) - 1.5
    hi = max(vals) + 1.2
    axes[0].set_xlim(lo, hi)
    for yp, v in zip(y_pos, vals):
        axes[0].text(v + 0.08, yp, f"{v:.2f}", va="center", fontsize=8.8, fontweight="bold", color=SLATE)
    style_ax(axes[0])
    axes[0].grid(axis="x", linestyle="--", alpha=0.4, color="#cbd5e1")
    axes[0].grid(axis="y", visible=False)

    crop = paw["crop_lift_validation"]
    deltas = crop.get("delta_histogram_sample", [])
    axes[1].hist(deltas, bins=24, color=PRIMARY, alpha=0.82, edgecolor="white")
    axes[1].axvline(crop["mean_delta"], color=ACCENT, linestyle="--", linewidth=2, label=f"Mean lift: +{crop['mean_delta']:.2f}")
    axes[1].set_xlabel("Predicted Pawpularity Score Gain (Auto-Crop − Original)")
    axes[1].set_ylabel("Held-Out Images (count)")
    axes[1].set_title(f"Counterfactual 6-Candidate Crop Lift (n={crop['n_heldout_images']})")
    axes[1].legend(frameon=False)
    style_ax(axes[1])
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "pawpularity_model_comparison.png", dpi=160)
    plt.close()

    # 2. Adoption urgency calibration & subgroup comparison
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=160)
    bins = ado["calibration"]["bins_c4"]
    px = [b["mean_pred"] for b in bins]
    py = [b["empirical_rate"] for b in bins]
    axes[0].plot([0, 1], [0, 1], linestyle="--", color=MUTED, label="Perfect calibration")
    axes[0].plot(px, py, marker="o", linewidth=2.2, color=PRIMARY, label=f"Temp-calibrated (T={ado['calibration']['temperature']:.2f})")
    axes[0].set_xlim(0, 0.85)
    axes[0].set_ylim(0, 0.85)
    axes[0].set_xlabel("Predicted P(Unadopted > 100 days)")
    axes[0].set_ylabel("Observed Empirical Rate")
    axes[0].set_title("Model 2: Calibration Diagram (RescuerID GroupKFold)")
    axes[0].legend(frameon=False, fontsize=8.8)
    style_ax(axes[0])

    sgs = ado["subgroups"]
    sg_names = [s["subgroup"] for s in sgs]
    sg_actual = [s["actual_unadopted_rate"] * 100 for s in sgs]
    sg_pred = [s["pred_unadopted_rate"] * 100 for s in sgs]
    idx = np.arange(len(sg_names))
    w = 0.36
    axes[1].barh(idx - w / 2, sg_actual, height=w, color=SLATE, label="Actual %")
    axes[1].barh(idx + w / 2, sg_pred, height=w, color=ACCENT, label="Predicted %")
    axes[1].set_yticks(idx, sg_names, fontsize=8.5)
    axes[1].invert_yaxis()
    axes[1].set_xlabel("Unadopted (>100 days) Rate (%)")
    axes[1].set_title("Subgroup Risk & Fairness Audit")
    axes[1].legend(frameon=False, fontsize=8.8)
    style_ax(axes[1])
    axes[1].grid(axis="x", linestyle="--", alpha=0.4, color="#cbd5e1")
    axes[1].grid(axis="y", visible=False)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "adoption_urgency_cv_and_calibration.png", dpi=160)
    plt.close()

    # 3. Anti-abuse PR curve + budget saved
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=160)
    prc = ab["pr_curves"]
    axes[0].plot(prc["lgb_recall"], prc["lgb_precision"], color=PRIMARY, linewidth=2.3, label=f"LightGBM (PR-AUC={ab['models'][2]['pr_auc']:.3f})")
    axes[0].plot(prc["lr_recall"], prc["lr_precision"], color=ACCENT, linestyle="--", linewidth=1.8, label=f"Logistic Reg (PR-AUC={ab['models'][1]['pr_auc']:.3f})")
    axes[0].set_xlabel("Recall")
    axes[0].set_ylabel("Precision")
    axes[0].set_title("Model 3: Bot/Abuse Precision-Recall (Cluster GroupKFold)")
    axes[0].set_xlim(0, 1.02)
    axes[0].set_ylim(0, 1.04)
    axes[0].legend(frameon=False)
    style_ax(axes[0])

    bs = ab["budget_simulation_per_10k_actions"]
    b_labels = ["No Filter\n(Exposure)", "Static\nRate-Limit", "LightGBM\n(Block ≥0.70)", "LightGBM\n(+Challenge)"]
    b_vals = [
        bs["total_fraud_exposure_usd"],
        bs["leaked_static_rule_usd"],
        bs["leaked_lgb_block_only_usd"],
        bs["leaked_lgb_block_plus_challenge_usd"],
    ]
    b_colors = ["#dc2626", "#f59e0b", "#0d9488", PRIMARY]
    axes[1].bar(b_labels, b_vals, color=b_colors, width=0.58)
    for i, v in enumerate(b_vals):
        axes[1].text(i, v + max(b_vals) * 0.025, f"${v:,.0f}", ha="center", fontweight="bold", fontsize=9, color=SLATE)
    axes[1].set_ylabel("Leaked Sponsor Match Budget ($ / 10k actions)")
    axes[1].set_title("Sponsor Pool Leakage Prevented (Simulated)")
    axes[1].set_ylim(0, max(b_vals) * 1.18)
    style_ax(axes[1])
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "anti_abuse_pr_curve.png", dpi=160)
    plt.close()

    # 4. Unit economics comparison
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2), dpi=160)
    comp = ue["cost_comparison_vs_cloud_llm"]
    c_names = [c["architecture"] for c in comp]
    c_vals = [c["cost_per_1k_mau_usd"] for c in comp]
    c_cols = [PRIMARY, "#64748b", "#94a3b8", "#dc2626"]
    yp = np.arange(len(c_names))
    axes[0].barh(yp, c_vals, color=c_cols, height=0.55)
    axes[0].set_yticks(yp, c_names, fontsize=8.8)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Monthly Hosting + Inference Cost ($ per 1,000 MAU)")
    axes[0].set_title("Zero-Server Cost Advantage vs Cloud Stacks")
    axes[0].set_xlim(0, max(c_vals) * 1.22)
    for y_i, v in zip(yp, c_vals):
        axes[0].text(v + 1.5, y_i, f"${v:.2f}", va="center", fontweight="bold", fontsize=9, color=SLATE)
    style_ax(axes[0])
    axes[0].grid(axis="x", linestyle="--", alpha=0.4, color="#cbd5e1")
    axes[0].grid(axis="y", visible=False)

    e_labels = ["Infra + Domain\nCost", "Payment Fees\n(~2.5%)", "Direct\nDonations", "Sponsor\nMatch", "Net to\nAnimals"]
    e_vals = [ue["infra_cost_per_1k_mau_usd"], ue["payment_processing_fees_usd"], ue["direct_donations_usd"], ue["sponsor_match_usd"], ue["net_to_animals_usd"]]
    e_cols = ["#dc2626", "#f59e0b", "#0ea5e9", "#8b5cf6", PRIMARY]
    axes[1].bar(e_labels, e_vals, color=e_cols, width=0.58)
    for i, v in enumerate(e_vals):
        axes[1].text(i, v + max(e_vals) * 0.025, f"${v:,.0f}" if v >= 10 else f"${v:.2f}", ha="center", fontweight="bold", fontsize=8.8, color=SLATE)
    axes[1].set_ylabel("USD / month per 1,000 MAU")
    axes[1].set_title(f"Monthly Unit Economics ({ue['net_margin_pct']}% Net Margin)")
    axes[1].set_ylim(0, max(e_vals) * 1.18)
    style_ax(axes[1])
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "unit_economics_margin.png", dpi=160)
    plt.close()


def main() -> None:
    paw = json.loads((ART_DIR / "pawpularity_metrics.json").read_text(encoding="utf-8"))
    ado = json.loads((ART_DIR / "adoption_metrics.json").read_text(encoding="utf-8"))
    ab = json.loads((ART_DIR / "anti_abuse_metrics.json").read_text(encoding="utf-8"))
    ue = compute_unit_economics()

    summary = {
        "project": "FurFund AI",
        "competition": "petfinder-ai-fur-good",
        "pawpularity": {k: v for k, v in paw.items() if k != "crop_lift_validation"}
        | {"crop_lift_validation": {k: v for k, v in paw["crop_lift_validation"].items() if k != "delta_histogram_sample"}},
        "adoption_urgency": ado,
        "anti_abuse": {k: v for k, v in ab.items() if k != "pr_curves"},
        "unit_economics": ue,
        "bundle_sizes": {
            "pawpularity_onnx_mb": paw["artifact"]["size_mb"],
            "adoption_json_kb": ado["artifact"]["size_kb"],
            "anti_abuse_json_kb": ab["artifact"]["size_kb"],
        },
    }
    out_path = ART_DIR / "metrics_summary.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    make_plots(paw, ado, ab, ue)
    print(f"[ok] Wrote {out_path} and 4 diagnostic charts in {PLOTS_DIR}")


if __name__ == "__main__":
    main()
