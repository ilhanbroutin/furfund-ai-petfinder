"""Zero-LLM-token submission readiness audit for FurFund AI (PetFinder.my - AI Fur Good)."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check_file(rel: str, min_bytes: int = 100) -> tuple[bool, str]:
    p = ROOT / rel
    if not p.exists():
        return False, f"MISSING {rel}"
    sz = p.stat().st_size
    if sz < min_bytes:
        return False, f"TOO_SMALL {rel} ({sz}B)"
    return True, f"OK {rel} ({sz / 1024:.1f}KB)"


def main() -> int:
    checks: list[tuple[bool, str]] = []

    required = [
        ("web/public/models/pawpularity_multitask.onnx", 1_000_000),
        ("web/public/models/adoption_urgency_model.json", 10_000),
        ("web/public/models/anti_abuse_model.json", 5_000),
        ("web/public/models/metrics_summary.json", 1_000),
        ("web/dist/index.html", 200),
        ("artifacts/plots/pawpularity_model_comparison.png", 10_000),
        ("artifacts/plots/adoption_urgency_cv_and_calibration.png", 10_000),
        ("artifacts/plots/anti_abuse_pr_curve.png", 10_000),
        ("artifacts/plots/unit_economics_margin.png", 10_000),
        ("submission/cover_image.png", 20_000),
        ("submission/demo_video_script.md", 500),
        ("notebook/furfund_ai_training_and_validation.ipynb", 5_000),
        ("LICENSE", 500),
        ("README.md", 500),
    ]
    for rel, mb in required:
        checks.append(check_file(rel, mb))

    # Screenshots (5 Playwright E2E captures)
    shots = sorted((ROOT / "submission" / "screenshots").glob("*.png"))
    checks.append((len(shots) >= 5, f"SCREENSHOTS count={len(shots)} (need>=5)"))

    # Writeup word count & key verified numbers
    wu_path = ROOT / "submission" / "writeup.md"
    ms_path = ROOT / "artifacts" / "metrics_summary.json"
    if wu_path.exists() and ms_path.exists():
        text = wu_path.read_text(encoding="utf-8", errors="replace")
        words = len(re.findall(r"\b\w+(?:[''-]\w+)*\b", text))
        checks.append((600 <= words <= 1500, f"WRITEUP_WORDS={words} (limit<=1500)"))

        ms = json.loads(ms_path.read_text(encoding="utf-8"))
        paw_rmse = f"{ms['pawpularity']['models'][-1]['oof_rmse']:.2f}"
        ado_auc = f"{ms['adoption_urgency']['models'][3]['unadopted_c4_roc_auc']:.3f}"
        ab_pr = f"{ms['anti_abuse']['models'][2]['pr_auc']:.3f}"
        found = {
            "paw_rmse": paw_rmse in text or paw_rmse[:-1] in text,
            "ado_auc": ado_auc in text or ado_auc[:-1] in text,
            "ab_pr": ab_pr in text or ab_pr[:-1] in text,
        }
        checks.append((all(found.values()), f"WRITEUP_NUMS={found} (exp {paw_rmse},{ado_auc},{ab_pr})"))

        # Verify bundle sizes
        onnx_mb = ms["bundle_sizes"]["pawpularity_onnx_mb"]
        checks.append((onnx_mb <= 25.0, f"ONNX_SIZE={onnx_mb:.2f}MB (limit<=25)"))
    else:
        checks.append((False, "WRITEUP_OR_METRICS_MISSING"))

    failed = [msg for ok, msg in checks if not ok]
    ok_count = sum(1 for ok, _ in checks if ok)
    print(f"CHECKS: {ok_count}/{len(checks)} passed")
    for ok, msg in checks:
        if not ok:
            print(f"  FAIL: {msg}")
    if ms_path.exists():
        ms = json.loads(ms_path.read_text(encoding="utf-8"))
        print(
            f"METRICS: paw_rmse={ms['pawpularity']['models'][-1]['oof_rmse']:.4f} | "
            f"ado_c4_auc={ms['adoption_urgency']['models'][3]['unadopted_c4_roc_auc']:.4f} | "
            f"ab_pr_auc={ms['anti_abuse']['models'][2]['pr_auc']:.4f} | "
            f"onnx={ms['bundle_sizes']['pawpularity_onnx_mb']}MB | "
            f"infra=${ms['unit_economics']['infra_cost_per_1k_mau_usd']:.2f}/1kMAU"
        )
    gate = "PASS" if not failed else "FAIL"
    print(f"HEALTH_GATE: {gate}")
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
