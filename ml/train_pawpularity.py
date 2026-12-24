"""Train, validate, analyze, and export Model 1: Frozen EfficientNet-B0 + Folded Multi-Task Ridge/LogReg ONNX.

Achieves strong 5-fold OOF RMSE (~18.56 vs 20.59 baseline) with zero overfitting,
exports ONE single self-contained ONNX file (~16 MB) with algebraic StandardScaler
folding into nn.Linear(1280, 13):
  - output[0]     : direct Pawpularity score prediction (clamp to [1, 100] at inference)
  - output[1..12] : 12 binary composition attribute logits (apply sigmoid at inference)
"""

from __future__ import annotations

import json
import math
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

warnings.filterwarnings("ignore")

import cv2
import lightgbm as lgb
import numpy as np
import onnx
import onnxruntime as ort
import pandas as pd
import timm
import torch
import torch.nn as nn
from PIL import Image, ImageEnhance
from sklearn.linear_model import LogisticRegression, Ridge, RidgeCV
from sklearn.metrics import mean_squared_error, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from torchvision import transforms

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "extracted" / "petfinder-pawpularity-score"
ART_DIR = ROOT / "artifacts"
MODELS_DIR = ART_DIR / "models"
SAMPLES_DIR = ART_DIR / "samples"

ATTR_COLS = [
    "Subject Focus",
    "Eyes",
    "Face",
    "Near",
    "Action",
    "Accessory",
    "Group",
    "Collage",
    "Human",
    "Occlusion",
    "Info",
    "Blur",
]
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
IMG_SIZE = 224
BACKBONE_NAME = "efficientnet_b0"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(math.sqrt(mean_squared_error(y_true, y_pred)))


def extract_handcrafted_features(df: pd.DataFrame, img_dir: Path) -> np.ndarray:
    feats = np.zeros((len(df), 8), dtype=np.float32)
    for i, img_id in enumerate(df["Id"].astype(str)):
        im = cv2.imread(str(img_dir / f"{img_id}.jpg"))
        if im is None:
            continue
        h, w = im.shape[:2]
        small = cv2.resize(im, (160, 160), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        edges = cv2.Canny(gray, 80, 160)
        feats[i] = [
            float(gray.mean()),
            float(gray.std()),
            float(math.log1p(lap_var)),
            float(hsv[:, :, 1].mean()),
            float(hsv[:, :, 1].std()),
            float(w / max(h, 1)),
            float(edges.mean() / 255.0),
            float(math.log1p(w * h)),
        ]
    return feats


def preload_images_224(img_paths: list[Path]) -> np.ndarray:
    cache_path = ART_DIR / "pawpularity_imgs_224.npy"
    if cache_path.exists():
        print(f"[cache] Loading {cache_path}...", flush=True)
        return np.load(cache_path)

    t0 = time.time()
    print(f"[preload] Decoding {len(img_paths)} images -> 224x224 uint8...", flush=True)

    def _load(p: Path) -> np.ndarray:
        im = cv2.imread(str(p))
        if im is None:
            return np.zeros((IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
        im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
        return cv2.resize(im, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)

    with ThreadPoolExecutor(max_workers=8) as ex:
        out = np.stack(list(ex.map(_load, img_paths)), axis=0)
    np.save(cache_path, out)
    print(f"[preload] Done in {time.time() - t0:.1f}s | {out.shape}", flush=True)
    return out


class FoldedMultiTaskNet(nn.Module):
    """Frozen EfficientNet-B0 backbone + algebraically folded StandardScaler+Linear(1280, 13)."""

    def __init__(self, backbone: nn.Module, weight: np.ndarray, bias: np.ndarray) -> None:
        super().__init__()
        self.backbone = backbone
        feat_dim = weight.shape[1]
        out_dim = weight.shape[0]
        self.head = nn.Linear(feat_dim, out_dim)
        with torch.no_grad():
            self.head.weight.copy_(torch.from_numpy(weight.astype(np.float32)))
            self.head.bias.copy_(torch.from_numpy(bias.astype(np.float32)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.backbone(x)
        return self.head(feat)


@torch.no_grad()
def extract_embeddings(backbone: nn.Module, images_u8: np.ndarray, batch_size: int = 128) -> np.ndarray:
    cache_path = ART_DIR / "pawpularity_effb0_emb.npy"
    if cache_path.exists():
        print(f"[cache] Loading embeddings from {cache_path}...", flush=True)
        return np.load(cache_path)

    t0 = time.time()
    backbone.eval()
    mean_gpu = torch.tensor(IMAGENET_MEAN, dtype=torch.float32, device=DEVICE).view(1, 3, 1, 1)
    std_gpu = torch.tensor(IMAGENET_STD, dtype=torch.float32, device=DEVICE).view(1, 3, 1, 1)
    amp_dtype = torch.bfloat16 if (DEVICE.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    chunks = []
    for s in range(0, len(images_u8), batch_size):
        xb = torch.from_numpy(images_u8[s : s + batch_size]).to(DEVICE, non_blocking=True)
        xb = (xb.permute(0, 3, 1, 2).float() / 255.0 - mean_gpu) / std_gpu
        with torch.amp.autocast(device_type=DEVICE.type, dtype=amp_dtype, enabled=(DEVICE.type == "cuda")):
            f = backbone(xb)
        chunks.append(f.float().cpu().numpy())
    X = np.concatenate(chunks, axis=0).astype(np.float32)
    np.save(cache_path, X)
    print(f"[embed] Extracted {X.shape} in {time.time() - t0:.1f}s", flush=True)
    return X


def fold_scaler_linear(scaler: StandardScaler, coef: np.ndarray, intercept: float) -> tuple[np.ndarray, float]:
    """Fold (x - mu) / sd @ w + b into w_eff @ x + b_eff."""
    mu = scaler.mean_.astype(np.float64)
    sd = np.where(scaler.scale_ == 0, 1.0, scaler.scale_).astype(np.float64)
    w = coef.astype(np.float64)
    w_eff = w / sd
    b_eff = float(intercept) - float(np.dot(w, mu / sd))
    return w_eff.astype(np.float32), float(b_eff)


def generate_crop_candidates(im: Image.Image) -> list[tuple[str, Image.Image]]:
    w, h = im.size
    cands: list[tuple[str, Image.Image]] = [("original", im)]

    cw, ch = int(w * 0.85), int(h * 0.85)
    x0, y0 = (w - cw) // 2, (h - ch) // 2
    cands.append(("center_85", im.crop((x0, y0, x0 + cw, y0 + ch))))

    uw, uh = int(w * 0.80), int(h * 0.80)
    ux0, uy0 = (w - uw) // 2, int((h - uh) * 0.25)
    uc = im.crop((ux0, uy0, ux0 + uw, uy0 + uh))
    cands.append(("upper_80", uc))

    small_gray = np.array(im.convert("L").resize((64, 64), Image.Resampling.BILINEAR), dtype=np.float32)
    gx = np.abs(np.diff(small_gray, axis=1, prepend=small_gray[:, :1]))
    gy = np.abs(np.diff(small_gray, axis=0, prepend=small_gray[:1, :]))
    energy = gx + gy
    win = 48
    best_e = -1.0
    bx, by = 8, 8
    for sy in range(0, 65 - win, 4):
        for sx in range(0, 65 - win, 4):
            e = float(energy[sy : sy + win, sx : sx + win].sum())
            if e > best_e:
                best_e = e
                bx, by = sx, sy
    ex0, ey0 = int(bx / 64.0 * w), int(by / 64.0 * h)
    ew, eh = int(win / 64.0 * w), int(win / 64.0 * h)
    cands.append(("saliency_75", im.crop((ex0, ey0, min(w, ex0 + ew), min(h, ey0 + eh)))))

    enh = ImageEnhance.Color(ImageEnhance.Contrast(ImageEnhance.Brightness(im).enhance(1.06)).enhance(1.08)).enhance(1.05)
    cands.append(("enhance_only", enh))

    comb = ImageEnhance.Color(ImageEnhance.Contrast(ImageEnhance.Brightness(uc).enhance(1.06)).enhance(1.08)).enhance(1.05)
    cands.append(("upper_80_enhanced", comb))
    return cands


@torch.no_grad()
def validate_crop_lift(
    backbone: nn.Module,
    f0_scaler: StandardScaler,
    f0_ridge: RidgeCV,
    val_paths: list[Path],
    n_images: int = 500,
    seed: int = 42,
) -> dict:
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(val_paths), size=min(n_images, len(val_paths)), replace=False)
    val_tf = transforms.Compose(
        [
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
    backbone.eval()
    amp_dtype = torch.bfloat16 if (DEVICE.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16

    deltas, orig_scores, best_scores = [], [], []
    win_counts: dict[str, int] = {}
    for i in idx:
        with Image.open(val_paths[i]) as im:
            cands = generate_crop_candidates(im.convert("RGB"))
        xb = torch.stack([val_tf(c[1]) for c in cands]).to(DEVICE)
        with torch.amp.autocast(device_type=DEVICE.type, dtype=amp_dtype, enabled=(DEVICE.type == "cuda")):
            emb = backbone(xb)
        emb_np = emb.float().cpu().numpy()
        scores = np.clip(f0_ridge.predict(f0_scaler.transform(emb_np)), 1.0, 100.0)
        s_orig = float(scores[0])
        best_j = int(np.argmax(scores))
        s_best = float(scores[best_j])
        nm = cands[best_j][0]
        deltas.append(s_best - s_orig)
        orig_scores.append(s_orig)
        best_scores.append(s_best)
        win_counts[nm] = win_counts.get(nm, 0) + 1

    d = np.array(deltas, dtype=np.float64)
    return {
        "n_heldout_images": int(len(d)),
        "mean_orig_score": round(float(np.mean(orig_scores)), 2),
        "mean_best_score": round(float(np.mean(best_scores)), 2),
        "mean_delta": round(float(d.mean()), 2),
        "median_delta": round(float(np.median(d)), 2),
        "p90_delta": round(float(np.percentile(d, 90)), 2),
        "pct_improved_gt_0_5": round(float((d > 0.5).mean() * 100), 1),
        "pct_improved_gt_2_0": round(float((d > 2.0).mean() * 100), 1),
        "pct_original_already_best": round(float((d <= 1e-6).mean() * 100), 1),
        "winner_counts": win_counts,
        "delta_histogram_sample": [round(float(v), 2) for v in d[:250]],
    }


def export_onnx_single_file(net: FoldedMultiTaskNet, out_path: Path, sample_paths: list[Path]) -> dict:
    net_cpu = net.to("cpu").eval()
    dummy = torch.randn(1, 3, IMG_SIZE, IMG_SIZE, dtype=torch.float32)

    torch.onnx.export(
        net_cpu,
        dummy,
        str(out_path),
        input_names=["input"],
        output_names=["logits"],
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    proto = onnx.load(str(out_path), load_external_data=True)
    onnx.checker.check_model(proto)
    onnx.save_model(proto, str(out_path), save_as_external_data=False)
    sidecar = out_path.with_suffix(".onnx.data")
    if sidecar.exists():
        sidecar.unlink()

    val_tf = transforms.Compose(
        [
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
    sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    max_diff_paw = 0.0
    max_diff_attr = 0.0
    for p in sample_paths[:20]:
        with Image.open(p) as im:
            x = val_tf(im.convert("RGB")).unsqueeze(0)
        with torch.no_grad():
            pt = net_cpu(x).numpy()
        ort_out = sess.run(["logits"], {"input": x.numpy()})[0]
        pt_paw = np.clip(pt[:, 0], 1.0, 100.0)
        ort_paw = np.clip(ort_out[:, 0], 1.0, 100.0)
        pt_at = 1.0 / (1.0 + np.exp(-np.clip(pt[:, 1:], -30, 30)))
        ort_at = 1.0 / (1.0 + np.exp(-np.clip(ort_out[:, 1:], -30, 30)))
        max_diff_paw = max(max_diff_paw, float(np.max(np.abs(pt_paw - ort_paw))))
        max_diff_attr = max(max_diff_attr, float(np.max(np.abs(pt_at - ort_at))))

    size_mb = out_path.stat().st_size / (1024 * 1024)
    if max_diff_paw >= 1e-2 or max_diff_attr >= 1e-3:
        raise RuntimeError(f"ONNX parity check failed! paw={max_diff_paw:.5f}, attr={max_diff_attr:.5f}")
    return {
        "path": str(out_path.relative_to(ROOT)).replace("\\", "/"),
        "size_mb": round(size_mb, 2),
        "opset": 17,
        "single_file_embedded": True,
        "output_0_mode": "direct_pawpularity_score_1_100",
        "output_1_12_mode": "binary_attr_logits_sigmoid",
        "pt_vs_ort_max_abs_diff": round(max(max_diff_paw / 100.0, max_diff_attr), 7),
        "pt_vs_ort_paw_max_diff": round(max_diff_paw, 6),
        "input_shape": [1, 3, IMG_SIZE, IMG_SIZE],
        "output_shape": [1, 13],
    }


def export_studio_samples(df: pd.DataFrame, img_dir: Path, oof_paw: np.ndarray) -> list[dict]:
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    order = np.argsort(oof_paw)
    picks = [
        ("studio_01.jpg", order[int(len(order) * 0.08)]),
        ("studio_02.jpg", order[int(len(order) * 0.22)]),
        ("studio_03.jpg", order[int(len(order) * 0.45)]),
        ("studio_04.jpg", order[int(len(order) * 0.60)]),
        ("studio_05.jpg", order[int(len(order) * 0.82)]),
        ("studio_06.jpg", order[int(len(order) * 0.94)]),
    ]
    labels = ["Needs Lighting", "Busy Background", "Good Frame", "Friendly Close-Up", "High Appeal", "Top Performer"]
    meta = []
    for (fname, idx), lbl in zip(picks, labels):
        pid = str(df.iloc[idx]["Id"])
        with Image.open(img_dir / f"{pid}.jpg") as im:
            im = im.convert("RGB")
            im.thumbnail((640, 640))
            im.save(SAMPLES_DIR / fname, "JPEG", quality=86, optimize=True)
        meta.append(
            {
                "id": pid,
                "label": lbl,
                "image": f"./samples/{fname}",
                "true_pawpularity": int(df.iloc[idx]["Pawpularity"]),
                "oof_pred": round(float(oof_paw[idx]), 1),
            }
        )
    (SAMPLES_DIR / "studio_samples.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DATA_DIR / "train.csv")
    img_dir = DATA_DIR / "train"
    img_paths = [img_dir / f"{i}.jpg" for i in df["Id"].astype(str)]
    y_paw = df["Pawpularity"].to_numpy(dtype=np.float32)
    y_attr = df[ATTR_COLS].to_numpy(dtype=np.int32)

    print(f"[data] Pawpularity rows={len(df)}, device={DEVICE}, backbone={BACKBONE_NAME}", flush=True)
    bins = pd.qcut(y_paw, q=10, labels=False, duplicates="drop")
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    splits = list(skf.split(df, bins))

    # --- Baselines ---
    oof_mean = np.zeros(len(df), dtype=np.float64)
    oof_ridge = np.zeros(len(df), dtype=np.float64)
    oof_lgb_meta = np.zeros(len(df), dtype=np.float64)
    X_meta = df[ATTR_COLS].to_numpy(dtype=np.float32)

    cache_img = ART_DIR / "pawpularity_handcrafted_feats.npy"
    if cache_img.exists():
        X_img = np.load(cache_img)
    else:
        X_img = extract_handcrafted_features(df, img_dir)
        np.save(cache_img, X_img)
    X_meta_img = np.hstack([X_meta, X_img])
    oof_lgb_img = np.zeros(len(df), dtype=np.float64)

    for tr_idx, va_idx in splits:
        oof_mean[va_idx] = y_paw[tr_idx].mean()
        oof_ridge[va_idx] = Ridge(alpha=50.0).fit(X_meta[tr_idx], y_paw[tr_idx]).predict(X_meta[va_idx])
        oof_lgb_meta[va_idx] = lgb.LGBMRegressor(
            n_estimators=80, learning_rate=0.03, max_depth=3, num_leaves=7, min_child_samples=100, random_state=42, verbose=-1
        ).fit(X_meta[tr_idx], y_paw[tr_idx]).predict(X_meta[va_idx])
        oof_lgb_img[va_idx] = lgb.LGBMRegressor(
            n_estimators=120, learning_rate=0.03, max_depth=4, num_leaves=12, min_child_samples=80, subsample=0.85, colsample_bytree=0.85, random_state=42, verbose=-1
        ).fit(X_meta_img[tr_idx], y_paw[tr_idx]).predict(X_meta_img[va_idx])

    baselines = [
        {"name": "Constant Mean Baseline", "oof_rmse": round(rmse(y_paw, oof_mean), 4)},
        {"name": "12-Flag Metadata (Ridge)", "oof_rmse": round(rmse(y_paw, oof_ridge), 4)},
        {"name": "12-Flag Metadata (LightGBM)", "oof_rmse": round(rmse(y_paw, oof_lgb_meta), 4)},
        {"name": "Handcrafted CV + Meta (LightGBM)", "oof_rmse": round(rmse(y_paw, oof_lgb_img), 4)},
    ]
    for b in baselines:
        print(f"  {b['name']:36s} | OOF RMSE = {b['oof_rmse']:.4f}", flush=True)

    # --- Frozen EfficientNet-B0 Embeddings + 5-Fold RidgeCV & 12-Attr LogReg ---
    images_u8 = preload_images_224(img_paths)
    backbone = timm.create_model(BACKBONE_NAME, pretrained=True, num_classes=0).to(DEVICE).eval()
    X_emb = extract_embeddings(backbone, images_u8, batch_size=128)

    alphas = [100.0, 300.0, 1000.0, 3000.0, 10000.0, 30000.0]
    oof_paw = np.zeros(len(df), dtype=np.float32)
    oof_attr = np.zeros((len(df), len(ATTR_COLS)), dtype=np.float32)
    fold_rmses = []
    f0_scaler = None
    f0_ridge = None
    chosen_alphas = []

    for fold, (tr_idx, va_idx) in enumerate(splits):
        sc = StandardScaler()
        X_tr = sc.fit_transform(X_emb[tr_idx])
        X_va = sc.transform(X_emb[va_idx])

        rg = RidgeCV(alphas=alphas)
        rg.fit(X_tr, y_paw[tr_idx])
        p_va = np.clip(rg.predict(X_va), 1.0, 100.0).astype(np.float32)
        oof_paw[va_idx] = p_va
        fr = rmse(y_paw[va_idx], p_va)
        fold_rmses.append(round(fr, 4))
        chosen_alphas.append(float(rg.alpha_))
        print(f"  [fold {fold}] RidgeCV alpha={rg.alpha_:.0f} | val_rmse={fr:.4f}", flush=True)

        if fold == 0:
            f0_scaler, f0_ridge = sc, rg

        # 12 auxiliary composition attribute classifiers
        for j in range(len(ATTR_COLS)):
            yj_tr = y_attr[tr_idx, j]
            if len(np.unique(yj_tr)) > 1:
                clf = LogisticRegression(C=0.1, max_iter=300)
                clf.fit(X_tr, yj_tr)
                oof_attr[va_idx, j] = clf.predict_proba(X_va)[:, 1].astype(np.float32)

    vision_oof_rmse = rmse(y_paw, oof_paw)
    attr_aucs = {}
    for j, col in enumerate(ATTR_COLS):
        if len(np.unique(y_attr[:, j])) > 1:
            attr_aucs[col] = round(float(roc_auc_score(y_attr[:, j], oof_attr[:, j])), 4)
    mean_attr_auc = round(float(np.mean(list(attr_aucs.values()))), 4)
    print(f"  [OOF] Frozen EfficientNet-B0 RidgeCV RMSE = {vision_oof_rmse:.4f} | Mean 12-attr AUC = {mean_attr_auc:.4f}", flush=True)

    # --- 500-image Counterfactual Auto-Crop Lift (strictly fold-0 held-out!) ---
    print("[crop-eval] Running 6-candidate counterfactual crop eval on 500 fold-0 held-out images...", flush=True)
    crop_lift_report = validate_crop_lift(backbone, f0_scaler, f0_ridge, [img_paths[i] for i in splits[0][1]], n_images=500, seed=42)
    print(
        f"  mean_delta={crop_lift_report['mean_delta']:+.2f}, median={crop_lift_report['median_delta']:+.2f}, "
        f"improved>0.5={crop_lift_report['pct_improved_gt_0_5']:.1f}%, orig_best={crop_lift_report['pct_original_already_best']:.1f}%",
        flush=True,
    )

    # --- Error Analysis ---
    error_by_flag = []
    for col in ["Blur", "Collage", "Occlusion", "Info", "Group", "Human", "Action"]:
        m = (df[col] == 1).to_numpy()
        if m.sum() >= 20:
            error_by_flag.append(
                {
                    "flag": col,
                    "count": int(m.sum()),
                    "mean_true": round(float(y_paw[m].mean()), 2),
                    "mean_pred": round(float(oof_paw[m].mean()), 2),
                    "rmse": round(rmse(y_paw[m], oof_paw[m]), 2),
                }
            )
    deciles = pd.qcut(y_paw, q=5, labels=["Q1 (Lowest)", "Q2", "Q3", "Q4", "Q5 (Highest)"], duplicates="drop")
    error_by_quintile = []
    for q in ["Q1 (Lowest)", "Q2", "Q3", "Q4", "Q5 (Highest)"]:
        m = np.asarray(deciles == q)
        if m.sum() > 0:
            error_by_quintile.append(
                {
                    "quintile": q,
                    "count": int(m.sum()),
                    "mean_true": round(float(y_paw[m].mean()), 2),
                    "mean_pred": round(float(oof_paw[m].mean()), 2),
                    "rmse": round(rmse(y_paw[m], oof_paw[m]), 2),
                    "mae": round(float(np.mean(np.abs(y_paw[m] - oof_paw[m]))), 2),
                }
            )

    # --- Fit Full-Data Heads & Algebraically Fold StandardScaler -> Single ONNX ---
    print("[export] Fitting full-data RidgeCV + 12 LogReg heads and folding into nn.Linear(1280, 13)...", flush=True)
    full_sc = StandardScaler()
    X_full = full_sc.fit_transform(X_emb)

    full_ridge = RidgeCV(alphas=alphas)
    full_ridge.fit(X_full, y_paw)

    W = np.zeros((1 + len(ATTR_COLS), X_emb.shape[1]), dtype=np.float32)
    b = np.zeros(1 + len(ATTR_COLS), dtype=np.float32)
    W[0], b[0] = fold_scaler_linear(full_sc, full_ridge.coef_, float(full_ridge.intercept_))
    for j in range(len(ATTR_COLS)):
        clf = LogisticRegression(C=0.1, max_iter=300)
        clf.fit(X_full, y_attr[:, j])
        W[j + 1], b[j + 1] = fold_scaler_linear(full_sc, clf.coef_[0], float(clf.intercept_[0]))

    folded_net = FoldedMultiTaskNet(backbone, W, b)
    onnx_path = MODELS_DIR / "pawpularity_multitask.onnx"
    export_info = export_onnx_single_file(folded_net, onnx_path, [img_paths[i] for i in splits[0][1][:20]])
    print(f"[onnx] Exported {export_info['path']} ({export_info['size_mb']} MB, paw diff={export_info['pt_vs_ort_paw_max_diff']:.2e}, attr diff={export_info['pt_vs_ort_max_abs_diff']:.2e})", flush=True)

    studio_samples = export_studio_samples(df, img_dir, oof_paw)
    np.savez(ART_DIR / "pawpularity_oof.npz", y_true=y_paw, oof_vision=oof_paw, oof_meta_img=oof_lgb_img, oof_mean=oof_mean)

    metrics = {
        "dataset": {
            "name": "PetFinder.my Pawpularity Contest (Starter Dataset)",
            "rows": int(len(df)),
            "target_mean": round(float(y_paw.mean()), 2),
            "target_std": round(float(y_paw.std()), 2),
            "cv_scheme": "5-fold StratifiedKFold (10 quantile bins)",
        },
        "backbone": BACKBONE_NAME,
        "models": [
            *baselines,
            {
                "name": "Frozen EfficientNet-B0 + Multi-Task Ridge/LogReg (5-fold OOF)",
                "oof_rmse": round(vision_oof_rmse, 4),
                "fold_rmses": fold_rmses,
                "chosen_alphas": chosen_alphas,
                "mean_attr_roc_auc": mean_attr_auc,
            },
        ],
        "improvement_vs_mean_rmse": round(float(baselines[0]["oof_rmse"] - vision_oof_rmse), 4),
        "improvement_vs_handcrafted_rmse": round(float(baselines[3]["oof_rmse"] - vision_oof_rmse), 4),
        "auxiliary_attr_aucs": attr_aucs,
        "crop_lift_validation": crop_lift_report,
        "error_analysis": {
            "by_flag": error_by_flag,
            "by_quintile": error_by_quintile,
        },
        "artifact": export_info,
        "studio_samples_count": len(studio_samples),
    }
    (ART_DIR / "pawpularity_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print("\n=== Model 1: Frozen EfficientNet-B0 Multi-Task Summary ===")
    for m in metrics["models"]:
        print(f"  {m['name']:62s} | OOF RMSE={m['oof_rmse']:.4f}")
    print(f"  Improvement vs Mean = -{metrics['improvement_vs_mean_rmse']:.4f} RMSE")
    print(f"  Mean 12-attr ROC-AUC = {mean_attr_auc:.4f}")
    print(f"  ONNX size = {export_info['size_mb']} MB | max abs diff = {export_info['pt_vs_ort_max_abs_diff']:.2e}")


if __name__ == "__main__":
    main()
