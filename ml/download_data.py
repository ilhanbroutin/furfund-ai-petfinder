"""Download and selectively extract PetFinder.my - AI Fur Good starter datasets.

Strictly uses the official Kaggle competition archive (zero scraping of live petfinder.my).
"""

from __future__ import annotations

import os
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

COMPETITION = "petfinder-ai-fur-good"
ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
EXTRACT_DIR = ROOT / "data" / "extracted"
ZIP_PATH = RAW_DIR / f"{COMPETITION}.zip"


def load_token() -> str:
    token_path = Path.home() / ".kaggle" / "access_token"
    if not token_path.exists():
        raise FileNotFoundError(f"Kaggle access token not found: {token_path}")
    return token_path.read_text(encoding="utf-8").strip()


def download_archive(zip_path: Path, token: str) -> None:
    if zip_path.exists() and zip_path.stat().st_size > 1_000_000_000:
        print(f"[skip] Archive already downloaded: {zip_path} ({zip_path.stat().st_size / 1e9:.2f} GB)")
        return

    zip_path.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://www.kaggle.com/api/v1/competitions/data/download-all/{COMPETITION}"
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}"})

    t0 = time.time()
    print(f"[download] Streaming {url} -> {zip_path}")
    part_path = zip_path.with_suffix(".zip.part")
    bytes_done = 0
    last_log = 0.0
    with urllib.request.urlopen(req, timeout=300) as resp:
        total = resp.headers.get("Content-Length")
        total_int = int(total) if total and total.isdigit() else 0
        print(f"[download] Content-Length: {total_int / 1e9:.2f} GB" if total_int else "[download] Content-Length: unknown")
        with open(part_path, "wb") as f:
            while True:
                chunk = resp.read(8 * 1024 * 1024)
                if not chunk:
                    break
                f.write(chunk)
                bytes_done += len(chunk)
                now = time.time()
                if now - last_log >= 5.0:
                    speed = bytes_done / max(now - t0, 1e-3) / 1e6
                    pct = f" ({100.0 * bytes_done / total_int:.1f}%)" if total_int else ""
                    print(f"  ... {bytes_done / 1e9:.2f} GB{pct} @ {speed:.1f} MB/s", flush=True)
                    last_log = now
    os.replace(part_path, zip_path)
    dt = time.time() - t0
    print(f"[ok] Downloaded {bytes_done / 1e9:.2f} GB in {dt:.1f}s ({bytes_done / max(dt, 1e-3) / 1e6:.1f} MB/s)")


def should_extract(name: str, first_img_count: int, max_first_imgs: int = 300) -> tuple[bool, bool]:
    """Return (extract, is_first_img_sample)."""
    low = name.replace("\\", "/")
    if low.endswith("/"):
        return False, False
    # All of Pawpularity dataset (CSVs + train images + test)
    if low.startswith("petfinder-pawpularity-score/"):
        return True, False
    # Adoption prediction tabular, labels, and sentiment JSONs
    if low.startswith("petfinder-adoption-prediction/"):
        rel = low[len("petfinder-adoption-prediction/") :]
        if rel.endswith(".csv"):
            return True, False
        if rel.startswith("train_sentiment/") and rel.endswith(".json"):
            return True, False
        # Sample primary pet photos (*-1.jpg) for UI gallery + image stats check
        if rel.startswith("train_images/") and rel.endswith("-1.jpg") and first_img_count < max_first_imgs:
            return True, True
        return False, False
    return False, False


def extract_needed(zip_path: Path, extract_dir: Path) -> None:
    extract_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    extracted = 0
    skipped = 0
    sample_imgs = 0
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = zf.namelist()
        print(f"[unzip] Archive contains {len(names)} entries")
        for info in zf.infolist():
            name = info.filename.replace("\\", "/")
            take, is_sample = should_extract(name, sample_imgs, max_first_imgs=300)
            if not take:
                continue
            target = extract_dir / name
            if target.exists() and target.stat().st_size == info.file_size:
                skipped += 1
                if is_sample:
                    sample_imgs += 1
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info, "r") as src, open(target, "wb") as dst:
                dst.write(src.read())
            extracted += 1
            if is_sample:
                sample_imgs += 1
            if extracted % 2000 == 0:
                print(f"  ... extracted {extracted} files (skipped {skipped})", flush=True)
    print(f"[ok] Extraction finished in {time.time() - t0:.1f}s: extracted={extracted}, skipped={skipped}, sample_imgs={sample_imgs}")


def verify() -> None:
    paw_csv = EXTRACT_DIR / "petfinder-pawpularity-score" / "train.csv"
    ado_csv = EXTRACT_DIR / "petfinder-adoption-prediction" / "train" / "train.csv"
    if not paw_csv.exists():
        # Try scanning in case archive has slightly different nesting
        hits = list(EXTRACT_DIR.rglob("train.csv"))
        print("[warn] Expected paths not found directly; train.csv hits:", [str(h) for h in hits])
        sys.exit(1)
    import pandas as pd

    paw = pd.read_csv(paw_csv)
    paw_imgs = list((EXTRACT_DIR / "petfinder-pawpularity-score" / "train").glob("*.jpg"))
    ado = pd.read_csv(ado_csv)
    sent_files = list((EXTRACT_DIR / "petfinder-adoption-prediction" / "train_sentiment").glob("*.json"))
    ado_imgs = list((EXTRACT_DIR / "petfinder-adoption-prediction" / "train_images").glob("*.jpg"))
    print(f"[verify] Pawpularity train.csv: {paw.shape}, cols={list(paw.columns)}")
    print(f"[verify] Pawpularity train images: {len(paw_imgs)}")
    print(f"[verify] Adoption train.csv: {ado.shape}, AdoptionSpeed={ado['AdoptionSpeed'].value_counts().sort_index().to_dict()}")
    print(f"[verify] Adoption unique RescuerID: {ado['RescuerID'].nunique()}")
    print(f"[verify] Adoption train_sentiment JSONs: {len(sent_files)}, sample train_images: {len(ado_imgs)}")
    assert len(paw) == 9912, f"Expected 9912 pawpularity rows, got {len(paw)}"
    assert len(ado) == 14993, f"Expected 14993 adoption rows, got {len(ado)}"
    assert len(paw_imgs) == 9912, f"Expected 9912 pawpularity images, got {len(paw_imgs)}"
    print("[ok] All starter dataset checks passed!")


def main() -> None:
    token = load_token()
    download_archive(ZIP_PATH, token)
    extract_needed(ZIP_PATH, EXTRACT_DIR)
    verify()


if __name__ == "__main__":
    main()
