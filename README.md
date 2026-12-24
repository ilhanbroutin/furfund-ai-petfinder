# FurFund AI — Zero-Server Digital Fundraising for PetFinder.my

Built for the **PetFinder.my - AI Fur Good** Kaggle Research Hackathon. **MIT Open-Source License.**

FurFund AI is a 100% static, browser-native digital fundraising web application and embeddable listing widget backed by **three rigorously cross-validated machine-learning models** executing directly on the user's device via ONNX Runtime Web (single-threaded WASM) and pure-TypeScript LightGBM.

- **Operating cost:** **~$0.20 / month per 1,000 MAU** (`$0.00` ML inference cost — static CDN hosting only)
- **Strict compliance:** Purely digital fundraising (no physical merchandise/shipping), simulated sandbox payment & sponsor hooks, **zero scraping of live `petfinder.my`**.

## Architecture

| Module | Model | Browser Format | Validation |
|---|---|---|---|
| **FurBoost Photo Studio** (Premium Perk) | Multi-task `mobilenetv3_large_100` (Pawpularity + 12 flags) | Single-file `.onnx` | 5-fold StratifiedKFold + 500-image auto-crop lift |
| **Urgent Rescue Radar & Widget** (Shelter Flow) | Compact LightGBM (5-class `AdoptionSpeed` + temp scaling) | Compact JSON | 5-fold `StratifiedGroupKFold` by `RescuerID` + leakage audit |
| **Sponsor Match Anti-Abuse Guard** (Community) | Compact LightGBM (binary bot/fraud classifier) | Compact JSON | 5-fold `StratifiedGroupKFold` by `cluster_id` (25k synthetic) |

## Quick Start (Local)

```bash
cd web
npm install
npm run test:parity   # Verify Python-vs-TypeScript LightGBM parity (< 1e-4)
npm run build         # Production static build -> web/dist/
npx vite preview      # Open http://localhost:4173
```

## Reproducing the ML Pipeline

1. Place official `petfinder-ai-fur-good` starter data in `data/extracted/` (or run `python ml/download_data.py`).
2. Train & export all three models:
   ```bash
   python ml/train_pawpularity.py
   python ml/train_adoption_urgency.py
   python ml/train_anti_abuse.py
   python ml/build_reports.py
   ```
3. Or run the self-contained Kaggle Notebook: `notebook/furfund_ai_training_and_validation.ipynb`.

## One-Click Free Deployment

Push this folder to a public GitHub repo and enable **Settings → Pages → GitHub Actions**. The included `.github/workflows/deploy-pages.yml` builds and publishes `web/dist/` automatically at **$0.00/month**.
