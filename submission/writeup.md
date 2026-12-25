# FurFund AI: Zero-Server Digital Fundraising for PetFinder.my

## 1. Executive Summary & Target Awards

Shelters and independent rescuers rarely have the staff time for physical supply drives—or the budget for cloud GPU/LLM tools that burn more cash than they raise. **FurFund AI** is a 100% static, open-source (MIT) digital fundraising web application and embeddable listing widget where **all three machine-learning models run directly inside the user's browser** via single-threaded ONNX Runtime Web (WASM) and pure-TypeScript LightGBM.

The result is **$0.00 ML inference cost** and roughly **$0.20/month per 1,000 Monthly Active Users (MAU)** in infrastructure—versus $14.50–$120.00/month for serverless CPU, GPU container, or commercial VLM API stacks.

**Target Awards:** Main Track (unified fundraising platform) · Budget Deployment (`15.33 MB` ONNX + `200.5 KB` / `27.7 KB` JSON on free static CDN) · Premium Feature (*FurBoost Photo Studio* HD supporter cards) · Community Engagement (*Anti-Abuse Guard* protecting sponsor matching pools).

---

## 2. Digital Fundraising Flow & Simulated Hooks

FurFund AI is **100% purely digital**—zero physical merchandise, inventory, or shipping logistics. Three funding streams route money toward PetFinder.my, shelters, and rescuers:

1. **Pet Owners (Premium Digital Perk):** Users upload a fresh photo into *FurBoost Photo Studio*, receive an instant Pawpularity score plus 12 composition diagnostics, run a live 6-candidate AI Auto-Crop optimizer, and preview a personalized *Rescue Supporter Card*. A micro-donation (default **RM 20 / ≈ $4.50**) unlocks the clean 1080×1350 HD PNG for social sharing while pairing directly with the highest-urgency shelter pet.
2. **Rescue Donors (Listing Widget & Radar):** *Urgent Rescue Radar* ranks shelter profiles by calibrated risk of remaining unadopted beyond 100 days and displays transparent, itemized MYR/USD care-cost goals. Shelters embed a two-line HTML widget directly onto listings with one-click micro-sponsorship tiers (RM 20 feed 3 days, RM 45 vaccinate, RM 100 sponsor care).
3. **Corporate Sponsors (Verified Action Matching):** Sponsors fund a matching pool ($0.10–$0.50 per verified action in our simulations). Our anti-abuse LightGBM model gates every action (`ALLOW`, `CHALLENGE`, `BLOCK`) before sponsor funds are committed.

**Simulated Hooks Disclosure:** All payment rails (**DuitNow QR**, **FPX**, **Card**) and sponsor matching (+25% pledge match / `$0.50` action match) run in **sandbox simulation mode** with zero real charges; in production they connect to PetFinder.my's merchant gateway and escrow ledger.

---

## 3. Data Science & Modeling

### Model 1 — Multi-Task Pawpularity & 12-Attribute Vision (`15.33 MB` ONNX)
Trained on the **PetFinder.my Pawpularity Contest** starter dataset (`9,912` photos, mean `38.04`, std `20.59`) using 5-fold `StratifiedKFold` over 10 quantile bins. Early experiments fine-tuning full backbones (`mobilenetv3_large_100` / `efficientnet_b0`) overfit label noise (`20.51–21.78` RMSE). Switching to frozen pretrained embeddings + heavily regularized linear heads eliminated overfitting while cutting training to seconds.

| Model (5-Fold OOF) | OOF RMSE |
|---|---:|
| Constant Mean Baseline | 20.5912 |
| 12-Flag Metadata (Ridge) | 20.5898 |
| 12-Flag Metadata (LightGBM) | 20.5696 |
| Handcrafted CV + Meta (LightGBM) | 20.5800 |
| **Frozen EfficientNet-B0 + Multi-Task Ridge/LogReg** | **18.5643** |

Our final model improves RMSE by **−2.0269** over the constant baseline (`fold RMSEs: 18.38, 18.81, 18.64, 18.66, 18.33`; `RidgeCV` selected `alpha=10000` consistently across every fold) and predicts all 12 binary composition flags with **0.8409 mean ROC-AUC**. `StandardScaler` parameters, the Pawpularity `RidgeCV` head, and 12 `LogisticRegression(C=0.1)` heads are folded algebraically into a single `nn.Linear(1280, 13)` inside one opset-17 ONNX file (`15.33 MB`, no external sidecars).

**Auto-Crop Validation:** Across `500` held-out fold-0 images (no leakage), the 6-candidate browser optimizer raised average score from `38.66` to `41.14` (**mean `+2.49`**, **median `+1.63`**, **p90 `+6.25`**, `73.2%` improved `> 0.5`). Original was already optimal on **`13.4%` (`67/500`)**; `saliency_75` won `157/500` and `center_85` won `93/500`.

**Error Analysis:** RMSE stays consistent across hard flags—`Blur` (`n=698`, RMSE `18.66`, mean true `36.28` vs pred `38.77`), `Collage` (`n=492`, RMSE `18.95`), `Occlusion` (`n=1,705`, RMSE `18.27`), and `Info` (`n=607`, RMSE `18.64`). Mild over-prediction on blurry shots (`+2.49`) motivates surfacing raw `Blur` and `Collage` probabilities in the UI.

### Model 2 — Adoption-Urgency Survival & Care-Cost Priority (`200.5 KB` JSON)
Trained on the **PetFinder.my Adoption Prediction** starter dataset (`14,993` listings across `5,595` unique `RescuerID`s) using **5-fold `StratifiedGroupKFold` grouped by `RescuerID`** so no rescuer appears in both train and validation splits.

| Model (`RescuerID` GroupKFold) | LogLoss | Brier | QWK (opt) | `C4` ROC-AUC | `C34` ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Class-Prior Baseline | 1.4654 | 0.7587 | 0.0000 | 0.4997 | 0.4997 |
| Multinomial Logistic Regression | 1.3795 | 0.7161 | 0.3423 | 0.7269 | 0.6759 |
| LightGBM Browser (Raw) | 1.3609 | 0.7077 | 0.3866 | **0.7520** | 0.6943 |
| **LightGBM Browser (Temp-Calibrated, `T=1.032`)** | **1.3607** | **0.7077** | **0.3868** | **0.7520** | **0.6943** |
| LightGBM Full (+Sentiment + Inner-OOF TF-IDF) | 1.3667 | 0.7111 | 0.3720 | 0.7448 | 0.6901 |
| XGBoost (Browser Features) | 1.3586 | 0.7068 | 0.3787 | 0.7510 | 0.6949 |

- **Leakage Audit:** Naive random `StratifiedKFold` scored `LL 1.3294` / `C4 AUC 0.7746`—an artificial **`+0.0226` AUC optimism gap** from rescuer memorization.
- **Ablation:** Adding `14,442` Google NLP sentiment scores + inner-OOF TF-IDF Ridge slightly *hurt* unseen-rescuer generalization (`1.3667` vs `1.3607` LogLoss), validating our API-free browser feature set.
- **Subgroup Fairness:** Unadopted (`>100d`) calibration gaps are small for `Dogs` (`+0.44%`, AUC `0.7615`), `Cats` (`−0.07%`, AUC `0.7374`), and `Seniors ≥36m` (`−1.94%`, AUC `0.7625`). `Injured` pets (`n=515`) under-predict slightly (`−3.93%`), so the UI adds explicit RM 250 / RM 650 vet buffers.

### Model 3 — Sponsor-Pool Anti-Abuse & Bot Filter (`27.7 KB` JSON)
Because PetFinder.my starter data contains no payment or bot logs, we built a **clearly disclosed synthetic 25,000-session benchmark** across six archetypes—including stealthy click-farms, subnet fan-out bots, duplicate-photo farmers, referral rings, and **viral legitimate creator spikes (hard negatives)**. Validation used 5-fold `StratifiedGroupKFold` by behavioral `cluster_id`.

| Model (Cluster GroupKFold) | PR-AUC | ROC-AUC | Recall @ 1% FPR | F1 @ 0.50 |
|---|---:|---:|---:|---:|
| Static Rate-Limit Rule | 0.2287 | 0.6249 | 4.9% | 0.1192 |
| Logistic Regression | 0.8681 | 0.9755 | 57.1% | 0.7880 |
| **Compact LightGBM (80 trees)** | **0.8928** | **0.9794** | **64.9%** | **0.7979** |

False-blocking of legitimate viral spikes drops from **`16.8%`** (static rule) to **`10.32%`** (LightGBM). At `$0.50/action` simulated matching, LightGBM cuts sponsor leakage per 10,000 actions from **`$650.00`** (no filter) and **`$606.00`** (static rule) down to **`$108.80`** (`ALLOW` only)—saving **`$541.20`** vs unfiltered pools and **`$497.20`** vs static rate limits.

---

## 4. System Architecture, Parity & Compliance

- **Stack:** Vite + React + TypeScript + Tailwind (`310 KB` JS / `95 KB` gzipped), `onnxruntime-web/wasm` (`numThreads=1`, `simd=true`, no COOP/COEP headers required), pure-TS LightGBM evaluator (`lgbmEval.ts`).
- **Parity:** Model 1 PyTorch-vs-ONNX diff **`1.50e-05`** (score) / **`3.00e-06`** (attrs); Model 2 Python-vs-TS diff **`2.059e-7`**; Model 3 **`2.645e-8`**.
- **Compliance:** Starter datasets and synthetic telemetry only—**zero live `petfinder.my` scraping**. Headless Chromium Playwright E2E passed with zero console/page errors.

---

## 5. Operating Cost & Margin per 1,000 MAU

| Stack Architecture | Monthly Cost / 1,000 MAU |
|---|---:|
| **FurFund AI (Static CDN + Browser ONNX/TS)** | **$0.20** |
| Serverless CPU Vision API | $14.50 |
| GPU Container (Always-on T4) | $65.00 |
| Commercial VLM API Chain | $120.00 |

Under conservative assumptions (`4.5%` Studio conversion + `2.5%` Radar conversion at `$5.00` average gift, plus `1.5` verified sponsor actions/MAU at `$0.10`), **1,000 MAU** generates **`$350.00` direct donations + `$150.00` sponsor match = `$500.00` gross**. Subtracting **`$0.20` amortized domain** (`$0.00` CDN, `$0.00` ML inference) and **`$8.75` blended payment fees (2.5%)** leaves **`$491.05` net to animals (`98.2%` net margin)**.

---

## 6. Reproducibility, Limitations & Links

**Limitations:** Pawpularity measures historical page-view appeal, not guaranteed adoptions. Model 3 uses synthetic clusters and requires live PetFinder.my traffic recalibration before production blocking. The `15.33 MB` ONNX file caches after first load. **License:** MIT.

- **Live Working Demo:** https://ilhanbroutin.github.io/furfund-ai-petfinder/
- **Public GitHub Repository:** https://github.com/ilhanbroutin/furfund-ai-petfinder
- **Reproducible Kaggle Notebook:** https://www.kaggle.com/code/ilhanbroutin/furfund-ai-zero-server-pet-fundraising-ml-system
- **Walkthrough Demo Video (≤3 min):** `[YOUTUBE DEMO VIDEO <=3 MIN]`
