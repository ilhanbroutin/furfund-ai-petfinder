# FurFund AI — Demo Video Script (2:40 total, ≤ 3:00 limit)

> **Goal (Top-100 Screening):** Immediately show a working live system on fresh inputs, connect each UI screen to the ML models inside our public Kaggle Notebook, walk through simulated checkout, and highlight near-zero operating cost.

---

### [0:00 – 0:20] Hook & Problem
- **Visual:** Show FurFund AI landing on **FurBoost Studio** (with live URL visible in browser bar).
- **Voiceover:** "Every shelter has the same problem: a lonely 'Donate Now' button rarely sparks action, and commercial AI tools cost more to run than shelters raise. Meet **FurFund AI** — an open-source, zero-server digital fundraising suite built for PetFinder.my, shelters, and rescuers. All three ML models run **100% in the browser** at **$0.00 inference cost**."

### [0:20 – 1:05] FurBoost Photo Studio (Premium Feature Flow — Fresh Upload + ONNX Auto-Crop)
- **Visual:** Click **Upload Fresh Photo**, select a never-before-seen dog/cat photo from disk. Show score rendering with latency (ms) and 12 multi-task attribute pills. Click **AI Auto-Crop & Enhance**, wait for 6 candidates to score live, point out before/after comparison and score lift. Type a pet name, click **Unlock HD Card & Donate RM 20 (Simulated)**, complete simulated DuitNow QR pledge, click **Download Watermark-Free HD PNG**.
- **Voiceover:** "First, pet owners upload *any* photo. Our distilled multi-task MobileNetV3 ONNX model scores Pawpularity and 12 composition cues right on the user's CPU. One click runs a 6-candidate Auto-Crop & Enhance benchmark live through ONNX to pick the strongest frame. Donors preview a shareable rescue card and complete a RM 20 simulated pledge—no real charge—to unlock the HD PNG paired directly with a high-risk shelter pet."

### [1:05 – 1:45] Urgent Rescue Radar & Embeddable Widget (Shelter Flow)
- **Visual:** Click **Urgent Rescue Radar**. Change Age to `84`, Health to `Serious Injury`, Vaccinated to `No`. Show Urgency Risk %, 5-class probabilities, itemized MYR/USD care-cost goal, and top attribution factors updating instantly. Scroll to **Live Embeddable Widget Preview** (clearly marked starter data, zero live scraping) and copy the 2-line `<script>` snippet.
- **Voiceover:** "For shelters, Urgent Rescue Radar predicts which pets risk staying unadopted past 100 days using a temperature-calibrated LightGBM model validated with leak-free `RescuerID` GroupKFold. Watch the risk score and transparent MYR care-cost goal update live when we enter an injured senior dog. Shelters embed this two-line widget onto listings using zero backend servers."

### [1:45 – 2:15] Anti-Abuse Guard (Community Engagement Flow)
- **Visual:** Click **Anti-Abuse Guard**. Show **Genuine Donor** (`ALLOW`), click **Viral Creator Spike** (`ALLOW` / hard negative preserved!), then click **Headless Click-Farm** (`BLOCK`) and **Duplicate Photo Farmer**.
- **Voiceover:** "To turn community actions into safe corporate sponsor matches, our third LightGBM model scores session telemetry in under a millisecond—catching click-farms, photo farmers, and referral rings while preserving legitimate viral creator spikes."

### [2:15 – 2:40] Validation, Unit Economics & Close
- **Visual:** Click **Validation & Costs**. Show bundle sizes, baseline comparisons, RescuerID leakage audit, and slide the MAU calculator from 1,000 to 10,000 MAU showing ~$0.20/1k infra cost. Switch briefly to the public Kaggle Notebook.
- **Voiceover:** "Every number on screen comes directly from our reproducible Kaggle Notebook. At roughly **$0.20 per 1,000 monthly active users** versus **$120+** for cloud VLM chains, FurFund AI keeps almost every ringgit flowing straight to rescue care. MIT-licensed and ready for PetFinder.my today. Thank you!"
