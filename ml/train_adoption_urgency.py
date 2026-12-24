"""Train, validate, calibrate, analyze, and export Model 2: Adoption-Urgency Survival Model.

Strictly uses 5-fold StratifiedGroupKFold grouped by RescuerID to prevent rescuer leakage.
Also quantifies naive random StratifiedKFold score to document leakage avoided.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from scipy.special import softmax
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    average_precision_score,
    cohen_kappa_score,
    log_loss,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lgbm_export import export_lgbm_compact

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "extracted" / "petfinder-adoption-prediction"
ART_DIR = ROOT / "artifacts"
MODELS_DIR = ART_DIR / "models"
SAMPLES_DIR = ART_DIR / "samples"

EXPECTED_DAYS_BY_CLASS = np.array([0.5, 4.0, 19.0, 60.0, 145.0], dtype=np.float64)

KEYWORDS = {
    "kw_medical": r"\b(?:injur|sick|vet|clinic|surgery|medical|wound|treat|fractur|tumor|fip|parvo|mange|blind|amput|disabled)\w*",
    "kw_urgent": r"\b(?:urgent|asap|emergency|help|critical|desperate|deadline|euthan|immediate|save)\w*",
    "kw_rescue": r"\b(?:rescu|stray|abandon|dump|street|highway|drain|found|orphan)\w*",
    "kw_friendly": r"\b(?:friendly|sweet|playful|gentle|affection|cuddly|loving|good with|calm|smart)\w*",
    "kw_vaccinated": r"\b(?:vaccin|vaxxed|deworm|shot)\w*",
    "kw_spayed": r"\b(?:spay|neuter|steril|fixed)\w*",
    "kw_shy": r"\b(?:shy|timid|scared|nervous|fearful|trauma)\w*",
}

BROWSER_FEATURES = [
    "Type",
    "Age",
    "log_age",
    "is_baby",
    "is_senior",
    "Breed1",
    "Breed2",
    "is_mixed_breed",
    "Gender",
    "Color1",
    "Color2",
    "Color3",
    "is_dark_coat",
    "MaturitySize",
    "FurLength",
    "Vaccinated",
    "Dewormed",
    "Sterilized",
    "Health",
    "care_completeness_score",
    "medical_need_flag",
    "Quantity",
    "Fee",
    "is_free",
    "State",
    "VideoAmt",
    "PhotoAmt",
    "has_photo",
    "desc_len",
    "desc_word_count",
    "desc_exclamations",
    "desc_upper_ratio",
] + list(KEYWORDS.keys())


def build_browser_features(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    out["Type"] = df["Type"].astype(float)
    age = df["Age"].fillna(12).clip(lower=0, upper=300).astype(float)
    out["Age"] = age
    out["log_age"] = np.log1p(age)
    out["is_baby"] = (age <= 3).astype(float)
    out["is_senior"] = (age >= 36).astype(float)
    out["Breed1"] = df["Breed1"].fillna(0).astype(float)
    out["Breed2"] = df["Breed2"].fillna(0).astype(float)
    out["is_mixed_breed"] = ((df["Breed2"].fillna(0) > 0) | (df["Breed1"].isin([307, 266, 265, 299]))).astype(float)
    out["Gender"] = df["Gender"].fillna(3).astype(float)
    out["Color1"] = df["Color1"].fillna(0).astype(float)
    out["Color2"] = df["Color2"].fillna(0).astype(float)
    out["Color3"] = df["Color3"].fillna(0).astype(float)
    out["is_dark_coat"] = df["Color1"].isin([1, 2]).astype(float)  # Black / Brown
    out["MaturitySize"] = df["MaturitySize"].fillna(0).astype(float)
    out["FurLength"] = df["FurLength"].fillna(0).astype(float)
    vacc = df["Vaccinated"].fillna(3).astype(float)
    dewm = df["Dewormed"].fillna(3).astype(float)
    ster = df["Sterilized"].fillna(3).astype(float)
    hlth = df["Health"].fillna(0).astype(float)
    out["Vaccinated"] = vacc
    out["Dewormed"] = dewm
    out["Sterilized"] = ster
    out["Health"] = hlth
    out["care_completeness_score"] = (vacc == 1).astype(float) + (dewm == 1).astype(float) + (ster == 1).astype(float)
    out["medical_need_flag"] = (hlth >= 2).astype(float)
    out["Quantity"] = df["Quantity"].fillna(1).clip(1, 50).astype(float)
    fee = df["Fee"].fillna(0).clip(0, 5000).astype(float)
    out["Fee"] = fee
    out["is_free"] = (fee == 0).astype(float)
    out["State"] = df["State"].fillna(0).astype(float)
    out["VideoAmt"] = df["VideoAmt"].fillna(0).clip(0, 20).astype(float)
    photo = df["PhotoAmt"].fillna(0).clip(0, 50).astype(float)
    out["PhotoAmt"] = photo
    out["has_photo"] = (photo > 0).astype(float)

    desc_series = df["Description"].fillna("").astype(str)
    out["desc_len"] = desc_series.str.len().clip(0, 5000).astype(float)
    out["desc_word_count"] = desc_series.str.split().str.len().clip(0, 1000).astype(float)
    out["desc_exclamations"] = desc_series.str.count("!").clip(0, 30).astype(float)
    out["desc_upper_ratio"] = desc_series.apply(
        lambda s: sum(1 for c in s if c.isupper()) / max(len(s), 1)
    ).astype(float)
    low = desc_series.str.lower()
    for col, pat in KEYWORDS.items():
        out[col] = low.str.contains(pat, regex=True).astype(float)
    return out[BROWSER_FEATURES]


def load_sentiment_features(pet_ids: pd.Series) -> pd.DataFrame:
    sent_dir = DATA_DIR / "train_sentiment"
    scores = np.zeros(len(pet_ids), dtype=np.float64)
    mags = np.zeros(len(pet_ids), dtype=np.float64)
    has_sent = np.zeros(len(pet_ids), dtype=np.float64)
    if sent_dir.exists():
        for i, pid in enumerate(pet_ids.astype(str)):
            p = sent_dir / f"{pid}.json"
            if p.exists():
                try:
                    j = json.loads(p.read_text(encoding="utf-8"))
                    ds = j.get("documentSentiment", {})
                    scores[i] = float(ds.get("score", 0.0))
                    mags[i] = float(ds.get("magnitude", 0.0))
                    has_sent[i] = 1.0
                except Exception:
                    pass
    return pd.DataFrame({"sent_score": scores, "sent_mag": mags, "has_sent": has_sent})


def probs_to_expected_class(probs: np.ndarray) -> np.ndarray:
    classes = np.arange(5, dtype=np.float64)
    return probs @ classes


def apply_thresholds(pred_cont: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
    return np.digitize(pred_cont, np.sort(thresholds))


def optimize_qwk_thresholds(y_true: np.ndarray, pred_cont: np.ndarray) -> tuple[np.ndarray, float]:
    def loss_fn(t: np.ndarray) -> float:
        t_sorted = np.sort(t)
        return -cohen_kappa_score(y_true, apply_thresholds(pred_cont, t_sorted), weights="quadratic")

    init = np.array([1.2, 2.0, 2.6, 3.1], dtype=np.float64)
    res = minimize(loss_fn, init, method="Nelder-Mead", options={"maxiter": 400})
    best_t = np.sort(res.x)
    best_qwk = -float(res.fun)
    return best_t, best_qwk


def fit_temperature(logits: np.ndarray, y_true: np.ndarray) -> float:
    def nll(temp: float) -> float:
        p = softmax(logits / temp, axis=1)
        return log_loss(y_true, p, labels=[0, 1, 2, 3, 4])

    res = minimize_scalar(nll, bounds=(0.5, 3.0), method="bounded")
    return float(res.x)


def brier_multiclass(y_true: np.ndarray, probs: np.ndarray) -> float:
    oh = np.eye(5)[y_true]
    return float(np.mean(np.sum((probs - oh) ** 2, axis=1)))


def compute_care_cost_myr(row: pd.Series, expected_days: float) -> dict:
    days_capped = min(max(expected_days, 1.0), 120.0)
    is_cat = int(row["Type"]) == 2
    mat = int(row["MaturitySize"])
    if is_cat or mat == 1:
        daily_rate = 4.5
    elif mat == 2:
        daily_rate = 7.0
    else:
        daily_rate = 10.0

    food_boarding = round(days_capped * daily_rate, 0)
    vacc_cost = 0 if int(row["Vaccinated"]) == 1 else 45
    deworm_cost = 0 if int(row["Dewormed"]) == 1 else 20
    ster_cost = 0 if int(row["Sterilized"]) == 1 else (120 if is_cat else 180)
    health = int(row["Health"])
    vet_cost = 250 if health == 2 else (650 if health >= 3 else 0)
    total_myr = food_boarding + vacc_cost + deworm_cost + ster_cost + vet_cost
    return {
        "expected_days": round(expected_days, 1),
        "daily_rate_myr": daily_rate,
        "food_boarding_myr": food_boarding,
        "vaccination_myr": vacc_cost,
        "deworming_myr": deworm_cost,
        "sterilization_myr": ster_cost,
        "vet_buffer_myr": vet_cost,
        "total_myr": int(total_myr),
        "total_usd": round(total_myr / 4.45, 2),
    }


def evaluate_predictions(name: str, y_true: np.ndarray, probs: np.ndarray, thresholds: np.ndarray | None = None) -> dict:
    probs = np.clip(probs, 1e-7, 1.0 - 1e-7)
    probs = probs / probs.sum(axis=1, keepdims=True)
    ll = float(log_loss(y_true, probs, labels=[0, 1, 2, 3, 4]))
    brier = brier_multiclass(y_true, probs)
    pred_cont = probs_to_expected_class(probs)
    qwk_raw = float(cohen_kappa_score(y_true, np.rint(np.clip(pred_cont, 0, 4)).astype(int), weights="quadratic"))
    if thresholds is None:
        thresholds, qwk_opt = optimize_qwk_thresholds(y_true, pred_cont)
    else:
        qwk_opt = float(cohen_kappa_score(y_true, apply_thresholds(pred_cont, thresholds), weights="quadratic"))
    p4_auc = float(roc_auc_score((y_true == 4).astype(int), probs[:, 4]))
    p4_pr = float(average_precision_score((y_true == 4).astype(int), probs[:, 4]))
    slow_auc = float(roc_auc_score((y_true >= 3).astype(int), probs[:, 3] + probs[:, 4]))
    return {
        "name": name,
        "log_loss": round(ll, 4),
        "brier_score": round(brier, 4),
        "qwk_argmax_expected": round(qwk_raw, 4),
        "qwk_threshold_opt": round(qwk_opt, 4),
        "unadopted_c4_roc_auc": round(p4_auc, 4),
        "unadopted_c4_pr_auc": round(p4_pr, 4),
        "slow_c34_roc_auc": round(slow_auc, 4),
    }


def build_sample_pets(df: pd.DataFrame, probs: np.ndarray, breeds_map: dict, states_map: dict, colors_map: dict) -> list[dict]:
    """Select 24 diverse starter pets (preferring ones with local sample photos)."""
    from PIL import Image

    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    img_dir = DATA_DIR / "train_images"
    has_local_img = df["PetID"].astype(str).apply(lambda pid: (img_dir / f"{pid}-1.jpg").exists())
    cand_df = df[has_local_img].copy()
    cand_probs = probs[has_local_img.to_numpy()]
    cand_df["urgency_p4"] = cand_probs[:, 4]
    cand_df["expected_days"] = cand_probs @ EXPECTED_DAYS_BY_CLASS
    cand_df["risk_tier"] = pd.cut(cand_df["urgency_p4"], bins=[-1, 0.25, 0.42, 1.0], labels=["low", "medium", "high"])

    # Pick balanced mix of dogs/cats & risk tiers
    chosen_indices = []
    for t in [1, 2]:
        for tier in ["high", "medium", "low"]:
            sub = cand_df[(cand_df["Type"] == t) & (cand_df["risk_tier"] == tier)]
            if len(sub) > 0:
                chosen_indices.extend(sub.sort_values("urgency_p4", ascending=(tier == "high")).head(4).index.tolist())
    # Deduplicate and cap at 24
    chosen_indices = list(dict.fromkeys(chosen_indices))[:24]
    if len(chosen_indices) < 20:
        extra = [i for i in cand_df.sort_values("urgency_p4", ascending=False).index.tolist() if i not in chosen_indices]
        chosen_indices.extend(extra[: 24 - len(chosen_indices)])

    samples = []
    for idx_num, df_idx in enumerate(chosen_indices):
        row = df.loc[df_idx]
        pid = str(row["PetID"])
        src_img = img_dir / f"{pid}-1.jpg"
        dst_name = f"pet_{idx_num + 1:02d}.jpg"
        dst_img = SAMPLES_DIR / dst_name
        with Image.open(src_img) as im:
            im = im.convert("RGB")
            im.thumbnail((480, 480))
            im.save(dst_img, "JPEG", quality=82, optimize=True)

        p = probs[df_idx]
        exp_days = float(p @ EXPECTED_DAYS_BY_CLASS)
        care = compute_care_cost_myr(row, exp_days)
        raw_name = str(row["Name"]) if pd.notna(row["Name"]) and str(row["Name"]).strip() else ("Buddy" if int(row["Type"]) == 1 else "Milo")
        desc = str(row["Description"]) if pd.notna(row["Description"]) else ""
        desc = re.sub(r"\s+", " ", desc).strip()
        if len(desc) > 280:
            desc = desc[:277].rsplit(" ", 1)[0] + "..."

        samples.append(
            {
                "id": pid,
                "name": raw_name[:28],
                "image": f"./samples/{dst_name}",
                "species": "Dog" if int(row["Type"]) == 1 else "Cat",
                "breed_label": breeds_map.get(int(row["Breed1"]), "Mixed Breed"),
                "state_label": states_map.get(int(row["State"]), "Selangor"),
                "color_label": colors_map.get(int(row["Color1"]), "Brown"),
                "features": {
                    "Type": int(row["Type"]),
                    "Age": int(row["Age"]),
                    "Breed1": int(row["Breed1"]),
                    "Breed2": int(row["Breed2"]),
                    "Gender": int(row["Gender"]),
                    "Color1": int(row["Color1"]),
                    "Color2": int(row["Color2"]),
                    "Color3": int(row["Color3"]),
                    "MaturitySize": int(row["MaturitySize"]),
                    "FurLength": int(row["FurLength"]),
                    "Vaccinated": int(row["Vaccinated"]),
                    "Dewormed": int(row["Dewormed"]),
                    "Sterilized": int(row["Sterilized"]),
                    "Health": int(row["Health"]),
                    "Quantity": int(row["Quantity"]),
                    "Fee": int(row["Fee"]),
                    "State": int(row["State"]),
                    "VideoAmt": int(row["VideoAmt"]),
                    "PhotoAmt": int(row["PhotoAmt"]),
                    "Description": desc,
                },
                "true_adoption_speed": int(row["AdoptionSpeed"]),
                "oof_urgency_p4": round(float(p[4]), 4),
                "care_cost": care,
            }
        )
    return samples


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(DATA_DIR / "train" / "train.csv")
    y = df["AdoptionSpeed"].to_numpy(dtype=np.int32)
    groups = df["RescuerID"].astype(str).to_numpy()

    # Load label lookup CSVs (handle filename capitalization variants)
    def load_label_csv(candidates: list[str], key_col: str, val_col: str) -> dict[int, str]:
        for c in candidates:
            p = DATA_DIR / c
            if p.exists():
                t = pd.read_csv(p)
                return {int(r[key_col]): str(r[val_col]) for _, r in t.iterrows()}
        return {}

    breeds_map = load_label_csv(["BreedLabels.csv", "breed_labels.csv"], "BreedID", "BreedName")
    states_map = load_label_csv(["StateLabels.csv", "state_labels.csv"], "StateID", "StateName")
    colors_map = load_label_csv(["ColorLabels.csv", "color_labels.csv"], "ColorID", "ColorName")

    X_browser_df = build_browser_features(df)
    X_browser = X_browser_df.to_numpy(dtype=np.float64)

    # Full feature ablation: add sentiment JSONs + OOF TF-IDF Ridge meta features
    sent_df = load_sentiment_features(df["PetID"])
    desc_text = df["Description"].fillna("").astype(str).tolist()
    print(f"[data] Adoption rows={len(df)}, unique RescuerID={df['RescuerID'].nunique()}, sentiment_matched={int(sent_df['has_sent'].sum())}")

    sgkf = StratifiedGroupKFold(n_splits=5)
    splits = list(sgkf.split(X_browser, y, groups))

    # 1. Class-prior baseline
    oof_prior = np.zeros((len(df), 5), dtype=np.float64)
    for tr_idx, va_idx in splits:
        priors = np.bincount(y[tr_idx], minlength=5) / len(tr_idx)
        oof_prior[va_idx] = priors

    # 2. Multinomial Logistic Regression
    oof_lr = np.zeros((len(df), 5), dtype=np.float64)
    for tr_idx, va_idx in splits:
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500, C=0.5))
        clf.fit(X_browser[tr_idx], y[tr_idx])
        oof_lr[va_idx] = clf.predict_proba(X_browser[va_idx])

    # 3. Compact LightGBM (Browser-deployable features — exported to TS!)
    lgb_params = {
        "objective": "multiclass",
        "num_class": 5,
        "metric": "multi_logloss",
        "learning_rate": 0.05,
        "num_leaves": 15,
        "max_depth": 4,
        "min_child_samples": 50,
        "subsample": 0.85,
        "colsample_bytree": 0.85,
        "reg_alpha": 1.0,
        "reg_lambda": 2.0,
        "seed": 42,
        "verbose": -1,
        "n_jobs": -1,
    }
    n_rounds = 140
    oof_lgb_logits = np.zeros((len(df), 5), dtype=np.float64)
    for tr_idx, va_idx in splits:
        dtr = lgb.Dataset(X_browser[tr_idx], label=y[tr_idx], feature_name=BROWSER_FEATURES)
        dva = lgb.Dataset(X_browser[va_idx], label=y[va_idx], feature_name=BROWSER_FEATURES, reference=dtr)
        b = lgb.train(lgb_params, dtr, num_boost_round=n_rounds, valid_sets=[dva])
        oof_lgb_logits[va_idx] = b.predict(X_browser[va_idx], raw_score=True)

    oof_lgb_raw = softmax(oof_lgb_logits, axis=1)
    best_temp = fit_temperature(oof_lgb_logits, y)
    oof_lgb_cal = softmax(oof_lgb_logits / best_temp, axis=1)
    brier_before = brier_multiclass(y, oof_lgb_raw)
    brier_after = brier_multiclass(y, oof_lgb_cal)

    # 4. Full-feature LightGBM (adds Google NLP sentiment + INNER-OOF TF-IDF Ridge signal — zero target leakage!)
    from sklearn.model_selection import cross_val_predict

    oof_lgb_full = np.zeros((len(df), 5), dtype=np.float64)
    for tr_idx, va_idx in splits:
        vec = TfidfVectorizer(max_features=4000, ngram_range=(1, 2), min_df=5, sublinear_tf=True)
        X_tr_txt = vec.fit_transform([desc_text[i] for i in tr_idx])
        X_va_txt = vec.transform([desc_text[i] for i in va_idx])

        rg = Ridge(alpha=10.0)
        tr_tfidf_pred = cross_val_predict(rg, X_tr_txt, y[tr_idx].astype(np.float64), cv=5).reshape(-1, 1)
        rg.fit(X_tr_txt, y[tr_idx].astype(np.float64))
        va_tfidf_pred = rg.predict(X_va_txt).reshape(-1, 1)

        rg4 = Ridge(alpha=10.0)
        tr_tfidf_c4 = cross_val_predict(rg4, X_tr_txt, (y[tr_idx] == 4).astype(np.float64), cv=5).reshape(-1, 1)
        rg4.fit(X_tr_txt, (y[tr_idx] == 4).astype(np.float64))
        va_tfidf_c4 = rg4.predict(X_va_txt).reshape(-1, 1)

        X_tr_f = np.hstack([X_browser[tr_idx], sent_df.iloc[tr_idx].to_numpy(), tr_tfidf_pred, tr_tfidf_c4])
        X_va_f = np.hstack([X_browser[va_idx], sent_df.iloc[va_idx].to_numpy(), va_tfidf_pred, va_tfidf_c4])
        dtr = lgb.Dataset(X_tr_f, label=y[tr_idx])
        dva = lgb.Dataset(X_va_f, label=y[va_idx], reference=dtr)
        b = lgb.train(lgb_params, dtr, num_boost_round=160, valid_sets=[dva])
        oof_lgb_full[va_idx] = b.predict(X_va_f)

    # 5. Optional XGBoost comparison (same GroupKFold)
    extra_models = []
    try:
        import xgboost as xgb

        oof_xgb = np.zeros((len(df), 5), dtype=np.float64)
        for tr_idx, va_idx in splits:
            model = xgb.XGBClassifier(
                n_estimators=160,
                max_depth=4,
                learning_rate=0.05,
                subsample=0.85,
                colsample_bytree=0.85,
                reg_alpha=1.0,
                reg_lambda=2.0,
                objective="multi:softprob",
                num_class=5,
                eval_metric="mlogloss",
                tree_method="hist",
                random_state=42,
                n_jobs=-1,
            )
            model.fit(X_browser[tr_idx], y[tr_idx])
            oof_xgb[va_idx] = model.predict_proba(X_browser[va_idx])
        extra_models.append(evaluate_predictions("XGBoost (Browser Features)", y, oof_xgb))
    except Exception as e:
        print(f"[warn] XGBoost skipped: {e}")

    # 6. Leakage Audit: naive random StratifiedKFold (NOT used for model selection!)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_naive = np.zeros((len(df), 5), dtype=np.float64)
    for tr_idx, va_idx in skf.split(X_browser, y):
        dtr = lgb.Dataset(X_browser[tr_idx], label=y[tr_idx])
        b = lgb.train(lgb_params, dtr, num_boost_round=n_rounds)
        oof_naive[va_idx] = b.predict(X_browser[va_idx])
    naive_metrics = evaluate_predictions("LEAKY Random StratifiedKFold (Audit)", y, oof_naive)

    # Collect model table
    models_table = [
        evaluate_predictions("Class-Prior Baseline", y, oof_prior),
        evaluate_predictions("Multinomial Logistic Reg", y, oof_lr),
        evaluate_predictions("LightGBM Browser (Raw)", y, oof_lgb_raw),
        evaluate_predictions("LightGBM Browser (Temp-Calibrated)", y, oof_lgb_cal),
        evaluate_predictions("LightGBM Full (+Sentiment+TF-IDF)", y, oof_lgb_full),
        *extra_models,
    ]

    # Calibration curve (reliability bins for High-Risk P(Speed==4))
    p4_true = (y == 4).astype(int)
    p4_pred = oof_lgb_cal[:, 4]
    bins = np.linspace(0.0, 1.0, 11)
    cal_bins = []
    for i in range(10):
        mask = (p4_pred >= bins[i]) & (p4_pred < bins[i + 1] + (1e-9 if i == 9 else 0.0))
        if mask.sum() > 0:
            cal_bins.append(
                {
                    "bin_center": round(float((bins[i] + bins[i + 1]) / 2), 2),
                    "mean_pred": round(float(p4_pred[mask].mean()), 4),
                    "empirical_rate": round(float(p4_true[mask].mean()), 4),
                    "count": int(mask.sum()),
                }
            )

    # Subgroup error analysis
    subgroups = []
    sg_defs = [
        ("Dogs", df["Type"] == 1),
        ("Cats", df["Type"] == 2),
        ("Senior (Age >= 36m)", df["Age"] >= 36),
        ("Baby (Age <= 3m)", df["Age"] <= 3),
        ("Injured (Health >= 2)", df["Health"] >= 2),
        ("Dark Coat (Black/Brown)", df["Color1"].isin([1, 2])),
        ("No Photos (PhotoAmt == 0)", df["PhotoAmt"] == 0),
        ("Short Bio (< 30 chars)", df["Description"].fillna("").str.len() < 30),
    ]
    for label, mask_s in sg_defs:
        m = mask_s.to_numpy()
        if m.sum() >= 20:
            subgroups.append(
                {
                    "subgroup": label,
                    "count": int(m.sum()),
                    "actual_unadopted_rate": round(float(p4_true[m].mean()), 4),
                    "pred_unadopted_rate": round(float(p4_pred[m].mean()), 4),
                    "calibration_gap": round(float(p4_pred[m].mean() - p4_true[m].mean()), 4),
                    "roc_auc_c4": round(float(roc_auc_score(p4_true[m], p4_pred[m])), 4) if len(np.unique(p4_true[m])) > 1 else None,
                    "log_loss": round(float(log_loss(y[m], oof_lgb_cal[m], labels=[0, 1, 2, 3, 4])), 4),
                }
            )

    # Fit final compact browser-feature model on full training set
    dfull = lgb.Dataset(X_browser, label=y, feature_name=BROWSER_FEATURES)
    final_booster = lgb.train(lgb_params, dfull, num_boost_round=n_rounds)

    gain_imp = final_booster.feature_importance(importance_type="gain")
    gain_sum = max(float(gain_imp.sum()), 1e-9)
    feature_importance = sorted(
        [
            {"feature": f, "gain_pct": round(float(g / gain_sum * 100), 2)}
            for f, g in zip(BROWSER_FEATURES, gain_imp)
        ],
        key=lambda d: d["gain_pct"],
        reverse=True,
    )

    # Build top Breed/State dropdown lists for the browser UI
    top_breeds = (
        df["Breed1"].value_counts().head(25).index.astype(int).tolist()
    )
    breed_options = [{"id": b, "label": breeds_map.get(b, f"Breed {b}"), "species": "mixed"} for b in top_breeds if b in breeds_map]
    state_options = [{"id": sid, "label": sname} for sid, sname in sorted(states_map.items())]

    ref_indices = np.linspace(0, len(df) - 1, 20, dtype=int)
    X_ref = X_browser[ref_indices]
    model_json = export_lgbm_compact(
        final_booster,
        BROWSER_FEATURES,
        num_class=5,
        X_verify=X_ref,
        extra={
            "temperature": round(best_temp, 6),
            "expected_days_by_class": EXPECTED_DAYS_BY_CLASS.tolist(),
            "feature_importance": feature_importance[:15],
            "breed_options": breed_options,
            "state_options": state_options,
            "cost_priors_myr": {
                "daily_cat_small": 4.5,
                "daily_med_dog": 7.0,
                "daily_large_dog": 10.0,
                "max_days_cap": 120,
                "vaccination": 45,
                "deworming": 20,
                "sterilization_cat": 120,
                "sterilization_dog": 180,
                "vet_minor_injury": 250,
                "vet_serious_injury": 650,
                "myr_per_usd": 4.45,
            },
        },
    )
    model_path = MODELS_DIR / "adoption_urgency_model.json"
    model_path.write_text(json.dumps(model_json, separators=(",", ":")), encoding="utf-8")

    ref_logits = final_booster.predict(X_ref, raw_score=True)
    ref_probs = softmax(ref_logits / best_temp, axis=1)
    ref_payload = {
        "feature_names": BROWSER_FEATURES,
        "temperature": round(best_temp, 6),
        "rows": [
            {
                "features": [round(float(v), 6) for v in X_ref[i]],
                "expected_probs": [float(v) for v in ref_probs[i]],
            }
            for i in range(len(ref_indices))
        ],
    }
    (MODELS_DIR / "adoption_parity_ref.json").write_text(json.dumps(ref_payload, indent=2), encoding="utf-8")

    # Build 24 curated starter-dataset sample pets for the UI gallery
    samples = build_sample_pets(df, oof_lgb_cal, breeds_map, states_map, colors_map)
    (SAMPLES_DIR / "sample_pets.json").write_text(json.dumps(samples, indent=2), encoding="utf-8")

    metrics = {
        "dataset": {
            "name": "PetFinder.my Adoption Prediction (Starter Dataset)",
            "rows": int(len(df)),
            "unique_rescuers": int(df["RescuerID"].nunique()),
            "class_counts": {str(k): int(v) for k, v in df["AdoptionSpeed"].value_counts().sort_index().items()},
            "cv_scheme": "5-fold StratifiedGroupKFold grouped by RescuerID",
            "sentiment_files_used": int(sent_df["has_sent"].sum()),
        },
        "models": models_table,
        "leakage_audit": {
            "leaky_random_kfold": naive_metrics,
            "honest_rescuer_group_kfold": models_table[2],
            "log_loss_optimism_gap": round(models_table[2]["log_loss"] - naive_metrics["log_loss"], 4),
            "c4_auc_optimism_gap": round(naive_metrics["unadopted_c4_roc_auc"] - models_table[2]["unadopted_c4_roc_auc"], 4),
        },
        "calibration": {
            "temperature": round(best_temp, 4),
            "brier_before": round(brier_before, 4),
            "brier_after": round(brier_after, 4),
            "bins_c4": cal_bins,
        },
        "subgroups": subgroups,
        "feature_importance": feature_importance[:15],
        "artifact": {
            "path": "artifacts/models/adoption_urgency_model.json",
            "size_kb": round(model_path.stat().st_size / 1024, 1),
            "num_trees": model_json["num_trees"],
            "python_export_max_raw_diff": model_json["python_export_max_raw_diff"],
            "sample_pets_exported": len(samples),
        },
    }
    (ART_DIR / "adoption_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print("=== Model 2: Adoption-Urgency Survival (5-fold RescuerID GroupKFold) ===")
    for m in models_table:
        print(
            f"  {m['name']:34s} | LL={m['log_loss']:.4f} | Brier={m['brier_score']:.4f} | "
            f"QWK={m['qwk_threshold_opt']:.4f} | C4-AUC={m['unadopted_c4_roc_auc']:.4f} | C34-AUC={m['slow_c34_roc_auc']:.4f}"
        )
    print(f"  LEAKAGE AUDIT (Random KFold):      | LL={naive_metrics['log_loss']:.4f} | C4-AUC={naive_metrics['unadopted_c4_roc_auc']:.4f} (gap={metrics['leakage_audit']['c4_auc_optimism_gap']:+.4f} AUC!)")
    print(f"  Temp-scaling T={best_temp:.3f}, Brier {brier_before:.4f} -> {brier_after:.4f}")
    print(f"  Exported {model_path.name}: {metrics['artifact']['size_kb']} KB ({len(samples)} sample pets)")


if __name__ == "__main__":
    main()
