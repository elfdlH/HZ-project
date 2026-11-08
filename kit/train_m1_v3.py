"""Milestone 1, version 3: LightGBM with native categoricals, market-relative price features,
early stopping inside a cross-validation and seed averaging.

Usage (from the repository root):  uv run python -m kit.train_m1_v3
Writes submissions/submission_m1_v3.csv and appends one line to reports/experiments.csv
(a log of what we tried: useful for the 2-page report).

Rules we follow:
  - no buyer_rating: it is filled in AFTER the sale (leakage, unavailable when the ad is posted);
  - no text / photo model (not needed for M1), only cheap metadata (lengths, number of photos);
  - no external data.
"""
import sys
from datetime import date

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from kit.data import ROOT, SUBMISSIONS, TARGET, load_test, load_train

REF_YEAR = 2026        # only used to build the car's age; any constant would give the same trees
N_FOLDS = 5
SEEDS = [0, 1, 2]      # the test prediction is averaged over seeds
CLIP = (0.02, 0.98)    # never submit extreme probabilities
NAME = "m1_v3_lgbm_native_cat"

train, test = load_train(), load_test()
y = train[TARGET].values
n_train = len(train)

# ------------------------------------------------------------------ diagnostics (go in the report)
print(f"train {train.shape}, test {test.shape}, sale rate {y.mean():.3f}")
rating_known = train["buyer_rating"].notna()
print(f"buyer_rating known: {rating_known.mean():.1%} of train | sale rate when known "
      f"{y[rating_known].mean():.2f}, when missing {y[~rating_known].mean():.2f}  -> LEAKAGE, not used")
overlap = test["seller_id"].isin(train["seller_id"]).mean()
print(f"share of test ads whose seller_id also appears in train: {overlap:.1%}")
print("post_month, train vs test (share):")
print(pd.concat([train["post_month"].value_counts(normalize=True).sort_index().rename("train"),
                 test["post_month"].value_counts(normalize=True).sort_index().rename("test")], axis=1).round(3))

# ------------------------------------------------------------------ features
df = pd.concat([train.drop(columns=[TARGET]), test], ignore_index=True)

df["age"] = REF_YEAR - df["reg_year"]
df["km_per_year"] = df["km"] / (df["age"].clip(lower=0) + 1)
df["log_price"] = np.log1p(df["price_mad"])
df["n_missing"] = df[["make", "model", "price_mad", "km", "color", "reg_year", "engine_l"]].isna().sum(axis=1)

opt_cols = [c for c in df.columns if c.startswith("opt_")]
df["n_options"] = df[opt_cols].sum(axis=1)

# cheap metadata (not a text / image model)
df["title_len"] = df["title"].fillna("").str.len()
df["desc_len"] = df["description"].fillna("").str.len()
df["n_images"] = df["image_files"].fillna("").apply(lambda s: len([p for p in s.split(";") if p]))

# Is the ad priced above or below similar cars? (features only, no label involved)
df["mm"] = df["make"].astype(str) + "|" + df["model"].astype(str)
df.loc[df["make"].isna() | df["model"].isna(), "mm"] = np.nan
for key, name in [("mm", "mm"), (["mm", "reg_year"], "mmy")]:
    g = df.groupby(key)
    df[f"price_ratio_{name}"] = df["price_mad"] / g["price_mad"].transform("median")
    df[f"km_ratio_{name}"] = df["km"] / g["km"].transform("median")
df["price_pct_in_model"] = df.groupby("mm")["price_mad"].rank(pct=True)
df["seller_n_ads"] = df.groupby("seller_id")["id"].transform("count")
df["seller_med_price_ratio"] = df.groupby("seller_id")["price_ratio_mm"].transform("median")

cat_cols = ["make", "model", "gearbox", "fuel", "body_type", "color", "city", "seller_type", "quartier"]
for c in cat_cols:
    df[c] = df[c].astype("category")     # LightGBM handles categories natively: no one-hot

drop = ["id", "title", "description", "image_files", "buyer_rating", "seller_id", "mm"]
X = df.drop(columns=drop)
X_tr, X_te = X.iloc[:n_train], X.iloc[n_train:]
print(f"{X.shape[1]} features")

# ------------------------------------------------------------------ validation scheme
# If test sellers are mostly unseen in train, validate with groups = seller_id to mimic that.
if overlap < 0.5:
    groups = train["seller_id"].fillna(train["id"]).astype(str)
    splits = list(StratifiedGroupKFold(N_FOLDS, shuffle=True, random_state=0).split(X_tr, y, groups))
    print("CV: StratifiedGroupKFold on seller_id")
else:
    splits = list(StratifiedKFold(N_FOLDS, shuffle=True, random_state=0).split(X_tr, y))
    print("CV: StratifiedKFold (shuffled)")

# ------------------------------------------------------------------ model
params = dict(
    objective="binary", learning_rate=0.02, n_estimators=5000,
    num_leaves=15, min_child_samples=100, subsample=0.8, subsample_freq=1,
    colsample_bytree=0.6, reg_lambda=5.0, cat_smooth=50, min_data_per_group=100,
    verbose=-1, n_jobs=-1,
)

oof = np.zeros(n_train)
pred_te = np.zeros(len(test))
for seed in SEEDS:
    for k, (tr, va) in enumerate(splits):
        m = lgb.LGBMClassifier(**params, random_state=seed)
        m.fit(X_tr.iloc[tr], y[tr], eval_set=[(X_tr.iloc[va], y[va])], eval_metric="binary_logloss",
              callbacks=[lgb.early_stopping(150, verbose=False)])
        oof[va] += m.predict_proba(X_tr.iloc[va])[:, 1] / len(SEEDS)
        pred_te += m.predict_proba(X_te)[:, 1] / (len(SEEDS) * N_FOLDS)
        if seed == SEEDS[0]:
            print(f"  fold {k}: {log_loss(y[va], oof[va] * len(SEEDS)):.4f}  ({m.best_iteration_} trees)")

oof = np.clip(oof, *CLIP)
cv = log_loss(y, oof)
print(f"\nCV log-loss: {cv:.4f}   (constant 'base rate' predictor: {log_loss(y, np.full(n_train, y.mean())):.4f})")
imp = pd.Series(m.booster_.feature_importance("gain"), index=X.columns).sort_values(ascending=False)
print("\nTop features (gain):\n", (imp / imp.sum()).head(12).round(3))

# ------------------------------------------------------------------ outputs
SUBMISSIONS.mkdir(exist_ok=True)
out = SUBMISSIONS / "submission_m1_v3.csv"
pd.DataFrame({"id": test["id"], TARGET: np.clip(pred_te, *CLIP)}).to_csv(out, index=False)
print(f"\nwritten {out}  (check it: just check {out.relative_to(ROOT).as_posix()})")

log = ROOT / "reports" / "experiments.csv"
log.parent.mkdir(exist_ok=True)
row = pd.DataFrame([{"date": date.today(), "name": NAME, "cv_logloss": round(cv, 4),
                     "n_features": X.shape[1], "public_score": ""}])
row.to_csv(log, mode="a", header=not log.exists(), index=False)
print(f"logged in {log} (fill in public_score after submitting)")