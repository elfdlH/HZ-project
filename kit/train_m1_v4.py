"""Milestone 1, version 4: LightGBM with Tabular + Text data (TF-IDF)."""
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from kit.data import SUBMISSIONS, TARGET, load_train, load_test

REF_YEAR = 2026
N_FOLDS = 5
SEEDS = [0, 1, 2]
CLIP = (0.02, 0.98)

train, test = load_train(), load_test()
y = train[TARGET].values
n_train = len(train)

# 1. Traitement du texte (TF-IDF)
# On combine le titre et la description
train_text = train["title"].fillna("") + " " + train["description"].fillna("")
test_text = test["title"].fillna("") + " " + test["description"].fillna("")

# On crée le vectoriseur (max 1000 mots pour ne pas surcharger le modèle)
tfidf = TfidfVectorizer(max_features=1000, stop_words=['le', 'la', 'les', 'de', 'des', 'un', 'une', 'et'])
X_train_text = tfidf.fit_transform(train_text)
X_test_text = tfidf.transform(test_text)

# 2. Traitement des données tabulaires (comme la v3)
df = pd.concat([train.drop(columns=[TARGET]), test], ignore_index=True)
df["age"] = REF_YEAR - df["reg_year"]
df["km_per_year"] = df["km"] / (df["age"].clip(lower=0) + 1)
df["log_price"] = np.log1p(df["price_mad"])
opt_cols = [c for c in df.columns if c.startswith("opt_")]
df["n_options"] = df[opt_cols].sum(axis=1)

df["mm"] = df["make"].astype(str) + "|" + df["model"].astype(str)
for key, name in [("mm", "mm"), (["mm", "reg_year"], "mmy")]:
    g = df.groupby(key)
    df[f"price_ratio_{name}"] = df["price_mad"] / g["price_mad"].transform("median")

cat_cols = ["make", "model", "gearbox", "fuel", "body_type", "color", "city", "seller_type", "quartier"]
for c in cat_cols:
    df[c] = df[c].astype("category")

drop = ["id", "title", "description", "image_files", "buyer_rating", "seller_id", "mm", "price_mad"]
X_tab = df.drop(columns=drop)
X_tr_tab, X_te_tab = X_tab.iloc[:n_train], X_tab.iloc[n_train:]

# 3. Validation
groups = train["seller_id"].fillna(train["id"]).astype(str)
splits = list(StratifiedGroupKFold(N_FOLDS, shuffle=True, random_state=0).split(X_tr_tab, y, groups))

# 4. Modèle LightGBM (qui accepte les matrices creuses du texte)
params = dict(
    objective="binary", learning_rate=0.02, n_estimators=3000,
    num_leaves=31, min_child_samples=50, subsample=0.8, subsample_freq=1,
    colsample_bytree=0.6, reg_lambda=5.0, verbose=-1, n_jobs=-1
)

oof = np.zeros(n_train)
pred_te = np.zeros(len(test))

for seed in SEEDS:
    for k, (tr, va) in enumerate(splits):
        m = lgb.LGBMClassifier(**params, random_state=seed)
        
        # On assemble le tableau et le texte pour l'entraînement
        X_tr_final = pd.concat([X_tr_tab.iloc[tr].reset_index(drop=True), 
                                pd.DataFrame(X_train_text[tr].toarray())], axis=1)
        X_va_final = pd.concat([X_tr_tab.iloc[va].reset_index(drop=True), 
                                pd.DataFrame(X_train_text[va].toarray())], axis=1)
        
        m.fit(X_tr_final, y[tr], eval_set=[(X_va_final, y[va])], eval_metric="binary_logloss",
              callbacks=[lgb.early_stopping(100, verbose=False)])
        
        oof[va] += m.predict_proba(X_va_final)[:, 1] / len(SEEDS)
        
        # Prédiction sur le test
        X_te_final = pd.concat([X_te_tab.reset_index(drop=True), 
                                pd.DataFrame(X_test_text.toarray())], axis=1)
        pred_te += m.predict_proba(X_te_final)[:, 1] / (len(SEEDS) * N_FOLDS)

oof = np.clip(oof, *CLIP)
cv = log_loss(y, oof)
print(f"CV log-loss v4 (avec texte) : {cv:.4f}")

SUBMISSIONS.mkdir(exist_ok=True)
out = SUBMISSIONS / "submission_m1_v4.csv"
pd.DataFrame({"id": test["id"], TARGET: np.clip(pred_te, *CLIP)}).to_csv(out, index=False)
print(f"Fichier créé : {out}")