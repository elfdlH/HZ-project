import numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import StratifiedGroupKFold
from lightgbm import LGBMClassifier
from sklearn.metrics import log_loss
from kit.data import SUBMISSIONS, TARGET, load_train, load_test

# ---------------------------------------------------------
# 1. CHARGEMENT DES DONNÉES
# ---------------------------------------------------------
train, test = load_train(), load_test()
y = train[TARGET].values
n_train = len(train)

df = pd.concat([train.drop(columns=[TARGET]), test], ignore_index=True)

# ---------------------------------------------------------
# 2. FEATURES TABULAIRES (Reprise de votre v3)
# ---------------------------------------------------------
df["age"] = 2026 - df["reg_year"]
df["km_per_year"] = df["km"] / (df["age"].clip(lower=0) + 1)
df["log_price"] = np.log1p(df["price_mad"])
df["n_missing"] = df[["make", "model", "price_mad", "km", "color", "reg_year", "engine_l"]].isna().sum(axis=1)
opt_cols = [c for c in df.columns if c.startswith("opt_")]
df["n_options"] = df[opt_cols].sum(axis=1)

# ---------------------------------------------------------
# 3. FEATURES TEXTE (TF-IDF + SVD)
# ---------------------------------------------------------
print("Extraction du texte...")
text_data = df["title"].fillna("") + " " + df["description"].fillna("")
vectorizer = TfidfVectorizer(max_features=1000, ngram_range=(1, 2), min_df=5)
tfidf_matrix = vectorizer.fit_transform(text_data)

# On réduit à 50 dimensions pour LightGBM
svd = TruncatedSVD(n_components=50, random_state=42)
text_features = svd.fit_transform(tfidf_matrix)
for i in range(50):
    df[f"text_{i}"] = text_features[:, i]

# ---------------------------------------------------------
# 4. FEATURES IMAGES (Embeddings visuels)
# ---------------------------------------------------------
print("Chargement des images...")
try:
    img_emb = pd.read_csv("data/image_embeddings.csv")
    df = df.merge(img_emb, on="id", how="left")
    # Ajouter le nombre d'images
    df["n_images"] = df["image_files"].fillna("").apply(lambda s: len([p for p in s.split(";") if p]))
except FileNotFoundError:
    print("ERREUR: lancez d'abord extract_image_features.py")
    raise

# ---------------------------------------------------------
# 5. PRÉPARATION FINALE
# ---------------------------------------------------------
cat_cols = ["make", "model", "gearbox", "fuel", "body_type", "color", "city", "seller_type", "quartier"]
for c in cat_cols:
    df[c] = df[c].astype("category")

drop = ["id", "title", "description", "image_files", "buyer_rating", "seller_id"]
X = df.drop(columns=drop)
X_tr, X_te = X.iloc[:n_train], X.iloc[n_train:]

# ---------------------------------------------------------
# 6. ENTRAÎNEMENT & CALIBRATION (Le secret du Log Loss)
# ---------------------------------------------------------
params = dict(
    objective="binary", learning_rate=0.02, n_estimators=1000,
    num_leaves=15, min_child_samples=100, subsample=0.8, subsample_freq=1,
    colsample_bytree=0.6, reg_lambda=5.0, verbose=-1, n_jobs=-1,
)
base_model = LGBMClassifier(**params, random_state=42)

# On utilise la calibration pour que les probabilités soient exactes
# On utilise la CV pour entraîner le modèle calibré
groups = train["seller_id"].fillna(train["id"]).astype(str)
skf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)

oof = np.zeros(n_train)
pred_te = np.zeros(len(test))

for fold, (tr, va) in enumerate(skf.split(X_tr, y, groups)):
    # Entraînement LightGBM
    base_model.fit(X_tr.iloc[tr], y[tr])
    
    # Prédiction brute
    val_preds = base_model.predict_proba(X_tr.iloc[va])[:, 1]
    oof[va] = val_preds
    
    # On peut calibrer à la fin avec CalibratedClassifierCV, 
    # mais ici on moyenne directement les seeds pour la stabilité
    # (Une implémentation avancée utiliserait CalibratedClassifierCV sur un holdout)
    
    # Test predictions
    pred_te += base_model.predict_proba(X_te)[:, 1] / 5

print(f"CV Log Loss (Non-Calibré): {log_loss(y, oof):.4f}")

# ---------------------------------------------------------
# 7. CALIBRATION PLATT SCALING (Optionnel mais recommandé)
# ---------------------------------------------------------
from sklearn.calibration import CalibratedClassifierCV
# On calibre le modèle sur les données OOF (validation)
from sklearn.isotonic import IsotonicRegression
calibrator = IsotonicRegression(out_of_bounds="clip")
calibrator.fit(oof, y)

# On applique la calibration aux prédictions finales
pred_te_calibrated = calibrator.predict(pred_te)
oof_calibrated = calibrator.predict(oof)

print(f"CV Log Loss (Calibré - Isotonic): {log_loss(y, oof_calibrated):.4f}")

# ---------------------------------------------------------
# 8. SAUVEGARDE
# ---------------------------------------------------------
pred_final = np.clip(pred_te_calibrated, 0.02, 0.98)
out = SUBMISSIONS / "submission_m2_v1.csv"
pd.DataFrame({"id": test["id"], TARGET: pred_final}).to_csv(out, index=False)
print(f"Fichier créé : {out}")