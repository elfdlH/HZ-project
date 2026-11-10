import numpy as np, pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from lightgbm import LGBMClassifier
from kit.data import SUBMISSIONS, TARGET, load_train, load_test

def prepare_features(df):
    df = df.copy()
    
    # 1. L'âge de la voiture
    df["age"] = 2026 - df["reg_year"]
    
    # 2. Le prix par rapport au kilométrage (un prix bas pour un gros km est suspect)
    df["prix_par_km"] = df["price_mad"] / (df["km"] + 1)
    
    # 3. Le nombre total d'options (on somme toutes les colonnes qui commencent par 'opt_')
    opt_cols = [c for c in df.columns if c.startswith('opt_')]
    df["total_options"] = df[opt_cols].sum(axis=1)
    
    # 4. Remplacer les valeurs manquantes du texte par "Inconnu" pour LightGBM
    # (LightGBM gère les NA numériques tout seul, mais on aide pour le texte)
    cat_cols = ["make", "model", "gearbox", "fuel", "body_type", "color", "city", "seller_type"]
    for col in cat_cols:
        df[col] = df[col].fillna("Inconnu")
        
    return df

train, test = load_train(), load_test()
train = prepare_features(train)
test = prepare_features(test)

# On ajoute nos nouvelles variables à la liste
NUMERIC = ["reg_year", "km", "engine_l", "price_mad", "seats", "doors", "post_month", "age", "prix_par_km", "total_options"]
CATEGORICAL = ["make", "model", "gearbox", "fuel", "body_type", "color", "city", "seller_type"]

cols = NUMERIC + CATEGORICAL
X, y = train[cols], train[TARGET]

# Le Pipeline
model = Pipeline([
    ("prep", ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL)],
                               remainder="passthrough")),
    # On augmente le nombre d'arbres à 500 pour qu'il apprenne plus finement
    ("clf", LGBMClassifier(random_state=42, n_estimators=500, learning_rate=0.03)),
])

print("Calcul du score de validation... (patientez)")
cv = -cross_val_score(model, X, y, cv=5, scoring="neg_log_loss")
print(f"Score Log-Loss (validation) : {cv.mean():.4f} (+/- {cv.std():.4f})")

print("Entraînement final...")
model.fit(X, y)

print("Prédictions en cours...")
p = model.predict_proba(test[cols])[:, 1]
p = np.clip(p, 0.01, 0.99)

SUBMISSIONS.mkdir(exist_ok=True)
out = SUBMISSIONS / "submission_m1_v2.csv"
pd.DataFrame({"id": test.id, TARGET: p}).to_csv(out, index=False)

print(f"Fichier créé : {out}")