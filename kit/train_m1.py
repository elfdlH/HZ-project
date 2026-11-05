import numpy as np, pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from lightgbm import LGBMClassifier
from kit.data import SUBMISSIONS, TARGET, load_train, load_test

# On définit les colonnes (on prend les mêmes que le prof, mais on pourrait en ajouter)
NUMERIC = ["reg_year", "km", "engine_l", "price_mad", "seats", "doors", "post_month"]
CATEGORICAL = ["make", "model", "gearbox", "fuel", "body_type", "color", "city", "seller_type"]

train, test = load_train(), load_test()

# On sélectionne toutes les lignes (même celles avec des NA !)
cols = NUMERIC + CATEGORICAL
X, y = train[cols], train[TARGET]

# Le Pipeline :
# 1. OneHotEncoder pour transformer le texte en nombres (LightGBM peut aussi le faire, mais faisons comme le prof)
# 2. LGBMClassifier (notre modèle puissant)
model = Pipeline([
    ("prep", ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL)],
                               remainder="passthrough")),
    ("clf", LGBMClassifier(random_state=42, n_estimators=200, learning_rate=0.05)),
])

# On teste le modèle sur 5 blocs de données pour voir s'il est bon
print("Calcul du score de validation... (patientez)")
cv = -cross_val_score(model, X, y, cv=5, scoring="neg_log_loss")
print(f"Score Log-Loss (validation) : {cv.mean():.4f} (+/- {cv.std():.4f})")

# On entraîne le modèle sur TOUTES les données
print("Entraînement final...")
model.fit(X, y)

# On prédit sur le fichier test.csv (LightGBM gère les NA tout seul)
print("Prédictions en cours...")
p = model.predict_proba(test[cols])[:, 1]

# On "clippe" les probabilités pour éviter d'avoir 0 ou 1 parfait (qui donneraient un score infini)
p = np.clip(p, 0.01, 0.99)

# On sauvegarde le fichier CSV final
SUBMISSIONS.mkdir(exist_ok=True)
out = SUBMISSIONS / "submission_m1.csv"
pd.DataFrame({"id": test.id, TARGET: p}).to_csv(out, index=False)

print(f"Fichier créé : {out}")