"""Milestone 2, version 3 : tabulaire + texte + images, avec STACKING hors-pli (OOF).

Usage (depuis la racine du repo) :  uv run python -m kit.train_m2_v3
Entree : data/image_embeddings.csv (colonne 'id' + colonnes d'embedding, genere sur Kaggle)
Sortie : submissions/submission_m2_v3.csv  + une ligne par experience dans la console

Ce qui change par rapport a v1/v2 :
  1. On RECUPERE par regex le prix / km / marque / modele caches dans le texte (beaucoup de NaN).
  2. Le texte n'est plus compresse par SVD : un modele lineaire (TF-IDF + regression logistique)
     est entraine hors-pli et sa prediction devient UNE feature pour LightGBM.
  3. Les 512 dimensions d'embedding ne sont plus jetees dans LightGBM : meme principe
     (regression logistique hors-pli) + 16 composantes PCA.
  4. Ablation : on mesure le gain de chaque bloc (tab, +texte, +images) pour le rapport.
  5. Calibration choisie par validation (brut / Platt / isotonique), clip optimise.

Regles respectees : pas de buyer_rating (fuite), pas de donnees externes.
"""
import re
import unicodedata
import warnings

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, early_stopping
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from kit.data import DATA, SUBMISSIONS, TARGET, load_test, load_train

warnings.filterwarnings("ignore")
REF_YEAR = 2026
N_FOLDS = 5
FINAL_SEEDS = [0, 1, 2]

# =========================================================================
# 1. CHARGEMENT
# =========================================================================
train, test = load_train(), load_test()
y = train[TARGET].values
n_train, n_test = len(train), len(test)
df = pd.concat([train.drop(columns=[TARGET]), test], ignore_index=True)
print(f"train {train.shape}, test {test.shape}, taux de vente {y.mean():.3f}")
print(f"log loss du predicteur constant : {log_loss(y, np.full(n_train, y.mean())):.4f}")

# =========================================================================
# 2. VALIDATION : memes plis pour TOUT (indispensable pour le stacking)
# =========================================================================
overlap = test["seller_id"].isin(train["seller_id"]).mean()
print(f"vendeurs du test deja vus dans train : {overlap:.1%}")
if overlap < 0.5:
    groups = train["seller_id"].fillna(train["id"]).astype(str)
    splits = list(StratifiedGroupKFold(N_FOLDS, shuffle=True, random_state=0).split(train, y, groups))
    print("CV : StratifiedGroupKFold sur seller_id")
else:
    splits = list(StratifiedKFold(N_FOLDS, shuffle=True, random_state=0).split(train, y))
    print("CV : StratifiedKFold")

# =========================================================================
# 3. EXTRACTION REGEX DU TEXTE (prix, km, marque, modele)
# =========================================================================
def norm(s):
    """minuscules, sans accents."""
    return unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()


title_n = df["title"].fillna("").map(norm)
desc_n = df["description"].fillna("").map(norm)
text_n = title_n + " . " + desc_n

# nombre avec separateurs de milliers ("579 500") ou 4 a 8 chiffres collés.
# (?<!\d) empeche de prendre l'annee collee devant ("2018 579 500" -> 579 500).
NUM = r"(?<!\d)(\d{1,3}(?:[ .,]\d{3})+|\d{4,8})"
PRICE_RX = re.compile(NUM + r"\s*(?:dh|dhs|mad|dirhams?)\b")
KM_RX = re.compile(NUM + r"\s*km\b")


def parse(rx, s, last=False):
    m = rx.findall(s)
    if not m:
        return np.nan
    return float(re.sub(r"\D", "", m[-1] if last else m[0]))


price_txt = title_n.map(lambda s: parse(PRICE_RX, s)).fillna(desc_n.map(lambda s: parse(PRICE_RX, s, last=True)))
km_txt = desc_n.map(lambda s: parse(KM_RX, s)).fillna(title_n.map(lambda s: parse(KM_RX, s)))
price_txt = price_txt.where(price_txt.between(1_000, 5_000_000))
km_txt = km_txt.where(km_txt.between(0, 1_000_000))
df["price_txt"], df["km_txt"] = price_txt, km_txt

# diagnostics : combien de NaN comble-t-on, et le texte est-il coherent avec la table ?
both_p = df["price_mad"].notna() & df["price_txt"].notna()
both_k = df["km"].notna() & df["km_txt"].notna()
print(f"prix : {df.price_mad.isna().sum()} NaN, dont {(df.price_mad.isna() & df.price_txt.notna()).sum()} recuperables par le texte ; "
      f"accord table/texte sur {(df.price_mad[both_p] == df.price_txt[both_p]).mean():.1%} des cas communs")
print(f"km   : {df.km.isna().sum()} NaN, dont {(df.km.isna() & df.km_txt.notna()).sum()} recuperables par le texte ; "
      f"accord table/texte sur {(df.km[both_k] == df.km_txt[both_k]).mean():.1%} des cas communs")

# n_missing AVANT remplissage (le fait qu'une valeur manque peut etre informatif)
df["n_missing"] = df[["make", "model", "price_mad", "km", "color", "reg_year", "engine_l"]].isna().sum(axis=1)
df["price_was_missing"] = df["price_mad"].isna().astype(int)
df["price_f"] = df["price_mad"].fillna(df["price_txt"])
df["km_f"] = df["km"].fillna(df["km_txt"])
df["price_txt_over_table"] = df["price_txt"] / df["price_mad"]  # ecart entre texte et table

# marque / modele manquants : on les cherche dans le texte, avec le vocabulaire des valeurs connues
df["make"] = df["make"].astype(object)
df["model"] = df["model"].astype(object)
known = df.dropna(subset=["make", "model"])
model_to_make = known.groupby("model")["make"].agg(lambda s: s.value_counts().index[0]).to_dict()
make_models = known.groupby("make")["model"].agg(lambda s: sorted(set(s), key=lambda m: -len(m))).to_dict()
makes_sorted = sorted(df["make"].dropna().unique(), key=lambda m: -len(m))


def word_rx(name):
    return re.compile(r"(?<![a-z0-9])" + re.escape(norm(name)) + r"(?![a-z0-9])")


make_rx = {m: word_rx(m) for m in makes_sorted}
model_rx = {mo: word_rx(mo) for mos in make_models.values() for mo in mos if len(norm(mo)) >= 2}
n_make_before, n_model_before = df["make"].isna().sum(), df["model"].isna().sum()

for i in df.index[df["make"].isna() | df["model"].isna()]:
    mk, mo, t = df.at[i, "make"], df.at[i, "model"], text_n.at[i]
    if pd.isna(mk) and pd.notna(mo):
        mk = model_to_make.get(mo, np.nan)
    if pd.isna(mk):
        for cand in makes_sorted:
            if make_rx[cand].search(t):
                mk = cand
                break
    if pd.isna(mo) and pd.notna(mk):
        for cand in make_models.get(mk, []):
            if cand in model_rx and model_rx[cand].search(t):
                mo = cand
                break
    df.at[i, "make"], df.at[i, "model"] = mk, mo

print(f"marque : {n_make_before} -> {df.make.isna().sum()} NaN ; modele : {n_model_before} -> {df.model.isna().sum()} NaN")

# =========================================================================
# 4. FEATURES TABULAIRES (avec les valeurs remplies)
# =========================================================================
df["age"] = REF_YEAR - df["reg_year"]
df["km_per_year"] = df["km_f"] / (df["age"].clip(lower=0) + 1)
df["log_price"] = np.log1p(df["price_f"])
opt_cols = [c for c in df.columns if c.startswith("opt_")]
df["n_options"] = df[opt_cols].sum(axis=1)

df["title_len"] = df["title"].fillna("").str.len()
df["desc_len"] = df["description"].fillna("").str.len()
df["desc_n_words"] = df["description"].fillna("").str.split().str.len()
df["n_images"] = df["image_files"].fillna("").apply(lambda s: len([p for p in s.split(";") if p]))

df["mm"] = df["make"].astype(str) + "|" + df["model"].astype(str)
df.loc[df["make"].isna() | df["model"].isna(), "mm"] = np.nan
df["mmy"] = df["mm"] + "|" + df["reg_year"].astype(str)
for key, nm in [("mm", "mm"), ("mmy", "mmy")]:
    g = df.groupby(key)
    df[f"price_ratio_{nm}"] = df["price_f"] / g["price_f"].transform("median")
    df[f"km_ratio_{nm}"] = df["km_f"] / g["km_f"].transform("median")
df["price_pct_mm"] = df.groupby("mm")["price_f"].rank(pct=True)
df["price_ratio_make_year"] = df["price_f"] / df.groupby(["make", "reg_year"])["price_f"].transform("median")
df["seller_n_ads"] = df.groupby("seller_id")["id"].transform("count")
df["seller_med_price_ratio"] = df.groupby("seller_id")["price_ratio_mm"].transform("median")
df["seller_mean_n_images"] = df.groupby("seller_id")["n_images"].transform("mean")

cat_cols = ["make", "model", "gearbox", "fuel", "body_type", "color", "city", "seller_type", "quartier"]
for c in cat_cols:
    df[c] = df[c].astype("category")

drop = ["id", "title", "description", "image_files", "buyer_rating", "seller_id", "mm", "mmy"]
X_all = df.drop(columns=drop)
TAB_COLS = list(X_all.columns)
print(f"{len(TAB_COLS)} features tabulaires")


# =========================================================================
# 5. MODELES LINEAIRES HORS-PLI (texte, images) -> 1 feature chacun
# =========================================================================
def oof_logit(make_est, M, valid=None):
    """Prediction (logit) hors-pli sur train, moyenne des 5 modeles sur test.
    Les lignes non valides (ex. annonce sans photo) restent NaN : LightGBM sait les gerer."""
    valid = np.ones(n_train + n_test, bool) if valid is None else valid
    v_tr, v_te = valid[:n_train], valid[n_train:]
    oof = np.full(n_train, np.nan)
    te = np.full(n_test, np.nan)
    te[v_te] = 0.0
    te_idx = np.where(v_te)[0] + n_train
    for tr, va in splits:
        tr_v, va_v = tr[v_tr[tr]], va[v_tr[va]]
        est = make_est().fit(M[tr_v], y[tr_v])
        oof[va_v] = est.decision_function(M[va_v])
        te[v_te] += est.decision_function(M[te_idx]) / N_FOLDS
    return oof, te


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def best_over_grid(name, grid, factory, M, valid=None):
    best = None
    for C in grid:
        oof, te = oof_logit(lambda C=C: factory(C), M, valid)
        ok = ~np.isnan(oof)
        s = log_loss(y[ok], sigmoid(oof[ok]))
        print(f"  {name} C={C}: log loss {s:.4f}")
        if best is None or s < best[0]:
            best = (s, C, oof, te)
    print(f"-> {name}: meilleur C={best[1]} ({best[0]:.4f})")
    return best[2], best[3]


print("\nModele texte (TF-IDF mots + caracteres -> regression logistique)")
raw_text = df["title"].fillna("") + " . " + df["description"].fillna("")
tfidf_w = TfidfVectorizer(strip_accents="unicode", lowercase=True, ngram_range=(1, 2), min_df=3,
                          max_features=150_000, sublinear_tf=True, token_pattern=r"(?u)\b[^\W\d_]{2,}\b")
tfidf_c = TfidfVectorizer(strip_accents="unicode", lowercase=True, analyzer="char_wb", ngram_range=(3, 5),
                          min_df=5, max_features=150_000, sublinear_tf=True)
from scipy.sparse import hstack  # noqa: E402

T = hstack([tfidf_w.fit_transform(raw_text), tfidf_c.fit_transform(raw_text)]).tocsr()
df["txt_lr"] = np.nan
oof_t, te_t = best_over_grid("texte", [0.1, 0.3, 1.0],
                             lambda C: LogisticRegression(C=C, solver="liblinear", max_iter=500), T)
txt_feature = np.concatenate([oof_t, te_t])

print("\nModele images (embeddings -> regression logistique)")
emb = pd.read_csv(DATA / "image_embeddings.csv").set_index("id").reindex(df["id"])
E = emb.values.astype(float)
valid_img = ~np.isnan(E).any(axis=1) & (np.abs(np.nan_to_num(E)).sum(axis=1) > 0)
print(f"embeddings : {E.shape[1]} dimensions, {valid_img.mean():.1%} des annonces ont une photo")
E = np.nan_to_num(E)
oof_i, te_i = best_over_grid("images", [0.001, 0.003, 0.01],
                             lambda C: make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000)),
                             E, valid_img)
img_feature = np.concatenate([oof_i, te_i])

# PCA (non supervisee, pas de fuite) : 16 axes principaux des embeddings
pca = PCA(n_components=16, random_state=0).fit(E[valid_img])
E_pca = np.full((n_train + n_test, 16), np.nan)
E_pca[valid_img] = pca.transform(E[valid_img])

X_all["txt_lr"] = txt_feature
X_all["img_lr"] = img_feature
PCA_COLS = [f"img_pca_{i}" for i in range(16)]
for i, c in enumerate(PCA_COLS):
    X_all[c] = E_pca[:, i]

# =========================================================================
# 6. LIGHTGBM : fonction d'entrainement + ablation
# =========================================================================
PARAMS = dict(objective="binary", learning_rate=0.02, n_estimators=4000, num_leaves=15,
              min_child_samples=100, subsample=0.8, subsample_freq=1, colsample_bytree=0.6,
              reg_lambda=5.0, cat_smooth=50, min_data_per_group=100, verbose=-1, n_jobs=-1)


def run_lgb(cols, seeds):
    Xtr, Xte = X_all.iloc[:n_train][cols], X_all.iloc[n_train:][cols]
    oof, te, iters = np.zeros(n_train), np.zeros(n_test), []
    for seed in seeds:
        for tr, va in splits:
            m = LGBMClassifier(**PARAMS, random_state=seed)
            m.fit(Xtr.iloc[tr], y[tr], eval_set=[(Xtr.iloc[va], y[va])], eval_metric="binary_logloss",
                  callbacks=[early_stopping(150, verbose=False)])
            iters.append(m.best_iteration_)
            oof[va] += m.predict_proba(Xtr.iloc[va])[:, 1] / len(seeds)
            te += m.predict_proba(Xte)[:, 1] / (len(seeds) * N_FOLDS)
    return oof, te, float(np.mean(iters)), m


print("\n=== ABLATION (1 seed) : que rapporte chaque bloc ? ===")
sets = {
    "tabulaire seul": TAB_COLS,
    "+ texte": TAB_COLS + ["txt_lr"],
    "+ texte + images": TAB_COLS + ["txt_lr", "img_lr"] + PCA_COLS,
}
ablation = {}
for name, cols in sets.items():
    o, _, it, _ = run_lgb(cols, [0])
    ablation[name] = log_loss(y, np.clip(o, 0.01, 0.99))
    print(f"{name:20s} CV log loss {ablation[name]:.4f}  ({it:.0f} arbres en moyenne)")

best_name = min(ablation, key=ablation.get)
FINAL_COLS = sets[best_name]
print(f"\n-> jeu retenu : {best_name}")

# =========================================================================
# 7. MODELE FINAL : plusieurs seeds
# =========================================================================
print(f"\n=== MODELE FINAL ({len(FINAL_SEEDS)} seeds x {N_FOLDS} plis) ===")
oof, pred_te, iters, last_model = run_lgb(FINAL_COLS, FINAL_SEEDS)
oof = np.clip(oof, 1e-4, 1 - 1e-4)
print(f"CV log loss brute : {log_loss(y, oof):.4f}  (arbres moyens {iters:.0f})")
imp = pd.Series(last_model.booster_.feature_importance("gain"), index=FINAL_COLS).sort_values(ascending=False)
print("Top features (gain) :\n", (imp / imp.sum()).head(12).round(3))


# =========================================================================
# 8. CALIBRATION : on compare brut / Platt / isotonique, valides hors-pli
# =========================================================================
def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p)).reshape(-1, 1)


def cv_calibrate(kind):
    out = np.zeros(n_train)
    for tr, va in splits:
        if kind == "platt":
            c = LogisticRegression(C=1e6).fit(logit(oof[tr]), y[tr])
            out[va] = c.predict_proba(logit(oof[va]))[:, 1]
        else:
            c = IsotonicRegression(out_of_bounds="clip").fit(oof[tr], y[tr])
            out[va] = c.predict(oof[va])
    return out


cands = {"brut": oof, "platt": cv_calibrate("platt"), "isotonique": cv_calibrate("iso")}
scores = {k: log_loss(y, np.clip(v, 0.01, 0.99)) for k, v in cands.items()}
for k, s in scores.items():
    print(f"calibration {k:11s}: CV log loss {s:.4f}")
best_cal = min(scores, key=scores.get)
print(f"-> calibration retenue : {best_cal}")

if best_cal == "platt":
    c = LogisticRegression(C=1e6).fit(logit(oof), y)
    final_te, final_oof = c.predict_proba(logit(pred_te))[:, 1], cands["platt"]
elif best_cal == "isotonique":
    c = IsotonicRegression(out_of_bounds="clip").fit(oof, y)
    final_te, final_oof = c.predict(pred_te), cands["isotonique"]
else:
    final_te, final_oof = pred_te, oof

# clip optimise sur l'OOF
best_clip = min([0.005, 0.01, 0.02, 0.03, 0.05],
                key=lambda c: log_loss(y, np.clip(final_oof, c, 1 - c)))
cv_final = log_loss(y, np.clip(final_oof, best_clip, 1 - best_clip))
print(f"clip [{best_clip}, {1 - best_clip}] -> CV log loss FINAL : {cv_final:.4f}   (objectif < 0.45)")

# =========================================================================
# 9. SAUVEGARDE
# =========================================================================
SUBMISSIONS.mkdir(exist_ok=True)
out = SUBMISSIONS / "submission_m2_v2.csv"
sub = pd.DataFrame({"id": test["id"], TARGET: np.clip(final_te, best_clip, 1 - best_clip)})
assert sub[TARGET].notna().all() and len(sub) == n_test
sub.to_csv(out, index=False)
print(f"\nFichier cree : {out}   moyenne {sub[TARGET].mean():.3f}  min {sub[TARGET].min():.3f}  max {sub[TARGET].max():.3f}")
print("Verifier ensuite avec : just check submissions/submission_m2_v3.csv")