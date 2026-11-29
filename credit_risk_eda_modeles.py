# %% [markdown]
# # Scoring de risque de crédit — EDA complète + 3 modèles
# Données : Kaggle "Credit Risk Dataset" (laotse) — fichier `credit_risk_dataset.csv`
# Cible : `loan_status` (1 = défaut, 0 = remboursé)
#
# Étapes : 1) chargement 2) valeurs nulles 3) univarié quantitatif (boxplots, IQR)
# 4) univarié qualitatif 5) bivarié / corrélations 6) nettoyage 7) modélisation
# (Régression logistique, Random Forest, XGBoost) 8) choix du meilleur modèle.

# %% Imports et configuration
import os, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, average_precision_score, brier_score_loss,
                             confusion_matrix, roc_curve, precision_recall_curve,
                             ConfusionMatrixDisplay)
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", palette="deep")
RANDOM_STATE = 42

DATA_PATH = os.environ.get("DATA_PATH", "credit_risk_dataset.csv")
FIG_DIR = "figures"
os.makedirs(FIG_DIR, exist_ok=True)


def save_show(name):
    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}/{name}.png", dpi=130, bbox_inches="tight")
    plt.show()
    plt.close()


# %% [markdown]
# ## 1. Chargement et aperçu

# %%
df = pd.read_csv(DATA_PATH)
TARGET = "loan_status"
print("Dimensions :", df.shape)
display(df.head()) if "display" in globals() else print(df.head())
print("\nTypes :\n", df.dtypes)
print("\nDoublons :", df.duplicated().sum())

num_cols = [c for c in df.select_dtypes(include="number").columns if c != TARGET]
cat_cols = df.select_dtypes(exclude="number").columns.tolist()
print("\nQuantitatives :", num_cols)
print("Qualitatives  :", cat_cols)

# %% [markdown]
# ## 2. Valeurs nulles : somme, pourcentage, visualisations

# %%
na = pd.DataFrame({
    "nb_nulls": df.isnull().sum(),
    "pct_nulls": (df.isnull().mean() * 100).round(2),
}).sort_values("nb_nulls", ascending=False)
print(na)
print("\nTotal de valeurs nulles :", int(df.isnull().sum().sum()))
print("Lignes avec au moins 1 null :", int(df.isnull().any(axis=1).sum()),
      f"({df.isnull().any(axis=1).mean()*100:.2f} %)")
na.to_csv("valeurs_nulles.csv")

# %% Graphique 1 : nombre et % de nulls par variable
fig, ax = plt.subplots(1, 2, figsize=(14, 5))
na["nb_nulls"].plot(kind="barh", ax=ax[0], color="tomato")
ax[0].set_title("Nombre de valeurs nulles par variable")
ax[0].invert_yaxis()
for i, v in enumerate(na["nb_nulls"]):
    ax[0].text(v, i, f" {v}", va="center")
na["pct_nulls"].plot(kind="barh", ax=ax[1], color="steelblue")
ax[1].set_title("% de valeurs nulles par variable")
ax[1].invert_yaxis()
for i, v in enumerate(na["pct_nulls"]):
    ax[1].text(v, i, f" {v}%", va="center")
save_show("01_valeurs_nulles_barres")

# %% Graphique 2 : carte des nulls (échantillon de lignes)
sample = df.sample(min(len(df), 1500), random_state=RANDOM_STATE).sort_index()
plt.figure(figsize=(12, 6))
sns.heatmap(sample.isnull(), cbar=False, cmap="viridis", yticklabels=False)
plt.title("Carte des valeurs nulles (jaune = manquant, échantillon de lignes)")
save_show("02_valeurs_nulles_heatmap")

# %% Graphique 3 : corrélation entre les patterns de nulls
null_corr = df.isnull().loc[:, df.isnull().any()].corr()
if null_corr.shape[0] > 1:
    plt.figure(figsize=(5, 4))
    sns.heatmap(null_corr, annot=True, cmap="coolwarm", vmin=-1, vmax=1)
    plt.title("Corrélation entre les patterns de valeurs nulles")
    save_show("03_valeurs_nulles_correlation")

# %% Graphique 4 : taux de défaut selon présence/absence de la valeur
cols_na = df.columns[df.isnull().any()].tolist()
if cols_na:
    fig, axes = plt.subplots(1, len(cols_na), figsize=(5 * len(cols_na), 4))
    axes = np.atleast_1d(axes)
    for ax, c in zip(axes, cols_na):
        rate = df.groupby(df[c].isnull())[TARGET].mean() * 100
        rate.index = ["Renseigné", "Manquant"]
        rate.plot(kind="bar", ax=ax, color=["#4c72b0", "#c44e52"])
        ax.set_title(f"Taux de défaut (%) — {c}")
        ax.set_xticklabels(rate.index, rotation=0)
        for i, v in enumerate(rate):
            ax.text(i, v, f"{v:.1f}%", ha="center", va="bottom")
    save_show("04_defaut_selon_nulls")

# %% [markdown]
# ## 3. Variable cible

# %%
vc = df[TARGET].value_counts()
vp = df[TARGET].value_counts(normalize=True) * 100
print(pd.DataFrame({"effectif": vc, "pourcentage": vp.round(2)}))
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
sns.countplot(x=TARGET, data=df, ax=ax[0])
ax[0].set_title("Répartition de loan_status (0 = OK, 1 = défaut)")
for p in ax[0].patches:
    ax[0].annotate(int(p.get_height()), (p.get_x() + p.get_width() / 2, p.get_height()),
                   ha="center", va="bottom")
ax[1].pie(vc.sort_index(), labels=["Remboursé (0)", "Défaut (1)"], autopct="%1.1f%%",
          colors=["#4c72b0", "#c44e52"], startangle=90)
ax[1].set_title("Déséquilibre des classes")
save_show("05_variable_cible")

# %% [markdown]
# ## 4. Analyse univariée — variables quantitatives

# %%
desc = df[num_cols].describe().T
desc["skewness"] = df[num_cols].skew()
desc["kurtosis"] = df[num_cols].kurt()
print(desc.round(2))
desc.round(3).to_csv("stats_descriptives.csv")

# %% Histogrammes + KDE
n = len(num_cols)
ncols = 3
nrows = int(np.ceil(n / ncols))
fig, axes = plt.subplots(nrows, ncols, figsize=(16, 4.2 * nrows))
for ax, c in zip(axes.ravel(), num_cols):
    sns.histplot(df[c].dropna(), kde=True, bins=40, ax=ax, color="#4c72b0")
    ax.axvline(df[c].mean(), color="red", ls="--", label="moyenne")
    ax.axvline(df[c].median(), color="green", ls="-.", label="médiane")
    ax.set_title(c)
    ax.legend()
for ax in axes.ravel()[n:]:
    ax.axis("off")
save_show("06_histogrammes_quantitatives")

# %% Boxplots (une fenêtre par variable, car les échelles diffèrent)
fig, axes = plt.subplots(nrows, ncols, figsize=(16, 4.2 * nrows))
for ax, c in zip(axes.ravel(), num_cols):
    sns.boxplot(x=df[c], ax=ax, color="#8da0cb", flierprops=dict(marker="o", markersize=3, alpha=.4))
    ax.set_title(f"Boxplot — {c}")
for ax in axes.ravel()[n:]:
    ax.axis("off")
save_show("07_boxplots_quantitatives")

# %% Q1, Q2 (médiane), Q3, IQR, bornes et % d'outliers
rows = []
for c in num_cols:
    s = df[c].dropna()
    q1, q2, q3 = s.quantile([.25, .5, .75])
    iqr = q3 - q1
    low, up = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    n_low, n_up = (s < low).sum(), (s > up).sum()
    rows.append({
        "variable": c, "Q1 (25%)": q1, "Q2 (médiane)": q2, "Q3 (75%)": q3, "IQR": iqr,
        "borne_basse": low, "borne_haute": up,
        "nb_outliers_bas": n_low, "nb_outliers_hauts": n_up,
        "nb_outliers_total": n_low + n_up,
        "% outliers": round((n_low + n_up) / len(s) * 100, 2),
        "min": s.min(), "max": s.max(),
    })
iqr_table = pd.DataFrame(rows).set_index("variable")
print(iqr_table.round(2).to_string())
iqr_table.round(3).to_csv("iqr_outliers.csv")

# %% Graphique : % d'outliers par variable
plt.figure(figsize=(9, 4.5))
ax = iqr_table["% outliers"].sort_values().plot(kind="barh", color="darkorange")
for i, v in enumerate(iqr_table["% outliers"].sort_values()):
    ax.text(v, i, f" {v}%", va="center")
plt.title("Part d'outliers (règle 1,5 × IQR) par variable")
plt.xlabel("% des observations")
save_show("08_pourcentage_outliers")

# %% Valeurs aberrantes « métier » (impossibles)
print("Âge > 100 ans      :", (df["person_age"] > 100).sum())
if "person_emp_length" in df:
    print("Ancienneté > 60 ans:", (df["person_emp_length"] > 60).sum())
print("Revenu > 1 M       :", (df["person_income"] > 1_000_000).sum())
print("Âge < 18 ans       :", (df["person_age"] < 18).sum())

# %% [markdown]
# ## 5. Analyse univariée — variables qualitatives

# %%
for c in cat_cols:
    t = pd.DataFrame({"effectif": df[c].value_counts(dropna=False),
                      "%": (df[c].value_counts(normalize=True, dropna=False) * 100).round(2)})
    print(f"\n--- {c} ---\n{t}")

fig, axes = plt.subplots(1, len(cat_cols), figsize=(5.5 * len(cat_cols), 4.5))
axes = np.atleast_1d(axes)
for ax, c in zip(axes, cat_cols):
    order = df[c].value_counts().index
    sns.countplot(x=c, data=df, order=order, ax=ax)
    ax.set_title(c)
    ax.tick_params(axis="x", rotation=45)
    tot = len(df)
    for p in ax.patches:
        ax.annotate(f"{p.get_height() / tot * 100:.1f}%",
                    (p.get_x() + p.get_width() / 2, p.get_height()), ha="center", va="bottom", fontsize=8)
save_show("09_qualitatives_effectifs")

# %% [markdown]
# ## 6. Analyse bivariée

# %% Quantitatives vs cible : boxplots
fig, axes = plt.subplots(nrows, ncols, figsize=(16, 4.4 * nrows))
for ax, c in zip(axes.ravel(), num_cols):
    sns.boxplot(x=TARGET, y=c, data=df, ax=ax, palette=["#4c72b0", "#c44e52"],
                flierprops=dict(marker="o", markersize=2, alpha=.3))
    ax.set_title(f"{c} selon loan_status")
for ax in axes.ravel()[n:]:
    ax.axis("off")
save_show("10_boxplots_vs_cible")

# %% Quantitatives vs cible : densités
fig, axes = plt.subplots(nrows, ncols, figsize=(16, 4.2 * nrows))
for ax, c in zip(axes.ravel(), num_cols):
    lo, hi = df[c].quantile([.005, .995])
    sub = df[(df[c] >= lo) & (df[c] <= hi)]
    sns.kdeplot(data=sub, x=c, hue=TARGET, fill=True, common_norm=False, ax=ax, palette=["#4c72b0", "#c44e52"])
    ax.set_title(f"Densité de {c} (0,5–99,5 percentile)")
for ax in axes.ravel()[n:]:
    ax.axis("off")
save_show("11_densites_vs_cible")

# %% Qualitatives vs cible : taux de défaut
fig, axes = plt.subplots(1, len(cat_cols), figsize=(5.5 * len(cat_cols), 4.5))
axes = np.atleast_1d(axes)
global_rate = df[TARGET].mean() * 100
for ax, c in zip(axes, cat_cols):
    rate = (df.groupby(c)[TARGET].mean() * 100).sort_values(ascending=False)
    rate.plot(kind="bar", ax=ax, color="#c44e52")
    ax.axhline(global_rate, color="black", ls="--", label=f"moyenne {global_rate:.1f}%")
    ax.set_title(f"Taux de défaut (%) par {c}")
    ax.tick_params(axis="x", rotation=45)
    ax.legend()
    for i, v in enumerate(rate):
        ax.text(i, v, f"{v:.1f}", ha="center", va="bottom", fontsize=8)
save_show("12_taux_defaut_qualitatives")

# %% Taux de défaut par tranches (variables continues clés)
bins_spec = {
    "person_age": [0, 25, 30, 35, 45, 60, 150],
    "loan_int_rate": [0, 8, 10, 12, 14, 16, 30],
    "loan_percent_income": [0, .1, .2, .3, .4, 1.5],
    "person_income": [0, 25_000, 40_000, 60_000, 90_000, 150_000, 1e9],
}
bins_spec = {k: v for k, v in bins_spec.items() if k in df.columns}
fig, axes = plt.subplots(1, len(bins_spec), figsize=(5 * len(bins_spec), 4.2))
axes = np.atleast_1d(axes)
for ax, (c, b) in zip(axes, bins_spec.items()):
    cut = pd.cut(df[c], bins=b)
    (df.groupby(cut)[TARGET].mean() * 100).plot(kind="bar", ax=ax, color="teal")
    ax.set_title(f"Taux de défaut (%) par tranche de {c}")
    ax.set_xlabel("")
    ax.tick_params(axis="x", rotation=60)
save_show("13_taux_defaut_par_tranches")

# %% Matrice de corrélation (Pearson + Spearman)
fig, ax = plt.subplots(1, 2, figsize=(16, 6))
for a, m in zip(ax, ["pearson", "spearman"]):
    corr = df[num_cols + [TARGET]].corr(method=m)
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=a, mask=np.triu(np.ones_like(corr, bool)))
    a.set_title(f"Corrélations ({m})")
save_show("14_correlations")

print("Corrélation avec la cible :")
print(df[num_cols + [TARGET]].corr()[TARGET].drop(TARGET).sort_values(key=abs, ascending=False).round(3))

# %% Crédit grade x home ownership (heatmap du taux de défaut)
if {"loan_grade", "person_home_ownership"} <= set(df.columns):
    pv = df.pivot_table(index="loan_grade", columns="person_home_ownership", values=TARGET, aggfunc="mean") * 100
    plt.figure(figsize=(7, 5))
    sns.heatmap(pv, annot=True, fmt=".1f", cmap="Reds")
    plt.title("Taux de défaut (%) : loan_grade × person_home_ownership")
    save_show("15_heatmap_grade_ownership")

# %% Pairplot (échantillon)
cols_pp = [c for c in ["person_age", "person_income", "loan_amnt", "loan_int_rate", "loan_percent_income"] if c in df]
sp = df[cols_pp + [TARGET]].dropna()
sp = sp[(sp["person_age"] < 100) & (sp["person_income"] < sp["person_income"].quantile(.99))]
sp = sp.sample(min(len(sp), 1500), random_state=RANDOM_STATE)
g = sns.pairplot(sp, hue=TARGET, corner=True, plot_kws=dict(alpha=.4, s=12), palette=["#4c72b0", "#c44e52"])
g.fig.suptitle("Pairplot (échantillon, sans outliers extrêmes)", y=1.02)
save_show("16_pairplot")

# %% Intérêt/montant/revenu : scatter coloré par défaut
if {"person_income", "loan_amnt"} <= set(df.columns):
    s2 = df[df["person_income"] < df["person_income"].quantile(.99)].sample(min(len(df), 4000), random_state=RANDOM_STATE)
    plt.figure(figsize=(8, 5.5))
    sns.scatterplot(data=s2, x="person_income", y="loan_amnt", hue=TARGET, alpha=.5, palette=["#4c72b0", "#c44e52"])
    plt.title("Revenu vs montant du prêt")
    save_show("17_scatter_revenu_montant")

# %% [markdown]
# ## 7. Nettoyage des données
# - suppression des doublons
# - suppression des valeurs impossibles (âge > 100 ans, ancienneté > 60 ans)
# - les valeurs nulles seront imputées **dans le pipeline** (médiane, apprise sur le train seulement → pas de fuite de données)
# - les outliers de revenu sont conservés (réalistes) mais on ajoute `log_income`

# %%
before = len(df)
d = df.drop_duplicates().copy()
print("Doublons supprimés :", before - len(d))
n1 = len(d)
d = d[(d["person_age"] <= 100) & (d["person_age"] >= 18)]
if "person_emp_length" in d:
    d = d[(d["person_emp_length"].isna()) | (d["person_emp_length"] <= 60)]
print("Valeurs impossibles supprimées :", n1 - len(d))
d["log_income"] = np.log1p(d["person_income"])
print("Taille finale :", d.shape, "| taux de défaut :", round(d[TARGET].mean() * 100, 2), "%")

# %% [markdown]
# ## 8. Modélisation

# %%
X = d.drop(columns=[TARGET])
y = d[TARGET]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)
print("Train :", X_train.shape, "| Test :", X_test.shape)

num_f = X.select_dtypes(include="number").columns.tolist()
cat_f = X.select_dtypes(exclude="number").columns.tolist()
ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)

prep_scaled = ColumnTransformer([
    ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_f),
    ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", ohe)]), cat_f),
])
prep_tree = ColumnTransformer([
    ("num", SimpleImputer(strategy="median"), num_f),
    ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", ohe)]), cat_f),
])

neg, pos = (y_train == 0).sum(), (y_train == 1).sum()
models = {
    "Régression logistique": Pipeline([
        ("prep", prep_scaled),
        ("clf", LogisticRegression(max_iter=2000, class_weight="balanced", C=1.0, random_state=RANDOM_STATE))]),
    "Random Forest": Pipeline([
        ("prep", prep_tree),
        ("clf", RandomForestClassifier(n_estimators=300, max_depth=12, min_samples_leaf=5,
                                       class_weight="balanced_subsample", n_jobs=-1,
                                       random_state=RANDOM_STATE))]),
    "XGBoost": Pipeline([
        ("prep", prep_tree),
        ("clf", XGBClassifier(n_estimators=400, learning_rate=0.05, max_depth=5, subsample=0.8,
                              colsample_bytree=0.8, scale_pos_weight=neg / pos,
                              eval_metric="auc", n_jobs=-1, random_state=RANDOM_STATE))]),
}

# %% Validation croisée (5 plis stratifiés) sur le jeu d'entraînement
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
cv_scores = {}
for name, m in models.items():
    s = cross_val_score(m, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=1)
    cv_scores[name] = s
    print(f"{name:22s} AUC CV = {s.mean():.4f} ± {s.std():.4f}")

# %% Entraînement final + évaluation sur le test
def ks_stat(y_true, proba):
    fpr, tpr, _ = roc_curve(y_true, proba)
    return float(np.max(tpr - fpr))

results, probas, preds = [], {}, {}
for name, m in models.items():
    m.fit(X_train, y_train)
    p = m.predict_proba(X_test)[:, 1]
    # seuil optimisé (F1) cherché sur le train via CV serait idéal ; ici seuil 0,5 + seuil F1-test indicatif
    yhat = (p >= 0.5).astype(int)
    probas[name], preds[name] = p, yhat
    results.append({
        "Modèle": name,
        "AUC CV (moy.)": cv_scores[name].mean(),
        "AUC test": roc_auc_score(y_test, p),
        "PR-AUC test": average_precision_score(y_test, p),
        "KS": ks_stat(y_test, p),
        "Accuracy": accuracy_score(y_test, yhat),
        "Precision": precision_score(y_test, yhat),
        "Recall": recall_score(y_test, yhat),
        "F1": f1_score(y_test, yhat),
        "Brier": brier_score_loss(y_test, p),
    })
res = pd.DataFrame(results).set_index("Modèle").round(4)
print(res.to_string())
res.to_csv("comparaison_modeles.csv")

# %% Courbes ROC, Precision-Recall, comparaison des métriques
fig, ax = plt.subplots(1, 3, figsize=(18, 5))
for name, p in probas.items():
    fpr, tpr, _ = roc_curve(y_test, p)
    ax[0].plot(fpr, tpr, label=f"{name} (AUC={roc_auc_score(y_test, p):.3f})")
    pr, rc, _ = precision_recall_curve(y_test, p)
    ax[1].plot(rc, pr, label=f"{name} (AP={average_precision_score(y_test, p):.3f})")
ax[0].plot([0, 1], [0, 1], "k--"); ax[0].set_title("Courbes ROC"); ax[0].set_xlabel("FPR"); ax[0].set_ylabel("TPR"); ax[0].legend()
ax[1].set_title("Courbes Précision-Rappel"); ax[1].set_xlabel("Rappel"); ax[1].set_ylabel("Précision"); ax[1].legend()
res[["AUC test", "PR-AUC test", "KS", "Recall", "F1"]].plot(kind="bar", ax=ax[2])
ax[2].set_title("Comparaison des métriques"); ax[2].tick_params(axis="x", rotation=15); ax[2].set_ylim(0, 1)
save_show("18_comparaison_modeles")

# %% Matrices de confusion
fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
for ax, (name, yhat) in zip(axes, preds.items()):
    ConfusionMatrixDisplay(confusion_matrix(y_test, yhat), display_labels=["OK", "Défaut"]).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(name)
save_show("19_matrices_confusion")

# %% Importance des variables (RF, XGBoost) et coefficients (LR)
def feat_names(pipe):
    return pipe.named_steps["prep"].get_feature_names_out()

fig, axes = plt.subplots(1, 3, figsize=(20, 6))
lr = models["Régression logistique"]
coef = pd.Series(lr.named_steps["clf"].coef_[0], index=feat_names(lr)).sort_values()
top = pd.concat([coef.head(8), coef.tail(8)])
top.plot(kind="barh", ax=axes[0], color=np.where(top > 0, "#c44e52", "#4c72b0"))
axes[0].set_title("Régression logistique — coefficients (↑ = + de risque)")
for ax, nm in zip(axes[1:], ["Random Forest", "XGBoost"]):
    mdl = models[nm]
    imp = pd.Series(mdl.named_steps["clf"].feature_importances_, index=feat_names(mdl)).sort_values().tail(15)
    imp.plot(kind="barh", ax=ax, color="seagreen")
    ax.set_title(f"{nm} — importance des variables")
save_show("20_importance_variables")

# %% [markdown]
# ## 9. Choix du meilleur modèle
# Sélection sur l'**AUC en validation croisée** (et non sur le test, pour éviter de choisir sur les données finales),
# puis confirmation sur le jeu de test.

# %%
best_name = res["AUC CV (moy.)"].idxmax()
print("Meilleur modèle (AUC CV) :", best_name)
print(res.loc[best_name])
print("\nMeilleur sur AUC test    :", res["AUC test"].idxmax())
joblib.dump(models[best_name], "meilleur_modelee.joblib")
print("Modèle sauvegardé : meilleur_modele.joblib")

# %% Courbe de calibration + découpage en classes de risque (aide à la décision)
from sklearn.calibration import calibration_curve
p_best = probas[best_name]
frac, mean_pred = calibration_curve(y_test, p_best, n_bins=10)
fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
ax[0].plot(mean_pred, frac, "o-", label=best_name); ax[0].plot([0, 1], [0, 1], "k--", label="parfait")
ax[0].set_title("Calibration"); ax[0].set_xlabel("Proba prédite"); ax[0].set_ylabel("Taux de défaut observé"); ax[0].legend()

risk = pd.cut(p_best, bins=[-.01, .2, .5, 1.0], labels=["Faible (<20%)", "Moyen (20–50%)", "Élevé (>50%)"])
tab = pd.DataFrame({"risque": risk, "defaut": y_test.values}).groupby("risque", observed=False)["defaut"].agg(["count", "mean"])
tab["mean"] = (tab["mean"] * 100).round(1)
tab.columns = ["effectif", "taux_defaut_observe_%"]
print(tab)
tab["taux_defaut_observe_%"].plot(kind="bar", ax=ax[1], color=["#55a868", "#dd8452", "#c44e52"])
ax[1].set_title("Taux de défaut observé par classe de risque"); ax[1].tick_params(axis="x", rotation=0)
save_show("21_calibration_classes_risque")
