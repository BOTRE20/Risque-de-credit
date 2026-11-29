"""Application Streamlit — Scoring de risque de crédit.

Utilise le modèle retenu sauvegardé par le notebook : meilleur_modele.joblib
(pipeline scikit-learn complet : imputation + encodage + modèle).
Lancement : streamlit run app.py
"""
import os
import numpy as np
import pandas as pd
import joblib
import streamlit as st

MODEL_PATH = os.environ.get("MODEL_PATH", "meilleur_modelee.joblib")

HOME = ["RENT", "MORTGAGE", "OWN", "OTHER"]
INTENT = ["PERSONAL", "EDUCATION", "MEDICAL", "VENTURE", "HOMEIMPROVEMENT", "DEBTCONSOLIDATION"]
GRADE = list("ABCDEFG")
RAW_COLS = [
    "person_age", "person_income", "person_home_ownership", "person_emp_length",
    "loan_intent", "loan_grade", "loan_amnt", "loan_int_rate", "loan_percent_income",
    "cb_person_default_on_file", "cb_person_cred_hist_length",
]
LABELS = {
    "person_age": "Âge", "person_income": "Revenu annuel",
    "person_home_ownership": "Logement", "person_emp_length": "Ancienneté emploi",
    "loan_intent": "Objet du prêt", "loan_grade": "Grade du prêt",
    "loan_amnt": "Montant du prêt", "loan_int_rate": "Taux d'intérêt",
    "cb_person_default_on_file": "Défaut antérieur",
    "cb_person_cred_hist_length": "Historique de crédit",
}
# Profil de référence (indicatif) pour l'explication « ce qui pèse dans le score »
REFERENCE = {
    "person_age": 27, "person_income": 55000, "person_home_ownership": "RENT",
    "person_emp_length": 4.0, "loan_intent": "EDUCATION", "loan_grade": "B",
    "loan_amnt": 8000, "loan_int_rate": 11.0, "cb_person_default_on_file": "N",
    "cb_person_cred_hist_length": 4,
}

st.set_page_config(page_title="Scoring de risque de crédit", page_icon="💳", layout="wide")


@st.cache_resource
def load_model(path):
    return joblib.load(path)


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Recalcule les variables dérivées exactement comme à l'entraînement."""
    d = df.copy()
    d["loan_percent_income"] = (d["loan_amnt"] / d["person_income"].replace(0, np.nan)).round(4)
    d["log_income"] = np.log1p(d["person_income"])
    return d


def predict_proba(model, df: pd.DataFrame) -> np.ndarray:
    return model.predict_proba(prepare(df))[:, 1]


def risk_class(p, low, high):
    return np.where(p < low, "Faible", np.where(p < high, "Moyen", "Élevé"))


def model_name(model):
    try:
        return type(model.named_steps["clf"]).__name__
    except Exception:
        return type(model).__name__


# ----------------------------------------------------------------- Chargement
if not os.path.exists(MODEL_PATH):
    st.error(f"Modèle introuvable : `{MODEL_PATH}`. Place `meilleur_modele.joblib` "
             "(généré par le notebook) dans le même dossier que `app.py`.")
    st.stop()
model = load_model(MODEL_PATH)

# --------------------------------------------------------------------- Sidebar
st.sidebar.title("⚙️ Paramètres")
st.sidebar.caption(f"Modèle chargé : **{model_name(model)}**")
low = st.sidebar.slider("Seuil risque faible → moyen", 0.05, 0.50, 0.20, 0.05)
high = st.sidebar.slider("Seuil risque moyen → élevé", 0.20, 0.90, 0.50, 0.05)
if high <= low:
    st.sidebar.warning("Le seuil « élevé » doit être supérieur au seuil « faible ».")
st.sidebar.info("Outil d'aide à la décision : le score ne remplace pas l'analyse de l'agent.")

st.title("💳 Scoring de risque de crédit")
tab1, tab2, tab3 = st.tabs(["👤 Dossier individuel", "📂 Scoring par lot (CSV)", "ℹ️ À propos"])

# ------------------------------------------------------------ Dossier individuel
with tab1:
    st.subheader("Saisie du dossier")
    c1, c2, c3 = st.columns(3)
    with c1:
        age = st.number_input("Âge", 18, 100, 30)
        income = st.number_input("Revenu annuel", 1000, 5_000_000, 50000, step=1000)
        home = st.selectbox("Logement", HOME)
        known_emp = st.checkbox("Ancienneté connue", True)
        emp = st.number_input("Ancienneté emploi (années)", 0.0, 60.0, 4.0, 1.0, disabled=not known_emp)
    with c2:
        intent = st.selectbox("Objet du prêt", INTENT)
        grade = st.selectbox("Grade du prêt", GRADE)
        amnt = st.number_input("Montant du prêt", 500, 100_000, 10000, step=500)
        known_rate = st.checkbox("Taux d'intérêt connu", True)
        rate = st.number_input("Taux d'intérêt (%)", 4.0, 30.0, 11.0, 0.1, disabled=not known_rate)
    with c3:
        dflt = st.selectbox("Défaut antérieur au fichier ?", ["N", "Y"],
                            format_func=lambda x: "Non" if x == "N" else "Oui")
        hist = st.number_input("Historique de crédit (années)", 0, 50, 5)
        st.metric("Prêt / revenu", f"{amnt / income:.0%}")
        if amnt / income > 0.5:
            st.warning("Le prêt dépasse 50 % du revenu annuel.")

    row = {
        "person_age": age, "person_income": income, "person_home_ownership": home,
        "person_emp_length": emp if known_emp else np.nan, "loan_intent": intent,
        "loan_grade": grade, "loan_amnt": amnt,
        "loan_int_rate": rate if known_rate else np.nan,
        "cb_person_default_on_file": dflt, "cb_person_cred_hist_length": hist,
    }
    X1 = pd.DataFrame([row])

    if st.button("Calculer le score", type="primary"):
        p = float(predict_proba(model, X1)[0])
        cls = str(risk_class(np.array([p]), low, high)[0])
        icon = {"Faible": "🟢", "Moyen": "🟠", "Élevé": "🔴"}[cls]

        m1, m2, m3 = st.columns(3)
        m1.metric("Probabilité de défaut", f"{p:.1%}")
        m2.metric("Classe de risque", f"{icon} {cls}")
        m3.metric("Recommandation", {"Faible": "Accord probable",
                                     "Moyen": "Analyse approfondie",
                                     "Élevé": "Refus / garanties"}[cls])
        st.progress(min(max(p, 0.0), 1.0))

        # Explication locale indicative : effet de chaque variable vs profil de référence
        base = {**REFERENCE}
        eff = []
        for k, lab in LABELS.items():
            alt = {**row}
            alt[k] = base[k]
            if (k == "person_emp_length" and not known_emp) or (k == "loan_int_rate" and not known_rate):
                continue
            p_alt = float(predict_proba(model, pd.DataFrame([alt]))[0])
            eff.append((lab, p - p_alt))
        eff_df = pd.DataFrame(eff, columns=["Variable", "Effet sur la proba (pts)"])
        eff_df["Effet sur la proba (pts)"] = (eff_df["Effet sur la proba (pts)"] * 100).round(1)
        eff_df = eff_df.sort_values("Effet sur la proba (pts)")

        st.markdown("**Ce qui pèse dans le score** (par rapport à un profil de référence, indicatif)")
        st.caption("Positif = la valeur saisie augmente le risque par rapport au profil de référence ; "
                   "négatif = elle le réduit.")
        st.bar_chart(eff_df.set_index("Variable"))

# ----------------------------------------------------------------- Scoring par lot
with tab2:
    st.subheader("Scorer plusieurs dossiers")
    st.write("Colonnes attendues : " + ", ".join(f"`{c}`" for c in RAW_COLS if c != "loan_percent_income")
             + " (`loan_percent_income` est recalculée automatiquement).")
    tpl = pd.DataFrame([{**REFERENCE}])
    st.download_button("⬇️ Télécharger un modèle de fichier", tpl.to_csv(index=False).encode(),
                       "modele_dossiers.csv", "text/csv")

    up = st.file_uploader("Charger un fichier CSV", type="csv")
    if up is not None:
        raw = pd.read_csv(up)
        need = [c for c in RAW_COLS if c != "loan_percent_income"]
        missing = [c for c in need if c not in raw.columns]
        if missing:
            st.error(f"Colonnes manquantes : {missing}")
        else:
            out = raw.copy()
            out["proba_defaut"] = predict_proba(model, raw[need]).round(4)
            out["classe_risque"] = risk_class(out["proba_defaut"].values, low, high)
            out = out.sort_values("proba_defaut", ascending=False)

            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Dossiers", len(out))
            k2.metric("Risque élevé", int((out["classe_risque"] == "Élevé").sum()))
            k3.metric("Risque moyen", int((out["classe_risque"] == "Moyen").sum()))
            k4.metric("Proba moyenne", f"{out['proba_defaut'].mean():.1%}")

            order = ["Faible", "Moyen", "Élevé"]
            st.bar_chart(out["classe_risque"].value_counts().reindex(order).fillna(0))
            sel = st.multiselect("Filtrer par classe", order, default=["Élevé", "Moyen"])
            st.dataframe(out[out["classe_risque"].isin(sel)], use_container_width=True)
            st.download_button("⬇️ Télécharger les résultats", out.to_csv(index=False).encode(),
                               "dossiers_scores.csv", "text/csv")

# --------------------------------------------------------------------------- About
with tab3:
    st.subheader("À propos")
    st.markdown(f"""
- **Modèle** : `{model_name(model)}` (pipeline complet sauvegardé par le notebook, sélectionné sur l'AUC en validation croisée).
- **Cible** : probabilité de défaut (`loan_status = 1`).
- **Classes de risque** : faible < {low:.0%} ≤ moyen < {high:.0%} ≤ élevé (réglables dans la barre latérale).
- **Limites** : modèle entraîné sur des données publiques Kaggle, non représentatives d'un portefeuille réel.
  Il doit être ré-entraîné et validé sur les données de l'institution avant tout usage opérationnel.
  Les probabilités peuvent être mal calibrées lorsque le déséquilibre des classes a été compensé.
""")
