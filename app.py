"""Interface Streamlit : gravité d'une interaction médicamenteuse prédite par SymDDI-Net (réseau siamois seul).
Lancement : streamlit run app.py   (lecture seule : rien n'est écrit dans resultats/, tables/ ni data/)."""
import os, sys
import numpy as np, pandas as pd, altair as alt, streamlit as st

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "modelisation"))
import common as C
import predict as P

SAFETY_THR = 0.005           # seuil de sécurité de SymDDI-Net seul, découpage "nouveaux médicaments" (tables/04_comparaison_modeles.csv)
SEP = " → "
LEVELS_FR = ["aucune", "mineure", "modérée", "majeure"]

st.set_page_config(page_title="SymDDI-Net — gravité d'une interaction", layout="centered")


@st.cache_resource
def get_model():
    return P.load_net("cold")        # (net, Dm) ; le réseau entraîné sur le découpage « nouveaux médicaments »


@st.cache_data
def get_options():
    """Noms proposés : tous les médicaments de la table + noms français/anglais alternatifs de name_lookup.csv."""
    look = pd.read_csv(f"{C.P}/data/processed/name_lookup.csv")
    known = set(C.feats.index)
    alt_names = look[(look.drug.isin(known)) & (look.nom != look.drug)]
    opts = set(known) | {f"{n}{SEP}{d}" for n, d in zip(alt_names.nom, alt_names.drug)}
    return sorted(opts)


@st.cache_data
def get_unseen():
    """Médicaments que le réseau cold n'a jamais vus dans ses paires d'entraînement (même découpage que l'entraînement)."""
    itr, iva, ite = C.splits("cold")
    names = C.feats.index.to_numpy()
    trained = set(np.r_[C.ia[itr], C.ib[itr]])
    test_only = set(np.r_[C.ia[ite], C.ib[ite]]) - set(np.r_[C.ia[~ite], C.ib[~ite]])   # les 184 mis de côté
    val_only = set(np.r_[C.ia[iva], C.ib[iva]]) - trained - test_only
    return {names[k] for k in test_only}, {names[k] for k in val_only}


net, Dm = get_model()
options = get_options()
test_drugs, val_drugs = get_unseen()

st.title("Gravité d'une interaction médicamenteuse")
st.caption("Modèle : **SymDDI-Net seul** (réseau siamois, entraîné sur le découpage « nouveaux médicaments »). "
           "Ce n'est **pas** l'ensemble LightGBM + SymDDI-Net.")

c1, c2 = st.columns(2)
raw = []
for col, key, default in ((c1, "a", "clarithromycin"), (c2, "b", "simvastatin")):
    with col:
        raw.append(st.selectbox(f"Médicament {key.upper()}", options, index=options.index(default), key=key,
                                accept_new_options=True))


def resolve(choice):
    return C.resolve_drug(choice.split(SEP)[0])


res = [resolve(r) for r in raw]
bad = False
for label, r, (drug, near) in zip("AB", raw, res):
    if drug is None:
        bad = True
        tip = f" Suggestions : {', '.join(near)}." if near else ""
        st.error(f"Médicament {label} inconnu : « {r} ».{tip}")
a, b = res[0][0], res[1][0]

if not bad:
    for label, typed, d in zip("AB", raw, (a, b)):
        extra = ""
        if d in test_drugs:
            extra = " — **mis de côté au découpage « nouveaux médicaments » : jamais vu à l'entraînement.**"
        elif d in val_drugs:
            extra = " — non vu à l'entraînement (réservé à la validation)."
        st.markdown(f"**{label}** : saisie « {typed.split(SEP)[0]} » → médicament du référentiel utilisé : **{d}**{extra}")
    if a == b:
        st.error("Choisissez deux médicaments différents.")
        bad = True

if st.button("Prédire", type="primary", disabled=bad):
    p = P.predict_pair(net, Dm, a, b)
    p_rev = P.predict_pair(net, Dm, b, a)
    df = pd.DataFrame({"niveau": LEVELS_FR, "probabilité": p})
    chart = alt.Chart(df).mark_bar().encode(
        x=alt.X("niveau:N", sort=LEVELS_FR, title=None, axis=alt.Axis(labelAngle=0)),
        y=alt.Y("probabilité:Q", scale=alt.Scale(domain=[0, 1])),
        tooltip=["niveau", alt.Tooltip("probabilité:Q", format=".3f")])
    st.altair_chart(chart, width="stretch")
    st.dataframe(df.assign(probabilité=df["probabilité"].map("{:.3f}".format)), hide_index=True)

    k = int(p.argmax())
    d1, d2 = st.columns(2)
    d1.metric("Décision par défaut (argmax)", LEVELS_FR[k], f"P = {p[k]:.2f}", delta_color="off")
    flagged = p[3] >= SAFETY_THR
    d2.metric(f"Seuil de sécurité (P majeure ≥ {SAFETY_THR})", "MAJEURE signalée" if flagged else "pas d'alerte majeure",
              f"P(majeure) = {p[3]:.3f}", delta_color="off")
    st.caption("Les deux verdicts peuvent différer : le seuil de sécurité est volontairement très bas pour ne pas manquer "
               "d'interaction majeure, au prix de nombreuses fausses alertes ; l'argmax retient simplement la classe la plus probable.")
    st.info(f"**Symétrie :** le réseau est symétrique par construction. Intervertir A et B donne le même résultat : "
            f"écart maximal |f(A,B) − f(B,A)| = {float(np.abs(p - p_rev).max()):.1e}.")
