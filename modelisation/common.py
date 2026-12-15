"""Shared data + protocol for the Phase 2 model comparison (same inner-train / validation / test for every model)."""
import os, sys, difflib, unicodedata
import numpy as np, pandas as pd
from scipy import sparse
from sklearn.metrics import f1_score, recall_score, precision_score, cohen_kappa_score, average_precision_score

# Racine du projet = dossier parent de modelisation/ ; surchargeable par DDI_PROJECT.
# Les scripts sont donc exécutables depuis n'importe quel répertoire courant.
P = os.environ.get("DDI_PROJECT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.environ.get("DDI_OUT", f"{P}/resultats")          # poids des réseaux + probabilités (.npy)
TABLES = f"{P}/tables"                                      # tableaux repris dans le rapport
FIGURES = f"{P}/figures/04_modelisation"                    # figures de la phase 2
for d in (OUT, TABLES, FIGURES):
    os.makedirs(d, exist_ok=True)
SEED = 42

pairs = pd.read_csv(f"{P}/data/processed/pairs_model.csv")
feats = pd.read_parquet(f"{P}/data/processed/drug_features.parquet")
y = pairs.label.to_numpy()
drug_pos = pd.Series(np.arange(len(feats)), index=feats.index)
ia = drug_pos[pairs.drug_a].to_numpy()
ib = drug_pos[pairs.drug_b].to_numpy()


_norm = lambda s: "".join(c for c in unicodedata.normalize("NFD", str(s).strip().lower())
                          if unicodedata.category(c) != "Mn")

# Noms acceptés en entrée : DCI françaises et anglaises de name_lookup.csv + noms du référentiel.
_lookup = pd.read_csv(f"{P}/data/processed/name_lookup.csv")
_alias = {_norm(n): d for n, d in zip(_lookup.nom, _lookup.drug) if d in feats.index}
_alias.update({_norm(d): d for d in feats.index})


def resolve_drug(name):
    """DCI française ou anglaise -> nom du référentiel, ou None. Renvoie aussi 3 suggestions proches."""
    key = _norm(name)
    if key in _alias:
        return _alias[key], []
    return None, difflib.get_close_matches(key, _alias.keys(), n=3, cutoff=0.75)


def drug_matrix():
    """Per-drug input for the Siamese net: fingerprint bits, standardised descriptors (log for long tails), ATC flags."""
    f = feats.copy()
    desc = [c for c in f.columns if c.startswith("desc_")]
    for c in ["desc_mol_wt", "desc_heavy_atoms", "desc_tpsa", "desc_rot_bonds", "desc_h_donors", "desc_h_acceptors"]:
        f[c] = np.log1p(f[c].clip(lower=0))
    f[desc] = ((f[desc] - f[desc].mean()) / (f[desc].std() + 1e-6)).clip(-5, 5)
    return f.to_numpy(np.float32)


def load_X():
    """Pair matrix (158,451 x 3,402). Rebuilt from drug_features.parquet with the Phase 1 function if absent."""
    path = f"{P}/data/processed/X_pairs.npz"
    if not os.path.exists(path):
        sys.path.insert(0, P)
        from ddi_utils import pair_matrix
        X, _ = pair_matrix(pairs, feats)
        sparse.save_npz(path, X.tocsr())
    return sparse.load_npz(path).tocsr()


def splits(split):
    """Return boolean masks (inner_train, val, test). Validation mimics the test protocol:
    random split -> 10% random pairs of train; cold split -> pairs touching 15% of the training drugs."""
    rng = np.random.default_rng(SEED)
    tr = (pairs[f"split_{split}"] == "train").to_numpy()
    te = ~tr
    if split == "random":
        val = tr & (rng.random(len(pairs)) < 0.10)
    else:
        train_drugs = np.unique(np.r_[ia[tr], ib[tr]])
        vd = rng.choice(train_drugs, int(0.15 * len(train_drugs)), replace=False)
        touch = np.isin(ia, vd) | np.isin(ib, vd)
        val = tr & touch
    return tr & ~val, val, te


def pick_threshold(p_val, y_val, target=0.80):
    """Largest P(major) threshold reaching the target major recall on validation (safety operating point)."""
    for t in np.arange(0.60, 0.004, -0.005):
        yp = np.where(p_val[:, 3] >= t, 3, p_val[:, :3].argmax(1))
        if recall_score(y_val, yp, labels=[3], average=None)[0] >= target:
            return round(float(t), 3)
    return 0.005


def metrics(yt, p, t=None):
    yp = p.argmax(1) if t is None else np.where(p[:, 3] >= t, 3, p[:, :3].argmax(1))
    return dict(macroF1=f1_score(yt, yp, average="macro"),
                rec_major=recall_score(yt, yp, labels=[3], average=None)[0],
                prec_major=precision_score(yt, yp, labels=[3], average=None, zero_division=0)[0],
                kappa_w=cohen_kappa_score(yt, yp, weights="quadratic"),
                ap_major=average_precision_score(yt == 3, p[:, 3]))
