"""Modeles classiques, meme protocole. Usage : python3 modelisation/classic.py <modele> <decoupage>"""
import sys, time, json, numpy as np
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
import lightgbm as lgb
import common as C

name, split = sys.argv[1], sys.argv[2]
itr, iva, ite = C.splits(split)
if name == "identity":
    # Sonde d'identite : seule l'identite des deux medicaments (one-hot a + one-hot b, symetrique, n_drugs colonnes).
    n, nd = len(C.y), len(C.feats)
    r = np.arange(n)
    X = sparse.csr_matrix((np.ones(2 * n, np.float32), (np.r_[r, r], np.r_[C.ia, C.ib])), shape=(n, nd))
else:
    X = C.load_X().astype(np.float32)
t0 = time.time()
if name == "majority":
    p = np.bincount(C.y[itr], minlength=4) / itr.sum()
    pv, pt = np.tile(p, (iva.sum(), 1)), np.tile(p, (ite.sum(), 1))
else:
    if name in ("logreg", "identity"):
        m = LogisticRegression(C=0.1, max_iter=400, class_weight="balanced")
    elif name == "rf":
        m = RandomForestClassifier(n_estimators=150, max_features="sqrt", min_samples_leaf=3, n_jobs=2,
                                   class_weight="balanced_subsample", random_state=C.SEED)
    elif name == "lgbm":
        m = lgb.LGBMClassifier(n_estimators=400, learning_rate=0.1, num_leaves=63, colsample_bytree=0.3, subsample=0.8,
                               subsample_freq=1, class_weight="balanced", min_child_samples=40, verbose=-1, n_jobs=2,
                               random_state=C.SEED)
    m.fit(X[itr], C.y[itr])
    pv, pt = m.predict_proba(X[iva]), m.predict_proba(X[ite])
np.save(f"{C.OUT}/{name}_{split}_val.npy", pv); np.save(f"{C.OUT}/{name}_{split}_test.npy", pt)
print(json.dumps(dict(model=name, split=split, secs=round(time.time() - t0))), flush=True)
