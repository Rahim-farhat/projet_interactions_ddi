"""Analyse jetable : metriques sur le test cold, separees selon que la paire a 1 ou 2 medicaments nouveaux.
Lecture seule : n'ecrit aucun fichier du projet, ne reentraine rien (SymDDI-Net rechargee depuis siamese_cold.pt)."""
import sys, os, numpy as np, pandas as pd, torch
sys.argv = ["x", "siamese", "cold", "42"]
import common as C
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "dl_models.py")).read().split("ordinal = model_name")[0])
from sklearn.metrics import f1_score

# a. ensemble cold = medicaments qui n'apparaissent dans aucune paire de train cold
tr = (C.pairs.split_cold == "train").to_numpy()
seen = set(C.ia[tr]) | set(C.ib[tr])
itr, iva, ite = C.splits("cold")
assert (ite == ~tr).all()
cold = set(range(len(C.feats))) - seen
new_a, new_b = ~np.isin(C.ia, list(seen)), ~np.isin(C.ib, list(seen))
both = (new_a & new_b)[ite]
print(f"medicaments cold: {len(cold)} | test cold: {ite.sum()} | deux nouveaux: {both.sum()} | un seul: {(~both).sum()}")
yt = C.y[ite]

# d. effectifs par classe
cnt = lambda m: np.bincount(yt[m], minlength=4)
print("classes 0..3  deux nouveaux:", cnt(both), "| complement:", cnt(~both), "| total test cold:", cnt(np.ones_like(both)))

def report(nom, pt):
    for lab, m in (("2 nouveaux", both), ("1 nouveau (complement)", ~both), ("tout le test", np.ones_like(both))):
        d = C.metrics(yt[m], pt[m])
        print(f"{nom:28s} {lab:24s} n={m.sum():6d} macroF1={d['macroF1']:.3f} rec_major={d['rec_major']:.3f} prec_major={d['prec_major']:.3f}")

# b. sonde d'identite (npy produits par classic.py)
report("identity", np.load(f"{C.OUT}/identity_cold_test.npy"))
report("majority (reference, recalcul)", np.tile(np.bincount(C.y[itr], minlength=4) / itr.sum(), (ite.sum(), 1)))

# c. SymDDI-Net depuis le .pt (graine 42 uniquement : seul poids conserve)
Dm = torch.tensor(C.drug_matrix())
net = SymDDINet(Dm.shape[1], 4); net.load_state_dict(torch.load(f"{C.OUT}/siamese_cold.pt")); net.eval()
A, B = torch.tensor(C.ia[ite]), torch.tensor(C.ib[ite])
with torch.no_grad():
    ps = torch.cat([torch.softmax(net(Dm[A[i:i+8192]], Dm[B[i:i+8192]]), 1) for i in range(0, len(A), 8192)]).numpy()
report("SymDDI-Net (seed 42, .pt)", ps)
