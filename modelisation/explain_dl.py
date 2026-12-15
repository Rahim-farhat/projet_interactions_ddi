"""Explain SymDDI-Net: symmetry check, gradient x input attribution by feature family, top drug features, example pairs."""
import sys, numpy as np, pandas as pd, torch
sys.argv = ["x", "siamese", "cold", "42"]
import common as C
import os
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "dl_models.py")).read().split("ordinal = model_name")[0])  # reuse class definitions
torch.set_num_threads(2)
Dm = torch.tensor(C.drug_matrix()); cols = C.feats.columns.to_numpy()
net = SymDDINet(Dm.shape[1], 4); net.load_state_dict(torch.load(f"{C.OUT}/siamese_cold.pt")); net.eval()
itr, iva, ite = C.splits("cold")
A, B = torch.tensor(C.ia[ite]), torch.tensor(C.ib[ite])
with torch.no_grad():
    p_ab = torch.softmax(net(Dm[A], Dm[B]), 1); p_ba = torch.softmax(net(Dm[B], Dm[A]), 1)
print("symmetry: max |f(a,b)-f(b,a)| =", float((p_ab - p_ba).abs().max()))

# gradient x input wrt the 'major' logit, on test pairs predicted major
sel = torch.where(p_ab.argmax(1) == 3)[0][:3000]
xa = Dm[A[sel]].clone().requires_grad_(True); xb = Dm[B[sel]].clone().requires_grad_(True)
net(xa, xb)[:, 3].sum().backward()
att = (xa.grad * xa + xb.grad * xb).detach().numpy()
fam = np.where(pd.Series(cols).str.startswith("fp_"), "Fingerprint (ECFP4)",
               np.where(pd.Series(cols).str.startswith("desc_"), "Physico-chemical descriptors", "ATC classes"))
absatt = np.abs(att).mean(0)
share = pd.Series(absatt).groupby(fam).sum(); share = (share / share.sum()).round(3)
print("\nshare of |attribution| for 'major' by family:\n", share.to_string())
signed = pd.Series(att.mean(0), index=cols)
print("\nfeatures pushing towards 'major':\n", signed.sort_values(ascending=False).head(10).round(4).to_string())
print("\nfeatures pushing away from 'major':\n", signed.sort_values().head(6).round(4).to_string())

# example pairs (drugs present in the feature table)
names = C.feats.index
def show(a, b):
    if a not in names or b not in names:
        print(f"{a} + {b}: not in feature table"); return
    i, j = C.drug_pos[a], C.drug_pos[b]
    with torch.no_grad():
        p = torch.softmax(net(Dm[[i]], Dm[[j]]), 1)[0].numpy()
    known = C.pairs[((C.pairs.drug_a == min(a, b)) & (C.pairs.drug_b == max(a, b)))]
    lab = int(known.label.iloc[0]) if len(known) else "not in dataset"
    split = known.split_cold.iloc[0] if len(known) else "-"
    print(f"{a} + {b}: P(none,minor,moderate,major)={np.round(p, 2)}  reference label={lab} ({split})")
print()
for a, b in [("clarithromycin", "simvastatin"), ("amiodarone", "simvastatin"), ("fluconazole", "warfarin"),
             ("acetylsalicylic acid", "acetaminophen"), ("ketoconazole", "simvastatin"), ("sildenafil", "nitroglycerin")]:
    show(a, b)
