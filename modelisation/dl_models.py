"""Deep-learning models for Model B.
  siamese      : SymDDI-Net — shared drug encoder + symmetric pair head (sum, product, |diff|), weighted cross-entropy
  siamese_ord  : same network, ordinal head (3 cumulative logits P(y>k), CORAL-style)
  siamese_reg  : same as siamese with input dropout 0.5, hidden dropout 0.5, weight decay 1e-3
  flatmlp      : plain MLP on the 3,402 pre-computed pair features (DL without the Siamese structure)
Usage : python3 modelisation/dl_models.py <modele> <decoupage> <graine>
"""
import sys, time, json, numpy as np, torch, torch.nn as nn
from sklearn.metrics import f1_score
import common as C

model_name, split, seed = sys.argv[1], sys.argv[2], int(sys.argv[3])
torch.manual_seed(seed); np.random.seed(seed); torch.set_num_threads(2)
itr, iva, ite = C.splits(split)
y = torch.tensor(C.y)
counts = np.bincount(C.y[itr], minlength=4)
w = torch.tensor(len(C.y[itr]) / (4 * counts), dtype=torch.float32)  # 'balanced' class weights


class DrugEncoder(nn.Module):
    def __init__(self, d_in, h=512, d_out=256, p_in=0.2, p=0.3):
        super().__init__()
        self.net = nn.Sequential(nn.Dropout(p_in), nn.Linear(d_in, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(p),
                                 nn.Linear(h, d_out), nn.BatchNorm1d(d_out), nn.ReLU())

    def forward(self, x):
        return self.net(x)


class SymDDINet(nn.Module):
    """f(a,b) = g([h_a + h_b ; h_a * h_b ; |h_a - h_b|]) with h = shared encoder -> symmetric by construction."""
    def __init__(self, d_in, n_out, d=256, p_in=0.2, p=0.3):
        super().__init__()
        self.enc = DrugEncoder(d_in, d_out=d, p_in=p_in, p=p)
        self.head = nn.Sequential(nn.Linear(3 * d, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.3),
                                  nn.Linear(256, n_out))

    def forward(self, xa, xb):
        ha, hb = self.enc(xa), self.enc(xb)
        return self.head(torch.cat([ha + hb, ha * hb, (ha - hb).abs()], 1))


class FlatMLP(nn.Module):
    def __init__(self, d_in, n_out):
        super().__init__()
        self.net = nn.Sequential(nn.Dropout(0.2), nn.Linear(d_in, 512), nn.BatchNorm1d(512), nn.ReLU(), nn.Dropout(0.3),
                                 nn.Linear(512, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.3), nn.Linear(256, n_out))

    def forward(self, x):
        return self.net(x)


ordinal = model_name == "siamese_ord"
n_out = 3 if ordinal else 4
if model_name.startswith("siamese"):
    Dm = torch.tensor(C.drug_matrix())
    A, B = torch.tensor(C.ia), torch.tensor(C.ib)
    reg = model_name == "siamese_reg"   # stronger regularisation for unseen drugs
    net = SymDDINet(Dm.shape[1], n_out, p_in=0.5 if reg else 0.2, p=0.5 if reg else 0.3)
    def fwd(idx):
        return net(Dm[A[idx]], Dm[B[idx]])
else:
    X = C.load_X().astype(np.float32)
    net = FlatMLP(X.shape[1], n_out)
    def fwd(idx):
        return net(torch.from_numpy(X[idx.numpy()].toarray()))


def loss_fn(logits, yb):
    if not ordinal:
        return nn.functional.cross_entropy(logits, yb, weight=w)
    target = torch.stack([(yb > k).float() for k in range(3)], 1)   # cumulative targets y>0, y>1, y>2
    per = nn.functional.binary_cross_entropy_with_logits(logits, target, reduction="none").sum(1)
    return (per * w[yb]).mean()


def to_proba(logits):
    if not ordinal:
        return torch.softmax(logits, 1)
    s = torch.sigmoid(logits)
    s = torch.cummin(s, 1).values                                    # enforce P(y>0) >= P(y>1) >= P(y>2)
    one = torch.ones(len(s), 1); zero = torch.zeros(len(s), 1)
    cum = torch.cat([one, s, zero], 1)
    return (cum[:, :-1] - cum[:, 1:]).clamp_min(0)


@torch.no_grad()
def predict(mask):
    net.eval(); idx = torch.tensor(np.where(mask)[0]); out = []
    for i in range(0, len(idx), 8192):
        out.append(to_proba(fwd(idx[i:i + 8192])))
    return torch.cat(out).numpy()


opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-3 if model_name == "siamese_reg" else 1e-4)
sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=2)
tr_idx = torch.tensor(np.where(itr)[0])
best, best_state, bad, t0, hist = -1, None, 0, time.time(), []
for epoch in range(40):
    net.train(); perm = tr_idx[torch.randperm(len(tr_idx))]
    for i in range(0, len(perm), 1024):
        b = perm[i:i + 1024]
        opt.zero_grad(); loss = loss_fn(fwd(b), y[b]); loss.backward(); opt.step()
    pv = predict(iva); f1 = f1_score(C.y[iva], pv.argmax(1), average="macro"); sched.step(f1); hist.append(round(f1, 4))
    if f1 > best:
        best, bad, best_state = f1, 0, {k: v.clone() for k, v in net.state_dict().items()}
    else:
        bad += 1
        if bad >= 5:
            break
net.load_state_dict(best_state)
np.save(f"{C.OUT}/{model_name}_s{seed}_{split}_val.npy", predict(iva))
np.save(f"{C.OUT}/{model_name}_s{seed}_{split}_test.npy", predict(ite))
if model_name == "siamese" and seed == 42:
    torch.save(net.state_dict(), f"{C.OUT}/siamese_{split}.pt")
print(json.dumps(dict(model=model_name, split=split, seed=seed, epochs=len(hist), best_val_macroF1=round(best, 4),
                      secs=round(time.time() - t0), params=sum(p.numel() for p in net.parameters()), val_curve=hist)))
