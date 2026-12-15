"""Predict the severity of one or more drug pairs with a trained SymDDI-Net.

Usage: python3 modelisation/predict.py "clarithromycin+simvastatin" "warfarin+fluconazole"
Options: DDI_SPLIT=cold|random chooses which trained network to load (default cold).
"""
import os, sys, numpy as np, torch, torch.nn as nn
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C

SPLIT = os.environ.get("DDI_SPLIT", "cold")
LEVELS = ["aucune", "mineure", "moderee", "majeure"]


class DrugEncoder(nn.Module):
    def __init__(self, d_in, h=512, d_out=256, p_in=0.2, p=0.3):
        super().__init__()
        self.net = nn.Sequential(nn.Dropout(p_in), nn.Linear(d_in, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(p),
                                 nn.Linear(h, d_out), nn.BatchNorm1d(d_out), nn.ReLU())

    def forward(self, x):
        return self.net(x)


class SymDDINet(nn.Module):
    def __init__(self, d_in, n_out, d=256, p_in=0.2, p=0.3):
        super().__init__()
        self.enc = DrugEncoder(d_in, d_out=d, p_in=p_in, p=p)
        self.head = nn.Sequential(nn.Linear(3 * d, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.3),
                                  nn.Linear(256, n_out))

    def forward(self, xa, xb):
        ha, hb = self.enc(xa), self.enc(xb)
        return self.head(torch.cat([ha + hb, ha * hb, (ha - hb).abs()], 1))


def load_net(split=SPLIT):
    """Return (net, Dm): the trained SymDDI-Net in eval mode and the per-drug input matrix."""
    Dm = torch.tensor(C.drug_matrix())
    net = SymDDINet(Dm.shape[1], 4)
    net.load_state_dict(torch.load(f"{C.OUT}/siamese_{split}.pt", map_location="cpu"))
    net.eval()
    return net, Dm


def predict_pair(net, Dm, a, b):
    """Probabilities (aucune, mineure, moderee, majeure) for two reference drug names."""
    i, j = C.drug_pos[a], C.drug_pos[b]
    with torch.no_grad():
        return torch.softmax(net(Dm[[i]], Dm[[j]]), 1)[0].numpy()


def main(pairs_txt):
    net, Dm = load_net()
    for text in pairs_txt:
        parts = [s for s in text.split("+") if s.strip()]
        if len(parts) != 2:
            print(f"{text}: donner deux medicaments separes par +")
            continue
        resolved, unknown = [], []
        for raw in parts:
            drug, near = C.resolve_drug(raw)
            if drug is None:
                unknown.append((raw.strip(), near))
            else:
                resolved.append(drug)
        if unknown:
            for raw, near in unknown:
                tip = f" ; proche de : {', '.join(near)}" if near else ""
                print(f"{text}: medicament inconnu -> {raw}{tip}")
            continue
        a, b = resolved
        p = predict_pair(net, Dm, a, b)
        best = int(p.argmax())
        detail = "  ".join(f"{lv} {p[k]:.2f}" for k, lv in enumerate(LEVELS))
        print(f"{a} + {b}: {LEVELS[best]} (P={p[best]:.2f})   [{detail}]")


if __name__ == "__main__":
    args = sys.argv[1:]
    if not args:
        print(__doc__)
        sys.exit(1)
    main(args)
