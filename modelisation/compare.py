"""Collect test metrics for every model (default argmax and safety threshold chosen on validation)."""
import glob, numpy as np, pandas as pd
from sklearn.metrics import f1_score
import common as C

LABELS = {"majority": "Majority class", "identity": "Identity probe", "lgbm": "LightGBM",
          "siamese": "SymDDI-Net (DL, proposed)", "ens": "Ensemble LightGBM + SymDDI-Net"}
rows = []
for split in ["random", "cold"]:
    _, iva, ite = C.splits(split)
    yv, yt = C.y[iva], C.y[ite]
    src = C.pairs.source.to_numpy()[ite]
    probs = {}
    for m in LABELS:
        if m == "ens":
            continue
        tv = sorted(glob.glob(f"{C.OUT}/{m}_s*_{split}_test.npy")) or sorted(glob.glob(f"{C.OUT}/{m}_{split}_test.npy"))
        if not tv:
            continue
        probs[m] = [(np.load(f.replace("_test", "_val")), np.load(f)) for f in tv]
    if "lgbm" in probs and "siamese" in probs:
        s42 = (np.mean([r[0] for r in probs["siamese"]], 0), np.mean([r[1] for r in probs["siamese"]], 0))  # seed-averaged net
        probs["ens"] = [((probs["lgbm"][0][0] + s42[0]) / 2, (probs["lgbm"][0][1] + s42[1]) / 2)]
    for m, runs in probs.items():
        res = []
        for pv, pt in runs:
            t = C.pick_threshold(pv, yv)
            d = {k + "": v for k, v in C.metrics(yt, pt).items()}
            s = C.metrics(yt, pt, t)
            d.update(thr=t, safe_rec_major=s["rec_major"], safe_prec_major=s["prec_major"], safe_macroF1=s["macroF1"])
            mask = np.isin(src, ["ANSM seule", "tirée (aucune)"])
            d["F1_ANSM_only"] = f1_score(yt[mask], pt[mask].argmax(1), average="macro")
            res.append(d)
        df = pd.DataFrame(res)
        row = dict(model=LABELS[m], split=split, n_runs=len(res), **df.mean().round(3).to_dict())
        if len(res) > 1:
            row["macroF1_sd"] = round(df.macroF1.std(), 3)
        rows.append(row)
out = pd.DataFrame(rows)
out.to_csv(f"{C.TABLES}/04_comparaison_modeles.csv", index=False)
pd.set_option("display.width", 250)
print(out.to_string(index=False))
