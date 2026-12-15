"""Shared functions for the drug-interaction project (phase 1: collection, understanding, preparation).

Used by the three notebooks:
  01_collecte_donnees.ipynb, 02_comprehension_donnees.ipynb, 03_preparation_donnees.ipynb
"""
import difflib
import hashlib
import re
import unicodedata
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests

# ---------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RAW, INTERIM, PROCESSED = DATA / "raw", DATA / "interim", DATA / "processed"
FIGURES = ROOT / "figures"
TABLES = ROOT / "tables"
for _p in (RAW, INTERIM, PROCESSED, FIGURES, TABLES):
    _p.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- target labels
LABELS = {0: "aucune", 1: "mineure", 2: "modérée", 3: "majeure"}
ANSM_LEVELS = {4: "Contre-indication", 3: "Association déconseillée", 2: "Précaution d'emploi",
               1: "À prendre en compte"}
ANSM_TO_LABEL = {4: 3, 3: 3, 2: 2, 1: 1}
DDINTER_TO_LABEL = {"major": 3, "moderate": 2, "minor": 1}

# ---------------------------------------------------------------- plotting helpers
PALETTE = ["#2F5D8A", "#E07B39", "#4C9A6A", "#B8433C", "#7A68A6", "#8C8C8C"]
SEVERITY_COLORS = {"aucune": "#9AA5B1", "mineure": "#4C9A6A", "modérée": "#E0A030", "majeure": "#B8433C"}


def setup_plots():
    import matplotlib.pyplot as plt
    plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 150, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25,
                         "axes.titleweight": "bold", "axes.titlesize": 12, "font.size": 10})
    return plt


def savefig(fig, phase, name):
    """Save a figure as figures/<phase>/<name>.png and return the path."""
    folder = FIGURES / phase
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}.png"
    fig.savefig(path, bbox_inches="tight")
    return path


def fmt(n):
    """French thousands separator: 12345 -> '12 345'."""
    return f"{n:,.0f}".replace(",", "\u202f")


def save_table(df, name, index=False):
    path = TABLES / f"{name}.csv"
    df.to_csv(path, index=index)
    return path


# ---------------------------------------------------------------- collection
def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def download(name, urls, dest_dir=RAW, timeout=120):
    """Download the first URL that works into dest_dir/name. Files already there are kept.
    Returns a dict describing the file (for the collection manifest)."""
    dest = Path(dest_dir) / name
    info = {"fichier": name, "url": urls[0], "statut": "déjà présent"}
    if not (dest.exists() and dest.stat().st_size > 0):
        info["statut"] = "échec"
        for url in urls:
            try:
                r = requests.get(url, timeout=timeout, headers={"User-Agent": "Mozilla/5.0 (projet etudiant DDI)"})
                r.raise_for_status()
                dest.write_bytes(r.content)
                info.update(statut="téléchargé", url=url)
                break
            except Exception as exc:
                info["erreur"] = str(exc)[:120]
    if dest.exists():
        info.update(taille_ko=round(dest.stat().st_size / 1024, 1), sha256=sha256(dest),
                    date=datetime.fromtimestamp(dest.stat().st_mtime, timezone.utc).strftime("%Y-%m-%d %H:%M"))
    return info


def load_ddinter(raw_dir=RAW):
    frames = []
    for f in sorted(Path(raw_dir).glob("ddinter_downloads_code_*.csv")):
        d = pd.read_csv(f, dtype=str)
        d.columns = [c.strip() for c in d.columns]
        d["atc_file"] = f.stem.split("_")[-1]
        frames.append(d)
    if not frames:
        raise FileNotFoundError("No DDInter CSV in data/raw - run notebook 01 first")
    return pd.concat(frames, ignore_index=True)



# ---------------------------------------------------------------- ANSM thesaurus (PDF parser)
import pdfplumber  # noqa: E402


def strip_accents(s: str) -> str:
    s = unicodedata.normalize("NFKD", str(s))
    return "".join(ch for ch in s if not unicodedata.combining(ch))


def key(s: str) -> str:
    """Matching key: uppercase, no accents, unified apostrophes/dashes, single spaces."""
    s = strip_accents(s).upper()
    s = s.replace("’", "'").replace("‘", "'").replace("–", "-").replace("—", "-")
    s = re.sub(r"\s+", " ", s)
    return s.strip(" .;,")


_LEVEL_RX = [
    (4, re.compile(r"CONTRE[- ]?INDICATION|\bCI\b")),
    (3, re.compile(r"DECONSEILLEE|\bASDEC\b")),
    (2, re.compile(r"PRECAUTION|\bPE\b")),
    (1, re.compile(r"PRENDRE EN COMPTE|\bAPEC\b")),
]


def detect_levels(text: str) -> list:
    t = key(text)
    return sorted({lvl for lvl, rx in _LEVEL_RX if rx.search(t)}, reverse=True)


_BOLD = {"fn": lambda name: "bold" in name.lower()}


def _detect_bold_rule(pdf, sample_pages=30):
    """Some editions name their fonts 'Helvetica-Bold', others only 'CIDFont+F1' (the Sept 2023 PDF was
    printed with 'Microsoft Print To PDF'). If no font name says 'bold', every font other than the
    main body font is treated as bold."""
    names = Counter()
    n = len(pdf.pages)
    for i in range(min(3, n - 1), n, max(1, n // sample_pages)):
        for w in pdf.pages[i].extract_words(extra_attrs=["fontname", "size"]):
            names[w["fontname"]] += 1
    if any("bold" in f.lower() for f in names):
        _BOLD["fn"] = lambda name: "bold" in name.lower()
    else:
        regular = names.most_common(1)[0][0]
        _BOLD["fn"] = lambda name: name != regular
    return names


def _is_bold(fontname: str) -> bool:
    return _BOLD["fn"](fontname)


def _lines(page, tol=1.5):
    """Group words into visual lines: list of dicts with words (each has x0, text, bold, size)."""
    words = page.extract_words(extra_attrs=["fontname", "size"], keep_blank_chars=False, use_text_flow=False)
    words.sort(key=lambda w: (round(w["top"]), w["x0"]))
    lines = []
    for w in words:
        w["bold"] = _is_bold(w["fontname"])
        if lines and abs(lines[-1]["top"] - w["top"]) <= tol:
            lines[-1]["words"].append(w)
        else:
            lines.append({"top": w["top"], "words": [w]})
    for ln in lines:
        ln["words"].sort(key=lambda w: w["x0"])
        ln["x0"] = ln["words"][0]["x0"]
        ln["text"] = " ".join(w["text"] for w in ln["words"])
        ln["size"] = Counter(round(w["size"], 1) for w in ln["words"]).most_common(1)[0][0]
        ln["bold"] = ln["words"][0]["bold"]
    return lines


def _layout_stats(pdf, sample_pages=40):
    """Find font sizes and the x position of the right column from the PDF itself,
    so the parser keeps working if ANSM changed the layout slightly between versions."""
    sizes, bold_sizes, right_x = Counter(), Counter(), []
    n = len(pdf.pages)
    idx = range(min(3, n - 1), n, max(1, n // sample_pages))
    for i in idx:
        for ln in _lines(pdf.pages[i]):
            for w in ln["words"]:
                sizes[round(w["size"], 1)] += 1
                if w["bold"]:
                    bold_sizes[round(w["size"], 1)] += 1
            # bold severity words that are not at the start of the line = right column
            for w in ln["words"][1:]:
                if w["bold"] and not ln["bold"] and detect_levels(w["text"]):
                    right_x.append(w["x0"])
    body = sizes.most_common(1)[0][0]
    bigger_bold = sorted(s for s in bold_sizes if s > body and bold_sizes[s] > 20)
    plus_size = bigger_bold[0] if bigger_bold else body
    header_size = bigger_bold[1] if len(bigger_bold) > 1 else plus_size
    right_x.sort()
    col_split = (right_x[len(right_x) // 2] - 5) if right_x else 300
    return {"body": body, "plus": plus_size, "header": header_size, "col_split": col_split}


def _split_top_level(s: str, sep=","):
    """Split on commas that are not inside parentheses."""
    out, depth, cur = [], 0, ""
    for ch in s:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        if ch == sep and depth == 0:
            out.append(cur)
            cur = ""
        else:
            cur += ch
    out.append(cur)
    return [x.strip() for x in out if x.strip()]


def parse_ansm_thesaurus(pdf_path):
    """Parse the ANSM 'Thésaurus des interactions médicamenteuses' PDF.

    Returns (entries, class_members):
      entries: list of dicts (main, plus, levels, mechanism, conduct, page)
      class_members: {class_key: [member names]} read from the grey zone under each class heading
    """
    pdf = pdfplumber.open(pdf_path)
    _detect_bold_rule(pdf)
    st = _layout_stats(pdf)
    page_h = pdf.pages[0].height
    entries, class_members = [], {}
    main = None            # current main heading
    grey_buf, grey_mode = "", None
    cur = None             # current '+' entry
    last_kind = None
    last_header = (None, 0)

    def close_entry():
        nonlocal cur
        if cur is not None and main is not None:
            cur["levels"] = detect_levels(cur["sev_text"])
            entries.append(cur)
        cur = None

    def close_grey():
        nonlocal grey_buf, grey_mode
        if main is not None and grey_buf.strip().startswith("("):
            inner = grey_buf.strip()
            if inner.endswith(")"):
                inner = inner[1:-1]
            else:
                inner = inner[1:]
            # 'anpu' is a placeholder used under non-drug headings (alcohol, grapefruit): not a class
            members = [m for m in _split_top_level(inner) if m and m.lower() != "anpu"]
            if members:
                class_members[key(main)] = members
        grey_buf, grey_mode = "", None

    def near(a, b):
        return abs(a - b) < 0.6

    for pno, page in enumerate(pdf.pages, start=1):
        for ln in _lines(page):
            text = ln["text"].strip()
            # page number at the top, footer at the bottom
            if ln["top"] < 45 and re.fullmatch(r"\d+", text):
                continue
            if ln["top"] > page_h - 45 or "www.ansm.sante.fr" in text:
                continue
            is_header = ln["bold"] and near(ln["size"], st["header"]) and not text.startswith("+")
            is_plus = ln["bold"] and near(ln["size"], st["plus"]) and text.startswith("+")
            is_plus_cont = (ln["bold"] and near(ln["size"], st["plus"]) and not text.startswith("+")
                            and cur is not None and not cur["mechanism"] and not cur["sev_text"])

            if is_header:
                close_entry()
                wrapped = (last_kind == "header" and grey_mode is None and main is not None
                           and pno == last_header[0] and ln["top"] - last_header[1] < 2 * st["header"])
                if wrapped:
                    main = main + " " + text          # heading wrapped on two lines
                else:
                    close_grey()
                    main = text
                last_header = (pno, ln["top"])
                last_kind = "header"
                continue
            if is_plus:
                close_grey()
                close_entry()
                cur = {"main": main, "plus": text.lstrip("+ ").strip(), "sev_text": "",
                       "mechanism": "", "conduct": "", "page": pno}
                last_kind = "plus"
                continue
            if is_plus_cont:
                cur["plus"] += " " + text
                continue
            # body text
            if cur is None:
                # grey zone under a heading: class members "( ... )" or "Voir aussi : ..."
                if main is None:
                    last_kind = "other"
                    continue
                if text.startswith("Voir aussi"):
                    grey_mode = "voir"
                elif text.startswith("(") and grey_mode is None:
                    grey_mode = "members"
                if grey_mode == "members":
                    grey_buf += " " + text
                last_kind = "grey"
                continue
            left = [w for w in ln["words"] if w["x0"] < st["col_split"]]
            right = [w for w in ln["words"] if w["x0"] >= st["col_split"]]
            if left:
                cur["mechanism"] += " " + " ".join(w["text"] for w in left)
            for w in right:
                if w["bold"]:
                    cur["sev_text"] += " " + w["text"]
                else:
                    cur["conduct"] += " " + w["text"]
            last_kind = "body"
    close_entry()
    close_grey()
    for e in entries:
        for f in ("mechanism", "conduct", "sev_text", "plus"):
            e[f] = re.sub(r"\s+", " ", e[f]).strip()
    return entries, class_members, st


# ---------------------------------------------------------------- ANSM: classes -> substance pairs

_INVERT = re.compile(r"^(?P<x>[^()]+?)\s*\((?P<y>ACIDE|[^()]*\b(?:DE|D'|DU|DES))\)$")


def substance_name(s: str) -> str:
    """French substance name -> clean lowercase form without accents.
    'VALPROÏQUE (ACIDE)' -> 'acide valproique'; 'sodium (bicarbonate de)' -> 'bicarbonate de sodium'."""
    k = key(s)
    m = _INVERT.match(k)
    if m:
        y, x = m.group("y").strip(), m.group("x").strip()
        k = f"{y}{x}" if y.endswith("'") else f"{y} {x}"
    k = re.sub(r"\s*\([^()]*\)\s*", " ", k)       # drop qualifiers such as (VOIE ORALE)
    return re.sub(r"\s+", " ", k).strip().lower()


def build_class_index(class_members):
    idx = dict(class_members)
    for ck, members in class_members.items():
        short = re.sub(r"\s*\([^()]*\)", "", ck).strip()
        idx.setdefault(short, members)
    return idx


def resolve_entity(name: str, class_idx) -> tuple:
    """ANSM heading or '+' name -> (list of French substances, is_class)."""
    k = key(name)
    if k in class_idx:
        return [substance_name(m) for m in class_idx[k]], True
    parts = [k]
    m = re.search(r"\(?\s*ET,? PAR EXTRAPOLATION,?\s*(.+?)\)?$", k)
    if m:
        base = k[: m.start()].strip()
        extra = re.split(r",| ET ", m.group(1))
        parts = [base] + [e.strip() for e in extra if e.strip()]
    out, is_class = [], False
    for p in parts:
        for piece in p.split(" + "):          # fixed combinations, e.g. OMBITASVIR + PARITAPREVIR
            piece = piece.strip()
            if piece.startswith("AUTRES "):    # '+ AUTRES AMINOSIDES' under the AMINOSIDES heading
                rest = piece[len("AUTRES "):]
                for cand in (rest, "MEDICAMENTS " + rest, rest.replace("MEDICAMENTS ", "", 1)):
                    if cand in class_idx:
                        piece = cand
                        break
            if piece in class_idx:
                out += [substance_name(x) for x in class_idx[piece]]
                is_class = True
                continue
            short = re.sub(r"\s*\([^()]*\)", "", piece).strip()
            if short in class_idx and not _INVERT.match(piece):
                out += [substance_name(x) for x in class_idx[short]]
                is_class = True
            else:
                out.append(substance_name(piece))
    return sorted(set(o for o in out if o)), is_class


_SECTION_RX = re.compile(r"(CONTRE[- ]?INDICATION|ASSOCIATION DECONSEILLEE|PRECAUTION D'EMPLOI|A PRENDRE EN COMPTE)")


def member_levels(entry, substances):
    """For entries with several levels (e.g. 'CI - ASDEC - PE'), find which substances each level
    names in the 'conduite à tenir' text. Returns {substance: level} for the substances mentioned."""
    parts = _SECTION_RX.split(key(entry["conduct"]))
    found = {}
    for i in range(1, len(parts) - 1, 2):
        lvl = detect_levels(parts[i])
        section = parts[i + 1].lower()
        for s in substances:
            if lvl and re.search(r"\b" + re.escape(s) + r"\b", section):
                found[s] = max(found.get(s, 0), lvl[0])
    return found


def expand_ansm(entries, class_members) -> pd.DataFrame:
    """One row per unordered pair of French substances.
    Several levels in one entry: if the text names the substances each level applies to, use that
    (others get the mildest level); if the levels depend on dose or patient instead, keep the most
    severe one, since missing a dangerous pair is worse than a false alarm."""
    class_idx = build_class_index(class_members)
    rows = []
    for e in entries:
        A, a_cls = resolve_entity(e["main"], class_idx)
        B, b_cls = resolve_entity(e["plus"], class_idx)
        named = member_levels(e, set(A) | set(B)) if len(e["levels"]) > 1 else {}
        for a in A:
            for b in B:
                if a == b:
                    continue
                if named:
                    lvl = max(named.get(a, 0), named.get(b, 0)) or min(e["levels"])
                else:
                    lvl = max(e["levels"])
                x, y = sorted((a, b))
                rows.append((x, y, lvl, min(e["levels"]), not (a_cls or b_cls),
                             e["main"], e["plus"]))
    df = pd.DataFrame(rows, columns=["fr_a", "fr_b", "ansm_level", "ansm_level_min", "direct",
                                     "src_main", "src_plus"])
    df = (df.sort_values(["ansm_level", "direct"], ascending=False)
            .groupby(["fr_a", "fr_b"], as_index=False)
            .agg(ansm_level=("ansm_level", "max"), ansm_level_min=("ansm_level_min", "min"),
                 direct=("direct", "max"), n_sources=("src_main", "size"),
                 src_main=("src_main", "first"), src_plus=("src_plus", "first")))
    return df


# ---------------------------------------------------------------- French -> English names
MANUAL_FR_EN = {
    "alcool": "ethanol", "millepertuis": "st. john's wort", "theine": "caffeine", "cafeine": "caffeine",
    "adrenaline": "epinephrine", "noradrenaline": "norepinephrine", "fer": "iron",
    "trinitrine": "nitroglycerin", "acide folinique": "folinic acid",
    # INN (WHO, French usage) -> name used by DDInter (US usage)
    "paracetamol": "acetaminophen", "glibenclamide": "glyburide", "pethidine": "meperidine",
    "colecalciferol": "cholecalciferol",
    "pamplemousse": None,   # food, not a drug
}
ANIONS = {"chlorure": "chloride", "bicarbonate": "bicarbonate", "carbonate": "carbonate", "sulfate": "sulfate",
          "gluconate": "gluconate", "citrate": "citrate", "hydroxyde": "hydroxide", "oxyde": "oxide",
          "phosphate": "phosphate", "acetate": "acetate", "lactate": "lactate", "iodure": "iodide",
          "fluorure": "fluoride", "oxybate": "oxybate"}
CATIONS = {"sodium": "sodium", "potassium": "potassium", "calcium": "calcium", "magnesium": "magnesium",
           "aluminium": "aluminium", "fer": "iron", "zinc": "zinc", "lithium": "lithium"}
SALT_ADJ = {"sodique": "sodium", "potassique": "potassium", "calcique": "calcium", "magnesique": "magnesium"}


def fr_candidates(fr):
    """Spelling rules French INN -> English INN, most likely first."""
    n = strip_accents(fr).lower().strip()
    n = re.sub(r"\s+par voie .*$", "", n)
    if n in MANUAL_FR_EN:
        return [MANUAL_FR_EN[n]] if MANUAL_FR_EN[n] else []
    cands = [n]
    m = re.match(r"^acide (.+?)ique$", n)
    if m:
        cands.insert(0, f"{m.group(1)}ic acid")                 # acide valproique -> valproic acid
    m = re.match(r"^(.+?) d[e'] ?(\w+)$", n)
    if m and m.group(1) in ANIONS and m.group(2) in CATIONS:   # chlorure de potassium -> potassium chloride
        cands.insert(0, f"{CATIONS[m.group(2)]} {ANIONS[m.group(1)]}")
    m = re.match(r"^(.+) (sodique|potassique|calcique|magnesique)$", n)
    if m:                                                       # docusate sodique -> docusate sodium
        cands.insert(0, f"{m.group(1)} {SALT_ADJ[m.group(2)]}")
    if n.endswith("e"):
        cands.append(n[:-1])                                    # warfarine -> warfarin
    cands += [c.replace("ciclo", "cyclo") for c in list(cands) if "ciclo" in c]
    return list(dict.fromkeys(cands))


def map_fr_to_en(fr_names, dd_vocab, atc_vocab, cutoff=0.93):
    """French substance names -> English names found in DDInter (preferred) or WHO ATC.
    Returns a table fr, en, method (rule->ddinter, rule->atc, fuzzy, rule only, unmatched)."""
    vocab = sorted(dd_vocab | atc_vocab)
    rows = []
    for fr in sorted(fr_names):
        cands = fr_candidates(fr)
        en, how, score = None, "unmatched", None
        for c in cands:
            if c in dd_vocab:
                en, how = c, "rule->ddinter"
                break
        if en is None:
            for c in cands:
                if c in atc_vocab:
                    en, how = c, "rule->atc"
                    break
        if en is None and cands:
            best = (None, 0)
            for c in cands:
                close = difflib.get_close_matches(c, vocab, n=1, cutoff=cutoff)
                if close:
                    r = difflib.SequenceMatcher(None, c, close[0]).ratio()
                    best = max(best, (close[0], r), key=lambda t: t[1])
            if best[0]:
                en, how, score = best[0], "fuzzy", round(best[1], 3)
        if en is None and cands and fr not in MANUAL_FR_EN:
            en, how = cands[0], "rule only"
        rows.append((fr, en, how, score))
    return pd.DataFrame(rows, columns=["fr", "en", "method", "fuzzy_score"])


# ---------------------------------------------------------------- chemical features
DESCRIPTOR_NAMES = ["mol_wt", "logp", "tpsa", "h_donors", "h_acceptors", "rot_bonds", "rings", "arom_rings",
                    "frac_csp3", "heavy_atoms"]


def drug_feature_table(smiles_of, atc_of, fp_bits=1024):
    """One row per drug: Morgan fingerprint bits, 10 RDKit descriptors, ATC level-1 and level-2 flags."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Descriptors, rdFingerprintGenerator
    RDLogger.DisableLog("rdApp.*")
    morgan = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=fp_bits)
    funcs = [Descriptors.MolWt, Descriptors.MolLogP, Descriptors.TPSA, Descriptors.NumHDonors,
             Descriptors.NumHAcceptors, Descriptors.NumRotatableBonds, Descriptors.RingCount,
             Descriptors.NumAromaticRings, Descriptors.FractionCSP3, Descriptors.HeavyAtomCount]
    atc1 = sorted({c[0] for cs in atc_of.values() for c in cs})
    atc2 = sorted({c[:3] for cs in atc_of.values() for c in cs})
    rows, failed = {}, []
    for drug, smi in sorted(smiles_of.items()):
        mol = Chem.MolFromSmiles(smi) if isinstance(smi, str) else None
        if mol is None:
            failed.append(drug)
            continue
        mol = max(Chem.GetMolFrags(mol, asMols=True), key=lambda m: m.GetNumHeavyAtoms())  # drop salt part
        fp = np.zeros(fp_bits, dtype=np.uint8)
        fp[list(morgan.GetFingerprint(mol).GetOnBits())] = 1
        codes = atc_of.get(drug, set())
        rows[drug] = np.concatenate([fp, [f(mol) for f in funcs],
                                     [any(c[0] == g for c in codes) for g in atc1],
                                     [any(c[:3] == g for c in codes) for g in atc2]]).astype(np.float32)
    cols = ([f"fp_{i}" for i in range(fp_bits)] + [f"desc_{d}" for d in DESCRIPTOR_NAMES]
            + [f"atc1_{g}" for g in atc1] + [f"atc2_{g}" for g in atc2])
    feats = pd.DataFrame.from_dict(rows, orient="index", columns=cols)
    feats.index.name = "drug"
    return feats, failed


def pair_matrix(pairs_df, feats):
    """Order-independent pair features [A+B, |A-B|, A*B] for every drug feature (sparse matrix)."""
    from scipy import sparse
    binary = [c for c in feats.columns if not c.startswith("desc_")]
    desc = [c for c in feats.columns if c.startswith("desc_")]
    pos = pd.Series(np.arange(len(feats)), index=feats.index)
    ia, ib = pos[pairs_df.drug_a].to_numpy(), pos[pairs_df.drug_b].to_numpy()
    B = sparse.csr_matrix(feats[binary].to_numpy(np.float32))
    D = feats[desc].to_numpy(np.float32)
    D = (D - D.mean(0)) / (D.std(0) + 1e-6)
    Ba, Bb, Da, Db = B[ia], B[ib], D[ia], D[ib]
    X = sparse.hstack([Ba + Bb, abs(Ba - Bb), Ba.multiply(Bb),
                       sparse.csr_matrix(np.hstack([Da + Db, np.abs(Da - Db), Da * Db]))]).tocsr()
    names = ([f"sum_{c}" for c in binary] + [f"absdiff_{c}" for c in binary] + [f"prod_{c}" for c in binary]
             + [f"sum_{c}" for c in desc] + [f"absdiff_{c}" for c in desc] + [f"prod_{c}" for c in desc])
    return X, names


def sample_negatives(pool_cov, pool_all, known, n, rng):
    """Random pairs (one drug from pool_cov, one from pool_all) that are in neither reference."""
    pool_cov = np.array(sorted(pool_cov), dtype=object)
    pool_all = np.array(sorted(pool_all), dtype=object)
    neg = set()
    for _ in range(20):
        if len(neg) >= n or len(pool_cov) == 0:
            break
        for a, b in zip(rng.choice(pool_cov, 2 * n), rng.choice(pool_all, 2 * n)):
            x, y = (a, b) if a < b else (b, a)
            if a != b and (x, y) not in known:
                neg.add((x, y))
                if len(neg) >= n:
                    break
    return pd.DataFrame(sorted(neg), columns=["drug_a", "drug_b"])


def load_pddiansm_fallback(raw_dir=RAW):
    """Oct 2020 thesaurus pre-parsed by pddiansm -> same structures as parse_ansm_thesaurus()."""
    import json
    ref = json.loads((Path(raw_dir) / "ansm_2020_thesaurus.json").read_text(encoding="utf-8"))
    idx = json.loads((Path(raw_dir) / "ansm_2020_index_substances.json").read_text(encoding="utf-8"))
    entries = []
    for r in ref:
        levels = sorted({lv for s in r["severity_levels"] for lv in detect_levels(s["level"])}, reverse=True)
        if levels:
            entries.append({"main": r["main_drug"], "plus": r["plus_drug"], "levels": levels,
                            "sev_text": " ".join(s["level"] for s in r["severity_levels"]),
                            "mechanism": r["interaction_mechanism"], "page": None,
                            "conduct": " ".join(s["level"] + " " + s["info"] for s in r["severity_levels"])})
    classes = {}
    for s in idx:
        for c in s["drug_classes"]:
            classes.setdefault(key(c), []).append(s["substance"])
    return entries, classes


def profile(df, name=None):
    """Column profile: type, distinct values, % missing (empty strings count as missing), example."""
    def missing(s):
        return (s.isna() | s.astype(str).str.strip().isin(["", "nan", "None"])).mean()
    out = pd.DataFrame({
        "colonne": df.columns,
        "type": [str(t) for t in df.dtypes],
        "valeurs_distinctes": [df[c].astype(str).nunique() for c in df.columns],
        "manquantes_%": [round(100 * missing(df[c]), 1) for c in df.columns],
        "exemple": [str(df[c].dropna().iloc[0])[:45] if df[c].notna().any() else "" for c in df.columns],
    })
    if name:
        save_table(out, name)
    return out
