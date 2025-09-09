import pandas as pd
import itertools
import json

# === PARAMÈTRES ===
TRAIN_CSV = "scripts/out10/train_bits.csv"
OUTPUT_RULES = "rules10_2.json"

CLAUSE_SIZE = 3          # plus sélectif
MAX_CLAUSES = 12         # plus de couverture par classe
TPR_MIN = 0.65
FPR_MAX = 0.15
TOP_K_BITS = 20          # restreindre la recherche aux bits les + discriminants

# === CHARGEMENT ===
df = pd.read_csv(TRAIN_CSV)
bit_cols = [c for c in df.columns if c != "label"]
classes = sorted(df["label"].unique())

# Détecter la zone des bits "peak one-hot": ici les 6 derniers
PEAK_BINS = 6
peak_start = len(bit_cols) - PEAK_BINS
peak_bits = bit_cols[peak_start:]

# Discriminativité 1-bit (écart de proportions moyen sur classes)
disc_scores = {}
for b in bit_cols:
    p_overall = df[b].mean()
    # moyenne des |p(b=1|c) - p(b=1)| sur classes
    diffs = []
    for c in classes:
        p_c = df.loc[df["label"]==c, b].mean()
        diffs.append(abs(p_c - p_overall))
    disc_scores[b] = sum(diffs)/len(diffs)

# Restreindre la recherche aux TOP_K_BITS + tous les peak bits
top_bits = sorted(bit_cols, key=lambda x: -disc_scores[x])[:TOP_K_BITS]
search_bits = list(dict.fromkeys(top_bits + peak_bits))  # garder l'ordre, uniques

rules = {"classes": list(classes), "dnf": {}}

def clause_stats(df_cls, df_not, combo, values):
    cond_cls = (df_cls[list(combo)] == values).all(axis=1)
    cond_not = (df_not[list(combo)] == values).all(axis=1)
    tpr = cond_cls.mean() if len(df_cls) else 0.0
    fpr = cond_not.mean() if len(df_not) else 0.0

    # fpr_max_par_autre_classe pour être robuste aux confusions ciblées
    fprs = []
    for c2 in df_not["label"].unique():
        part = df_not[df_not["label"]==c2]
        fprs.append(((part[list(combo)] == values).all(axis=1)).mean())
    worst_fpr = max(fprs) if fprs else 0.0

    score = tpr - worst_fpr                 # pénalise la pire confusion
    prec = (cond_cls.sum()) / max(1, (cond_cls.sum() + (cond_not & (df_not[list(combo)] == values).all(axis=1)).sum()))
    return float(tpr), float(worst_fpr), float(score), float(prec)

for cls in classes:
    df_cls = df[df["label"] == cls].copy()
    df_not = df[df["label"] != cls].copy()

    candidates = []

    # clauses CLAUSE_SIZE avec contrainte: >=1 bit "peak"
    for combo in itertools.combinations(search_bits, CLAUSE_SIZE):
        if not any(b in peak_bits for b in combo):
            continue  # imposer 1 ancre spectrale

        for values in itertools.product([0,1], repeat=CLAUSE_SIZE):
            tpr, worst_fpr, score, prec = clause_stats(df_cls, df_not, combo, values)
            if tpr >= TPR_MIN and worst_fpr <= FPR_MAX:
                candidates.append({
                    "combo": combo, "values": values,
                    "tpr": tpr, "worst_fpr": worst_fpr,
                    "score": score, "prec": prec
                })

    # tri par score puis précision puis tpr
    candidates.sort(key=lambda d: (-d["score"], -d["prec"], -d["tpr"]))

    # anti-redondance simple: éviter clauses quasi-identiques (même sous-ensemble 2 bits)
    kept = []
    seen_pairs = set()
    for cand in candidates:
        pairs = tuple(sorted(itertools.combinations(zip(cand["combo"], cand["values"]), 2)))
        if pairs in seen_pairs:
            continue
        seen_pairs.add(pairs)
        kept.append(cand)
        if len(kept) >= MAX_CLAUSES:
            break

    # conversion en format [[idx,bool], ...]
    cls_clauses = []
    for k in kept:
        clause_bits = []
        for bit_name, val in zip(k["combo"], k["values"]):
            clause_bits.append([bit_cols.index(bit_name), bool(val)])
        cls_clauses.append(clause_bits)

    rules["dnf"][cls] = cls_clauses

with open(OUTPUT_RULES, "w") as f:
    json.dump(rules, f, indent=2)

print(f"Rules saved to {OUTPUT_RULES} for {len(classes)} classes.")
