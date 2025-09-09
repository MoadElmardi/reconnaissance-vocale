import pandas as pd
import itertools
import json

TRAIN_CSV = "scripts/out10/train_bits.csv"     # adapte le chemin
OUTPUT_RULES = "regles/rules10_3.json"

# Hypothèse initiale : les N derniers bits sont le one-hot de la bande de pic
ASSUME_PEAK_LAST = True
PEAK_BINS = 6    # adapte si tu as 4/5/8 bins au lieu de 6

# Paramètres de départ
TOP_K_BITS_START = 24
CLAUSE_SIZES_TRY   = [3, 2]           # on essaie d'abord 3 bits, puis 2 bits
PASSES = [
    # (TPR_MIN, FPR_MAX, TOP_K_BITS, require_peak)
    (0.70, 0.12, TOP_K_BITS_START, True),
    (0.65, 0.15, TOP_K_BITS_START, True),
    (0.60, 0.20, TOP_K_BITS_START, True),
    (0.60, 0.20, TOP_K_BITS_START+12, True),
    (0.55, 0.25, TOP_K_BITS_START+24, True),
    # si toujours rien, on lâche la contrainte peak :
    (0.60, 0.20, TOP_K_BITS_START+24, False),
    (0.55, 0.25, TOP_K_BITS_START+36, False),
]
MAX_CLAUSES = 12

df = pd.read_csv(TRAIN_CSV)
bit_cols = [c for c in df.columns if c != "label"]
classes = sorted(df["label"].unique())

# Détection (optionnelle) de la zone peak
if ASSUME_PEAK_LAST and len(bit_cols) >= PEAK_BINS:
    peak_bits = bit_cols[-PEAK_BINS:]
else:
    peak_bits = []  # on ne sait pas isoler les peaks

# Score de discriminativité 1-bit
disc_scores = {}
p_overall = {b: df[b].mean() for b in bit_cols}
for b in bit_cols:
    diffs = []
    for c in classes:
        p_c = df.loc[df["label"]==c, b].mean()
        diffs.append(abs(p_c - p_overall[b]))
    disc_scores[b] = sum(diffs)/len(diffs)

def clause_stats(df_cls, df_not, combo, values):
    mask_cls = (df_cls[list(combo)] == values).all(axis=1)
    mask_not = (df_not[list(combo)] == values).all(axis=1)
    tpr = mask_cls.mean() if len(df_cls) else 0.0
    fpr = mask_not.mean() if len(df_not) else 0.0
    # pire FPR par autre classe
    worst = 0.0
    for c2 in df_not["label"].unique():
        part = df_not[df_not["label"]==c2]
        worst = max(worst, ((part[list(combo)] == values).all(axis=1)).mean())
    score = tpr - worst
    # précision (indicative)
    tp = int(mask_cls.sum()); fp = int(mask_not.sum())
    prec = tp / max(1, tp + fp)
    return float(tpr), float(worst), float(score), float(prec)

rules = {"classes": list(classes), "dnf": {}}

for cls in classes:
    df_cls = df[df["label"] == cls].copy()
    df_not = df[df["label"] != cls].copy()

    # on retentera plusieurs passes
    kept = []
    for clause_size in CLAUSE_SIZES_TRY:
        if kept:
            break  # on a déjà trouvé des clauses avec une taille plus grande

        for (TPR_MIN, FPR_MAX, TOP_K_BITS, require_peak) in PASSES:
            # sélection des bits candidats
            top_bits = sorted(bit_cols, key=lambda x: -disc_scores[x])[:TOP_K_BITS]
            search_bits = list(dict.fromkeys(top_bits + (peak_bits if peak_bits else [])))

            candidates = []
            for combo in itertools.combinations(search_bits, clause_size):
                if require_peak and peak_bits:
                    if not any(b in peak_bits for b in combo):
                        continue

                for values in itertools.product([0,1], repeat=clause_size):
                    tpr, worst_fpr, score, prec = clause_stats(df_cls, df_not, combo, values)
                    if tpr >= TPR_MIN and worst_fpr <= FPR_MAX:
                        candidates.append({
                            "combo": combo, "values": values,
                            "tpr": tpr, "worst_fpr": worst_fpr,
                            "score": score, "prec": prec
                        })

            # tri + anti-redondance
            candidates.sort(key=lambda d: (-d["score"], -d["prec"], -d["tpr"]))
            seen_pairs = set()
            for cand in candidates:
                # anti-doublon : même 2-sous-ensemble
                pairs = tuple(sorted(itertools.combinations(zip(cand["combo"], cand["values"]), min(2, clause_size))))
                if pairs in seen_pairs:
                    continue
                seen_pairs.add(pairs)
                kept.append(cand)
                if len(kept) >= MAX_CLAUSES:
                    break

            if kept:
                print(f"[{cls}] {len(kept)} clauses avec size={clause_size}, "
                      f"TPR≥{TPR_MIN}, FPR≤{FPR_MAX}, TOP_K={TOP_K_BITS}, "
                      f"require_peak={require_peak}")
                break  # on passe à la classe suivante

    # si toujours rien, fallback minimal : meilleures 1-bit (très conservateur)
    if not kept:
        print(f"[{cls}] Aucune clause trouvée — fallback 1-bit.")
        onebit_candidates = []
        for b in bit_cols:
            for val in [0,1]:
                tpr, worst_fpr, score, prec = clause_stats(df_cls, df_not, [b], [val])
                onebit_candidates.append({
                    "combo": (b,), "values": (val,),
                    "tpr": tpr, "worst_fpr": worst_fpr,
                    "score": score, "prec": prec
                })
        onebit_candidates.sort(key=lambda d: (-d["score"], -d["prec"], -d["tpr"]))
        kept = onebit_candidates[:max(3, MAX_CLAUSES//2)]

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
