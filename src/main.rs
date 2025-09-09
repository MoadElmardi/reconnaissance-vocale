use anyhow::{Context, Result, bail, anyhow};
use csv::{Reader, StringRecord};
use serde_json::Value;
use std::{collections::HashMap, fs::File};
use tfhe::boolean::{gen_keys, ciphertext::Ciphertext, prelude::*};

// -------------------- Dataset I/O --------------------

#[derive(Debug)]
struct Dataset {
    labels: Vec<String>,
    bits: Vec<Vec<bool>>,
    bit_names: Vec<String>,
}

fn parse_bool_loose(s: &str) -> Result<bool> {
    let sl = s.trim();
    match sl {
        "1" | "true" | "True" | "TRUE" => Ok(true),
        "0" | "false" | "False" | "FALSE" => Ok(false),
        _ => {
            // tolère "1.0", "0.0", etc.
            let v: f64 = sl.parse().context("valeur binaire invalide")?;
            Ok(v != 0.0)
        }
    }
}

fn load_bits_csv(path: &str) -> Result<Dataset> {
    let mut rdr = Reader::from_path(path)?;
    let headers = rdr.headers()?.clone();

    let first = headers.get(0).context("headers vides")?;
    if first != "label" {
        bail!("Première colonne attendue: 'label', trouvée: '{}'", first);
    }

    let bit_names: Vec<String> = headers.iter().skip(1).map(|s| s.to_string()).collect();

    let mut labels = Vec::new();
    let mut bits = Vec::new();

    for rec in rdr.records() {
        let rec: StringRecord = rec?;
        let label = rec.get(0).context("label manquant")?.to_string();
        labels.push(label);

        let mut row = Vec::with_capacity(bit_names.len());
        for i in 1..rec.len() {
            let b = parse_bool_loose(rec.get(i).unwrap())?;
            row.push(b);
        }
        bits.push(row);
    }

    Ok(Dataset {
        labels,
        bits,
        bit_names,
    })
}

// -------------------- Rules I/O --------------------

#[derive(Debug)]
struct Rules {
    classes: Vec<String>,
    // DNF: par classe, une liste de clauses; une clause = liste de (index_bit, valeur_attendue)
    dnf: HashMap<String, Vec<Vec<(usize, bool)>>>,
    // optionnel: poids par clause (même structure que dnf: par classe, un vecteur de poids aligné aux clauses)
    weights: HashMap<String, Vec<f32>>,
}

fn load_rules(path: &str) -> Result<Rules> {
    let v: Value = serde_json::from_reader(File::open(path)?)?;

    let classes: Vec<String> = v["classes"]
        .as_array()
        .ok_or_else(|| anyhow!("rules.classes manquant ou non-array"))?
        .iter()
        .map(|x| {
            x.as_str()
                .ok_or_else(|| anyhow!("classe non-string"))
                .map(|s| s.to_string())
        })
        .collect::<Result<Vec<_>>>()?;

    let mut dnf: HashMap<String, Vec<Vec<(usize, bool)>>> = HashMap::new();
    let d = v["dnf"]
        .as_object()
        .ok_or_else(|| anyhow!("rules.dnf manquant ou non-objet"))?;

    for cname in &classes {
        let arr = d
            .get(cname)
            .ok_or_else(|| anyhow!("règles absentes pour la classe '{}'", cname))?;
        let mut clauses = Vec::new();
        for clause in arr
            .as_array()
            .ok_or_else(|| anyhow!("clause doit être un array"))?
        {
            let mut lits = Vec::new();

            for lit in clause
                .as_array()
                .ok_or_else(|| anyhow!("clause doit être un array de littéraux"))?
            {
                let arr = lit
                    .as_array()
                    .ok_or_else(|| anyhow!("literal doit être un array [idx,bool]"))?;
                if arr.len() != 2 {
                    bail!("literal invalide, attendu [idx,bool]");
                }
                let idx = arr[0]
                    .as_u64()
                    .ok_or_else(|| anyhow!("idx non-u64"))? as usize;
                let b = arr[1]
                    .as_bool()
                    .ok_or_else(|| anyhow!("bool attendu"))?;
                lits.push((idx, b));
            }


            if lits.is_empty() {
                bail!("clause vide détectée");
            }
            clauses.push(lits);
        }
        dnf.insert(cname.clone(), clauses);
    }

    // Poids optionnels
    let mut weights: HashMap<String, Vec<f32>> = HashMap::new();
    if let Some(wobj) = v.get("weights") {
        if let Some(wmap) = wobj.as_object() {
            for cname in &classes {
                if let Some(arr) = wmap.get(cname) {
                    let ws: Vec<f32> = arr
                        .as_array()
                        .ok_or_else(|| anyhow!("weights['{}'] doit être un array", cname))?
                        .iter()
                        .map(|x| {
                            x.as_f64()
                                .ok_or_else(|| anyhow!("poids non-numérique"))
                                .map(|f| f as f32)
                        })
                        .collect::<Result<Vec<_>>>()?;
                    weights.insert(cname.clone(), ws);
                }
            }
        }
    }

    // Vérifier alignement éventuel des poids
    for (cname, clauses) in &dnf {
        if let Some(ws) = weights.get(cname) {
            if ws.len() != clauses.len() {
                bail!(
                    "weights['{}'] a longueur {}, mais dnf['{}'] a {} clauses",
                    cname,
                    ws.len(),
                    cname,
                    clauses.len()
                );
            }
        }
    }

    Ok(Rules {
        classes,
        dnf,
        weights,
    })
}

// ====== Évaluation homomorphe des règles ======

fn enc_bits(bits: &[bool], ck: &ClientKey) -> Vec<Ciphertext> {
    bits.iter().map(|&b| ck.encrypt(b)).collect()
}

fn eval_clause(
    enc: &[Ciphertext],
    clause: &[(usize, bool)],
    sk: &ServerKey,
) -> Ciphertext {
    // AND de tous les littéraux
    let mut acc_opt: Option<Ciphertext> = None;
    for &(idx, expected) in clause {
        let lit = if expected {
            enc[idx].clone()
        } else {
            sk.not(&enc[idx])
        };
        acc_opt = Some(if let Some(acc) = acc_opt {
            sk.and(&acc, &lit)
        } else {
            lit
        });
    }
    acc_opt.expect("clause vide")
}

fn main() -> Result<()> {
    // 1) Charger données + règles
    let train = load_bits_csv("scripts/out10/train_bits.csv")?;
    let test = load_bits_csv("scripts/out10/test_bits.csv")?;
    let rules = load_rules("regles/rules10_2.json")?;

    println!("Noms des bits : {:?}", train.bit_names);

    // 2) Vérifs de cohérence
    if test.bits.is_empty() {
        bail!("test set vide");
    }
    let nbits = test.bits[0].len();
    for (cname, clauses) in &rules.dnf {
        for clause in clauses {
            for (idx, _) in clause {
                if *idx >= nbits {
                    bail!(
                        "rules: index de bit {} hors limites (nbits={}) dans la classe '{}'",
                        idx,
                        nbits,
                        cname
                    );
                }
            }
        }
    }

    // 3) Générer les clés
    let (cks, sks) = gen_keys();

    // 4) Maps de classes
    let mut class_to_idx: HashMap<String, usize> = HashMap::new();
    for (i, c) in rules.classes.iter().enumerate() {
        class_to_idx.insert(c.clone(), i);
    }
    let k = rules.classes.len();

    // 5) Prédictions sur le test: décision par score de clauses
    let mut y_true = Vec::with_capacity(test.labels.len());
    let mut y_pred = Vec::with_capacity(test.labels.len());

    for (bits, label) in test.bits.iter().zip(test.labels.iter()) {
        let enc = enc_bits(bits, &cks);

        // score par classe: somme des poids des clauses vraies (ou 1 par clause si pas de poids)
        let mut class_scores = vec![0.0f32; k];

        for (ci, cname) in rules.classes.iter().enumerate() {
            let clauses = rules
                .dnf
                .get(cname)
                .unwrap_or_else(|| panic!("règles absentes pour {}", cname));
            let w_opt = rules.weights.get(cname);
            let mut score = 0.0f32;

            for (j, clause) in clauses.iter().enumerate() {
                let cval = eval_clause(&enc, clause, &sks); // Bool chiffré
                let is_true = cks.decrypt(&cval); // déchiffrer clause-par-clause
                if is_true {
                    let w = w_opt.map(|ws| ws[j]).unwrap_or(1.0);
                    score += w;
                }
            }
            class_scores[ci] = score;
        }

        // décision: argmax du score; si max==0 => unknown
        let mut best_idx: Option<usize> = None;
        let mut best_score = 0.0f32;
        for (i, &s) in class_scores.iter().enumerate() {
            if s > best_score {
                best_score = s;
                best_idx = Some(i);
            }
        }
        let pred_label = if best_score <= 0.0 {
            "unknown".to_string()
        } else {
            rules.classes[best_idx.unwrap()].clone()
        };

        y_true.push(label.clone());
        y_pred.push(pred_label);
    }

    // 6) Accuracy et matrice de confusion (dernière colonne = unknown)
    let mut correct = 0usize;
    for (t, p) in y_true.iter().zip(y_pred.iter()) {
        if t == p {
            correct += 1;
        }
    }
    let acc = correct as f32 / y_true.len() as f32;
    println!("Test accuracy (règles FHE) = {:.2}%", 100.0 * acc);

    let mut cm = vec![vec![0usize; k + 1]; k];
    for (t, p) in y_true.iter().zip(y_pred.iter()) {
        let ti = *class_to_idx
            .get(t)
            .unwrap_or_else(|| panic!("label inconnu côté règles: {}", t));
        let pj = match class_to_idx.get(p) {
            Some(&j) => j,
            None => k, // unknown
        };
        cm[ti][pj] += 1;
    }

    println!("Confusion matrix (rows=true, cols=pred incl. unknown):");
    for row in cm {
        println!("{:?}", row);
    }

    Ok(())
}
