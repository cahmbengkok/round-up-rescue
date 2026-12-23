#!/usr/bin/env python3
"""Round-Up Rescue — long-stay risk model (numpy only, no sklearn).

Predicts P(AdoptionSpeed >= 3) i.e. waiting 31+ days, from PetFinder-style
tabular fields + simple description features.

Data honesty: if a real Kaggle starter `train.csv` is placed next to this
file (or passed as argv[1]) it is used. Otherwise a deterministic SYNTHETIC
dataset with the same schema is generated so the pipeline runs end-to-end
locally. Synthetic metrics must never be quoted as real-world performance;
swap in the real starter data before submission.

Exports:
  app/data.js   — demo pets ranked by risk + model weights (browser inference)
  model/model.json — weights, feature names, metrics, provenance
"""
import csv, json, math, os, sys
import numpy as np

SEED = 42
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

# --- schema (PetFinder tabular fields we use) -------------------------------
NUMERIC = ["Age", "MaturitySize", "FurLength", "Vaccinated", "Dewormed",
           "Sterilized", "Health", "Quantity", "Fee", "VideoAmt", "PhotoAmt"]
DESC = ["desc_len", "desc_words", "desc_has_health_word"]
FEATURES = (["Type_dog", "Gender_male", "Gender_mixed", "Color1_dark",
             "Breed_mixed"] + NUMERIC + DESC)
TABULAR_FEATURES = [f for f in FEATURES if f not in DESC]

NAMES = ["Milo", "Luna", "Kopi", "Susu", "Boba", "Mochi", "Teh", "Roti",
         "Sate", "Nasi", "Puding", "Kacang", "Biskut", "Cendol", "Duku",
         "Rambutan", "Manggis", "Pisang", "Kelapa", "Serai", "Pandan",
         "Kunyit", "Asam", "Gula", "Santan", "Lemang", "Ketupat", "Rendang",
         "Satay", "Nyonya", "Baba", "Ahmad", "Mei", "Priya", "Raju", "Aisha",
         "Chen", "Devi", "Hassan", "Li Wei"]
NEEDS = [("Food for 1 month", 120), ("Vaccination", 80),
         ("Sterilisation", 180), ("Deworming + check-up", 60),
         ("Food + litter for 1 month", 150)]  # RM, illustrative


def synthetic_rows(n=4000, seed=SEED):
    """Deterministic synthetic rows mimicking PetFinder schema/distributions.
    Label depends on known drivers so the pipeline can be sanity-checked."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        age = min(int(rng.gamma(2.0, 8.0)), 96)      # months, right-skewed
        photo = int(rng.poisson(3))
        desc_len = int(rng.gamma(2.5, 60))
        r = {
            "PetID": f"syn{i:05d}", "RescuerID": f"rescuer{rng.integers(0, 120):03d}",
            "Name": NAMES[i % len(NAMES)],
            "Type": int(rng.integers(1, 3)),          # 1 dog, 2 cat
            "Age": age, "Breed1": int(rng.choice([0, 265, 307, 113, 205], p=[.45, .2, .15, .1, .1])),
            "Gender": int(rng.integers(1, 4)),        # 1 male 2 female 3 mixed
            "Color1": int(rng.integers(1, 8)),
            "MaturitySize": int(rng.integers(1, 5)), "FurLength": int(rng.integers(1, 4)),
            "Vaccinated": int(rng.choice([1, 2, 3], p=[.55, .25, .2])),
            "Dewormed": int(rng.choice([1, 2, 3], p=[.6, .2, .2])),
            "Sterilized": int(rng.choice([1, 2, 3], p=[.4, .4, .2])),
            "Health": int(rng.choice([1, 2, 3], p=[.8, .15, .05])),
            "Quantity": int(rng.choice([1, 1, 1, 2, 3, 4])),
            "Fee": int(rng.choice([0, 0, 50, 100, 200, 300])),
            "VideoAmt": int(rng.poisson(0.3)), "PhotoAmt": photo,
            "desc_len": desc_len, "desc_words": max(1, desc_len // 6),
            "desc_has_health_word": int(rng.random() < 0.4),
        }
        logit = (-1.6 + 0.035 * min(age, 60) + 0.55 * (r["Breed1"] == 0)
                 + 0.45 * (r["Color1"] == 1) + 0.35 * (r["Health"] > 1)
                 + 0.30 * (r["Vaccinated"] != 1) + 0.25 * (r["Sterilized"] != 1)
                 + 0.18 * (r["Quantity"] - 1) + 0.0012 * r["Fee"]
                 - 0.22 * min(photo, 8) - 0.35 * (desc_len > 150)
                 - 0.20 * r["desc_has_health_word"] - 0.3 * min(r["VideoAmt"], 2))
        p = 1 / (1 + math.exp(-logit))
        r["AdoptionSpeed"] = int(rng.choice([0, 1, 2, 3, 4],
                                            p=_speed_probs(p)))
        rows.append(r)
    return rows


def _speed_probs(p_long):
    rest = 1 - p_long
    return [rest * .08, rest * .32, rest * .60, p_long * .55, p_long * .45]


def load_csv_rows(path):
    rows = []
    with open(path, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            desc = r.get("Description") or ""
            rows.append({
                "PetID": r.get("PetID", ""), "RescuerID": r.get("RescuerID", "?"),
                "Name": r.get("Name") or "Unnamed",
                "Type": int(r["Type"]), "Age": int(r["Age"]),
                "Breed1": int(r.get("Breed1") or 0), "Gender": int(r["Gender"]),
                "Color1": int(r.get("Color1") or 0),
                "MaturitySize": int(r["MaturitySize"]), "FurLength": int(r["FurLength"]),
                "Vaccinated": int(r["Vaccinated"]), "Dewormed": int(r["Dewormed"]),
                "Sterilized": int(r["Sterilized"]), "Health": int(r["Health"]),
                "Quantity": int(r["Quantity"]), "Fee": int(r["Fee"]),
                "VideoAmt": int(r["VideoAmt"]), "PhotoAmt": int(r["PhotoAmt"]),
                "desc_len": len(desc), "desc_words": len(desc.split()),
                "desc_has_health_word": int(any(w in desc.lower() for w in
                    ("vaccin", "steril", "deworm", "healthy", "vet"))),
                "AdoptionSpeed": int(r["AdoptionSpeed"]),
            })
    return rows


def featurize(r):
    return [
        1.0 if r["Type"] == 1 else 0.0,
        1.0 if r["Gender"] == 1 else 0.0,
        1.0 if r["Gender"] == 3 else 0.0,
        1.0 if r["Color1"] == 1 else 0.0,          # black coat
        1.0 if r["Breed1"] == 0 else 0.0,          # mixed / unknown breed
    ] + [float(r[k]) for k in NUMERIC] + [float(r[k]) for k in DESC]


def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -30, 30)))


def fit_logreg(X, y, l2=1.0, lr=0.5, epochs=600):
    """Full-batch gradient descent on standardised features."""
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Xs = (X - mu) / sd
    w, b = np.zeros(X.shape[1]), 0.0
    for _ in range(epochs):
        err = sigmoid(Xs @ w + b) - y
        w -= lr * (Xs.T @ err / len(y) + l2 * w / len(y))
        b -= lr * err.mean()
    return {"w": w, "b": b, "mu": mu, "sd": sd}


def predict(model, X):
    return sigmoid(((X - model["mu"]) / model["sd"]) @ model["w"] + model["b"])


def auc(y, p):
    order = np.argsort(p); ranks = np.empty(len(p)); ranks[order] = np.arange(1, len(p) + 1)
    # average ranks for ties
    sp = p[order]; i = 0
    while i < len(sp):
        j = i
        while j + 1 < len(sp) and sp[j + 1] == sp[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = ranks[order[i:j + 1]].mean()
        i = j + 1
    pos, neg = y.sum(), len(y) - y.sum()
    return float((ranks[y == 1].sum() - pos * (pos + 1) / 2) / (pos * neg))


def metrics(y, p):
    eps = 1e-12
    return {"auc": round(auc(y, p), 4),
            "logloss": round(float(-np.mean(y * np.log(p + eps) + (1 - y) * np.log(1 - p + eps))), 4),
            "accuracy@0.5": round(float(np.mean((p >= 0.5) == (y == 1))), 4),
            "base_rate": round(float(y.mean()), 4)}


def group_kfold(rows, k=5, seed=SEED):
    """Folds split by RescuerID so one rescuer never spans train/test."""
    groups = sorted({r["RescuerID"] for r in rows})
    rng = np.random.default_rng(seed); rng.shuffle(groups)
    fold_of = {g: i % k for i, g in enumerate(groups)}
    return [fold_of[r["RescuerID"]] for r in rows]


def evaluate(rows, feature_idx):
    X = np.array([featurize(r) for r in rows])[:, feature_idx]
    y = np.array([1.0 if r["AdoptionSpeed"] >= 3 else 0.0 for r in rows])
    folds = np.array(group_kfold(rows))
    oof = np.zeros(len(y))
    for f in range(5):
        tr, te = folds != f, folds == f
        oof[te] = predict(fit_logreg(X[tr], y[tr]), X[te])
    return metrics(y, oof), oof


def main():
    csv_path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "train.csv")
    if os.path.exists(csv_path):
        rows, provenance = load_csv_rows(csv_path), f"real starter data: {csv_path}"
    else:
        rows, provenance = synthetic_rows(), "SYNTHETIC placeholder (no train.csv found)"
    print(f"rows={len(rows)} provenance={provenance}")

    all_idx = list(range(len(FEATURES)))
    tab_idx = [FEATURES.index(f) for f in TABULAR_FEATURES]
    m_all, _ = evaluate(rows, all_idx)
    m_tab, _ = evaluate(rows, tab_idx)
    print("GroupKFold(RescuerID) tabular+desc:", m_all)
    print("GroupKFold(RescuerID) tabular only (ablation):", m_tab)

    X = np.array([featurize(r) for r in rows])
    y = np.array([1.0 if r["AdoptionSpeed"] >= 3 else 0.0 for r in rows])
    model = fit_logreg(X, y)
    risk = predict(model, X)

    # demo pets: highest-risk 12, with a concrete need each
    top = np.argsort(-risk)[:12]
    pets = []
    for rank, i in enumerate(top):
        r = rows[int(i)]; need, cost = NEEDS[rank % len(NEEDS)]
        pets.append({"id": r["PetID"], "name": r["Name"],
                     "species": "Dog" if r["Type"] == 1 else "Cat",
                     "ageMonths": r["Age"], "risk": round(float(risk[i]), 3),
                     "need": need, "needCostRM": cost,
                     "raisedRM": round(cost * float(risk[i]) * 0.35, 2),
                     "photos": r["PhotoAmt"]})
    payload = {"provenance": provenance, "pets": pets,
               "model": {"features": FEATURES, "weights": [round(float(v), 6) for v in model["w"]],
                         "bias": round(float(model["b"]), 6),
                         "mu": [round(float(v), 6) for v in model["mu"]],
                         "sd": [round(float(v), 6) for v in model["sd"]]},
               "metrics": {"tabular+desc": m_all, "tabular_only_ablation": m_tab}}
    with open(os.path.join(HERE, "model.json"), "w") as fh:
        json.dump(payload, fh, indent=2)
    with open(os.path.join(ROOT, "app", "data.js"), "w") as fh:
        fh.write("// Generated by model/train.py — do not edit by hand.\n")
        fh.write("window.ROUNDUP_DATA = " + json.dumps(payload) + ";\n")
    print("wrote model/model.json and app/data.js; top pet:",
          pets[0]["name"], pets[0]["risk"])


if __name__ == "__main__":
    main()
