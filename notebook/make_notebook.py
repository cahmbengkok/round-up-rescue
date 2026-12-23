#!/usr/bin/env python3
"""Build round_up_rescue.ipynb embedding model/train.py so the Kaggle
notebook is standalone and runs the exact code tested locally."""
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(HERE, "..", "model", "train.py")).read()
src = src.split('if __name__ == "__main__":')[0].rstrip() + "\n"


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(True)}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None,
            "outputs": [], "source": text.splitlines(True)}


cells = [
    md("# Round-Up Rescue — long-stay risk model\n\n"
       "Predicts P(adoption takes 31+ days) (`AdoptionSpeed >= 3`) so round-up "
       "donations can be directed to animals likely to wait longest. "
       "Validation is GroupKFold by `RescuerID` (no rescuer spans train/test). "
       "numpy-only logistic regression: the exported model is <5 KB and runs "
       "in the browser, which is the Budget Deployment story.\n\n"
       "**Data:** attach the competition starter data; the notebook looks for "
       "`train.csv` under `/kaggle/input/`. Without it, a clearly-labelled "
       "synthetic placeholder with the same schema is used so the pipeline "
       "still runs end-to-end — synthetic metrics are not real performance."),
    code(src),
    code("import glob\n"
         "candidates = glob.glob('/kaggle/input/**/train.csv', recursive=True) + ['train.csv']\n"
         "real = next((p for p in candidates if os.path.exists(p)), None)\n"
         "rows = load_csv_rows(real) if real else synthetic_rows()\n"
         "print('source:', real or 'SYNTHETIC placeholder', '| rows:', len(rows))\n"
         "y = [1 if r['AdoptionSpeed'] >= 3 else 0 for r in rows]\n"
         "print('long-stay base rate:', round(sum(y) / len(y), 3))"),
    md("## Validation + ablation\nTabular only vs tabular + description features:"),
    code("m_all, oof = evaluate(rows, list(range(len(FEATURES))))\n"
         "m_tab, _ = evaluate(rows, [FEATURES.index(f) for f in TABULAR_FEATURES])\n"
         "print('tabular+desc :', m_all)\nprint('tabular only :', m_tab)"),
    md("## Fit final model + export browser weights"),
    code("X = np.array([featurize(r) for r in rows])\n"
         "y = np.array([1.0 if r['AdoptionSpeed'] >= 3 else 0.0 for r in rows])\n"
         "model = fit_logreg(X, y)\n"
         "export = {'features': FEATURES, 'weights': model['w'].round(6).tolist(),\n"
         "          'bias': round(float(model['b']), 6),\n"
         "          'mu': model['mu'].round(6).tolist(), 'sd': model['sd'].round(6).tolist()}\n"
         "print(json.dumps(export)[:300], '...')\n"
         "risk = predict(model, X)\n"
         "top = np.argsort(-risk)[:10]\n"
         "for i in top:\n"
         "    r = rows[int(i)]\n"
         "    print(f\"{r['Name']:<12} {'Dog' if r['Type']==1 else 'Cat'} \"\n"
         "          f\"age={r['Age']}mo photos={r['PhotoAmt']} risk={risk[i]:.3f}\")"),
    md("## Notes / limitations\n"
       "- Risk ranks *need for support*, not an animal's worth; copy in the demo says so.\n"
       "- Description features are deliberately tiny (length + health keywords) to keep "
       "the browser model small; a text model is future work if budget allows.\n"
       "- Before submission: rerun on the real starter data and replace all metrics."),
]
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3",
        "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.12"}},
      "nbformat": 4, "nbformat_minor": 5}
out = os.path.join(HERE, "round_up_rescue.ipynb")
json.dump(nb, open(out, "w"), indent=1)
print("wrote", out, len(cells), "cells")
