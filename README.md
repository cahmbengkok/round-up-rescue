# Round-Up Rescue — PetFinder.my AI Fur Good (local build)

Live demo: https://cahmbengkok.github.io/round-up-rescue/
Repo: https://github.com/cahmbengkok/round-up-rescue
Concept: `~/workspace/goals/petfinder-my-ai-fur-good-kaggle/hidden_files/KONSEP.md`.
Deadline 1 Mar 2027 06:59 WIB. Kaggle profile name still needs fixing before submit.

## Run
```bash
python3 model/train.py            # trains, writes model/model.json + app/data.js
python3 -m unittest discover -s tests
node tests/test_roundup.js
python3 notebook/make_notebook.py # rebuilds notebook/round_up_rescue.ipynb
# demo: open app/index.html in a browser (fully static, works from file://)
```

## Data honesty
No real Kaggle starter data locally yet, so `train.py` generates a
deterministic **synthetic** dataset with the PetFinder schema. Drop the real
`train.csv` into `model/` (or pass its path) and rerun — same code path.
Synthetic GroupKFold(RescuerID) metrics: AUC 0.681 tabular+desc vs 0.673
tabular-only ablation. **Never quote these as real performance.**

## Layout
- `model/train.py` — numpy-only logistic regression, GroupKFold, ablation, export
- `app/` — static demo (index/styles/app + roundup.js logic + generated data.js)
- `notebook/round_up_rescue.ipynb` — standalone Kaggle notebook (embeds train.py)
- `writeup/WRITEUP.md` — ≤1,500-word draft with cost-per-1,000-users table
- `writeup/VIDEO-SCRIPT.md` — ≤3-minute walkthrough outline
- `tests/` — 6 Python + JS round-up/allocation/inference tests

## Next
1. Get real starter data from Kaggle, rerun, replace metrics everywhere before final deadline 1 Mar 2027.
