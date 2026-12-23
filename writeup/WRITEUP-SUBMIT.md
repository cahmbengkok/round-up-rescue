# Round-Up Rescue: spare change, directed by long-stay risk

PetFinder.my AI Fur Good writeup. Live demo: https://cahmbengkok.github.io/round-up-rescue/ — Code: https://github.com/cahmbengkok/round-up-rescue — Video: [add YouTube link]

## The problem

Some animals wait. Older animals, mixed breeds, black-coated cats and animals
with few photos or incomplete health records can sit in shelters for months
while kittens and puppies leave in days. Shelters feel that wait as food,
litter, vaccination and sterilisation bills. Donors, meanwhile, rarely give
because the ask feels big and abstract: "support our shelter."

Round-Up Rescue connects two things that already exist. At small counters and
warungs across Malaysia and Indonesia, customers pay amounts like RM 17.40 all
day. Rounding that payment up to RM 20 creates RM 2.60 of painless spare
change. If a model can say *which* animals are most likely to wait longest,
that spare change can be directed, visibly, to a named animal with a concrete
need: "Mochi needs RM 180 for sterilisation — 78% funded."

## What we built

1. **Long-stay risk model.** A logistic regression predicting
   P(adoption takes 31+ days), i.e. `AdoptionSpeed >= 3`, from tabular fields
   (type, age, breed, colour, size, fur, vaccination/deworming/sterilisation
   status, health, quantity, fee, photo/video counts) plus three tiny
   description features (length, word count, health keywords). It is
   deliberately small: 19 features, numpy-only training, exported weights
   under 5 KB.
2. **Static demo.** A single web page with no server and no paid API. The
   model weights ship with the page and inference runs in the visitor's
   browser. The page lists the highest-risk animals with a concrete need and
   funding progress each, and simulates a round-up: enter a transaction,
   choose round-up to RM 1/5/10, and the difference is split across animals
   in proportion to long-stay risk, capped at each animal's remaining need.
   Payments are clearly labelled simulated/sandbox.
3. **Public notebook.** The exact training code, runnable end-to-end,
   including validation and an ablation.

## Validation, honestly

Validation is **GroupKFold by RescuerID**, so animals from the same rescuer
never appear in both train and test — a random split would flatter the model
by leaking rescuer habits. We report AUC, log-loss and accuracy, plus an
ablation removing the description features, so judges can see what the text
features actually add.

> Current numbers are from a synthetic placeholder dataset with the same
> schema, used while the starter data is wired in, and must not be read as
> real performance: AUC 0.681 (tabular+description) vs 0.673 (tabular only),
> log-loss 0.559, base rate 0.29. [Replace with real-data run before submit.]

Risk is used to rank *need for support*, never an animal's worth, and the demo
copy says so. The model will inevitably encode biases in historical adoption
(e.g. against black coats); directing extra funding toward those animals is
precisely the point — it compensates for the bias instead of amplifying it.

## Budget Deployment: cost per 1,000 users

| Item | Cost / 1,000 users / month |
|---|---|
| Static hosting (free tier) | RM 0 |
| Inference (in-browser, <5 KB model) | RM 0 |
| Database / API server | RM 0 (none) |
| Payment processing | borne by existing counter/payment flow; sandbox in demo |
| **Total marginal cost** | **≈ RM 0** |

Projected fund at modest assumptions: 1,000 users × 20 transactions/month ×
RM 1.60 average round-up ≈ **RM 32,000/month**, enough to fully fund roughly
260 animals' monthly needs at RM 120 each. Even at one-tenth of that uptake,
the fund dwarfs the running cost, because there is essentially no running
cost. A shelter or counter network can deploy this as a static page or QR
link with no infrastructure team.

## Why this fits

Fundraising is purely digital (round-up at payment), the ML is real and
load-bearing (it decides allocation), and the deployment is as cheap as a web
page can be. The concept comes from running a small payment counter: people
already round up for convenience; Round-Up Rescue gives that habit a face, a
name and a finish line.

## Limitations & next steps

- Swap synthetic placeholder for the real starter data; re-tune and report.
- Richer text/image features only if they beat the tiny model enough to
  justify their size.
- Real payment integration needs a licensed partner; the demo stays sandbox.
- Guardrails: cap per-animal funding at stated need, publish allocation
  rules, and audit that risk ranking does not starve newly listed animals.
