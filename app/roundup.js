// Round-up + in-browser inference logic. Works in browser and Node (tests).
(function (root) {
  "use strict";

  // Round a transaction up to the next multiple of `step`; the difference is
  // the donation. Already-round amounts donate 0 (never charge extra silently).
  function roundUp(amount, step) {
    if (!(amount > 0) || !(step > 0)) return { total: amount, donation: 0 };
    var total = Math.ceil(amount / step - 1e-9) * step;
    var donation = Math.round((total - amount) * 100) / 100;
    return { total: Math.round(total * 100) / 100, donation: donation };
  }

  // Split a donation pool across pets by long-stay risk, capped at each
  // pet's remaining need; leftover redistributes to uncapped pets.
  function allocate(pool, pets) {
    var remaining = pets.map(function (p) {
      return Math.max(0, p.needCostRM - p.raisedRM);
    });
    var alloc = pets.map(function () { return 0; });
    var left = pool;
    for (var iter = 0; iter < 10 && left > 0.004; iter++) {
      var open = pets.map(function (p, i) { return remaining[i] - alloc[i] > 0.004 ? i : -1; })
                     .filter(function (i) { return i >= 0; });
      if (!open.length) break;
      var wsum = open.reduce(function (s, i) { return s + pets[i].risk; }, 0) || 1;
      var spent = 0;
      open.forEach(function (i) {
        var give = Math.min(left * pets[i].risk / wsum, remaining[i] - alloc[i]);
        alloc[i] += give; spent += give;
      });
      left -= spent;
      if (spent < 0.004) break;
    }
    return alloc.map(function (v) { return Math.round(v * 100) / 100; });
  }

  // Logistic-regression inference identical to model/train.py predict().
  function predictRisk(model, featureVector) {
    var z = model.bias;
    for (var i = 0; i < model.weights.length; i++) {
      z += model.weights[i] * (featureVector[i] - model.mu[i]) / model.sd[i];
    }
    return 1 / (1 + Math.exp(-Math.max(-30, Math.min(30, z))));
  }

  // Projected monthly fund from N users rounding up T transactions/month.
  function projectFund(users, txPerMonth, avgDonation) {
    return Math.round(users * txPerMonth * avgDonation * 100) / 100;
  }

  var api = { roundUp: roundUp, allocate: allocate,
              predictRisk: predictRisk, projectFund: projectFund };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  root.RoundUp = api;
})(typeof window !== "undefined" ? window : globalThis);
