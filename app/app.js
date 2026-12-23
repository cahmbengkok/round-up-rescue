(function () {
  "use strict";
  var data = window.ROUNDUP_DATA;
  var pets = data.pets.map(function (p) { return Object.assign({}, p); });
  var poolTotal = 0;

  document.getElementById("provenance").textContent =
    "Data: " + data.provenance + ".";

  var amountEl = document.getElementById("amount");
  var stepEl = document.getElementById("step");
  var resultEl = document.getElementById("result");

  function current() {
    return window.RoundUp.roundUp(parseFloat(amountEl.value) || 0,
                                  parseFloat(stepEl.value));
  }
  function renderResult() {
    var r = current();
    resultEl.textContent = r.donation > 0
      ? "Pay RM " + r.total.toFixed(2) + " → RM " + r.donation.toFixed(2) +
        " goes to long-stay pets."
      : "Already round — no donation this time.";
  }
  amountEl.addEventListener("input", renderResult);
  stepEl.addEventListener("change", renderResult);
  renderResult();

  function renderPets() {
    document.getElementById("pets").innerHTML = pets.map(function (p) {
      var pct = Math.min(100, Math.round(100 * p.raisedRM / p.needCostRM));
      return '<article class="card"><h3>' + p.name + "</h3>" +
        "<p>" + p.species + " · " + p.ageMonths + " months · " + p.photos + " photos</p>" +
        '<p class="risk">Long-stay risk ' + Math.round(p.risk * 100) + "%</p>" +
        "<p>Needs: " + p.need + " (RM " + p.needCostRM + ")</p>" +
        '<div class="bar"><div style="width:' + pct + '%"></div></div>' +
        "<p>RM " + p.raisedRM.toFixed(2) + " raised (" + pct + "%)</p></article>";
    }).join("");
  }
  renderPets();

  document.getElementById("donate").addEventListener("click", function () {
    var r = current();
    if (r.donation <= 0) return;
    var alloc = window.RoundUp.allocate(r.donation, pets);
    pets.forEach(function (p, i) { p.raisedRM = Math.round((p.raisedRM + alloc[i]) * 100) / 100; });
    poolTotal = Math.round((poolTotal + r.donation) * 100) / 100;
    document.getElementById("pool").textContent =
      "Simulated donations this session: RM " + poolTotal.toFixed(2) +
      ", split by long-stay risk.";
    renderPets();
  });

  var monthly = window.RoundUp.projectFund(1000, 20, 1.60);
  document.getElementById("projection").textContent =
    "1,000 users × 20 transactions/month × RM 1.60 average round-up ≈ RM " +
    monthly.toLocaleString() + " / month — enough to fully fund roughly " +
    Math.floor(monthly / 120) + " animals' monthly needs at RM 120 each.";
})();
