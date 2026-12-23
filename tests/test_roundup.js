"use strict";
const assert = require("assert");
const { roundUp, allocate, predictRisk, projectFund } = require("../app/roundup.js");
const data = require("../model/model.json");

// roundUp
assert.deepStrictEqual(roundUp(17.40, 5), { total: 20, donation: 2.60 });
assert.deepStrictEqual(roundUp(20, 5), { total: 20, donation: 0 });
assert.deepStrictEqual(roundUp(0, 5), { total: 0, donation: 0 });
assert.deepStrictEqual(roundUp(9.99, 1), { total: 10, donation: 0.01 });

// allocate: risk-weighted, capped at remaining need, sums to pool
const pets = [
  { risk: 0.9, needCostRM: 100, raisedRM: 90 },   // only RM10 left
  { risk: 0.5, needCostRM: 100, raisedRM: 0 },
  { risk: 0.1, needCostRM: 100, raisedRM: 0 },
];
const a = allocate(60, pets);
assert.ok(a[0] <= 10.01, "cap respected: " + a);
assert.ok(Math.abs(a.reduce((s, v) => s + v, 0) - 60) < 0.05, "pool spent: " + a);
assert.ok(a[1] > a[2], "higher risk gets more");

// allocate when everything is funded -> nothing given
assert.deepStrictEqual(
  allocate(50, [{ risk: 1, needCostRM: 10, raisedRM: 10 }]), [0]);

// predictRisk matches a hand-computed sigmoid and stays in [0,1]
const m = data.model;
const zeros = m.mu.slice(); // feature vector at the mean -> z = bias
const p = predictRisk(m, zeros);
assert.ok(Math.abs(p - 1 / (1 + Math.exp(-m.bias))) < 1e-9);
assert.ok(p >= 0 && p <= 1);
assert.strictEqual(m.weights.length, m.features.length);

// projection
assert.strictEqual(projectFund(1000, 20, 1.6), 32000);

console.log("all roundup tests passed");
