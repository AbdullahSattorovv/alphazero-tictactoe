const assert = require('node:assert/strict');
const test = require('node:test');
const E = require('../engine.js');
const weights = require('../model/weights.json');

const EMPTY = Array(9).fill(0);

function decisionStates() {
  const seen = new Map();
  (function walk(b) {
    if (E.isOver(b) || seen.has(b.join())) return;
    seen.set(b.join(), b);
    E.legal(b).forEach((m) => walk(E.play(b, m)));
  })(EMPTY);
  return [...seen.values()];
}

test('solver: the empty board is a draw and there are 4520 decision states', () => {
  assert.equal(E.solve(EMPTY), 0);
  assert.equal(decisionStates().length, 4520);
});

test('search takes a win and blocks a loss', () => {
  const evaluate = E.createEvaluator(weights);
  assert.equal(E.argmax(E.search([1, 1, 0, -1, -1, 0, 0, 0, 0], evaluate, 200)), 2);
  assert.equal(E.argmax(E.search([1, 1, 0, 0, -1, 0, 0, 0, 0], evaluate, 200)), 2);
});

test('the shipped model is at least 99% optimal with search in the browser engine', () => {
  const evaluate = E.createEvaluator(weights);
  const states = decisionStates();
  const hits = states.filter((s) => E.optimalMoves(s).includes(E.argmax(E.search(s, evaluate, 100))));
  const rate = hits.length / states.length;
  console.log(`browser engine, network + search: ${(rate * 100).toFixed(2)}%`);
  assert.ok(rate >= 0.99);
});

test('analysis reports consistent search statistics', () => {
  const { moves, line, visits } = E.analyze(EMPTY, E.createEvaluator(weights), 100);
  assert.equal(moves.reduce((s, m) => s + m.visits, 0), 100);
  assert.ok(Math.abs(visits.reduce((s, v) => s + v, 0) - 1) < 1e-9);
  assert.ok(line.length > 0);
});
