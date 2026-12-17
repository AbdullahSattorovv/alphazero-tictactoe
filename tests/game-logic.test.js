const assert = require('node:assert/strict');
const test = require('node:test');
const game = require('../game-logic.js');

test('detects a completed row', () => {
  assert.equal(game.getWinner(['X', 'X', 'X', '', '', '', '', '', '']), 'X');
  assert.equal(game.getWinner(['X', 'O', '', '', 'O', '', '', '', '']), null);
});

test('takes a winning move and blocks an immediate loss', () => {
  assert.equal(game.findBestMove(['O', 'O', '', 'X', 'X', '', '', '', '']), 2);
  assert.equal(game.findBestMove(['X', 'X', '', 'O', '', '', '', '', '']), 2);
});

test('returns no move when the game is complete and validates board shape', () => {
  assert.equal(game.findBestMove(['X', 'X', 'X', 'O', 'O', '', '', '', '']), null);
  assert.throws(() => game.findBestMove(['X']), TypeError);
});
