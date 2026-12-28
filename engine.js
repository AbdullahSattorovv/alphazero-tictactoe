// Rules, exact solver, network inference and PUCT search. Mirrors the az/ Python package.
(function expose(root, factory) {
  if (typeof module === 'object' && module.exports) module.exports = factory();
  else root.Engine = factory();
})(globalThis, () => {
  const LINES = [[0, 1, 2], [3, 4, 5], [6, 7, 8], [0, 3, 6], [1, 4, 7], [2, 5, 8], [0, 4, 8], [2, 4, 6]];
  const C_PUCT = 1.5;

  const winningLine = (b) => LINES.find(([x, y, z]) => b[x] && b[x] === b[y] && b[x] === b[z]) || null;
  const winner = (b) => (winningLine(b) ? b[winningLine(b)[0]] : 0);
  const toMove = (b) => (b.reduce((s, v) => s + v, 0) === 0 ? 1 : -1);
  const legal = (b) => b.flatMap((v, i) => (v === 0 ? [i] : []));
  const isOver = (b) => winner(b) !== 0 || !b.includes(0);
  const play = (b, m) => b.map((v, i) => (i === m ? toMove(b) : v));

  const memo = new Map();
  function solve(b) {
    const key = b.join();
    if (!memo.has(key)) {
      let value = winner(b) ? -1 : 0;
      if (!isOver(b)) value = Math.max(...legal(b).map((m) => -solve(play(b, m)))) + 0;
      memo.set(key, value);
    }
    return memo.get(key);
  }
  const moveValue = (b, m) => -solve(play(b, m)) + 0;
  const optimalMoves = (b) => legal(b).filter((m) => moveValue(b, m) === solve(b));

  const dense = (x, w, bias) => bias.map((bj, j) => x.reduce((s, xi, i) => s + xi * w[i][j], bj));
  const relu = (x) => x.map((v) => Math.max(0, v));

  function createEvaluator(p) {
    const cache = new Map();
    return (b) => {
      const key = b.join();
      if (!cache.has(key)) {
        const me = toMove(b);
        const x = [...b.map((v) => Number(v === me)), ...b.map((v) => Number(v === -me))];
        const h1 = relu(dense(x, p.W1, p.b1));
        const h = relu(dense(h1, p.W2, p.b2));
        const logits = dense(h, p.Wp, p.bp);
        const moves = legal(b);
        const top = Math.max(...moves.map((m) => logits[m]));
        const z = moves.map((m) => Math.exp(logits[m] - top));
        const total = z.reduce((s, v) => s + v, 0);
        cache.set(key, { moves, prior: z.map((v) => v / total), value: Math.tanh(dense(h, p.Wv, p.bv)[0]), layers: [x, h1, h] });
      }
      return cache.get(key);
    };
  }

  function analyze(board, evaluate, sims) {
    const node = (b) => ({ board: b, moves: null, children: [] });
    function simulate(n) {
      if (isOver(n.board)) return winner(n.board) ? -1 : 0;
      if (!n.moves) {
        const { moves, prior, value } = evaluate(n.board);
        Object.assign(n, { moves, prior, n: moves.map(() => 0), w: moves.map(() => 0) });
        return value;
      }
      const sqrt = Math.sqrt(n.n.reduce((s, v) => s + v, 0) + 1);
      const score = n.moves.map((_, i) => (n.n[i] ? n.w[i] / n.n[i] : 0) + (C_PUCT * n.prior[i] * sqrt) / (1 + n.n[i]));
      const i = score.indexOf(Math.max(...score));
      n.children[i] ||= node(play(n.board, n.moves[i]));
      const value = -simulate(n.children[i]);
      n.n[i] += 1;
      n.w[i] += value;
      return value;
    }
    const root = node(board);
    simulate(root);
    for (let k = 0; k < sims; k += 1) simulate(root);
    const total = root.n.reduce((s, v) => s + v, 0);
    const visits = Array(9).fill(0);
    const moves = root.moves.map((move, i) => {
      visits[move] = root.n[i] / total;
      return { move, prior: root.prior[i], visits: root.n[i], q: root.n[i] ? root.w[i] / root.n[i] : null, exact: moveValue(board, move) };
    });
    // Principal variation: follow the most visited child.
    const line = [];
    for (let n = root; n?.moves;) {
      const i = n.n.indexOf(Math.max(...n.n));
      if (!n.n[i]) break;
      line.push(n.moves[i]);
      n = n.children[i];
    }
    return { visits, moves, line };
  }
  const search = (board, evaluate, sims) => analyze(board, evaluate, sims).visits;

  const argmax = (xs) => xs.indexOf(Math.max(...xs));

  return { winningLine, winner, toMove, legal, isOver, play, solve, moveValue, optimalMoves, createEvaluator, analyze, search, argmax };
});
