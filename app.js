const $ = (s) => document.querySelector(s);
const E = Engine;
const cells = [...document.querySelectorAll('.cell')];
const NAMES = ['loses', 'draws', 'wins'];
let board, human, timer, evaluate, note;
const record = { win: 0, draw: 0, loss: 0 };

const sims = () => Number($('#sims').value);
const spot = (i) => `row ${Math.floor(i / 3) + 1}, column ${(i % 3) + 1}`;
const symbol = (v) => (v === 1 ? 'X' : v === -1 ? 'O' : '');
const pct = (v) => `${(v * 100).toFixed(1)}%`;

function agentMove() {
  const kind = $('#agent').value;
  const moves = E.legal(board);
  const pick = (list) => list[Math.floor(Math.random() * list.length)];
  if (kind === 'random') return pick(moves);
  if (kind === 'solver') return pick(E.optimalMoves(board));
  if (kind === 'policy') {
    const out = evaluate(board);
    return out.moves[E.argmax(out.prior)];
  }
  return E.argmax(E.search(board, evaluate, sims()));
}

function render() {
  const over = E.isOver(board);
  const mine = !over && E.toMove(board) === human;
  const line = E.winningLine(board);
  const view = $('#view').value;
  let heat = null;
  if (!over && evaluate && view !== 'off') {
    if (view === 'visits') heat = E.search(board, evaluate, sims());
    else {
      const out = evaluate(board);
      heat = Array(9).fill(0);
      out.moves.forEach((m, i) => { heat[m] = out.prior[i]; });
    }
  }
  const best = over ? [] : E.optimalMoves(board);
  cells.forEach((cell, i) => {
    const mark = symbol(board[i]);
    cell.textContent = mark || (heat ? pct(heat[i]) : '');
    cell.className = `cell ${mark ? `mark-${mark}` : 'hint'}`;
    cell.classList.toggle('won', Boolean(line?.includes(i)));
    cell.classList.toggle('best', !mark && $('#truth').checked && best.includes(i));
    cell.style.setProperty('--heat', mark || !heat ? 0 : heat[i]);
    cell.disabled = !mine || board[i] !== 0;
    cell.setAttribute('aria-label', `${spot(i)}: ${mark || 'empty'}`);
  });

  if (over) {
    const w = E.winner(board);
    $('#status').textContent = w === 0 ? 'Draw.' : w === human ? 'You win.' : 'The agent wins.';
  } else {
    $('#status').textContent = mine ? `Your move (${symbol(human)}).` : 'The agent is searching…';
  }
  const v = over || !evaluate ? null : evaluate(board).value;
  $('#estimate').textContent = v === null ? 'Game over' : `${v >= 0 ? '+' : ''}${v.toFixed(2)}`;
  $('#exact').textContent = over ? 'Game over' : `Side to move ${NAMES[E.solve(board) + 1]}`;
  $('#note').textContent = note;
}

function commit(move) {
  board = E.play(board, move);
  if (E.isOver(board)) {
    const w = E.winner(board);
    record[w === 0 ? 'draw' : w === human ? 'win' : 'loss'] += 1;
    $('#record').textContent = `${record.win} won, ${record.draw} drawn, ${record.loss} lost`;
  }
  render();
  if (!E.isOver(board) && E.toMove(board) !== human) timer = setTimeout(() => commit(agentMove()), 350);
}

function newGame() {
  clearTimeout(timer);
  board = Array(9).fill(0);
  human = Number($('#side').value);
  note = 'Each of your moves is graded by the exact solver.';
  render();
  if (human === -1) timer = setTimeout(() => commit(agentMove()), 350);
}

cells.forEach((cell, i) => cell.addEventListener('click', () => {
  if (E.isOver(board) || E.toMove(board) !== human || board[i] !== 0) return;
  const value = E.moveValue(board, i);
  const best = E.solve(board);
  note = value === best
    ? `Your move at ${spot(i)} was optimal.`
    : `Mistake: ${spot(i)} ${NAMES[value + 1]} with best play, but ${spot(E.optimalMoves(board)[0])} ${NAMES[best + 1]}.`;
  commit(i);
}));

function chart(runs) {
  const rates = runs.flatMap((r) => r.curve.map((c) => c.policy));
  const low = Math.floor(Math.min(...rates) * 10) / 10;
  const last = runs[0].curve.at(-1).iteration;
  const x = (i) => 44 + ((i - 1) / (last - 1)) * 540;
  const y = (v) => 190 - ((v - low) / (1 - low)) * 175;
  const grid = [low, (low + 1) / 2, 1].map((v) => `<line x1="44" x2="584" y1="${y(v)}" y2="${y(v)}"/><text x="0" y="${y(v) + 4}">${Math.round(v * 100)}%</text>`).join('');
  const lines = runs.map((r, k) => `<polyline class="seed${k}" points="${r.curve.map((c) => `${x(c.iteration)},${y(c.policy)}`).join(' ')}"/>`).join('');
  $('#chart').innerHTML = `${grid}${lines}<text x="44" y="212">iteration 1</text><text x="584" y="212" text-anchor="end">iteration ${last}</text>`;
}

function table({ runs }) {
  const rows = [['Untrained network + search', 'untrained_plus_search'], ['Trained network only', 'policy_only'], ['Trained network + search', 'network_plus_search']];
  $('#results').innerHTML = rows.map(([label, key]) => {
    const v = runs.map((r) => r.results[key]);
    const mean = v.reduce((s, a) => s + a, 0) / v.length;
    return `<tr><th scope="row">${label}</th><td>${pct(mean)}</td><td>${pct(Math.min(...v))} to ${pct(Math.max(...v))}</td></tr>`;
  }).join('');
}

async function load(path) {
  const res = await fetch(path);
  if (!res.ok) throw new Error(`${path}: ${res.status}`);
  return res.json();
}

['#side', '#agent'].forEach((s) => $(s).addEventListener('change', newGame));
['#view', '#truth'].forEach((s) => $(s).addEventListener('change', render));
$('#sims').addEventListener('input', () => { $('#sims-out').textContent = sims(); render(); });
$('#restart').addEventListener('click', newGame);

Promise.all([load('model/weights.json'), load('model/metrics.json')])
  .then(([weights, metrics]) => {
    evaluate = E.createEvaluator(weights);
    newGame();
    chart(metrics.runs);
    table(metrics);
  })
  .catch((error) => {
    $('#status').textContent = 'The model did not load. Serve this folder with: python -m http.server';
    console.error(error);
  });
