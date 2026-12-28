const $ = (s) => document.querySelector(s);
const E = Engine;
const cells = [...document.querySelectorAll('.cell')];
const NAMES = ['loses', 'draws', 'wins'];
let board, human, timer, evaluate, note, history, match;
const record = { win: 0, draw: 0, loss: 0 };

const sims = () => Number($('#sims').value);
const spot = (i) => `row ${Math.floor(i / 3) + 1}, column ${(i % 3) + 1}`;
const symbol = (v) => (v === 1 ? 'X' : v === -1 ? 'O' : '');
const pct = (v) => `${(v * 100).toFixed(1)}%`;

function agentMove(kind = $('#agent').value, state = board) {
  const moves = E.legal(state);
  const pick = (list) => list[Math.floor(Math.random() * list.length)];
  if (kind === 'random') return pick(moves);
  if (kind === 'solver') return pick(E.optimalMoves(state));
  if (kind === 'policy') {
    const out = evaluate(state);
    return out.moves[E.argmax(out.prior)];
  }
  return E.argmax(E.search(state, evaluate, sims()));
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
  inspect();
  timeline();
}

function inspect() {
  if (!evaluate || E.isOver(board)) {
    $('#tree').innerHTML = '<tr><td colspan="5">The game is over. Start a new game to inspect a search.</td></tr>';
    $('#line').textContent = '';
    return;
  }
  const { moves, line } = E.analyze(board, evaluate, sims());
  $('#tree').innerHTML = [...moves].sort((x, y) => y.visits - x.visits).map((m) =>
    `<tr><th scope="row">${spot(m.move)}</th><td>${pct(m.prior)}</td><td><meter min="0" max="${sims()}" value="${m.visits}"></meter> ${m.visits}</td><td>${m.q === null ? 'not visited' : m.q.toFixed(2)}</td><td class="v${m.exact + 1}">${NAMES[m.exact + 1]}</td></tr>`).join('');
  $('#line').textContent = `Expected continuation: ${line.map((m, i) => `${symbol(i % 2 ? -E.toMove(board) : E.toMove(board))} at ${spot(m)}`).join(', then ')}.`;
}

function timeline() {
  const x = (i) => 30 + i * 61;
  const y = (v) => 80 - v * 65;
  const points = (f) => history.map((b, i) => `${x(i)},${y(f(b))}`).join(' ');
  const exact = (b) => (E.isOver(b) ? E.winner(b) : E.solve(b) * E.toMove(b));
  const net = (b) => (E.isOver(b) ? E.winner(b) : evaluate(b).value * E.toMove(b));
  const grid = [1, 0, -1].map((v) => `<line x1="30" x2="584" y1="${y(v)}" y2="${y(v)}"/><text x="0" y="${y(v) + 4}">${v > 0 ? '+1' : v}</text>`).join('');
  const dots = history.map((b, i) => `<circle cx="${x(i)}" cy="${y(exact(b))}" r="4"/>`).join('');
  $('#timeline').innerHTML = `${grid}<polyline class="seed0" points="${points(exact)}"/><polyline class="estimate" points="${points(net)}"/>${dots}`;
}

function runMatch() {
  const names = [$('#a').value, $('#b').value];
  const tally = [0, 0, 0]; // first wins, draws, second wins
  let game = 0;
  $('#run').disabled = true;
  (function step() {
    const first = game % 2 ? -1 : 1;
    let b = Array(9).fill(0);
    while (!E.isOver(b)) b = E.play(b, agentMove(names[E.toMove(b) === first ? 0 : 1], b));
    tally[1 - E.winner(b) * first] += 1;
    game += 1;
    $('#match').textContent = `${game} of 100 games. First agent won ${tally[0]}, drew ${tally[1]}, lost ${tally[2]}.`;
    if (game < 100) match = setTimeout(step);
    else $('#run').disabled = false;
  })();
}

function commit(move) {
  board = E.play(board, move);
  history.push(board);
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
  history = [board];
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
$('#run').addEventListener('click', runMatch);
['#a', '#b'].forEach((id, i) => {
  $(id).innerHTML = $('#agent').innerHTML;
  $(id).value = i ? 'random' : 'search';
});

Promise.all([load('model/weights.json'), load('model/metrics.json'), load('model/sweep.json')])
  .then(([weights, metrics, sweep]) => {
    $('#sweep').innerHTML = sweep.rows.map((r) => `<tr><th scope="row">${r.sims}</th><td>${pct(r.trained)}</td><td>${pct(r.untrained)}</td></tr>`).join('');
    $('#run').disabled = false;
    evaluate = E.createEvaluator(weights);
    newGame();
    chart(metrics.runs);
    table(metrics);
  })
  .catch((error) => {
    $('#status').textContent = 'The model did not load. Serve this folder with: python -m http.server';
    console.error(error);
  });
