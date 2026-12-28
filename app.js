const $ = (s) => document.querySelector(s);
const E = Engine;
$('.board').innerHTML = '<button type="button" class="cell" disabled></button>'.repeat(9);
const cells = [...document.querySelectorAll('.cell')];
const PLACES = ['Top left', 'Top', 'Top right', 'Left', 'Centre', 'Right', 'Bottom left', 'Bottom', 'Bottom right'];
const ART = {
  X: '<svg viewBox="0 0 100 100" aria-hidden="true"><path d="M12 12L88 88M88 12L12 88"/></svg>',
  O: '<svg viewBox="0 0 100 100" aria-hidden="true"><circle cx="50" cy="50" r="40"/></svg>',
};
let replay;
const NAMES = ['loses', 'draws', 'wins'];
let board, human, timer, evaluate, note, history, match;
const record = { win: 0, draw: 0, loss: 0 };

const sims = () => Number($('#sims').value);
const spot = (i) => PLACES[i].toLowerCase();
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

// `depth` is lower than the slider value only while the search is being replayed.
function render(depth = sims()) {
  if (!evaluate) return;
  const over = E.isOver(board);
  const mine = !over && E.toMove(board) === human;
  const line = E.winningLine(board);
  const view = $('#view').value;
  const net = over ? null : evaluate(board);
  const tree = over ? null : E.analyze(board, evaluate, depth);
  const best = over ? [] : E.optimalMoves(board);
  cells.forEach((cell, i) => {
    const mark = symbol(board[i]);
    let heat = null;
    if (!mark && net && view === 'visits') heat = tree.visits[i];
    if (!mark && net && view === 'prior') heat = net.prior[net.moves.indexOf(i)];
    cell.innerHTML = mark ? ART[mark]
      : heat === null ? '' : `<span class="dot" style="--heat:${heat}"></span><small>${Math.round(heat * 100)}%</small>`;
    cell.className = `cell ${mark ? `mark-${mark}` : ''}`;
    cell.classList.toggle('won', Boolean(line?.includes(i)));
    cell.classList.toggle('best', !mark && $('#truth').checked && best.includes(i));
    cell.disabled = !mine || board[i] !== 0;
    cell.setAttribute('aria-label', `${PLACES[i]}: ${mark || 'empty'}`);
  });

  const w = E.winner(board);
  $('#status').textContent = over
    ? (w === 0 ? 'It’s a draw' : w === human ? 'You win' : 'The agent wins')
    : mine ? `Your turn, you are ${symbol(human)}` : 'The agent is thinking…';
  $('#note').textContent = note;
  $('#replay').disabled = over;

  // The network's value is from the mover's side; show it from the player's side.
  const value = over ? w * human : net.value * E.toMove(board) * human;
  const chance = Math.round((value + 1) * 50);
  $('#meter i').style.width = `${chance}%`;
  $('#meter').setAttribute('aria-label', `Your outlook: ${chance} out of 100`);
  $('#estimate').textContent = over ? 'Game finished'
    : `Network’s view of your position: ${value >= 0 ? '+' : ''}${value.toFixed(2)} (−1 losing, +1 winning)`;

  $('#tree').innerHTML = over ? '<li>Start a new game to see a search.</li>'
    : [...tree.moves].sort((a, b) => b.visits - a.visits).slice(0, 4).map((m) =>
      `<li><span>${PLACES[m.move]}</span><span class="track"><i style="width:${(m.visits / depth) * 100}%"></i></span><span>${Math.round((m.visits / depth) * 100)}%</span></li>`).join('');
  $('#line').textContent = over ? '' : `Expected next moves: ${tree.line.slice(0, 4).map(spot).join(', ')}.`;
  $('#net').innerHTML = over ? '' : net.layers.map((layer, k) => {
    const top = Math.max(...layer, 1e-9);
    return `<div class="layer ${k ? '' : 'input'}" aria-hidden="true">${layer.map((a) => `<i style="--a:${a / top}"></i>`).join('')}</div>`;
  }).join('');
  review();
}

function replaySearch() {
  clearInterval(replay);
  let depth = 0;
  replay = setInterval(() => {
    depth = Math.min(sims(), depth + Math.ceil(sims() / 30));
    $('#sims-out').textContent = depth;
    render(depth);
    if (depth === sims()) clearInterval(replay);
  }, 90);
}

function review() {
  const result = (b) => (E.isOver(b) ? E.winner(b) : E.solve(b) * E.toMove(b)); // 1: X wins, -1: O wins
  const rows = history.slice(1).map((after, i) => {
    const before = history[i];
    const player = E.toMove(before);
    const mistake = result(after) * player < result(before) * player;
    const square = after.findIndex((v, k) => v !== before[k]);
    return `<li>${i + 1}. ${symbol(player)}, ${spot(square)}: <span class="${mistake ? 'bad' : ''}">${mistake ? 'mistake' : 'optimal'}</span></li>`;
  });
  $('#moves').innerHTML = rows.join('') || '<li>No moves yet.</li>';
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
    document.querySelectorAll('#tally i').forEach((bar, k) => { bar.style.width = `${(tally[k] / game) * 100}%`; });
    if (game < 100) match = setTimeout(step);
    else $('#run').disabled = false;
  })();
}

function commit(move) {
  clearInterval(replay);
  $('#sims-out').textContent = sims();
  board = E.play(board, move);
  history.push(board);
  if (E.isOver(board)) {
    const w = E.winner(board);
    record[w === 0 ? 'draw' : w === human ? 'win' : 'loss'] += 1;
    $('#record').textContent = `This session: ${record.win} won, ${record.draw} drawn, ${record.loss} lost`;
  }
  render();
  if (!E.isOver(board) && E.toMove(board) !== human) timer = setTimeout(() => commit(agentMove()), 350);
}

function newGame() {
  clearTimeout(timer);
  clearInterval(replay);
  $('#sims-out').textContent = sims();
  board = Array(9).fill(0);
  history = [board];
  human = Number($('#side').value);
  note = 'A perfect solver checks every move you make.';
  render();
  if (human === -1) timer = setTimeout(() => commit(agentMove()), 350);
}

cells.forEach((cell, i) => cell.addEventListener('click', () => {
  if (E.isOver(board) || E.toMove(board) !== human || board[i] !== 0) return;
  const value = E.moveValue(board, i);
  const best = E.solve(board);
  note = value === best
    ? `Your move at ${spot(i)} was optimal.`
    : `That was a mistake. With perfect play, ${spot(i)} ${NAMES[value + 1]}, but ${spot(E.optimalMoves(board)[0])} ${NAMES[best + 1]}.`;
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
    const mean = runs.reduce((s, r) => s + r.results[key], 0) / runs.length;
    return `<div><span>${label}</span><span class="track"><i style="width:${mean * 100}%"></i></span><span>${pct(mean)}</span></div>`;
  }).join('');
}

async function load(path) {
  const res = await fetch(path);
  if (!res.ok) throw new Error(`${path}: ${res.status}`);
  return res.json();
}

['#side', '#agent'].forEach((s) => $(s).addEventListener('change', newGame));
['#view', '#truth'].forEach((s) => $(s).addEventListener('change', () => render()));
$('#replay').addEventListener('click', replaySearch);
document.querySelectorAll('nav button').forEach((button) => button.addEventListener('click', () => {
  document.querySelectorAll('nav button').forEach((b) => {
    b.setAttribute('aria-pressed', b === button);
    $(`#${b.dataset.tab}`).hidden = b !== button;
  });
}));
$('#sims').addEventListener('input', () => { clearInterval(replay); $('#sims-out').textContent = sims(); render(); });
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
