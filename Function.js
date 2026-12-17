const cells = [...document.querySelectorAll('.board button')];
const boardElement = document.querySelector('#board');
const statusElement = document.querySelector('#status');
const restartButton = document.querySelector('#restart');
let board = Array(9).fill('');
let running = true;
let gameId = 0;
let computerTimer = null;

function renderBoard() {
  cells.forEach((cell, index) => {
    cell.textContent = board[index];
    cell.setAttribute('aria-label', `Cell ${index + 1}${board[index] ? `: ${board[index]}` : ''}`);
    cell.disabled = !running || board[index] !== '';
    cell.classList.toggle('computer-mark', board[index] === 'O');
  });
}

function finishIfComplete() {
  const winner = TicTacToe.getWinner(board);
  if (winner) {
    running = false;
    statusElement.textContent = winner === 'X' ? 'You win.' : 'Computer wins.';
  } else if (board.every(Boolean)) {
    running = false;
    statusElement.textContent = 'Draw.';
  } else {
    return false;
  }
  renderBoard();
  return true;
}

function playComputerTurn(turnId) {
  computerTimer = window.setTimeout(() => {
    if (!running || turnId !== gameId) return;
    const move = TicTacToe.findBestMove(board);
    if (move !== null) board[move] = 'O';
    renderBoard();
    if (!finishIfComplete()) statusElement.textContent = 'Your turn.';
  }, 250);
}

boardElement.addEventListener('click', (event) => {
  const cell = event.target.closest('button[data-index]');
  if (!cell || !running) return;
  const index = Number(cell.dataset.index);
  if (board[index] !== '') return;

  board[index] = 'X';
  renderBoard();
  if (finishIfComplete()) return;

  statusElement.textContent = 'Computer is thinking…';
  playComputerTurn(gameId);
});

restartButton.addEventListener('click', () => {
  gameId += 1;
  window.clearTimeout(computerTimer);
  board = Array(9).fill('');
  running = true;
  statusElement.textContent = 'Your turn.';
  renderBoard();
  cells[0].focus();
});

renderBoard();
