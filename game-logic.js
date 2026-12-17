(function exposeTicTacToe(root, factory) {
  const api = factory();
  if (typeof module === 'object' && module.exports) {
    module.exports = api;
  } else {
    root.TicTacToe = api;
  }
})(globalThis, function createTicTacToeLogic() {
  const winningLines = [
    [0, 1, 2], [3, 4, 5], [6, 7, 8],
    [0, 3, 6], [1, 4, 7], [2, 5, 8],
    [0, 4, 8], [2, 4, 6],
  ];

  function getWinner(board) {
    for (const [a, b, c] of winningLines) {
      if (board[a] && board[a] === board[b] && board[a] === board[c]) return board[a];
    }
    return null;
  }

  function scorePosition(board, player, depth) {
    const winner = getWinner(board);
    if (winner === 'O') return 10 - depth;
    if (winner === 'X') return depth - 10;
    if (board.every(Boolean)) return 0;

    const scores = [];
    for (let index = 0; index < board.length; index += 1) {
      if (board[index]) continue;
      board[index] = player;
      scores.push(scorePosition(board, player === 'O' ? 'X' : 'O', depth + 1));
      board[index] = '';
    }
    return player === 'O' ? Math.max(...scores) : Math.min(...scores);
  }

  function findBestMove(board) {
    if (!Array.isArray(board) || board.length !== 9 || board.some((cell) => !['', 'X', 'O'].includes(cell))) {
      throw new TypeError('Board must contain nine empty, X, or O cells.');
    }
    if (getWinner(board) || board.every(Boolean)) return null;

    let bestScore = -Infinity;
    let bestMove = null;
    const workingBoard = [...board];
    for (let index = 0; index < workingBoard.length; index += 1) {
      if (workingBoard[index]) continue;
      workingBoard[index] = 'O';
      const score = scorePosition(workingBoard, 'X', 1);
      workingBoard[index] = '';
      if (score > bestScore) {
        bestScore = score;
        bestMove = index;
      }
    }
    return bestMove;
  }

  return { getWinner, findBestMove };
});
