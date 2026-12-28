"""Rules and exact solver. A board is a 9-tuple of 1 (X), -1 (O) or 0."""
from functools import lru_cache

LINES = ((0, 1, 2), (3, 4, 5), (6, 7, 8), (0, 3, 6), (1, 4, 7), (2, 5, 8), (0, 4, 8), (2, 4, 6))
EMPTY = (0,) * 9


def winner(board):
    for a, b, c in LINES:
        if board[a] and board[a] == board[b] == board[c]:
            return board[a]
    return 0


def to_move(board):
    return 1 if sum(board) == 0 else -1


def legal(board):
    return [i for i, v in enumerate(board) if v == 0]


def is_over(board):
    return winner(board) != 0 or 0 not in board


def play(board, move):
    return board[:move] + (to_move(board),) + board[move + 1:]


@lru_cache(maxsize=None)
def solve(board):
    """Game-theoretic value for the player to move: 1 win, 0 draw, -1 loss."""
    if winner(board):
        return -1  # the previous player just completed a line
    if 0 not in board:
        return 0
    return max(-solve(play(board, m)) for m in legal(board))


def optimal_moves(board):
    best = solve(board)
    return [m for m in legal(board) if -solve(play(board, m)) == best]


def decision_states():
    """Every reachable position in which a move still has to be made."""
    seen, stack = set(), [EMPTY]
    while stack:
        board = stack.pop()
        if board in seen or is_over(board):
            continue
        seen.add(board)
        stack.extend(play(board, m) for m in legal(board))
    return sorted(seen)
