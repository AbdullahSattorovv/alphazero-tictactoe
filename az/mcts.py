"""PUCT Monte Carlo tree search guided by a policy-value function."""
import numpy as np

from .game import is_over, legal, play, to_move, winner
from .network import encode

C_PUCT = 1.5


def net_evaluator(net):
    cache = {}

    def evaluate(board):
        if board not in cache:
            logits, value, _ = net.forward(encode(board, to_move(board)))
            moves = legal(board)
            z = np.exp(logits[moves] - logits[moves].max())
            cache[board] = (moves, z / z.sum(), float(value))
        return cache[board]

    return evaluate


class Node:
    def __init__(self, board):
        self.board = board
        self.moves = None
        self.children = {}

    def expand(self, evaluate):
        self.moves, self.prior, value = evaluate(self.board)
        self.n = np.zeros(len(self.moves))
        self.w = np.zeros(len(self.moves))
        return value


def simulate(node, evaluate):
    """Return the value of `node` for its player to move."""
    if is_over(node.board):
        return -1.0 if winner(node.board) else 0.0
    if node.moves is None:
        return node.expand(evaluate)
    q = np.divide(node.w, node.n, out=np.zeros_like(node.w), where=node.n > 0)
    u = C_PUCT * node.prior * np.sqrt(node.n.sum() + 1) / (1 + node.n)
    i = int(np.argmax(q + u))
    child = node.children.setdefault(i, Node(play(node.board, node.moves[i])))
    value = -simulate(child, evaluate)
    node.n[i] += 1
    node.w[i] += value
    return value


def search(board, evaluate, sims, rng=None):
    """Visit distribution over the 9 cells. Passing `rng` adds root noise for self-play."""
    root = Node(board)
    root.expand(evaluate)
    if rng is not None:
        root.prior = 0.75 * root.prior + 0.25 * rng.dirichlet([1.0] * len(root.moves))
    for _ in range(sims):
        simulate(root, evaluate)
    pi = np.zeros(9)
    pi[root.moves] = root.n / root.n.sum()
    return pi
