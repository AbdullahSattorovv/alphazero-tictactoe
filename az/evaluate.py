"""Score an agent on all reachable positions against the exact solver."""
import numpy as np

from .game import decision_states, optimal_moves
from .mcts import net_evaluator, search


def optimal_move_rate(choose, states=None):
    states = states or decision_states()
    return sum(choose(s) in optimal_moves(s) for s in states) / len(states)


def policy_agent(net):
    evaluate = net_evaluator(net)

    def choose(board):
        moves, probs, _ = evaluate(board)
        return moves[int(np.argmax(probs))]

    return choose


def search_agent(net, sims):
    evaluate = net_evaluator(net)
    return lambda board: int(np.argmax(search(board, evaluate, sims)))
