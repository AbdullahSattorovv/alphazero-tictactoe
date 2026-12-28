"""Self-play training loop.  Usage: python -m az.train --seeds 0 1 2"""
import argparse
import json
from collections import deque
from pathlib import Path

import numpy as np

from .evaluate import optimal_move_rate, policy_agent, search_agent
from .game import EMPTY, decision_states, is_over, play, to_move, winner
from .mcts import net_evaluator, search
from .network import PolicyValueNet, encode

SYMMETRIES = []
for k in range(4):
    grid = np.rot90(np.arange(9).reshape(3, 3), k)
    SYMMETRIES += [grid.ravel(), np.fliplr(grid).ravel()]


def self_play(evaluate, sims, rng):
    board, history = EMPTY, []
    while not is_over(board):
        pi = search(board, evaluate, sims, rng)
        history.append((board, pi))
        explore = len(history) <= 4
        move = rng.choice(9, p=pi) if explore else int(np.argmax(pi))
        board = play(board, int(move))
    result = winner(board)
    for state, pi in history:
        b = np.array(state)
        for perm in SYMMETRIES:
            x = encode(b[perm], to_move(state))
            yield x, pi[perm], float(result * to_move(state)), b[perm] == 0


def train(seed, iterations=40, games=100, sims=50, batches=200, batch_size=128, log=True):
    rng = np.random.default_rng(seed)
    net = PolicyValueNet(seed=seed)
    buffer = deque(maxlen=40_000)
    states = decision_states()
    curve = []
    for it in range(1, iterations + 1):
        evaluate = net_evaluator(net)
        for _ in range(games):
            buffer.extend(self_play(evaluate, sims, rng))
        data = [np.array(col) for col in zip(*buffer)]
        losses = []
        for _ in range(batches):
            idx = rng.integers(len(buffer), size=batch_size)
            loss, grads = net.loss_and_grads(*(col[idx] for col in data))
            net.step(grads)
            losses.append(loss)
        if it % 5 == 0 or it == 1:
            rate = optimal_move_rate(policy_agent(net), states)
            curve.append({"iteration": it, "loss": round(float(np.mean(losses)), 4), "policy": round(rate, 4)})
            if log:
                print(f"seed {seed} iter {it:3d} loss {curve[-1]['loss']} policy-optimal {rate:.1%}", flush=True)
    return net, curve


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--iterations", type=int, default=40)
    ap.add_argument("--out", type=Path, default=Path("model"))
    args = ap.parse_args()
    args.out.mkdir(exist_ok=True)

    runs = []
    for seed in args.seeds:
        net, curve = train(seed, args.iterations)
        results = {
            "policy_only": optimal_move_rate(policy_agent(net)),
            "network_plus_search": optimal_move_rate(search_agent(net, 100)),
            "untrained_plus_search": optimal_move_rate(search_agent(PolicyValueNet(seed=seed), 100)),
        }
        print(seed, results, flush=True)
        runs.append({"seed": seed, "curve": curve, "results": results})
        if seed == args.seeds[0]:  # fixed choice in advance, not best-of-N
            (args.out / "weights.json").write_text(json.dumps(net.to_dict(), separators=(",", ":")))
    meta = {"positions": len(decision_states()), "eval_simulations": 100, "runs": runs}
    (args.out / "metrics.json").write_text(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
