"""How much comes from the network and how much from search?  Usage: python -m az.sweep"""
import json
from pathlib import Path

import numpy as np

from .evaluate import optimal_move_rate, search_agent
from .game import decision_states
from .network import PolicyValueNet

BUDGETS = [10, 25, 50, 100, 200, 400]


def load(path):
    net = PolicyValueNet()
    net.params = {k: np.array(v) for k, v in json.loads(Path(path).read_text()).items()}
    return net


def main():
    states = decision_states()
    agents = {"trained": load("model/weights.json"), "untrained": PolicyValueNet(seed=0)}
    rows = []
    for sims in BUDGETS:
        row = {"sims": sims}
        for name, net in agents.items():
            row[name] = round(optimal_move_rate(search_agent(net, sims), states), 4)
        print(row, flush=True)
        rows.append(row)
    Path("model/sweep.json").write_text(json.dumps({"seed": 0, "rows": rows}, indent=1))


if __name__ == "__main__":
    main()
