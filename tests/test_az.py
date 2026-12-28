import json
from pathlib import Path

import numpy as np

from az.game import EMPTY, decision_states, solve
from az.network import PolicyValueNet


def test_solver():
    assert solve(EMPTY) == 0
    assert len(decision_states()) == 4520


def test_backpropagation_matches_finite_differences():
    rng = np.random.default_rng(1)
    net = PolicyValueNet(hidden=8, seed=1)
    x = rng.random((4, 18))
    pi = rng.dirichlet(np.ones(9), size=4)
    v = rng.uniform(-1, 1, 4)
    mask = np.ones((4, 9), dtype=bool)
    _, grads = net.loss_and_grads(x, pi, v, mask)
    for name, grad in grads.items():
        idx = tuple(rng.integers(s) for s in grad.shape)
        original = net.params[name][idx]
        net.params[name][idx] = original + 1e-6
        up, _ = net.loss_and_grads(x, pi, v, mask)
        net.params[name][idx] = original - 1e-6
        down, _ = net.loss_and_grads(x, pi, v, mask)
        net.params[name][idx] = original
        assert np.isclose((up - down) / 2e-6, grad[idx], atol=1e-5), name


def test_shipped_weights_match_the_architecture():
    weights = json.loads((Path(__file__).parent.parent / "model" / "weights.json").read_text())
    net = PolicyValueNet()
    assert {k: np.shape(v) for k, v in weights.items()} == {k: v.shape for k, v in net.params.items()}
