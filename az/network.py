"""Two-layer policy-value network with hand-written backpropagation and Adam."""
import numpy as np


def encode(board, player):
    """18 inputs: the mover's stones, then the opponent's."""
    b = np.asarray(board)
    return np.concatenate([b == player, b == -player]).astype(np.float64)


class PolicyValueNet:
    def __init__(self, hidden=64, seed=0):
        rng = np.random.default_rng(seed)
        sizes = {"1": (18, hidden), "2": (hidden, hidden), "p": (hidden, 9), "v": (hidden, 1)}
        self.params = {}
        for name, (i, o) in sizes.items():
            self.params["W" + name] = rng.normal(0, np.sqrt(2 / i), (i, o))
            self.params["b" + name] = np.zeros(o)
        self.m = {k: np.zeros_like(v) for k, v in self.params.items()}
        self.v = {k: np.zeros_like(v) for k, v in self.params.items()}
        self.t = 0

    def forward(self, x):
        p = self.params
        h1 = np.maximum(0, x @ p["W1"] + p["b1"])
        h2 = np.maximum(0, h1 @ p["W2"] + p["b2"])
        logits = h2 @ p["Wp"] + p["bp"]
        value = np.tanh(h2 @ p["Wv"] + p["bv"])
        return logits, value[..., 0], (x, h1, h2)

    def loss_and_grads(self, x, target_pi, target_v, legal_mask):
        """Cross-entropy on search visits plus squared error on the outcome."""
        p = self.params
        logits, value, (x, h1, h2) = self.forward(x)
        logits = np.where(legal_mask, logits, -1e9)
        logits -= logits.max(axis=1, keepdims=True)
        probs = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
        n = len(x)
        loss = -(target_pi * np.log(probs + 1e-12)).sum() / n + ((value - target_v) ** 2).mean()

        d_logits = (probs - target_pi) / n
        d_value = (2 * (value - target_v) * (1 - value ** 2) / n)[:, None]
        g = {"Wp": h2.T @ d_logits, "bp": d_logits.sum(0), "Wv": h2.T @ d_value, "bv": d_value.sum(0)}
        d_h2 = (d_logits @ p["Wp"].T + d_value @ p["Wv"].T) * (h2 > 0)
        g["W2"], g["b2"] = h1.T @ d_h2, d_h2.sum(0)
        d_h1 = (d_h2 @ p["W2"].T) * (h1 > 0)
        g["W1"], g["b1"] = x.T @ d_h1, d_h1.sum(0)
        return loss, g

    def step(self, grads, lr=3e-3, weight_decay=1e-4):
        self.t += 1
        for k, grad in grads.items():
            if k.startswith("W"):
                grad = grad + weight_decay * self.params[k]
            self.m[k] = 0.9 * self.m[k] + 0.1 * grad
            self.v[k] = 0.999 * self.v[k] + 0.001 * grad ** 2
            m = self.m[k] / (1 - 0.9 ** self.t)
            v = self.v[k] / (1 - 0.999 ** self.t)
            self.params[k] -= lr * m / (np.sqrt(v) + 1e-8)

    def to_dict(self):
        return {k: np.round(v, 5).tolist() for k, v in self.params.items()}
