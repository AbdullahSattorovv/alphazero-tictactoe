# AlphaZero Tic-Tac-Toe

A policy-value network that learns by self-play with Monte Carlo tree search, checked against an exact solver. Written in NumPy and JavaScript.

**[Play in the browser](https://abdullahsattorovv.github.io/alphazero-tictactoe/)** · [Model card](MODEL_CARD.md)

![The Play view](docs/screenshot.png)

## Results

Optimal-move rate on all 4,520 decision states (mean of 3 seeds, 100 simulations):

| Agent | Optimal moves |
|---|---|
| Untrained network + search | 97.0% |
| Trained network only | 96.0% |
| Trained network + search | 99.4% |

Training helps most at low search budgets: at 10 simulations, 98.7% against 86.0% untrained; at 400, both reach 99.7% (seed 0).

## Run

```bash
pip install -r requirements.txt
python -m az.train --seeds 0 1 2
python -m az.sweep
python -m pytest -q && npm test
```

## Reference

Silver et al., *A general reinforcement learning algorithm that masters chess, shogi, and Go through self-play*, Science, 2018.

MIT License.
