# AlphaZero Tic-Tac-Toe

A policy-value network that learns Tic-Tac-Toe by self-play, guided by Monte Carlo tree search, with every decision checked against an exact solver.

**[Play it in the browser](https://abdullahsattorovv.github.io/alphazero-tictactoe/)**

![The Play view](docs/screenshot.png)

Tic-Tac-Toe is solved, so move quality can be measured exactly on every position.

## Results

Share of all 4,520 reachable decision states where the chosen move is optimal. Mean over training seeds 0, 1 and 2; 100 simulations where search is used.

| Agent | Mean | Range |
|---|---|---|
| Untrained network + search | 97.0% | 96.2–97.5% |
| Trained network only | 96.0% | 95.5–96.3% |
| Trained network + search | 99.4% | 99.2–99.5% |

### Observations

- An untrained network with 100 search simulations selects an optimal move in 97.0% of positions.
- Network-only accuracy changes little after iteration 5.
- For seed 0, network plus search scored 99.7% after 1 iteration and 99.5% after 40.
- Results use three seeds. The agent does not play perfectly.

## Effect of simulation budget

Optimal-move rate by simulation budget on all 4,520 positions (`python -m az.sweep`, about 3 minutes).

| Simulations | Trained | Untrained |
|---|---|---|
| 10 | 98.7% | 86.0% |
| 25 | 99.2% | 92.1% |
| 50 | 99.4% | 95.4% |
| 100 | 99.5% | 97.5% |
| 200 | 99.7% | 98.9% |
| 400 | 99.7% | 99.7% |

The benefit of training is largest at low simulation budgets and nearly disappears at 400. These results use seed 0 only.

## In the app

- **Play:** see search attention or network instinct on the board, replay the tree search, inspect neuron activations and review every move against the solver.
- **Compare agents:** 100-game matches between any two agents.
- **Research:** results, training curves and the simulation-budget experiment.

See the [model card](MODEL_CARD.md) for intended use and limitations.

## Method

| Part | Choice |
|---|---|
| Input | 18 values: own stones and opponent stones |
| Network | Two ReLU layers of 64 units, policy head (9) and tanh value head |
| Search | PUCT, `c_puct = 1.5`, Dirichlet root noise in self-play |
| Data | 100 games per iteration, 8 board symmetries, 40,000-sample replay buffer |
| Optimiser | Adam, weight decay, batch size 128, 200 batches per iteration |
| Training | 40 iterations; a few minutes on one CPU core for three seeds |

The network, backpropagation and search are written directly in NumPy and JavaScript, without an ML framework. A finite-difference test checks the gradients.

## Run

```bash
python -m http.server 8000        # then open http://localhost:8000

pip install -r requirements.txt
python -m az.train --seeds 0 1 2  # retrain and rewrite model/
python -m az.sweep                # simulation-budget experiment
python -m pytest -q               # solver, gradients, weights
npm test                          # browser engine and shipped model
```

## Layout

```
az/          rules, solver, network, search, training, evaluation
engine.js    the same inference and search for the browser
app.js       game and analysis interface
model/       seed 0 weights and metrics for all seeds
tests/       Python and JavaScript tests
```

## Next experiments

- Repeat the simulation sweep across several seeds.
- Ablate symmetry augmentation and root noise.
- Extend the method to Connect Four, which has a much larger state space.

## References

Silver et al., *A general reinforcement learning algorithm that masters chess, shogi, and Go through self-play*, Science, 2018.

MIT License.
