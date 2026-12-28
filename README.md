# AlphaZero Tic-Tac-Toe

A policy-value network that learns Tic-Tac-Toe by self-play, guided by Monte Carlo tree search, with every decision checked against an exact solver.

**[Play it in the browser](https://abdullahsattorovv.github.io/alphazero-tictactoe/)**

Tic-Tac-Toe is already solved. That is why it is useful here: agent quality can be measured exactly on every position instead of estimated from a few games.

## Results

Share of all 4,520 reachable decision states where the chosen move is optimal. Mean over training seeds 0, 1 and 2; 100 simulations where search is used.

| Agent | Mean | Range |
|---|---|---|
| Untrained network + search | 97.0% | 96.2–97.5% |
| Trained network only | 96.0% | 95.5–96.3% |
| Trained network + search | 99.4% | 99.2–99.5% |

### Reading these numbers

- Search does most of the work on a game this small: an untrained network with 100 simulations already reaches about 97%.
- Network-only accuracy levels off early in training, mostly by iteration 5.
- With search, the seed 0 network scored 99.7% after a single iteration and 99.5% after 40. These runs give no evidence that longer training improves the combined agent.
- The agent is not perfect. Use the exact solver opponent for perfect play.
- Three seeds is a small sample.

## Network versus search

Optimal-move rate by simulation budget on all 4,520 positions (`python -m az.sweep`, about 3 minutes).

| Simulations | Trained | Untrained |
|---|---|---|
| 10 | 98.7% | 86.0% |
| 25 | 99.2% | 92.1% |
| 50 | 99.4% | 95.4% |
| 100 | 99.5% | 97.5% |
| 200 | 99.7% | 98.9% |
| 400 | 99.7% | 99.7% |

Training buys the most when search is cheap. At 400 simulations the gap is gone, because search alone covers enough of this small tree. This uses seed 0 only, so it is not a multi-seed estimate.

## Interpretability tools in the app

- **Search inspector:** prior, visit count, Q value and exact result per move, plus the principal variation.
- **Game review:** network value estimate against the exact value at every ply.
- **Agent arena:** 100-game matches between any two agents.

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
- Move to Connect Four, where search cannot cover as much of the tree.

## References

Silver et al., *A general reinforcement learning algorithm that masters chess, shogi, and Go through self-play*, Science, 2018.

MIT License.
