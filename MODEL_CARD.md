# Model card

**Model:** policy-value network, 18 inputs, two ReLU layers of 64 units, 9-way policy head and tanh value head.

**Intended use:** teaching and studying AlphaZero-style search and self-play on a solved game.

**Training:** self-play only; 40 iterations of 100 games, 8 board symmetries. The shipped weights are seed 0, fixed in advance.

**Evaluation:** share of all 4,520 reachable decision states where the chosen move is optimal according to an exact solver. See the README for results.

**Limitations**
- The agent is not perfect, even with search.
- With 400 simulations an untrained network does almost as well, so strength at high budgets comes mainly from search.
- The simulation-budget experiment uses one seed.
- Results on Tic-Tac-Toe do not show that the method scales to larger games.
- The value shown in the app is the network's estimate, not a calibrated win probability.
