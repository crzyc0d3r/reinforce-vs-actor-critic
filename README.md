# REINFORCE vs. actor-critic on CartPole

Train three policies in a self-contained CartPole environment and compare
the reward curves. The NumPy implementation exposes the gradients and the
signals that drive each update.

1. **REINFORCE.** Use the sampled return, which can vary sharply across
   episodes.
2. **REINFORCE with normalized returns.** Center and scale returns within
   each episode. This changes the weighting of updates across episodes.
3. **One-step actor-critic.** A learned value function supplies the
   temporal-difference error $`\delta=r+\gamma V(s')-V(s)`$. For a terminal
   state, the bootstrap value is zero. Bootstrapping can reduce variance
   while introducing bias from imperfect value estimates.

Everything runs on CPU in a couple of minutes. No gym, no torch, no GPU. The
environment follows the classic CartPole-v1 definition (as in
[Gymnasium](https://github.com/Farama-Foundation/Gymnasium)) but is
implemented inline in ~60 lines.

## Code map

| File | Responsibility |
| --- | --- |
| `cartpole.py` | Minimal CartPole physics: reset/step, +1 reward per step, 12° / 2.4 m / 500-step termination, and a `failed` flag that separates true failure from time-limit truncation. |
| `networks.py` | `PolicyNetwork` (softmax over 2 actions) and `ValueNetwork` (scalar critic), both one tanh hidden layer with hand-derived backprop — the whole autograd story in ~100 lines. |
| `reinforce.py` | Episode rollouts, discounted returns-to-go, the log-derivative-trick update, optional whitening baseline. |
| `actor_critic.py` | Online one-step TD actor-critic: critic learns by semi-gradient TD, actor is updated with the TD error as advantage. |
| `train.py` | Runs all three configurations, plots smoothed training curves plus a rolling-std panel, prints last-100-episode summaries. |

## Architecture

![REINFORCE vs. actor-critic on CartPole · Architecture and data flow](docs/architecture.svg)

## Run it

```bash
pip install -r requirements.txt
python train.py                  # full comparison, 500 episodes each
python train.py --episodes 200   # quicker sanity run
```

Output: `training_curves.png` (gitignored) with two panels — the smoothed
training curves and the rolling standard deviation of raw returns, where the
variance gap between Monte Carlo returns and TD advantages is unmistakable —
plus a console summary of last-100-episode means. Results are seeded and
reproducible; try `--seed` to see run-to-run spread.
