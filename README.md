# reinforce-vs-actor-critic

Policy gradient methods learn the *choosing itself* instead of scoring
actions with a value function and picking the best one. This repo implements
the two canonical algorithms — **REINFORCE** (Monte Carlo policy gradient)
and **one-step actor-critic** — entirely in numpy, with hand-written
gradients and a self-contained CartPole environment, and puts their training
curves side by side so the famous *variance difference* is visible in an
actual plot rather than a formula.

Why it matters: RLHF, PPO, and GRPO — the machinery behind modern LLM
post-training — are all built on exactly these moving parts: the
log-derivative trick, baselines, advantage estimates, and the actor-critic
split. Watching REINFORCE's returns whipsaw while the TD-advantage version
climbs steadily is the variance-bias tradeoff those methods exist to manage
(GAE interpolates between these two endpoints).

Three configurations are trained and compared:

1. **REINFORCE, no baseline** — unbiased, painfully high variance.
2. **REINFORCE + baseline** — returns whitened per episode; same estimator,
   much less variance, still unbiased.
3. **Actor-critic** — a learned critic V(s) turns the update signal into the
   TD error `r + γV(s′) − V(s)`: lower variance still, at the cost of bias.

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

```mermaid
flowchart LR
    subgraph rollout [Rollout]
        ENV[CartPole env] <-->|obs, reward / action| PI[PolicyNetwork π]
    end
    PI -->|"grad log π(a|s)"| UPD[Update rule]
    ENV -->|rewards| SIG
    subgraph SIG [Update signal]
        G["REINFORCE: return-to-go G_t<br/>(optionally whitened)"]
        TD["Actor-critic: TD error<br/>r + γV(s') − V(s)"]
    end
    V[ValueNetwork V] --> TD
    TD -->|semi-gradient TD| V
    SIG --> UPD
    UPD -->|gradient ascent| PI
    UPD --> CURVES[training_curves.png]
```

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
