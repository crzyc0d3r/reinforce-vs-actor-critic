"""Monte Carlo policy gradient (REINFORCE), with an optional baseline.

Uses the log-derivative trick: grad J = E[ G_t * grad log pi(a_t | s_t) ].
The full-episode return G_t is an unbiased but *high-variance* estimate of
action quality — which is exactly what the comparison against actor-critic
is meant to show. The optional baseline (whitening the returns within each
episode) reduces that variance without introducing bias.
"""
import numpy as np

from cartpole import CartPole
from networks import PolicyNetwork


def run_episode(env, policy):
    obs = env.reset()
    steps = []
    done = False
    while not done:
        action, probs, cache = policy.sample(obs)
        next_obs, reward, done, _ = env.step(action)
        steps.append((action, probs, cache, reward))
        obs = next_obs
    return steps


def returns_to_go(rewards, gamma):
    out = np.zeros(len(rewards))
    running = 0.0
    for t in reversed(range(len(rewards))):
        running = rewards[t] + gamma * running
        out[t] = running
    return out


def train(episodes=500, gamma=0.99, lr=0.01, use_baseline=True, seed=0,
          log_every=100):
    rng = np.random.default_rng(seed)
    env = CartPole(rng)
    policy = PolicyNetwork(rng)
    episode_returns = []

    for episode in range(1, episodes + 1):
        steps = run_episode(env, policy)
        rewards = [s[3] for s in steps]
        episode_returns.append(float(sum(rewards)))

        g = returns_to_go(rewards, gamma)
        if use_baseline:
            g = (g - g.mean()) / (g.std() + 1e-8)  # whitening baseline

        total = policy.zero_like()
        for (action, probs, cache, _), g_t in zip(steps, g):
            grads = policy.grad_log_prob(action, probs, cache)
            for key in total:
                total[key] += g_t * grads[key]
        for key in total:
            total[key] /= len(steps)
        policy.apply_gradients(total, lr)

        if log_every and episode % log_every == 0:
            recent = np.mean(episode_returns[-log_every:])
            print(f"    episode {episode:4d} | "
                  f"mean return (last {log_every}) = {recent:6.1f}")

    return episode_returns
