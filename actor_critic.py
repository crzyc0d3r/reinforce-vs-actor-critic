"""One-step TD actor-critic: the critic's TD error replaces the raw return.

Instead of waiting for a whole episode and using the noisy Monte Carlo
return, the critic V(s) supplies a learned baseline at every step and the
TD error  delta = r + gamma * V(s') - V(s)  acts as a low-variance (but
biased) advantage estimate. This is the variance-bias trade at the heart of
the REINFORCE-vs-actor-critic comparison, and the two endpoints that GAE
interpolates between.
"""
import numpy as np

from cartpole import CartPole
from networks import PolicyNetwork, ValueNetwork


def train(episodes=500, gamma=0.99, actor_lr=0.004, critic_lr=0.02, seed=0,
          log_every=100):
    rng = np.random.default_rng(seed)
    env = CartPole(rng)
    actor = PolicyNetwork(rng)
    critic = ValueNetwork(rng)
    episode_returns = []

    for episode in range(1, episodes + 1):
        obs = env.reset()
        done = False
        total_reward = 0.0
        discount = 1.0  # gamma^t factor from the policy gradient theorem

        while not done:
            action, probs, cache = actor.sample(obs)
            next_obs, reward, done, failed = env.step(action)
            total_reward += reward

            value, v_cache = critic.forward(obs)
            # Bootstrap unless the episode genuinely failed; hitting the
            # 500-step time limit is truncation, not a zero-value state.
            next_value = 0.0 if failed else critic.forward(next_obs)[0]
            td_error = reward + gamma * next_value - value

            # Critic update: semi-gradient step on 0.5 * td_error^2.
            v_grads = critic.gradients(v_cache)
            critic.apply_gradients(
                {k: td_error * g for k, g in v_grads.items()}, critic_lr)

            # Actor update: policy gradient with delta as the advantage.
            a_grads = actor.grad_log_prob(action, probs, cache)
            actor.apply_gradients(
                {k: discount * td_error * g for k, g in a_grads.items()},
                actor_lr)

            discount *= gamma
            obs = next_obs

        episode_returns.append(total_reward)
        if log_every and episode % log_every == 0:
            recent = np.mean(episode_returns[-log_every:])
            print(f"    episode {episode:4d} | "
                  f"mean return (last {log_every}) = {recent:6.1f}")

    return episode_returns
