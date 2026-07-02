"""Tiny numpy networks with hand-written gradients.

No autograd: the point is to see exactly which quantities the policy
gradient theorem asks for. Both networks are one hidden tanh layer.
"""
import numpy as np


class PolicyNetwork:
    """Softmax policy: obs (4) -> tanh hidden -> logits over 2 actions."""

    def __init__(self, rng, obs_dim=4, hidden=32, n_actions=2):
        self.rng = rng
        self.params = {
            "W1": rng.normal(0, 1.0 / np.sqrt(obs_dim), (hidden, obs_dim)),
            "b1": np.zeros(hidden),
            "W2": rng.normal(0, 1.0 / np.sqrt(hidden), (n_actions, hidden)),
            "b2": np.zeros(n_actions),
        }

    def forward(self, obs):
        z1 = self.params["W1"] @ obs + self.params["b1"]
        h = np.tanh(z1)
        logits = self.params["W2"] @ h + self.params["b2"]
        logits = logits - logits.max()  # numerical stability
        probs = np.exp(logits)
        probs /= probs.sum()
        return probs, (obs, h)

    def sample(self, obs):
        probs, cache = self.forward(obs)
        action = int(self.rng.choice(len(probs), p=probs))
        return action, probs, cache

    def grad_log_prob(self, action, probs, cache):
        """Gradient of log pi(action | obs) w.r.t. every parameter.

        For softmax outputs, d(log pi_a)/d(logits) = onehot(a) - probs;
        the rest is ordinary backprop through the hidden layer.
        """
        obs, h = cache
        dlogits = -probs.copy()
        dlogits[action] += 1.0
        dW2 = np.outer(dlogits, h)
        db2 = dlogits
        dh = self.params["W2"].T @ dlogits
        dz1 = dh * (1.0 - h ** 2)
        dW1 = np.outer(dz1, obs)
        db1 = dz1
        return {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2}

    def apply_gradients(self, grads, lr):
        """Gradient *ascent* step (we maximize expected return)."""
        for key in self.params:
            self.params[key] = self.params[key] + lr * grads[key]

    def zero_like(self):
        return {k: np.zeros_like(v) for k, v in self.params.items()}


class ValueNetwork:
    """Critic: obs (4) -> tanh hidden -> scalar V(s)."""

    def __init__(self, rng, obs_dim=4, hidden=32):
        self.params = {
            "W1": rng.normal(0, 1.0 / np.sqrt(obs_dim), (hidden, obs_dim)),
            "b1": np.zeros(hidden),
            "w2": rng.normal(0, 1.0 / np.sqrt(hidden), hidden),
            "b2": 0.0,
        }

    def forward(self, obs):
        z1 = self.params["W1"] @ obs + self.params["b1"]
        h = np.tanh(z1)
        value = float(self.params["w2"] @ h + self.params["b2"])
        return value, (obs, h)

    def gradients(self, cache):
        """Gradient of V(s) w.r.t. every parameter."""
        obs, h = cache
        dw2 = h
        db2 = 1.0
        dh = self.params["w2"]
        dz1 = dh * (1.0 - h ** 2)
        dW1 = np.outer(dz1, obs)
        db1 = dz1
        return {"W1": dW1, "b1": db1, "w2": dw2, "b2": db2}

    def apply_gradients(self, grads, lr):
        for key in self.params:
            self.params[key] = self.params[key] + lr * grads[key]
