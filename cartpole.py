"""A minimal CartPole environment (numpy only, no gym dependency).

Classic cart-pole physics: the agent pushes a cart left or right and must
keep the pole upright. An episode ends when the pole tips past 12 degrees,
the cart leaves the track (|x| > 2.4), or 500 steps elapse. Reward is +1 per
surviving step, matching the standard CartPole-v1 definition used by
Gymnasium (https://github.com/Farama-Foundation/Gymnasium).
"""
import numpy as np


class CartPole:
    GRAVITY = 9.8
    CART_MASS = 1.0
    POLE_MASS = 0.1
    TOTAL_MASS = CART_MASS + POLE_MASS
    POLE_HALF_LENGTH = 0.5
    POLE_MASS_LENGTH = POLE_MASS * POLE_HALF_LENGTH
    FORCE_MAG = 10.0
    TAU = 0.02  # seconds between state updates
    THETA_LIMIT = 12 * 2 * np.pi / 360
    X_LIMIT = 2.4
    MAX_STEPS = 500

    def __init__(self, rng):
        self.rng = rng
        self.state = None
        self.steps = 0

    def reset(self):
        self.state = self.rng.uniform(-0.05, 0.05, size=4)
        self.steps = 0
        return self.state.copy()

    def step(self, action):
        """Advance one step. Returns (obs, reward, done, failed).

        ``failed`` distinguishes a genuine failure (pole fell / cart left the
        track) from the 500-step time limit, so bootstrapping methods know
        whether the next state's value is really zero.
        """
        x, x_dot, theta, theta_dot = self.state
        force = self.FORCE_MAG if action == 1 else -self.FORCE_MAG
        cos_t, sin_t = np.cos(theta), np.sin(theta)

        temp = (force + self.POLE_MASS_LENGTH * theta_dot ** 2 * sin_t) \
            / self.TOTAL_MASS
        theta_acc = (self.GRAVITY * sin_t - cos_t * temp) / (
            self.POLE_HALF_LENGTH
            * (4.0 / 3.0 - self.POLE_MASS * cos_t ** 2 / self.TOTAL_MASS)
        )
        x_acc = temp - self.POLE_MASS_LENGTH * theta_acc * cos_t \
            / self.TOTAL_MASS

        x += self.TAU * x_dot
        x_dot += self.TAU * x_acc
        theta += self.TAU * theta_dot
        theta_dot += self.TAU * theta_acc

        self.state = np.array([x, x_dot, theta, theta_dot])
        self.steps += 1

        failed = abs(x) > self.X_LIMIT or abs(theta) > self.THETA_LIMIT
        done = failed or self.steps >= self.MAX_STEPS
        return self.state.copy(), 1.0, done, failed
