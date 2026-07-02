"""Train REINFORCE and actor-critic on CartPole and compare their curves."""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import actor_critic
import reinforce


def moving_average(values, window=25):
    kernel = np.ones(window) / window
    return np.convolve(values, kernel, mode="valid")


def rolling_std(values, window=50):
    return [float(np.std(values[max(0, i - window):i + 1]))
            for i in range(len(values))]


def main():
    parser = argparse.ArgumentParser(
        description="Compare REINFORCE and actor-critic on CartPole.")
    parser.add_argument("--episodes", type=int, default=500,
                        help="Episodes per method (use 200 for a quick run).")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    print("Training REINFORCE (no baseline)...")
    plain = reinforce.train(episodes=args.episodes, use_baseline=False,
                            seed=args.seed)
    print("Training REINFORCE (whitened-returns baseline)...")
    baseline = reinforce.train(episodes=args.episodes, use_baseline=True,
                               seed=args.seed)
    print("Training one-step actor-critic...")
    ac = actor_critic.train(episodes=args.episodes, seed=args.seed)

    runs = {
        "REINFORCE (no baseline)": plain,
        "REINFORCE + baseline": baseline,
        "Actor-critic (TD advantage)": ac,
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    window = 25
    for label, returns in runs.items():
        ax1.plot(returns, alpha=0.25)
        smoothed = moving_average(returns, window)
        ax1.plot(range(window - 1, len(returns)), smoothed, label=label)
        ax2.plot(rolling_std(returns), label=label)
    ax1.set_xlabel("episode")
    ax1.set_ylabel("return")
    ax1.set_title(f"Training curves ({window}-episode moving average)")
    ax1.legend()
    ax2.set_xlabel("episode")
    ax2.set_ylabel("std of returns (50-episode window)")
    ax2.set_title("Where the variance difference shows up")
    ax2.legend()
    fig.tight_layout()
    fig.savefig("training_curves.png", dpi=150)
    print("\nWrote training_curves.png")

    print("\nSummary over the last 100 episodes:")
    for label, returns in runs.items():
        tail = returns[-100:]
        print(f"  {label:30s} mean return = {np.mean(tail):6.1f} "
              f"(std {np.std(tail):5.1f})")


if __name__ == "__main__":
    main()
