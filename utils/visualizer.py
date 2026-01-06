import matplotlib.pyplot as plt
import numpy as np

def plot_rewards(all_rewards, window=20, title="Training Rewards over Episodes"):
    """
    Plots total rewards per episode and a moving average.

    Parameters:
    - all_rewards: list of total rewards per episode
    - window: int, size of moving average window
    - title: str, title of the plot
    """

    # Moving average berechnen
    def moving_average(rewards, window):
        return [np.mean(rewards[max(0, i-window+1):i+1]) for i in range(len(rewards))]

    ma_rewards = moving_average(all_rewards, window)

    plt.figure(figsize=(10, 5))
    plt.plot(all_rewards, color='blue', alpha=0.3, label='Episode Reward', linewidth=2)
    plt.plot(ma_rewards, color='red', label=f'Moving Average ({window})', linewidth=2)
    plt.xlabel("Episode")
    plt.ylabel("Total Reward")
    plt.title(title)
    plt.legend()
    plt.grid(True)
    plt.savefig("plots/training_rewards.png")
    plt.show()


def plot_training_stats(rewards, mean_q, window=20):
    rewards = np.array(rewards)
    mean_q = np.array(mean_q)

    def moving_avg(x, window):
        ma = np.convolve(x, np.ones(window) / window, mode="valid")
        pad = [np.nan] * (window - 1)
        return pad + ma.tolist()

    plt.figure(figsize=(12, 6))

    plt.subplot(2, 1, 1)
    plt.plot(rewards, alpha=0.4, label="Episode Reward", linewidth=2)
    plt.plot(moving_avg(rewards, window), label=f"Reward MA ({window})", linewidth=2)
    plt.legend()
    plt.title("Episode Reward")

    plt.subplot(2, 1, 2)
    plt.plot(mean_q, label="Mean Max Q(s,a)", linewidth=2)
    plt.plot(moving_avg(mean_q, window), label=f"Q MA ({window})", linewidth=2)
    plt.legend()
    plt.title("Expected Return (Q-values)")
    plt.tight_layout()
    plt.savefig("plots/training_stats.png")
    plt.show()