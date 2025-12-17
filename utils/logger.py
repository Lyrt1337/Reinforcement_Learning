#C:\Users\tschilvano\Documents\GitHub\Reinforcement_Learning\utils\logger.py
import time

class Logger:
    def __init__(self):
        self.start = time.time()

    def log(self, episode, reward, epsilon):
        elapsed = time.time() - self.start
        print(f"[Ep {episode}] Reward={reward} | Epsilon={epsilon:.3f} | Time Elapsed={elapsed:.2f}s")