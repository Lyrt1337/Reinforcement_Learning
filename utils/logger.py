import time

class Logger:
    def __init__(self):
        self.start = time.time()

    def log(self, episode, reward, epsilon):
        elapsed = time.time() - self.start
        print(f"[Ep {episode}] Reward={reward} | Epsilon={epsilon:.3f} | Time Elapsed={elapsed:.2f}s")






# import time

# class Logger:
#     def __init__(self):
#         self.start = time.time()

#     def log(self, episode, reward, epsilon):
#         print(f"[Ep {episode:04d}] Reward={reward:5d} | Epsilon={epsilon:.3f}")
