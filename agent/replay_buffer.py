#C:\Users\tschilvano\Documents\GitHub\Reinforcement_Learning\agent\replay_buffer.py
import random
import numpy as np

class ReplayBuffer:
    def __init__(self, size):
        self.size = size
        self.buffer = []
        self.pos = 0

    def push(self, state, action, reward, next_state, done):
        data = (state, action, reward, next_state, done)
        if len(self.buffer) < self.size:
            self.buffer.append(data)
        else:
            self.buffer[self.pos] = data
        self.pos = (self.pos + 1) % self.size

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        state, act, rew, next_state, done = map(np.array, zip(*batch))
        return state, act, rew, next_state, done

    def __len__(self):
        return len(self.buffer)
