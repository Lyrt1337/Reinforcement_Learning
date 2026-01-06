import random
import numpy as np
from collections import deque

class ReplayBuffer:
    def __init__(self, capacity):
        self.capacity = capacity
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        state = state.astype(np.uint8)
        next_state = next_state.astype(np.uint8)
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        state, action, reward, next_state, done = map(np.array, zip(*batch))

        state      = np.stack([b[0] for b in batch])
        action     = np.array([b[1] for b in batch], dtype=np.int64)
        reward     = np.array([b[2] for b in batch], dtype=np.float32)
        next_state = np.stack([b[3] for b in batch])
        done       = np.array([b[4] for b in batch], dtype=np.float32)

        return state, action, reward, next_state, done

    def __len__(self):
        return len(self.buffer)

    def save(self, path):
        np.save(path, np.array(self.buffer, dtype=object))

    def load(self, path):
        data = np.load(path, allow_pickle=True)
        self.buffer = deque(data.tolist(), maxlen=self.capacity)
