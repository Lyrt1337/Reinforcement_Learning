#C:\Users\tschilvano\Documents\GitHub\Reinforcement_Learning\agent\dqn_agent.py
import torch
import torch.nn as nn
import torch.optim as optim
import random
import numpy as np
from config import DEVICE, GAMMA, LR

class DQN(nn.Module):
    def __init__(self, action_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(4, 32, 8, stride=4),
            nn.ReLU(),
            nn.Conv2d(32, 64, 4, stride=2),
            nn.ReLU(),
            nn.Conv2d(64, 64, 3, stride=1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(3136, 512),
            nn.ReLU(),
            nn.Linear(512, action_dim)
        )

    def forward(self, x):
        x = x / 255.0
        return self.net(x)

class DQNAgent:
    def __init__(self, action_dim):
        self.action_dim = action_dim
        self.policy_net = DQN(action_dim).to(DEVICE)
        self.target_net = DQN(action_dim).to(DEVICE)
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=LR)
        self.update_target()

    def update_target(self):
        self.target_net.load_state_dict(self.policy_net.state_dict())

    def act(self, state, epsilon):
        if random.random() < epsilon:
            return random.randrange(self.action_dim)
        state = torch.tensor(np.array(state), dtype=torch.float32, device=DEVICE).unsqueeze(0)
        with torch.no_grad():
            q = self.policy_net(state)
        return q.argmax(dim=1).item()

    def train_step(self, batch):
        states, actions, rewards, next_states, dones = batch
        states = torch.tensor(states, dtype=torch.float32, device=DEVICE)
        next_states = torch.tensor(next_states, dtype=torch.float32, device=DEVICE)
        actions = torch.tensor(actions, dtype=torch.int64, device=DEVICE)
        rewards = torch.tensor(rewards, dtype=torch.float32, device=DEVICE)
        dones = torch.tensor(dones, dtype=torch.float32, device=DEVICE)

        q_values = self.policy_net(states).gather(1, actions.unsqueeze(1)).squeeze()

        with torch.no_grad():
            next_q = self.target_net(next_states).max(1)[0]
            target = rewards + GAMMA * next_q * (1 - dones)

        loss = nn.MSELoss()(q_values, target)

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        return loss.item()
