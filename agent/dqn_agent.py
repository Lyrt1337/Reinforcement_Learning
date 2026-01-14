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
        self.device = DEVICE
        self.action_dim = action_dim
        self.policy_net = DQN(action_dim).to(DEVICE)
        self.target_net = DQN(action_dim).to(DEVICE)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=LR)
        self.loss_fn = nn.SmoothL1Loss()
        self.update_target()

    def update_target(self):
        self.target_net.load_state_dict(self.policy_net.state_dict())

    def act(self, state, epsilon):
        if random.random() < epsilon:
            return random.randrange(self.action_dim)
        state = torch.from_numpy(state).float().to(DEVICE).unsqueeze(0)
        with torch.no_grad():
            q = self.policy_net(state)
        return q.argmax(dim=1).item()

    def train_step(self, batch):
        states, actions, rewards, next_states, dones = batch

        states = torch.tensor(states, dtype=torch.float32, device=DEVICE) / 255.0
        next_states = torch.tensor(next_states, dtype=torch.float32, device=DEVICE) / 255.0
        actions = torch.tensor(actions, dtype=torch.int64, device=DEVICE)
        rewards = torch.tensor(rewards, dtype=torch.float32, device=DEVICE)
        dones = torch.tensor(dones, dtype=torch.float32, device=DEVICE)

        q_values = self.policy_net(states).gather(1, actions.unsqueeze(1)).squeeze()

        # Double DQN target-calculation
        with torch.no_grad():
            next_actions = self.policy_net(next_states).argmax(1)
            next_q = self.target_net(next_states).gather(
                1, next_actions.unsqueeze(1)
            ).squeeze(1)

            target = rewards + GAMMA * next_q * (1 - dones)

        loss = self.loss_fn(q_values, target)

        self.optimizer.zero_grad()
        loss.backward()

        # 🔒 gradient clipping
        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), 10.0)
        self.optimizer.step()

        return loss.item()
