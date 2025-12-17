#C:\Users\tschilvano\Documents\GitHub\Reinforcement_Learning\\config.py

import torch

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Training config
NUM_EPISODES = 10          # reduzierter Scope für Präsentation
EPS_START = 1.0
EPS_END = 0.05
EPS_DECAY = 40000
GAMMA = 0.99
LR = 1e-4
BATCH_SIZE = 32
TARGET_UPDATE = 500
REPLAY_BUFFER_SIZE = 50000

# Env config
FRAME_STACK = 4
FRAME_SIZE = 84
FRAME_SKIP = 4
ROM_PATH = r"rom/pacman_fixed.nes"
LOG_INTERVAL = 5            # nach wie vielen Episoden ausgeben
# CHECKPOINT_INTERVAL = 50    # wie oft speichern
CHECKPOINT_INTERVAL = 1      # reduzierter Scope für Präsentation
CHECKPOINT_PATH = "checkpoints/"
