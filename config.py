import torch

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Training config
NUM_EPISODES = 5          # reduzierter Scope für Präsentation
MAX_STEPS_EP = 1000    # maximales Schritte pro Episode
EPS_START = 1.0
EPS_END = 0.05
EPS_DECAY = 40000           # in wie vielen Frames von START zu END (setze evtl. auf 200'000 für längeres Training)
GAMMA = 0.99
LR = 1e-5
BATCH_SIZE = 32
TARGET_UPDATE = 500        # wie oft Target-Netzwerk updaten (setze evtl. auf 10'000 für längeres Training)
REPLAY_BUFFER_SIZE = 50000
RENDER = True

# Env config
FRAME_STACK = 4
FRAME_SIZE = 84
FRAME_SKIP = 4
ROM_PATH = r"rom/pacman_fixed.nes"
LOG_INTERVAL = 5            # nach wie vielen Episoden ausgeben
# CHECKPOINT_INTERVAL = 50    # wie oft speichern
CHECKPOINT_INTERVAL = 2      # wie oft ein checkpoint gespeichert wird, reduzierter Scope für Präsentation
CHECKPOINT_PATH = "checkpoints/"

