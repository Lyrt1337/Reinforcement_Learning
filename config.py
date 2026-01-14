import torch

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Training config
NUM_EPISODES = 300              # how many episodes to train
MAX_STEPS_EP = 1000             # max steps per episode

EPS_START = 1.0
EPS_END = 0.05
EPS_DECAY = 100_000             # in how many steps to decay epsilon (from start to end)

GAMMA = 0.99
LR = 1e-5
BATCH_SIZE = 32
TARGET_UPDATE = 5000            # how often target network will be updated (might set to 10'000 for longer training)
REPLAY_BUFFER_SIZE = 20_000


# Env config
FRAME_STACK = 4
FRAME_SIZE = 84
FRAME_SKIP = 4
ROM_PATH = r"rom/pacman_fixed.nes"
LOG_INTERVAL = 5                # log after n episodes

RENDER = True
CHECKPOINT_INTERVAL = 50        # save checkpoint every n episodes
CHECKPOINT_PATH = "checkpoints/"

