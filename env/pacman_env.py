import gym
from gym.envs.registration import register
from gym.utils import seeding
from nes_py import NESEnv
from nes_py.wrappers import JoypadSpace
import os

class PacManEnv(NESEnv):
    def __init__(self):
        super().__init__(os.path.join(os.path.dirname(__file__), "..", "rom", "pacman_fixed.nes"))

try:
    register(
        id="PacManNES-v0",
        entry_point=PacManEnv,
    )
except gym.error.Error:
    pass

ACTIONS = [
    [], 
    ["start"],
    ["up"],
    ["down"],
    ["left"],
    ["right"]
]

# def make_env():
#     return JoypadSpace(gym.make("PacManNES-v0"), ACTIONS)

def make_env():
    env = gym.make(
        "PacManNES-v0",
        # render_mode="human"   # <- wichtig
    )

    env = JoypadSpace(env, ACTIONS)

    # Gym erwartet render_modes in metadata
    if not hasattr(env, "metadata"):
        env.metadata = {}
    env.metadata["render_modes"] = ["human"]
    env.metadata["render_fps"] = 60


    return env
