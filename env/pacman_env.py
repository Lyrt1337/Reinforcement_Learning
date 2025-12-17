#C:\Users\tschilvano\Documents\GitHub\Reinforcement_Learning\env\pacman_env.py
import gym
from gym.envs.registration import register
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

def make_env():
    return JoypadSpace(gym.make("PacManNES-v0"), ACTIONS)
