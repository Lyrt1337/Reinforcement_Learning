#C:\Users\tschilvano\Documents\GitHub\Reinforcement_Learning\env\reward_wrapper.py
import gym

def read_score(ram):
    digits = [
        ram[0x0075],
        ram[0x0074],
        ram[0x0073],
        ram[0x0072],
        ram[0x0071],
        ram[0x0070],
    ]
    score = 0
    for d in digits:
        score = score * 10 + int(d)
    return score


class PacmanRewardWrapper(gym.Wrapper):
    def __init__(self, env):
        super().__init__(env)
        self.last_score = 0
        self.last_pellets = 0

    def reset(self, **kwargs):
        obs = self.env.reset(**kwargs)
        ram = self.env.unwrapped.ram  # IMPORTANT
        self.last_score = read_score(ram)
        self.last_pellets = ram[0x006A]
        return obs

    def step(self, action):
        obs, _, done, info = self.env.step(action)
        ram = self.env.unwrapped.ram  # IMPORTANT

        # ---- base reward (true game reward) ----
        score = read_score(ram)
        reward = score - self.last_score
        self.last_score = score

        # ---- shaping starts here ----

        # Pellet / power pellet info
        pellets = ram[0x006A]
        #pellet_delta = self.last_pellets - pellets
        self.last_pellets = pellets

        # 👻 Ghost eaten (large score jump)
        if reward >= 200:
            reward += 50

        # 🍒 Fruit eaten (fruit timer active + score jump)
        fruit_timer = ram[0x00D7]
        if fruit_timer > 0 and reward >= 100:
            reward += 20

        # Optional: death penalty
        if done:
            reward -= 50

        # normalize (VERY important)
        reward /= 10.0

        return obs, reward, done, info
