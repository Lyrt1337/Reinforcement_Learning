import gym
from env.pacman_env import ACTIONS
import matplotlib.pyplot as plt

# save observation for debugging
def save_obs(obs, path="obs.png"):
    plt.imsave(path, obs, cmap="gray")

class PacmanRewardWrapper(gym.Wrapper):
    """
    Reward basiert auf den gefressenen Pellets,
    stabil und ohne Flackern.
    """

    def __init__(self, env):
        super().__init__(env)
        self.env = env
        self.last_score = 0
        self.last_pellets = 0
        self.action_space = env.action_space
        self.just_reset = True
        self.start_idx = ACTIONS.index(["start"])
        self.last_lives = 0

    def _get_score(self):
        ram = self.env.ram

        score = (
            int(ram[0x0070]) * 10 +
            int(ram[0x0071]) * 100 +
            int(ram[0x0072]) * 1_000 +
            int(ram[0x0073]) * 10_000 +
            int(ram[0x0074]) * 100_000 +
            int(ram[0x0075]) * 1_000_000
        )
        return score

    def reset(self, **kwargs):
        # print("reward Wrapper Environment reset")
        obs = self.env.reset(**kwargs)
        # for i in range(100):
        #     obs, _, done, _ = self.env.step(self.start_idx)
        if isinstance(obs, tuple):
            obs = obs[0]

        ram = self.env.ram

        # Score-Register zurücksetzen
        for addr in range(0x0070, 0x0076):
            ram[addr] = 0
        ram[0x0067] = 0  # lives auf 0 setzen


        # start block
        # step_count = 0
        # while self.last_lives == 0 and step_count < 100:
        #     obs, _, _, _ = self.env.step(0)  # No-Op
        #     self.last_lives = self.env.ram[0x0067]
        #     step_count += 1
            # print("Waiting for lives to be set, step:", step_count)

        
        self.last_score = self._get_score()
        self.last_pellets = int(ram[0x006A])
        self.last_lives = int(ram[0x0067])
        self.just_reset = True

        return obs

    def step(self, action):
        # start button ignored during gameplay
        if action == self.start_idx and self.last_lives > 0:
            action = 0  # No-Op, Start ignorieren
        # print("action:", action)
        ram = self.env.ram
        pellets = int(ram[0x006A])
        lives = int(ram[0x0067])

        obs, _, done, info = self.env.step(action)

        score = self._get_score()
        # print(f"step score: {score}")
        

        # print("lives:", lives)

        # reward
        if self.just_reset:
            reward = 0.0
            self.just_reset = False
        else:
            # game score
            reward = score - self.last_score
        
            # step penalty
            reward -= 0.01

            # death penalty
            if lives < self.last_lives:
                reward -= 15

        # level clear bonus
        if pellets == 0 and self.last_pellets > 0:
            reward += 200        # Level clear

        self.last_score = score
        self.last_pellets = pellets
        self.last_lives = lives

        # print(f"obs={obs} reward={reward} done={done} info={info}")
        # print(f"obs={obs}")
        # save_obs(obs, "plots/obs_frame.png")

        return obs, reward, done, info