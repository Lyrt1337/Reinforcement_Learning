import gym

class PacmanRewardWrapper(gym.Wrapper):
    """
    Reward basiert auf den gefressenen Pellets,
    stabil und ohne Flackern.
    """
    def __init__(self, env):
        super().__init__(env)
        self.initial_pellets = None
        self.last_remaining = None

    def reset(self, **kwargs):
        obs = self.env.reset(**kwargs)
        ram = self.env.ram
        self.initial_pellets = ram[0x006A]  # Pellets total at start
        self.last_remaining = self.initial_pellets
        return obs

    def step(self, action):
        obs, _, done, info = self.env.step(action)
        ram = self.env.ram
        remaining = ram[0x006A]

        # Reward = Anzahl gefressener Pellets seit letztem Step
        reward = self.last_remaining - remaining
        self.last_remaining = remaining

        return obs, reward, done, info





# import gym

# class PacmanRewardWrapper(gym.Wrapper):
#     """ Wraps the NES Pac-Man environment to compute a reward
#     based on score differences, because nes-py does not expose
#     score for Pac-Man. """
#     def __init__(self, env):
#         super().__init__(env)
#         self.last_score = 0
    
    
#     def _get_score(self):
#         """Extract score from NES RAM."""
#         ram = self.env.ram # nes-py exposes the full 2 KB RAM array
#         # Pac-Man score digits stored in RAM:
#         # # 0x06B5 = hundred-thousands
#         # # 0x06B6 = ten-thousands
#         # # 0x06B7 = thousands
#         # # 0x06B8 = hundreds
#         # # 0x06B9 = tens
#         # # 0x06BA = ones
#         high = ram[0x0040]
#         low  = ram[0x0041]

#         # Convert BCD to decimal
#         score = (high >> 4) * 1000 \
#             + (high & 0x0F) * 100  \
#             + (low >> 4)  * 10    \
#             + (low & 0x0F)
#         return score
    

#     def reset(self, **kwargs):
#         """Reset env and reset score tracking."""
#         obs = self.env.reset(**kwargs)
#         self.last_score = self._get_score()
#         return obs
    

#     def step(self, action):
#         """Compute reward from score difference."""
#         obs, _, done, info = self.env.step(action)
#         current_score = self._get_score()
#         reward = current_score - self.last_score
#         self.last_score = current_score
#         # optional: detect life loss (not reliable on Pac-Man NES)
#         # # You could add:
#         # # if info.get("life_lost", False):
#         # # reward -= 50
#         return obs, reward, done, info