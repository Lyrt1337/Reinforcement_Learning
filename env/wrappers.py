import cv2
import gym
import numpy as np
from collections import deque

class PreprocessFrame(gym.Wrapper):
    def __init__(self, env, size=84):
        super().__init__(env)
        self.size = size
        self.observation_space = gym.spaces.Box(
            low=0, high=255, shape=(size, size), dtype=np.uint8
        )

    def reset(self, **kwargs):
        obs = self.env.reset(**kwargs)
        # if isinstance(obs, tuple):
        #     obs = obs[0]
        return self.process(obs)

    def step(self, action):
        obs, reward, done, info = self.env.step(action)
        return self.process(obs), reward, done, info

    def process(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        resized = cv2.resize(gray, (self.size, self.size), interpolation=cv2.INTER_AREA)
        return resized.astype(np.uint8)
    

    def render(self):
        self.env.render()
        
    
    def close(self):
        self.env.close()
        
class FrameStack(gym.Wrapper):
    def __init__(self, env, k=4):
        super().__init__(env)
        self.k = k
        self.frames = deque(maxlen=k)

    def reset(self, **kwargs):
        obs = self.env.reset(**kwargs)
        # if isinstance(obs, tuple):
        #     obs = obs[0]

        self.frames.clear()
        for _ in range(self.k):
            self.frames.append(obs)
        return np.stack(self.frames, axis=0)

    def step(self, action):
        obs, reward, done, info = self.env.step(action)
        self.frames.append(obs)
        return np.stack(self.frames, axis=0), reward, done, info
    
    
    def render(self):
        self.env.render()
    
    
    def close(self):
        self.env.close()
        
class FrameSkip(gym.Wrapper):
    def __init__(self, env, skip=4):
        super().__init__(env)
        self.skip = skip

    def reset(self, **kwargs):
        obs = self.env.reset(**kwargs)
        # if isinstance(obs, tuple):
        #     obs = obs[0]
        return obs

    def step(self, action):
        total_reward = 0
        done = False
        for _ in range(self.skip):
            obs, reward, done, info = self.env.step(action)
            total_reward += reward
            if done:
                break
        return obs, total_reward, done, info


    def render(self):
        self.env.render()
    
    
    def close(self):
        self.env.close()