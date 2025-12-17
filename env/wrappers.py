import cv2
import numpy as np
from collections import deque
import gym

class PreprocessFrame(gym.Wrapper):
    def __init__(self, env, size=84):
        super().__init__(env)
        self.size = size

    def reset(self, **kwargs):
        obs = self.env.reset(**kwargs)
        return self.process(obs)

    def step(self, action):
        obs, r, done, info = self.env.step(action)
        return self.process(obs), r, done, info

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
        for _ in range(self.k):
            self.frames.append(obs)
        return np.stack(self.frames, axis=0)

    def step(self, action):
        obs, r, done, info = self.env.step(action)
        self.frames.append(obs)
        return np.stack(self.frames, axis=0), r, done, info



    
    
    def render(self):
        self.env.render()
    
    
    def close(self):
        self.env.close()
        
class FrameSkip(gym.Wrapper):
    def __init__(self, env, skip=4):
        super().__init__(env)
        self.skip = skip

    def reset(self, **kwargs):
        return self.env.reset(**kwargs)

    def step(self, action):
        total_reward = 0
        done = False
        info = {}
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