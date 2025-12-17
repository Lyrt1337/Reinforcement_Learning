#C:\Users\tschilvano\Documents\GitHub\Reinforcement_Learning\main.py

import numpy as np
import time
from config import *
from env.pacman_env import make_env
from env.wrappers import PreprocessFrame, FrameStack, FrameSkip
from env.reward_wrapper import PacmanRewardWrapper
from agent.dqn_agent import DQNAgent
from agent.replay_buffer import ReplayBuffer
from utils.logger import Logger
from utils.visualizer import LivePlot

def setup_env():
    env = make_env()
    env = PacmanRewardWrapper(env)
    env = FrameSkip(env, skip=FRAME_SKIP)
    env = PreprocessFrame(env, size=FRAME_SIZE)
    env = FrameStack(env, k=FRAME_STACK)
    return env

def train():
    env = setup_env()
    action_dim = env.action_space.n
    agent = DQNAgent(action_dim)
    buffer = ReplayBuffer(REPLAY_BUFFER_SIZE)
    logger = Logger()
    plotter = LivePlot()
    start_time = time.time()

    epsilon = EPS_START
    frame_count = 0
    MAX_STEPS_PER_EP = 1000

    for ep in range(NUM_EPISODES):
        state = env.reset()
        done = False
        total_reward = 0
        step_count = 0
        # print(f"🚀 Episode: {ep}")

        while not done and step_count < MAX_STEPS_PER_EP:
            step_count += 1
            frame_count += 1
            epsilon = max(EPS_END, EPS_START - frame_count / EPS_DECAY)

            action = agent.act(state, epsilon)
            next_state, reward, done, info = env.step(action)
                
            buffer.push(state, action, reward, next_state, done)
            state = next_state
            total_reward += reward
            if reward != 0:
                print(f"  Reward: {reward} at step {step_count}")

            # NES-Fenster anzeigen
            env.render()
            # kleine Pause, sonst zu schnell
            time.sleep(0.01)

            if len(buffer) > BATCH_SIZE:
                batch = buffer.sample(BATCH_SIZE)
                agent.train_step(batch)

            if frame_count % TARGET_UPDATE == 0:
                agent.update_target()

        logger.log(ep, total_reward, epsilon)
        plotter.update(total_reward)

        if ep % CHECKPOINT_INTERVAL == 0:
            torch.save(agent.policy_net.state_dict(), f"checkpoints/dqn_ep{ep}.pth")

    env.close()
    plotter.fig.savefig('checkpoints/pacman_training.png', dpi=300, bbox_inches='tight')


if __name__ == "__main__":
    train()
