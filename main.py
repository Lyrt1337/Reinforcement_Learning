import numpy as np
import os
import torch
import time
import matplotlib.pyplot as plt
import warnings
from config import *
from env.pacman_env import make_env, ACTIONS
from env.wrappers import PreprocessFrame, FrameStack, FrameSkip
from env.reward_wrapper import PacmanRewardWrapper
from agent.dqn_agent import DQNAgent
from agent.replay_buffer import ReplayBuffer
from utils.logger import Logger
from utils.visualizer import plot_rewards, plot_training_stats

warnings.filterwarnings("ignore", category=DeprecationWarning)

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
    start_time = time.time()

    MAX_STEPS_PER_EP = MAX_STEPS_EP  # limit steps per episode

    # rewards
    all_rewards_path = "checkpoints/all_rewards.npy"
    if os.path.exists(all_rewards_path):
        all_rewards = list(np.load(all_rewards_path))
    else:
        all_rewards = []

    # mean Q values
    all_mean_q_path = "checkpoints/all_mean_q.npy"
    if os.path.exists(all_mean_q_path):
        all_mean_q = list(np.load(all_mean_q_path))
    else:
        all_mean_q = []

    # checkpoints
    checkpoint_dir = CHECKPOINT_PATH
    os.makedirs(checkpoint_dir, exist_ok=True)

    # -----------------------------
    # 1️⃣ load checkpoint if available
    # -----------------------------
    checkpoint_files = [f for f in os.listdir(checkpoint_dir) if f.endswith(".pth")]
    if checkpoint_files:
        checkpoint_files.sort(key=lambda f: int(f.split("_ep")[-1].split(".pth")[0]))
        latest_checkpoint = checkpoint_files[-1]
        path = os.path.join(checkpoint_dir, latest_checkpoint)
        agent.policy_net.load_state_dict(torch.load(path))
        agent.policy_net.train()
        start_ep = int(latest_checkpoint.split("_ep")[-1].split(".pth")[0]) + 1
        frame_count = (start_ep - 1) * MAX_STEPS_PER_EP  # für epsilon-Decay
        print(f"✅ Loaded checkpoint: {latest_checkpoint}, resuming from episode {start_ep}")
        print("device", DEVICE)
    else:
        start_ep = 1
        frame_count = 0

    # replay buffer only load if needed, makes sense for bigger projects
    # replay buffer laden, wenn vorhanden
    # buffer_path = os.path.join(checkpoint_dir, "replay_buffer.npy")
    # if os.path.exists(buffer_path):
    #     buffer.load(buffer_path)
    #     print(f"✅ Loaded replay buffer with: {len(buffer)} transitions")
    # else:
    #     print("No replay buffer found, starting fresh.")

    # -----------------------------
    # 2️⃣ training loop
    # -----------------------------
    for ep in range(start_ep, start_ep + NUM_EPISODES):
        state = env.reset()
        done = False
        total_reward = 0
        episode_q_values = []
        step_count = 0

        while not done and step_count < MAX_STEPS_PER_EP:
            step_count += 1
            frame_count += 1

            epsilon = max(EPS_END, EPS_START - frame_count / EPS_DECAY)

            action = agent.act(state, epsilon)

            # Q-Values for logging (reward function)
            with torch.no_grad():
                state_t = torch.tensor(state, dtype=torch.float32, device=agent.device).unsqueeze(0)
                q_values = agent.policy_net(state_t)
                max_q = q_values.max(1)[0].item()
                episode_q_values.append(max_q)

            next_state, reward, done, info = env.step(action)

            buffer.push(state, action, reward, next_state, done)
            state = next_state
            total_reward += reward

            # print rewards per step for debugging
            # if reward != 0:
            #     print(f"  Reward: {reward} at step {step_count}, total: {total_reward}")

            if RENDER:
                env.render()
                time.sleep(0.01)

            if len(buffer) > BATCH_SIZE:
                batch = buffer.sample(BATCH_SIZE)
                agent.train_step(batch)

            if frame_count % TARGET_UPDATE == 0:
                agent.update_target()

        mean_q = np.mean(episode_q_values) if episode_q_values else 0
        all_mean_q.append(mean_q)
        all_rewards.append(total_reward)
        logger.log(ep, total_reward, epsilon)

        # -----------------------------
        # Checkpoint + Buffer speichern periodisch
        # -----------------------------
        if ep % CHECKPOINT_INTERVAL == 0:
            cp_path = os.path.join(checkpoint_dir, f"dqn_ep{ep}.pth")
            torch.save(agent.policy_net.state_dict(), cp_path)
            # buffer.save(buffer_path)
            print(f"💾 Saved checkpoint: {cp_path}")

    env.close()

    # -----------------------------
    # Finaler Checkpoint am Ende + Buffer save
    # -----------------------------
    final_cp_path = os.path.join(checkpoint_dir, f"dqn_ep{start_ep + NUM_EPISODES - 1}.pth")
    if os.path.exists(final_cp_path):
        pass
    else:
        torch.save(agent.policy_net.state_dict(), final_cp_path)
        print(f"💾 Saved final checkpoint: {final_cp_path}")
    # buffer.save(buffer_path)

    # -----------------------------
    # Rewards speichern & plotten
    # -----------------------------
    np.save(all_rewards_path, np.array(all_rewards))
    np.save(all_mean_q_path, np.array(all_mean_q))
    plot_rewards(all_rewards, window=20)
    plot_training_stats(all_rewards, all_mean_q, window=20)

if __name__ == "__main__":
    train()
