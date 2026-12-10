# RL Project Proposal: Pac-Man Agent
## 🗂️ Overview

In this project, we have trained a reinforcement learning agent to play Pac-Man (NES) using the nes-py emulator framework.
 This allowed us to interact with the game through a Gym-compatible environment without creating a custom game.

 Pac-Man is one of the harder RL-Games, due to rare rewards, long episodes, POMDP-Strukturen, delayed rewards and a complex multi-agent-dynamik. The agent needs to survive, explore, manage resources and anticipate ghost-AI — this leads to a huge, error sensitive state-space.

### 🏁 Goal

Our goal was to train an agent to navigate the maze, collect pellets and fruits, and avoid ghosts using pixel observations and a limited action space. The focus lied on integrating the NES environment, applying an RL algorithm, and evaluating learning progress.

## 🤖 Approach

- We used [nes-py](https://pypi.org/project/nes-py/) to set up a Gym environment
- Preprocessed frames (resize, grayscale, framestack and frameskip)
- Tracked performance through score (from RAM), survival time, and learning curves
- Trained with a double Deep-Q-Network

Since we had to read almost everything from the games RAM, we used the following RAM map:
https://datacrystal.tcrf.net/wiki/Pac-Man_(NES%2C_Famicom_Disk_System)/RAM_map

## 🚀 How to use
In this repository, the ROM (patched) is provided. To use another ROM, it needs to be patched first, see ```test/patch_rom.py```.

Set the ```config.py``` to apply the desired parameters for training and start training with ```main.py```.
If a model-checkpoint already exists, it will be loaded automatically to continue training.


## 🎮 Results

We were able to observe clear improvements after training 2200 Episodes. Pac-Man started to follow the pellets and even collected fruits sometimes. It was evident that ghosts still posed a huge problem and Pac-Man would also be stuck in a corner for some time.

![image](plots\pac_man_Ep2200.png)

The graph **Episode Reward** shows a lot of variance when it comes to direct rewards, due to different outcomes per game. Sometimes Pac-Man would perform better or simply be lucky, other times the ghosts get him right away. In other situations observed, some pellets were collected, but then Pac-Man got stuck, this however led to him surviving for longer and not be punished by dying to ghosts.

The mean clearly shows that the score did not change that much at all.

In the lower graph "**Expected Return (Q-Values)**"" we can observe some learning progress at around Episode 100 and falls off and shows more variance, which is a typical behaviour for Atari-RL trainings and was expected. At around Episode 1500 we can see how the training is stabilyzing. The sudden drops afterwards, happen when training is restarted. In these situations the buffer is emptied, the model needs to re-evaluate and quickly recovers.

## 🔍 Conclusion
Training Pac-Man was deceptively easy. There was a good amount of difficulties we did not factor in at the start of this project. Due to the huge state-space we concluded that a lot more training would be needed for better performance.


