# RL Project Proposal: Pac-Man Agent
## 🗂️ Overview

We plan to build a reinforcement learning agent that learns to play Pac-Man (NES) using the nes-py emulator framework. This allows us to interact with the game through a Gym-compatible environment without creating a custom game.

## 🏁 Goal

Train an agent to navigate the maze, collect pellets, and avoid ghosts using pixel observations and a limited action space. The focus is on integrating the NES environment, applying an RL algorithm, and evaluating learning progress.

## 🤖 Approach

- Load Pac-Man via [nes-py](https://pypi.org/project/nes-py/) and set up a Gym environment
- Preprocess frames (resize, grayscale, stack)
- Track performance through score, survival time, and learning curves

## 🎮 Expected Outcome

A working agent that can play Pac-Man at a basic to moderate skill level, plus insights into how algorithm choice, preprocessing, and reward design affect performance.