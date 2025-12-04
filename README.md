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



Pac-Man zählt zu den härteren RL-Games, weil es spärliche Rewards, lange Episoden, POMDP-Strukturen, stark verzögerte Rewards und eine komplexe Multi-Agent-Dynamik besitzt. Der Agent muss gleichzeitig überleben, erkunden, Ressourcen managen und Ghost-AI antizipieren — was zu einem riesigen State-Space mit empfindlicher Fehlerwirkung führt.


Ziel:
1. funktionierendes Environment
2. Agent, der sichtbar besser ist als Zufall
3. Auswertung, warum es schwer ist
4. Demo-Video / Live Demo

Wir haben versucht, Pac-Man ueber nes-py mit einem Deep-Q-Network zu trainieren. Der Agent zeigt eine deutliche Verbesserung gegenueber Zufall, lernt ueberleben und Pellets sammeln, aber hat Schwierigkeiten mit spaeten Rewards und der Ghost-AI. Daraus kann man gut erklaeren, warum Pac-Man fuer Reinforcement Learning anspruchsvoll ist.

RAM Adresses
https://datacrystal.tcrf.net/wiki/Pac-Man_(NES%2C_Famicom_Disk_System)/RAM_map