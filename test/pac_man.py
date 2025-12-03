import gym
from gym.envs.registration import register
from nes_py import NESEnv
from nes_py.wrappers import JoypadSpace

# --------------------------
# NES-Environment definieren
# --------------------------

class PacManEnv(NESEnv):
    def __init__(self):
        super().__init__(r"rom\pacman_fixed.nes")  # Pfad zur ROM

# Umgebung registrieren
register(
    id="PacManNES-v0",
    entry_point=PacManEnv,
)

print("Registered envs:", [k for k in gym.envs.registry.keys() if "Pac" in k])
# --------------------------
# Umgebung testen
# --------------------------

def main():
    # Steuerung vereinfachen
    actions = [
        [],       # no button
        ["start"],        
        ["up"],
        ["down"],
        ["left"],
        ["right"]
    ]

    env = JoypadSpace(gym.make("PacManNES-v0"), actions)
    print(env.get_rom_info())

    obs = env.reset()
    done = False
    total_reward = 0

    while not done:
        action = env.action_space.sample()
        obs, reward, done, info = env.step(action)
        total_reward += reward

        env.render()

    env.close()
    print("Done. Reward:", total_reward)


if __name__ == "__main__":
    main()
