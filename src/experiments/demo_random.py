"""Demo 1: okno z wahadłem i losowymi ruchami. Pokazuje punkt startowy."""

from environment import make_env


def main() -> None:
    env = make_env(render=True)
    for episode in range(1, 6):
        env.reset(seed=episode)
        env.action_space.seed(episode)
        steps = 0
        done = False
        while not done:
            _, _, terminated, truncated, _ = env.step(env.action_space.sample())
            steps += 1
            done = terminated or truncated
        print(f"epizod {episode}: {steps} kroków")
    env.close()


if __name__ == "__main__":
    main()
