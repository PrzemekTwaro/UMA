import gymnasium as gym

def main() -> None:
    env = gym.make("CartPole-v1", render_mode="human")
    env.reset(seed=48)


    try:
        while True:
            _,_, terminated,truncated, _ = env.step(env.action_space.sample())
            if terminated or truncated:
                env.reset()
    except KeyboardInterrupt:
        pass
    finally:
        env.close()


if __name__=="__main__":
    main()