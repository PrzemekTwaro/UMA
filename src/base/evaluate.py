import gymnasium as gym
import numpy as np

def evaluate(agent, episodes: int = 100, seed: int =10000) ->dict:
    env = gym.make("CartPole-v1")
    returns = []

    for i in range(episodes):
        obs, _ = env.reset(seed=seed+ i)
        total = 0.0
        done = False

        while not done:
            action = agent.act(obs, epsilon=0.0)
            obs,reward, terminated, truncated, _ = env.step(action)
            total += float(reward)
            done = terminated or truncated

            returns.append(total)

    env.close()
    return {"mean": float(np.mean(returns)),
            "std": float(np.std(returns)),
            "returns": returns,}

