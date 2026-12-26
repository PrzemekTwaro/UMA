"""Trening i ewaluacja, takie same dla każdego agenta."""

from dataclasses import dataclass, field

import numpy as np

from agents.base import Agent
from environment import make_env

# Ewaluacja używa innych ziaren niż trening.
EVAL_SEED_OFFSET = 10_000


@dataclass
class History:
    returns: list[float] = field(default_factory=list)  # wynik każdego epizodu
    steps: list[int] = field(default_factory=list)  # suma kroków po epizodzie


def train(
    agent: Agent,
    episodes: int,
    seed: int,
    max_steps: int | None = None,
    log_every: int | None = None,
) -> History:
    """Trenuje agenta. max_steps kończy trening po epizodzie, który
    przekroczył budżet kroków (potrzebne do porównania z DQN)."""
    env = make_env()
    history = History()
    total_steps = 0

    for episode in range(1, episodes + 1):
        # Ziarno podajemy raz. Kolejne epizody losują dalej z tego samego ciągu.
        state, _ = env.reset(seed=seed if episode == 1 else None)
        episode_return = 0.0
        done = False
        while not done:
            action = agent.select_action(state)
            next_state, reward, terminated, truncated, _ = env.step(action)
            agent.update(state, action, float(reward), next_state, terminated)
            state = next_state
            episode_return += float(reward)
            total_steps += 1
            done = terminated or truncated
        agent.end_episode()
        history.returns.append(episode_return)
        history.steps.append(total_steps)

        if log_every and episode % log_every == 0:
            mean = np.mean(history.returns[-100:])
            print(f"epizod {episode:5d} | średni wynik z ostatnich 100: {mean:6.1f}")
        if max_steps is not None and total_steps >= max_steps:
            break

    env.close()
    return history


def evaluate(
    agent: Agent, seed: int, episodes: int = 100, render: bool = False
) -> list[float]:
    """Gra bez losowych ruchów i bez uczenia. Zwraca wynik każdego epizodu."""
    env = make_env("human" if render else None)
    returns = []
    for episode in range(episodes):
        state, _ = env.reset(seed=EVAL_SEED_OFFSET + seed if episode == 0 else None)
        total = 0.0
        done = False
        while not done:
            action = agent.select_action(state, greedy=True)
            state, reward, terminated, truncated, _ = env.step(action)
            total += float(reward)
            done = terminated or truncated
        returns.append(total)
    env.close()
    return returns
