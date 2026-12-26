"""Tablicowy Q-Learning."""

import json
from pathlib import Path

import numpy as np

from agents.base import Agent
from discretization import Discretizer


class QLearningAgent(Agent):
    def __init__(
        self,
        discretizer: Discretizer,
        n_actions: int = 2,
        learning_rate: float = 0.1,
        learning_rate_decay: float = 1.0,
        learning_rate_min: float = 0.01,
        discount_factor: float = 0.99,
        epsilon: float = 1.0,
        epsilon_decay: float = 0.99,
        epsilon_min: float = 0.01,
        seed: int | None = None,
    ):
        self.discretizer = discretizer
        self.n_actions = n_actions
        self.learning_rate = learning_rate
        self.learning_rate_decay = learning_rate_decay
        self.learning_rate_min = learning_rate_min
        self.discount_factor = discount_factor
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min
        self.rng = np.random.default_rng(seed)
        self.q_table = np.zeros((*discretizer.bins, n_actions))

    def select_action(self, state, greedy=False):
        if not greedy and self.rng.random() < self.epsilon:
            return int(self.rng.integers(self.n_actions))
        values = self.q_table[self.discretizer(state)]
        # Przy remisie losujemy, żeby pusta tablica nie dawała zawsze akcji 0.
        best = np.flatnonzero(values == values.max())
        return int(best[0] if len(best) == 1 else self.rng.choice(best))

    def update(self, state, action, reward, next_state, terminated):
        cell = (*self.discretizer(state), action)
        future = 0.0 if terminated else self.q_table[self.discretizer(next_state)].max()
        target = reward + self.discount_factor * future
        self.q_table[cell] += self.learning_rate * (target - self.q_table[cell])

    def end_episode(self):
        if self.learning_rate_decay < 1:
            self.learning_rate = max(
                self.learning_rate_min, self.learning_rate * self.learning_rate_decay
            )
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def config(self) -> dict:
        return {
            "bins": self.discretizer.bins,
            "limits": self.discretizer.limits,
            "dense": self.discretizer.dense,
            "learning_rate": self.learning_rate,
            "learning_rate_decay": self.learning_rate_decay,
            "learning_rate_min": self.learning_rate_min,
            "discount_factor": self.discount_factor,
            "epsilon": self.epsilon,
            "epsilon_decay": self.epsilon_decay,
            "epsilon_min": self.epsilon_min,
        }

    def save(self, path: Path) -> None:
        np.savez_compressed(path, q_table=self.q_table, config=json.dumps(self.config()))

    @classmethod
    def load(cls, path: Path) -> "QLearningAgent":
        with np.load(path) as data:
            config = json.loads(str(data["config"]))
            q_table = data["q_table"]
        discretizer = Discretizer(
            config.pop("bins"), config.pop("limits"), config.pop("dense")
        )
        agent = cls(discretizer, n_actions=q_table.shape[-1], **config)
        agent.q_table = q_table
        return agent
