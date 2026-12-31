
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import DQN
from stable_baselines3.common.monitor import Monitor

from agents.base import Agent
from environment import make_env


class SB3DQNAgent(Agent):
    """Uczy się przez learn(), bo SB3 ma własną pętlę treningu."""

    def __init__(
        self,
        total_steps: int,
        hidden: int = 128,
        learning_rate: float = 1e-3,
        discount_factor: float = 0.99,
        buffer_size: int = 50_000,
        batch_size: int = 64,
        learning_starts: int = 1_000,
        target_every: int = 500,
        loss: str = "huber",
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.05,
        epsilon_decay_steps: int = 20_000,
        seed: int | None = None,
    ):
        if loss != "huber":
            raise ValueError("DQN z SB3 ma na stałe stratę Hubera")
        self.params = {
            "total_steps": total_steps,
            "hidden": hidden,
            "learning_rate": learning_rate,
            "discount_factor": discount_factor,
            "buffer_size": buffer_size,
            "batch_size": batch_size,
            "learning_starts": learning_starts,
            "target_every": target_every,
            "loss": loss,
            "epsilon_start": epsilon_start,
            "epsilon_end": epsilon_end,
            "epsilon_decay_steps": epsilon_decay_steps,
        }
        torch.set_num_threads(1)  # jak w DQNAgent
        self.env = Monitor(make_env())  # zapisuje wynik i długość epizodów
        self.model = DQN(
            "MlpPolicy",
            self.env,
            learning_rate=learning_rate,
            buffer_size=buffer_size,
            # SB3 zaczyna po przekroczeniu progu, a DQNAgent po jego osiągnięciu.
            learning_starts=learning_starts - 1,
            batch_size=batch_size,
            gamma=discount_factor,
            # Uczenie po każdym kroku; domyślnie SB3 uczy się co 4 kroki.
            train_freq=1,
            gradient_steps=1,
            target_update_interval=target_every,
            # SB3 podaje spadek epsilon jako część całego treningu.
            exploration_fraction=epsilon_decay_steps / total_steps,
            exploration_initial_eps=epsilon_start,
            exploration_final_eps=epsilon_end,
            max_grad_norm=10.0,
            policy_kwargs={"net_arch": [hidden, hidden]},
            seed=seed,
            device="cpu",
        )

    def learn(self) -> tuple[list[float], list[int]]:
        """Cały trening. Zwraca wyniki epizodów i sumę kroków po każdym z nich.

        SB3 kończy dokładnie po total_steps, więc ostatni, przerwany epizod
        nie trafia do wyników.
        """
        self.model.learn(self.params["total_steps"])
        steps = np.cumsum(self.env.get_episode_lengths()).tolist()
        return self.env.get_episode_rewards(), steps

    def select_action(self, state, greedy=False):
        action, _ = self.model.predict(state, deterministic=greedy)
        return int(action)

    def update(self, state, action, reward, next_state, terminated):
        raise NotImplementedError("Agent z SB3 uczy się przez learn()")

    def config(self) -> dict:
        return dict(self.params)

    def save(self, path: Path) -> None:
        self.model.save(path)
