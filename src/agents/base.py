"""Wspólna abstrakcja agenta. Implementują ją Q-Learning i DQN."""

from abc import ABC, abstractmethod

import numpy as np


class Agent(ABC):
    """Agent dostaje surowy stan [x, x_dot, theta, theta_dot]."""

    @abstractmethod
    def select_action(self, state: np.ndarray, greedy: bool = False) -> int:
        """Wybiera ruch. greedy=True wyłącza losowe ruchy (ewaluacja)."""

    @abstractmethod
    def update(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        terminated: bool,
    ) -> None:
        """Uczy się z jednego kroku.

        terminated oznacza upadek. Limit 500 kroków to nie jest upadek.
        """

    def end_episode(self) -> None:
        """Wywoływane po każdym epizodzie treningu, np. żeby zmniejszyć epsilon."""
