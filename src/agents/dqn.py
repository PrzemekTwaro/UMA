"""DQN: funkcję wartości akcji Q(s, a) przybliża sieć neuronowa."""

from pathlib import Path

import numpy as np
import torch
from torch import nn

from agents.base import Agent
from agents.dqn_network import DQN_Network
from agents.replay_buffer import ReplayBuffer

LOSSES = {"huber": nn.SmoothL1Loss, "mse": nn.MSELoss}


class DQNAgent(Agent):
    def __init__(
        self,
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
        self.hidden = hidden
        self.learning_rate = learning_rate
        self.discount_factor = discount_factor
        self.buffer_size = buffer_size
        self.batch_size = batch_size
        self.learning_starts = learning_starts
        self.target_every = target_every
        self.loss = loss
        self.epsilon_start = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay_steps = epsilon_decay_steps

        # Runner liczy wiele treningów naraz, więc każdy używa jednego wątku.
        torch.set_num_threads(1)
        if seed is not None:
            torch.manual_seed(seed)  # początkowe wagi sieci
        self.rng = np.random.default_rng(seed)
        self.steps = 0  # ile kroków treningu za nami

        self.net = DQN_Network(hidden)  # uczy się i wybiera ruchy
        self.target_net = DQN_Network(hidden)  # zamrożona kopia do liczenia celu
        self.sync_target()
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=learning_rate)
        self.loss_fn = LOSSES[loss]()
        self.buffer = ReplayBuffer(buffer_size, seed)

    @property
    def epsilon(self) -> float:
        """Spada liniowo od epsilon_start do epsilon_end, potem jest stały."""
        progress = min(self.steps / self.epsilon_decay_steps, 1.0)
        return self.epsilon_start + progress * (self.epsilon_end - self.epsilon_start)

    def select_action(self, state, greedy=False):
        if not greedy and self.rng.random() < self.epsilon:
            return int(self.rng.integers(2))
        with torch.no_grad():
            values = self.net(torch.as_tensor(state, dtype=torch.float32))
        return int(values.argmax())

    def update(self, state, action, reward, next_state, terminated):
        self.buffer.add(state, action, reward, next_state, terminated)
        self.steps += 1
        if self.steps >= self.learning_starts:
            self.learn(self.buffer.sample(self.batch_size))
        if self.steps % self.target_every == 0:
            self.sync_target()

    def compute_target(self, rewards, next_states, terminated) -> torch.Tensor:
        """y = r + γ · (1 - terminated) · max Q(s', a'; w⁻)"""
        with torch.no_grad():
            best_next = self.target_net(next_states).max(dim=1).values
        return rewards + self.discount_factor * (1 - terminated) * best_next

    def learn(self, batch) -> float:
        """Jeden krok optymalizatora na paczce przejść. Zwraca stratę."""
        states, actions, rewards, next_states, terminated = map(torch.as_tensor, batch)

        # Sieć ocenia obie akcje, gather wybiera tę wykonaną.
        values = self.net(states).gather(1, actions.unsqueeze(1)).squeeze(1)
        targets = self.compute_target(rewards, next_states, terminated)
        loss = self.loss_fn(values, targets)

        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.net.parameters(), 10.0)
        self.optimizer.step()
        return loss.item()

    def sync_target(self) -> None:
        self.target_net.load_state_dict(self.net.state_dict())

    def config(self) -> dict:
        return {
            "hidden": self.hidden,
            "learning_rate": self.learning_rate,
            "discount_factor": self.discount_factor,
            "buffer_size": self.buffer_size,
            "batch_size": self.batch_size,
            "learning_starts": self.learning_starts,
            "target_every": self.target_every,
            "loss": self.loss,
            "epsilon_start": self.epsilon_start,
            "epsilon_end": self.epsilon_end,
            "epsilon_decay_steps": self.epsilon_decay_steps,
        }

    def save(self, path: Path) -> None:
        """Zapisuje parametry i wagi. Bufor nie jest potrzebny do gry."""
        torch.save({"config": self.config(), "weights": self.net.state_dict()}, path)

    @classmethod
    def load(cls, path: Path) -> "DQNAgent":
        data = torch.load(path, weights_only=True)
        agent = cls(**data["config"])
        agent.net.load_state_dict(data["weights"])
        agent.sync_target()
        return agent
