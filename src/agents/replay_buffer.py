import numpy as np


class ReplayBuffer:

    def __init__(self, capacity: int = 50_000, seed: int | None = None):
        self.capacity = capacity  # ile przejść się mieści
        self.pos = 0  # gdzie wpisać następne
        self.size = 0  # ile miejsc jest zajętych
        self.rng = np.random.default_rng(seed)

        # jeden wiersz = jedno przejście
        self.states = np.zeros((capacity, 4), dtype=np.float32)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.next_states = np.zeros((capacity, 4), dtype=np.float32)
        self.terminated = np.zeros(capacity, dtype=np.float32)

    def add(self, state, action, reward, next_state, terminated) -> None:
        i = self.pos
        self.states[i] = state
        self.actions[i] = action
        self.rewards[i] = reward
        self.next_states[i] = next_state
        self.terminated[i] = terminated

        self.pos = (i + 1) % self.capacity  # po końcu wróć na 0
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int) -> tuple[np.ndarray, ...]:
        idx = self.rng.integers(self.size, size=batch_size)
        return (
            self.states[idx],
            self.actions[idx],
            self.rewards[idx],
            self.next_states[idx],
            self.terminated[idx],
        )
