"""Rzeczy wspólne dla skryptów z eksperymentami."""

from pathlib import Path

import numpy as np

RESULTS_DIR = Path(__file__).resolve().parents[2] / "results"
DEMO_DIR = RESULTS_DIR / "demo"
AGENT_PATH = DEMO_DIR / "agent.npz"
BEST_Q_AGENT_PATH = RESULTS_DIR / "best_q_agent.npz"
BEST_DQN_AGENT_PATH = RESULTS_DIR / "best_dqn_agent.npz"


def moving_average(values, window: int = 100) -> np.ndarray:
    """Średnia z ostatnich `window` wartości (na początku z tylu, ile jest)."""
    sums = np.cumsum(np.insert(np.asarray(values, dtype=float), 0, 0.0))
    ends = np.arange(1, len(values) + 1)
    starts = np.maximum(0, ends - window)
    return (sums[ends] - sums[starts]) / (ends - starts)
