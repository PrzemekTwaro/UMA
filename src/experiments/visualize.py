"""Mapa polityki agenta tablicowego z E2 i nagrania GIF (także DQN z E3)."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from PIL import Image

from agents.base import Agent
from agents.dqn import DQNAgent
from agents.q_learning import QLearningAgent
from environment import make_env
from experiments.common import BEST_DQN_AGENT_PATH, BEST_Q_AGENT_PATH, RESULTS_DIR
from training import EVAL_SEED_OFFSET

OUT_DIR = RESULTS_DIR / "visuals"
FRAME_STEP = 2  # co druga klatka; symulacja ma 50 klatek na sekundę
FRAME_MS = 20 * FRAME_STEP
COLORS = ["#4C78A8", "#F58518", "#DDDDDD"]
LABELS = ["w lewo (0)", "w prawo (1)", "remis lub brak danych"]


def policy_grid(agent: QLearningAgent, thetas, theta_dots) -> np.ndarray:
    """0: w lewo, 1: w prawo, 2: obie akcje mają tę samą wartość.

    Przekrój dla wózka stojącego na środku toru (x = 0, x_dot = 0).
    """
    grid = np.zeros((len(theta_dots), len(thetas)), dtype=int)
    for i, theta_dot in enumerate(theta_dots):
        for j, theta in enumerate(thetas):
            left, right = agent.q_table[agent.discretizer([0, 0, theta, theta_dot])]
            grid[i, j] = 2 if left == right else int(right > left)
    return grid


def plot_policy(agent: QLearningAgent, path) -> None:
    _, _, theta_limit, theta_dot_limit = agent.discretizer.limits
    thetas = np.linspace(-theta_limit, theta_limit, 300)
    theta_dots = np.linspace(-theta_dot_limit, theta_dot_limit, 300)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.pcolormesh(
        np.degrees(thetas),
        theta_dots,
        policy_grid(agent, thetas, theta_dots),
        cmap=ListedColormap(COLORS),
        vmin=-0.5,
        vmax=2.5,
        shading="nearest",
    )
    ax.set(
        title=r"Polityka agenta tablicowego ($x = 0$, $\dot x = 0$)",
        xlabel="kąt θ [stopnie]",
        ylabel=r"prędkość kątowa $\dot\theta$ [rad/s]",
    )
    ax.legend(
        handles=[Patch(color=c, label=label) for c, label in zip(COLORS, LABELS)],
        loc="upper center",
        bbox_to_anchor=(0.5, -0.13),
        ncols=3,
        frameon=False,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"mapa polityki: {path}")


def record_gif(agent: Agent, path, greedy: bool, seed: int = EVAL_SEED_OFFSET) -> int:
    """Nagrywa jeden epizod i zwraca liczbę kroków."""
    env = make_env("rgb_array")
    state, _ = env.reset(seed=seed)
    frames = [env.render()]
    steps = 0
    done = False
    while not done:
        action = agent.select_action(state, greedy=greedy)
        state, _, terminated, truncated, _ = env.step(action)
        steps += 1
        done = terminated or truncated
        if steps % FRAME_STEP == 0 or done:
            frames.append(env.render())
    env.close()
    images = [
        Image.fromarray(f).resize((300, 200)).quantize(colors=32) for f in frames
    ]
    images[0].save(
        path, save_all=True, append_images=images[1:], duration=FRAME_MS, loop=0
    )
    print(f"nagranie ({steps} kroków): {path}")
    return steps


def main() -> None:
    if not BEST_Q_AGENT_PATH.exists():
        raise SystemExit("Najpierw uruchom E2: python -m experiments.e2_hyperparameters")
    agent = QLearningAgent.load(BEST_Q_AGENT_PATH)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    plot_policy(agent, OUT_DIR / "policy_map.png")

    untrained = QLearningAgent(agent.discretizer, epsilon=1.0, seed=0)
    record_gif(untrained, OUT_DIR / "untrained.gif", greedy=False)
    record_gif(agent, OUT_DIR / "trained.gif", greedy=True)

    if BEST_DQN_AGENT_PATH.exists():
        dqn = DQNAgent.load(BEST_DQN_AGENT_PATH)
        record_gif(dqn, OUT_DIR / "trained_dqn.gif", greedy=True)
    else:
        print("Brak agenta DQN, pomijam nagranie. Najpierw uruchom: make e3")


if __name__ == "__main__":
    main()
