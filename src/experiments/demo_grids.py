"""Demo 4: mała wersja E1. Porównuje trzy siatki dyskretyzacji."""

import matplotlib.pyplot as plt
import numpy as np

from agents.q_learning import QLearningAgent
from discretization import Discretizer
from experiments.common import DEMO_DIR, moving_average
from training import evaluate, train

GRIDS = [(1, 1, 6, 12), (3, 3, 6, 6), (6, 6, 12, 12)]
SEEDS = [0, 1]
EPISODES = 1000


def main() -> None:
    for bins in GRIDS:
        name = "x".join(map(str, bins))
        curves, scores = [], []
        for seed in SEEDS:
            agent = QLearningAgent(Discretizer(bins), seed=seed)
            curves.append(moving_average(train(agent, EPISODES, seed).returns))
            scores.append(np.mean(evaluate(agent, seed)))
        per_seed = ", ".join(f"{s:.1f}" for s in scores)
        print(f"siatka {name:10s} | wynik po treningu dla każdego ziarna: {per_seed}")
        plt.plot(np.mean(curves, axis=0), label=name)

    plt.xlabel("epizod")
    plt.ylabel("średni wynik z ostatnich 100 epizodów")
    plt.title(f"Wpływ siatki (średnia z {len(SEEDS)} ziaren)")
    plt.legend()
    DEMO_DIR.mkdir(parents=True, exist_ok=True)
    plot_path = DEMO_DIR / "siatki.png"
    plt.savefig(plot_path, dpi=150)
    print(f"wykres: {plot_path}")


if __name__ == "__main__":
    main()
