"""Demo 2: trening Q-Learningu, wykres i zapis agenta."""

import argparse

import matplotlib.pyplot as plt
import numpy as np

from agents.q_learning import QLearningAgent
from discretization import Discretizer
from experiments.common import AGENT_PATH, DEMO_DIR, moving_average
from training import evaluate, train


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=1000)
    parser.add_argument("--alpha", type=float, default=0.1, help="współczynnik uczenia")
    parser.add_argument("--gamma", type=float, default=0.99, help="waga przyszłych nagród")
    parser.add_argument("--bins", type=int, nargs=4, default=[1, 1, 6, 12],
                        help="przedziały dla: x, x_dot, theta, theta_dot")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    agent = QLearningAgent(
        Discretizer(args.bins),
        learning_rate=args.alpha,
        discount_factor=args.gamma,
        seed=args.seed,
    )
    before = evaluate(agent, args.seed)
    history = train(agent, args.episodes, args.seed, log_every=100)
    after = evaluate(agent, args.seed)
    print(f"\nwynik przed treningiem: {np.mean(before):.1f}")
    print(f"wynik po treningu:      {np.mean(after):.1f}  (maksimum to 500)")

    DEMO_DIR.mkdir(parents=True, exist_ok=True)
    agent.save(AGENT_PATH)
    plt.plot(history.returns, alpha=0.3, label="wynik epizodu")
    plt.plot(moving_average(history.returns), label="średnia z ostatnich 100")
    plt.xlabel("epizod")
    plt.ylabel("liczba kroków bez upadku")
    plt.title("Trening Q-Learningu")
    plt.legend()
    plot_path = DEMO_DIR / "trening.png"
    plt.savefig(plot_path, dpi=150)
    print(f"wykres: {plot_path}")


if __name__ == "__main__":
    main()
