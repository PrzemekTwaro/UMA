"""E2: hiperparametry tablicowego Q-Learningu."""

from agents.q_learning import QLearningAgent
from discretization import DEFAULT_LIMITS, Discretizer
from experiments.common import BEST_Q_AGENT_PATH
from experiments.runner import (
    Config,
    parse_args,
    plot_curves,
    run_experiment,
    save_best_agent,
)

EPISODES = 5000

# Dyskretyzacja z najwyższą średnią ewaluacji w E1 (theta_dot_limit_5.0).
X, X_DOT, THETA, _ = DEFAULT_LIMITS
BINS = (1, 1, 6, 12)
LIMITS = (X, X_DOT, THETA, 5.0)

# Punkt odniesienia. Każda grupa zmienia tylko jeden parametr.
BASE = Config(
    "base",
    "bazowa: α=0.1, γ=0.99, spadek ε=0.99, ε_min=0.01",
    {
        "learning_rate": 0.1,
        "discount_factor": 0.99,
        "epsilon_decay": 0.99,
        "epsilon_min": 0.01,
    },
)


def variant(name: str, label: str, **changes) -> Config:
    return Config(name, label, BASE.params | changes)


ALPHA = [
    variant("alpha_0.05", "α=0.05", learning_rate=0.05),
    variant("alpha_0.5", "α=0.5", learning_rate=0.5),
    variant(
        "alpha_decay",
        "α malejące: 0.5 → 0.01",
        learning_rate=0.5,
        learning_rate_decay=0.999,
        learning_rate_min=0.01,
    ),
]
GAMMA = [variant(f"gamma_{g}", f"γ={g}", discount_factor=g) for g in (0.9, 0.999)]
EPSILON_DECAY = [
    variant(f"eps_decay_{d}", f"spadek ε={d}", epsilon_decay=d) for d in (0.95, 0.999)
]
EPSILON_MIN = [
    variant(f"eps_min_{m}", f"ε_min={m}", epsilon_min=m) for m in (0.05, 0.1)
]


def make_agent(params: dict, seed: int) -> QLearningAgent:
    return QLearningAgent(Discretizer(BINS, LIMITS), seed=seed, **params)


def main() -> None:
    args = parse_args(__doc__, "e2", EPISODES)
    groups = [
        (ALPHA, "E2: współczynnik uczenia α", "alpha.png"),
        (GAMMA, "E2: współczynnik dyskontowania γ", "gamma.png"),
        (EPSILON_DECAY, "E2: tempo spadku ε", "epsilon_decay.png"),
        (EPSILON_MIN, "E2: minimalne ε", "epsilon_min.png"),
    ]
    configs = [BASE] + [config for group, _, _ in groups for config in group]
    results = run_experiment(
        configs, make_agent, args.out_dir, args.episodes, seeds=args.seeds, jobs=args.jobs
    )
    for group, title, filename in groups:
        plot_curves(
            [results[c.name] for c in [BASE, *group]], title, args.out_dir / filename
        )
    best_path = args.out_dir / "best_q_agent.npz" if args.quick else BEST_Q_AGENT_PATH
    save_best_agent(results, args.out_dir, best_path)


if __name__ == "__main__":
    main()
