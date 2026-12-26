"""E1: wpływ dyskretyzacji na tablicowy Q-Learning."""

from agents.q_learning import QLearningAgent
from discretization import DEFAULT_LIMITS, Discretizer
from experiments.runner import Config, parse_args, plot_curves, run_experiment

EPISODES = 5000
GRIDS = [(1, 1, 6, 12), (3, 3, 6, 6), (6, 6, 12, 12)]
X, _, THETA, _ = DEFAULT_LIMITS


def make_agent(params: dict, seed: int) -> QLearningAgent:
    return QLearningAgent(Discretizer(**params), seed=seed)


def grid_name(bins) -> str:
    return "x".join(map(str, bins))


# Siatki: równomierne i gęstsze w okolicy zera.
UNIFORM = [Config(f"grid_{grid_name(b)}", grid_name(b), {"bins": b}) for b in GRIDS]
DENSE = [
    Config(
        f"grid_{grid_name(b)}_dense",
        f"{grid_name(b)}, gęstszy przy zerze",
        {"bins": b, "dense": True},
    )
    for b in GRIDS
]

# Zakresy prędkości. Zmieniamy po jednym; punkt odniesienia to zakresy domyślne.
# Zakres x_dot badamy na siatce 3x3x6x6, bo siatka 1x1x6x12 pomija tę zmienną.
THETA_DOT_LIMITS = [
    Config(
        f"theta_dot_limit_{limit}",
        rf"$\dot\theta$ w zakresie ±{limit}",
        {"bins": GRIDS[0], "limits": (X, 3.0, THETA, limit)},
    )
    for limit in (2.0, 5.0)
]
X_DOT_LIMITS = [
    Config(
        f"x_dot_limit_{limit}",
        rf"$\dot x$ w zakresie ±{limit}",
        {"bins": GRIDS[1], "limits": (X, limit, THETA, 3.5)},
    )
    for limit in (1.5, 5.0)
]


def main() -> None:
    args = parse_args(__doc__, "e1", EPISODES)
    configs = UNIFORM + DENSE + THETA_DOT_LIMITS + X_DOT_LIMITS
    results = run_experiment(
        configs, make_agent, args.out_dir, args.episodes, seeds=args.seeds, jobs=args.jobs
    )

    def plot(group, title, filename):
        plot_curves([results[c.name] for c in group], title, args.out_dir / filename)

    plot(UNIFORM, "E1: rozmiar siatki", "grids.png")
    for uniform, dense in zip(UNIFORM, DENSE):
        title = f"E1: podział równomierny i gęstszy przy zerze ({uniform.label})"
        plot([uniform, dense], title, f"dense_{uniform.label}.png")
    plot(
        [UNIFORM[0], *THETA_DOT_LIMITS],
        "E1: zakres prędkości kątowej (1x1x6x12 domyślnie ±3.5)",
        "theta_dot_limits.png",
    )
    plot(
        [UNIFORM[1], *X_DOT_LIMITS],
        "E1: zakres prędkości wózka (3x3x6x6 domyślnie ±3.0)",
        "x_dot_limits.png",
    )


if __name__ == "__main__":
    main()
