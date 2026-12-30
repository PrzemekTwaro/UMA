
import argparse

from agents.dqn import DQNAgent
from experiments.common import BEST_DQN_AGENT_PATH, DEMO_DIR, RESULTS_DIR
from experiments.runner import (
    SEEDS,
    Config,
    plot_curves_by_steps,
    run_experiment,
    save_best_agent,
)

MAX_STEPS = 200_000

BASE = Config(
    "base",
    "bazowa: 2×128, lr=0.0001, bufor 50 000, paczka 64, kopia co 500, Huber",
    {
        "hidden": 128,
        "learning_rate": 0.0001,
        "discount_factor": 0.99,
        "buffer_size": 50_000,
        "batch_size": 64,
        "target_every": 500,
        "loss": "huber",
    },
)


def variant(name: str, label: str, **changes) -> Config:
    return Config(name, label, BASE.params | changes)



NO_BUFFER = {"buffer_size": 1, "batch_size": 1}
NO_TARGET = {"target_every": 1}

ABLATIONS = [
    variant("no_buffer", "bez bufora", **NO_BUFFER),
    variant("no_target", "bez sieci docelowej", **NO_TARGET),
    variant("no_buffer_no_target", "bez obu", **NO_BUFFER, **NO_TARGET),
]
TARGET_EVERY = [
    variant(f"target_every_{n}", f"kopia co {n}", target_every=n) for n in (100, 1000)
]
HIDDEN = [variant(f"hidden_{n}", f"sieć 2×{n}", hidden=n) for n in (64, 256)]
LOSS = [variant("loss_mse", "MSE", loss="mse")]
BUFFER_SIZE = [
    variant(f"buffer_{n}", f"bufor {n}", buffer_size=n) for n in (10_000, 100_000)
]
BATCH_SIZE = [variant(f"batch_{n}", f"paczka {n}", batch_size=n) for n in (32, 128)]


def make_agent(params: dict, seed: int) -> DQNAgent:
    return DQNAgent(seed=seed, **params)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=8, help="ile treningów naraz")
    parser.add_argument(
        "--quick",
        action="store_true",
        help="szybka próba: 5000 kroków, 2 ziarna, wyniki w results/demo",
    )
    args = parser.parse_args()

    max_steps = 5_000 if args.quick else MAX_STEPS
    seeds = SEEDS[:2] if args.quick else SEEDS
    out_dir = (DEMO_DIR if args.quick else RESULTS_DIR) / "e3"

    groups = [
        (ABLATIONS, "E3: ablacje", "ablations.png"),
        (TARGET_EVERY, "E3: częstość kopiowania sieci docelowej", "target_every.png"),
        (HIDDEN, "E3: rozmiar sieci", "hidden.png"),
        (LOSS, "E3: funkcja straty", "loss.png"),
        (BUFFER_SIZE, "E3: rozmiar bufora", "buffer_size.png"),
        (BATCH_SIZE, "E3: rozmiar paczki", "batch_size.png"),
    ]
    configs = [BASE] + [config for group, _, _ in groups for config in group]
    # Trening kończy limit kroków, więc limit epizodów ma być tylko duży.
    results = run_experiment(
        configs, make_agent, out_dir, episodes=max_steps,
        max_steps=max_steps, seeds=seeds, jobs=args.jobs,
    )
    for group, title, filename in groups:
        plot_curves_by_steps(
            [results[c.name] for c in [BASE, *group]], title, out_dir / filename
        )
    best_path = out_dir / "best_dqn_agent.npz" if args.quick else BEST_DQN_AGENT_PATH
    save_best_agent(results, out_dir, best_path)


if __name__ == "__main__":
    main()
