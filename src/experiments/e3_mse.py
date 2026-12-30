"""E3, uzupełnienie: ablacje DQN ze stratą MSE zamiast Hubera.

Z Huberem częste kopiowanie sieci docelowej kończy się rozbieganiem wartości Q.
Tu sprawdzamy, czy z MSE jest tak samo. Punkt odniesienia to loss_mse z E3.
"""

import argparse
import json

import numpy as np

from experiments.common import DEMO_DIR, RESULTS_DIR
from experiments.e3_dqn import MAX_STEPS, NO_BUFFER, NO_TARGET, make_agent, variant
from experiments.runner import (
    SEEDS,
    Config,
    Result,
    plot_curves_by_steps,
    run_experiment,
)

CONFIGS = [
    variant("mse_target_every_100", "MSE, kopia co 100", loss="mse", target_every=100),
    variant("mse_no_target", "MSE, bez sieci docelowej", loss="mse", **NO_TARGET),
    variant("mse_no_buffer", "MSE, bez bufora", loss="mse", **NO_BUFFER),
    variant(
        "mse_no_buffer_no_target", "MSE, bez obu", loss="mse", **NO_BUFFER, **NO_TARGET
    ),
]


def load_result(directory, name: str, label: str) -> Result:
    """Wczytuje zapisaną konfigurację, żeby nie trenować jej drugi raz."""
    data = json.loads((directory / f"{name}.json").read_text(encoding="utf-8"))
    seeds = [run["seed"] for run in data["runs"]]
    with np.load(directory / f"{name}.npz") as arrays:
        curves = [arrays[f"returns_{seed}"] for seed in seeds]
        steps = [arrays[f"steps_{seed}"] for seed in seeds]
    return Result(Config(name, label, data["agent"]), data["runs"], curves, steps)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=6, help="ile treningów naraz")
    parser.add_argument(
        "--quick",
        action="store_true",
        help="szybka próba: 5000 kroków, 2 ziarna, wyniki w results/demo",
    )
    args = parser.parse_args()

    max_steps = 5_000 if args.quick else MAX_STEPS
    seeds = SEEDS[:2] if args.quick else SEEDS
    root = DEMO_DIR if args.quick else RESULTS_DIR
    # Przed treningiem, żeby brak wyników E3 wyszedł od razu.
    baseline = load_result(root / "e3", "loss_mse", "MSE, kopia co 500")

    results = run_experiment(
        CONFIGS, make_agent, root / "e3_mse", episodes=max_steps,
        max_steps=max_steps, seeds=seeds, jobs=args.jobs,
    )
    plot_curves_by_steps(
        [baseline, *results.values()],
        "E3: ablacje ze stratą MSE",
        root / "e3_mse" / "ablations_mse.png",
    )


if __name__ == "__main__":
    main()
