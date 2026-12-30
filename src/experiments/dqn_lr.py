
import argparse

from agents.dqn import DQNAgent
from experiments.common import DEMO_DIR, RESULTS_DIR
from experiments.runner import Config, plot_curves_by_steps, run_experiment

LEARNING_RATES = (0.001, 0.0005, 0.0003, 0.0001)
SEEDS = range(5, 15)  # inne niż 0-4, które zostają na wyniki do raportu
MAX_STEPS = 100_000


def make_agent(params: dict, seed: int) -> DQNAgent:
    return DQNAgent(seed=seed, **params)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=8, help="ile treningów naraz")
    parser.add_argument("--lr", type=float, nargs="+", default=LEARNING_RATES)
    parser.add_argument("--steps", type=int, default=MAX_STEPS, help="kroki treningu")
    parser.add_argument("--quick", action="store_true", help="krótka próba")
    args = parser.parse_args()

    max_steps = 5_000 if args.quick else args.steps
    seeds = SEEDS[:2] if args.quick else SEEDS
    
    name = "dqn_lr" if args.steps == MAX_STEPS else f"dqn_lr_{args.steps}"
    out_dir = (DEMO_DIR if args.quick else RESULTS_DIR) / name
    configs = [Config(f"lr_{lr}", f"lr={lr}", {"learning_rate": lr}) for lr in args.lr]

    # Trening kończy limit kroków, więc limit epizodów ma być tylko duży.
    results = run_experiment(
        configs, make_agent, out_dir, episodes=max_steps,
        max_steps=max_steps, seeds=seeds, jobs=args.jobs,
    )
    plot_curves_by_steps(
        list(results.values()), "DQN: współczynnik uczenia", out_dir / "learning_rate.png"
    )


if __name__ == "__main__":
    main()
