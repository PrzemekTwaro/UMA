

import argparse

from agents.base import Agent
from agents.dqn import DQNAgent
from agents.q_learning import QLearningAgent
from agents.sb3_dqn import SB3DQNAgent
from discretization import Discretizer
from experiments import e2_hyperparameters as e2
from experiments import e3_dqn as e3
from experiments.common import DEMO_DIR, RESULTS_DIR
from experiments.runner import Config, plot_curves_by_steps, run_experiment
from training import History, train

# Inne niż 0-4 (E1-E3) i 5-14 (dobór lr), żeby nie oceniać konfiguracji
# na ziarnach, na których ją wybraliśmy.
SEEDS = range(15, 20)
MAX_STEPS = 200_000

# E2: alpha_decay ma ten sam wynik, ale osiąga próg 475 średnio dopiero po
# 329 tys. kroków, a gamma_0.999 po 118 tys., czyli w budżecie.
Q_PARAMS = e2.variant("q", "", discount_factor=0.999).params
# E3: hidden_256 to najlepsza konfiguracja i jedyna z progiem na 5/5 ziaren.
DQN_PARAMS = e3.variant("dqn", "", hidden=256).params


def make_configs(max_steps: int) -> list[Config]:
    return [
        Config("q_learning", "Q-Learning tablicowy", Q_PARAMS),
        Config("dqn", "własny DQN", DQN_PARAMS),
        Config("dqn_sb3", "DQN z SB3", DQN_PARAMS | {"total_steps": max_steps}),
    ]


def make_agent(params: dict, seed: int) -> Agent:
    if "total_steps" in params:  # tylko SB3 musi z góry znać długość treningu
        return SB3DQNAgent(seed=seed, **params)
    if "hidden" in params:
        return DQNAgent(seed=seed, **params)
    return QLearningAgent(Discretizer(e2.BINS, e2.LIMITS), seed=seed, **params)


def train_any(agent: Agent, episodes: int, seed: int, max_steps: int) -> History:
    if isinstance(agent, SB3DQNAgent):
        return History(*agent.learn())
    return train(agent, episodes, seed, max_steps)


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
    out_dir = (DEMO_DIR if args.quick else RESULTS_DIR) / "e4"

    # Trening kończy limit kroków, więc limit epizodów ma być tylko duży.
    results = run_experiment(
        make_configs(max_steps), make_agent, out_dir, episodes=max_steps,
        max_steps=max_steps, seeds=seeds, jobs=args.jobs, train_fn=train_any,
    )
    plot_curves_by_steps(
        list(results.values()),
        "E4: Q-Learning, własny DQN i DQN z SB3",
        out_dir / "comparison.png",
    )


if __name__ == "__main__":
    main()
