"""Demo 3: okno z agentem zapisanym przez demo_train."""

from agents.q_learning import QLearningAgent
from experiments.common import AGENT_PATH
from training import evaluate


def main() -> None:
    if not AGENT_PATH.exists():
        raise SystemExit("Najpierw uruchom: make train")
    agent = QLearningAgent.load(AGENT_PATH)
    for episode, steps in enumerate(evaluate(agent, seed=0, episodes=3, render=True), 1):
        print(f"epizod {episode}: {steps:.0f} kroków")


if __name__ == "__main__":
    main()
