import csv
import json

import numpy as np

from agents.q_learning import QLearningAgent
from discretization import Discretizer
from experiments.runner import (
    Config,
    Result,
    best_result,
    first_solved,
    run_experiment,
    save_best_agent,
)


def make_agent(params, seed):
    return QLearningAgent(Discretizer(), seed=seed, **params)


def test_first_solved_needs_full_window():
    assert first_solved([500] * 99) is None
    assert first_solved([500] * 100) == 100
    assert first_solved([0] * 100 + [500] * 100) == 195
    assert first_solved([400] * 300) is None


def test_best_result_breaks_ties_by_end_of_training():
    def result(name, score, last):
        return Result(Config(name, name), [{"eval_mean": score, "last_100_mean": last}], [])

    results = {
        "weak": result("weak", 400, 499),
        "unstable": result("unstable", 500, 450),
        "stable": result("stable", 500, 490),
    }
    assert best_result(results).config.name == "stable"


def test_run_experiment_saves_everything(tmp_path):
    configs = [Config("a", "a"), Config("b", "b", {"learning_rate": 0.5})]
    results = run_experiment(
        configs, make_agent, tmp_path, episodes=5, seeds=(0, 1), jobs=2
    )

    data = json.loads((tmp_path / "b.json").read_text(encoding="utf-8"))
    assert data["agent"]["learning_rate"] == 0.5
    assert data["agent"]["epsilon"] == 1.0  # wartość sprzed treningu
    assert [run["seed"] for run in data["runs"]] == [0, 1]
    assert "gymnasium" in data["versions"]

    with np.load(tmp_path / "a.npz") as curves:
        assert len(curves["returns_1"]) == 5
        assert curves["steps_1"][-1] == data_steps(tmp_path / "a.json", 1)
    with (tmp_path / "summary.csv").open(encoding="utf-8") as file:
        assert [row["config"] for row in csv.DictReader(file)] == ["a", "b"]

    save_best_agent(results, tmp_path, tmp_path / "best.npz")
    assert QLearningAgent.load(tmp_path / "best.npz").q_table.any()


def data_steps(path, seed):
    return json.loads(path.read_text(encoding="utf-8"))["runs"][seed]["total_steps"]
