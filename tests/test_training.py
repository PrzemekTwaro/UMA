import numpy as np

from agents.q_learning import QLearningAgent
from discretization import Discretizer
from training import evaluate, train


def test_training_is_repeatable_and_evaluation_does_not_learn():
    a, b = (QLearningAgent(Discretizer(), seed=0) for _ in range(2))
    assert train(a, 30, seed=1).returns == train(b, 30, seed=1).returns
    before = a.q_table.copy()
    evaluate(a, seed=1, episodes=5)
    assert np.array_equal(a.q_table, before)
