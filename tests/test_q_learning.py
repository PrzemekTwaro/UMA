import numpy as np
import pytest

from agents.q_learning import QLearningAgent
from discretization import Discretizer

STATE = np.zeros(4)


def make_agent(**kwargs):
    return QLearningAgent(Discretizer(), seed=0, **kwargs)


@pytest.mark.parametrize("terminated, expected", [(False, 0.5 * (1 + 0.9 * 10)), (True, 0.5)])
def test_update_follows_rule_2(terminated, expected):
    agent = make_agent(learning_rate=0.5, discount_factor=0.9)
    next_state = np.array([0, 0, 0.2, 3.0])
    agent.q_table[agent.discretizer(next_state)] = [10, 3]
    agent.update(STATE, 1, 1.0, next_state, terminated)
    assert agent.q_table[agent.discretizer(STATE)][1] == pytest.approx(expected)


def test_ties_are_random_and_greedy_picks_best():
    agent = make_agent()
    assert {agent.select_action(STATE, greedy=True) for _ in range(50)} == {0, 1}
    agent.q_table[agent.discretizer(STATE)] = [0, 1]
    assert {agent.select_action(STATE, greedy=True) for _ in range(50)} == {1}


def test_epsilon_stops_at_minimum():
    agent = make_agent(epsilon_decay=0.5, epsilon_min=0.1)
    for _ in range(10):
        agent.end_episode()
    assert agent.epsilon == 0.1


def test_learning_rate_is_constant_unless_decay_is_set():
    constant = make_agent(learning_rate=0.005)
    decaying = make_agent(
        learning_rate=0.5, learning_rate_decay=0.5, learning_rate_min=0.1
    )
    rates = []
    for _ in range(4):
        constant.end_episode()
        decaying.end_episode()
        rates.append(decaying.learning_rate)
    assert constant.learning_rate == 0.005
    assert rates == [0.25, 0.125, 0.1, 0.1]


def test_save_and_load(tmp_path):
    agent = make_agent(learning_rate=0.3)
    agent.update(STATE, 1, 1.0, STATE, False)
    agent.save(tmp_path / "a.npz")
    loaded = QLearningAgent.load(tmp_path / "a.npz")
    assert np.array_equal(loaded.q_table, agent.q_table)
    assert loaded.config() == agent.config()
