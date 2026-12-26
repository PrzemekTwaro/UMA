from PIL import Image

from agents.q_learning import QLearningAgent
from discretization import Discretizer
from experiments.visualize import policy_grid, record_gif


def test_policy_grid_shows_left_right_and_ties():
    agent = QLearningAgent(Discretizer((1, 1, 2, 1)), seed=0)
    agent.q_table[0, 0, 0] = [2, 1]
    assert policy_grid(agent, [-0.1, 0.1], [0.0]).tolist() == [[0, 2]]
    agent.q_table[0, 0, 1] = [1, 2]
    assert policy_grid(agent, [-0.1, 0.1], [0.0]).tolist() == [[0, 1]]


def test_record_gif(tmp_path):
    agent = QLearningAgent(Discretizer(), seed=0)
    steps = record_gif(agent, tmp_path / "a.gif", greedy=False)
    with Image.open(tmp_path / "a.gif") as gif:
        assert gif.n_frames > 1
        assert gif.info["duration"] == 40
    assert steps > 0
