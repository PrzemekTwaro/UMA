import numpy as np
import pytest
import torch

from agents.dqn import DQNAgent
from agents.replay_buffer import ReplayBuffer
from training import evaluate, train

STATE = np.array([0.01, 0.02, 0.03, 0.04], dtype=np.float32)


def small_agent(**changes) -> DQNAgent:
    """Mała sieć i wczesny start uczenia, żeby testy były szybkie."""
    params = {"hidden": 16, "learning_starts": 50, "target_every": 100, "seed": 0}
    return DQNAgent(**(params | changes))


def weights(net) -> torch.Tensor:
    return torch.cat([p.detach().flatten().clone() for p in net.parameters()])


def test_buffer_overwrites_oldest():
    buffer = ReplayBuffer(capacity=3, seed=0)
    for i in range(4):
        buffer.add([i] * 4, 0, 1.0, [i] * 4, False)
    assert buffer.size == 3
    assert buffer.states[:, 0].tolist() == [3, 1, 2]


def test_buffer_samples_only_filled_rows_and_keeps_transitions_together():
    buffer = ReplayBuffer(capacity=100, seed=0)
    for i in range(1, 6):
        buffer.add([i] * 4, i % 2, i, [i + 10] * 4, i == 5)
    states, actions, rewards, next_states, terminated = buffer.sample(200)
    assert set(rewards.tolist()) == {1, 2, 3, 4, 5}
    assert np.array_equal(states[:, 0], rewards)
    assert np.array_equal(actions, rewards % 2)
    assert np.array_equal(next_states[:, 0], rewards + 10)
    assert np.array_equal(terminated, rewards == 5)


def test_target_uses_target_net_and_ignores_future_after_fall():
    agent = small_agent(discount_factor=0.9)
    with torch.no_grad():
        for p in agent.target_net.parameters():
            p.zero_()
        agent.target_net.layers[-1].bias.copy_(torch.tensor([10.0, 20.0]))
    targets = agent.compute_target(
        torch.ones(2), torch.zeros(2, 4), torch.tensor([0.0, 1.0])
    )
    assert targets.tolist() == pytest.approx([1 + 0.9 * 20, 1])


def test_epsilon_falls_linearly_and_stops():
    agent = small_agent(epsilon_start=1.0, epsilon_end=0.1, epsilon_decay_steps=100)
    values = []
    for steps in (0, 50, 100, 1000):
        agent.steps = steps
        values.append(agent.epsilon)
    assert values == pytest.approx([1.0, 0.55, 0.1, 0.1])


def test_greedy_ignores_epsilon():
    agent = small_agent(epsilon_start=1.0)
    assert len({agent.select_action(STATE, greedy=True) for _ in range(50)}) == 1
    assert {agent.select_action(STATE) for _ in range(50)} == {0, 1}


@pytest.mark.parametrize("loss", ["huber", "mse"])
def test_learning_reduces_loss(loss):
    agent = small_agent(loss=loss)
    for i in range(20):
        agent.buffer.add(STATE * i, i % 2, 1.0, STATE * (i + 1), i % 5 == 0)
    batch = agent.buffer.sample(64)
    first = agent.learn(batch)
    for _ in range(200):
        last = agent.learn(batch)
    assert last < first / 2


def test_learning_and_target_sync_start_on_time():
    agent = small_agent(learning_starts=5, target_every=10)
    start = weights(agent.net)

    def step(n):
        for _ in range(n):
            agent.update(STATE, 1, 1.0, STATE, False)

    step(4)
    assert torch.equal(weights(agent.net), start)
    step(5)  # razem 9: sieć już się uczy, kopia jeszcze stara
    assert not torch.equal(weights(agent.net), start)
    assert torch.equal(weights(agent.target_net), start)
    step(1)  # razem 10: kopia odświeżona
    assert torch.equal(weights(agent.target_net), weights(agent.net))


def test_training_is_repeatable_and_evaluation_does_not_learn():
    a, b = small_agent(), small_agent()
    assert train(a, 20, seed=1).returns == train(b, 20, seed=1).returns
    before = weights(a.net)
    assert torch.equal(before, weights(b.net))
    evaluate(a, seed=1, episodes=3)
    assert torch.equal(weights(a.net), before)


def test_save_and_load(tmp_path):
    agent = small_agent(loss="mse", learning_rate=0.01)
    train(agent, 10, seed=0)
    path = tmp_path / "agent.npz"  # runner używa tego rozszerzenia
    agent.save(path)
    loaded = DQNAgent.load(path)
    assert loaded.config() == agent.config()
    assert torch.equal(weights(loaded.net), weights(agent.net))
    assert evaluate(loaded, seed=0, episodes=3) == evaluate(agent, seed=0, episodes=3)
