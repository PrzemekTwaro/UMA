import pytest
import torch

from agents.dqn import DQNAgent
from agents.sb3_dqn import SB3DQNAgent
from experiments.e4_comparison import MAX_STEPS, make_agent, make_configs, train_any


def test_both_dqns_have_the_same_settings():
    _, own, sb3 = [make_agent(c.params, seed=0) for c in make_configs(MAX_STEPS)]
    assert isinstance(own, DQNAgent) and isinstance(sb3, SB3DQNAgent)
    shared = sb3.config()
    assert shared.pop("total_steps") == MAX_STEPS
    assert shared == own.config()

    # To, co naprawdę dostała biblioteka.
    model = sb3.model
    shapes = [p.shape for p in own.net.parameters()]
    assert [p.shape for p in model.q_net.parameters()] == shapes
    assert [p.shape for p in model.q_net_target.parameters()] == shapes
    ours, theirs = own.optimizer, model.policy.optimizer
    assert type(theirs) is type(ours) is torch.optim.Adam
    for key in ("lr", "betas", "eps", "weight_decay"):
        assert theirs.param_groups[0][key] == ours.param_groups[0][key]
    assert model.replay_buffer.buffer_size == own.buffer_size
    assert model.replay_buffer.handle_timeout_termination
    assert (model.gamma, model.batch_size) == (own.discount_factor, own.batch_size)
    assert model.target_update_interval == own.target_every
    assert (model.train_freq.frequency, model.gradient_steps) == (1, 1)
    for step in (0, 10_000, 20_000, 100_000):
        own.steps = step
        epsilon = model.exploration_schedule(1 - step / MAX_STEPS)
        assert epsilon == pytest.approx(own.epsilon)


def test_sb3_agent_learns_through_its_own_loop(tmp_path):
    agent = SB3DQNAgent(
        total_steps=300, hidden=16, learning_starts=50, epsilon_decay_steps=100, seed=0
    )
    history = train_any(agent, episodes=300, seed=0, max_steps=300)
    assert agent.model._n_updates == 300 - 50 + 1  # jak w DQNAgent
    assert len(history.returns) == len(history.steps) > 0
    assert history.steps[-1] == sum(history.returns) <= 300
    agent.save(tmp_path / "agent.npz")
    assert (tmp_path / "agent.npz").exists()


def test_sb3_rejects_other_losses():
    with pytest.raises(ValueError):
        SB3DQNAgent(total_steps=100, loss="mse")
