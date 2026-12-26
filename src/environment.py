"""Wspólne środowisko dla wszystkich agentów."""

import gymnasium as gym

ENV_NAME = "CartPole-v1"


def make_env(render: bool = False) -> gym.Env:
    """Tworzy CartPole-v1. render=True otwiera okno z animacją."""
    return gym.make(ENV_NAME, render_mode="human" if render else None)
