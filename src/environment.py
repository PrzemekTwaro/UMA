"""Wspólne środowisko dla wszystkich agentów."""

import gymnasium as gym

ENV_NAME = "CartPole-v1"


def make_env(render_mode: str | None = None) -> gym.Env:
    """Tworzy CartPole-v1.

    render_mode="human" otwiera okno, "rgb_array" pozwala pobierać klatki.
    """
    return gym.make(ENV_NAME, render_mode=render_mode)
