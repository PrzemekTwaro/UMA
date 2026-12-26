"""Zamiana ciągłego stanu na indeks komórki w tablicy Q."""

from bisect import bisect_right

import numpy as np

# Zakresy robocze: x, x_dot, theta, theta_dot. Wartości spoza zakresu
# trafiają do skrajnego przedziału.
DEFAULT_LIMITS = (2.4, 3.0, 0.2095, 3.5)


class Discretizer:
    def __init__(self, bins=(1, 1, 6, 12), limits=DEFAULT_LIMITS, dense=False):
        """
        bins:   liczba przedziałów dla każdej zmiennej; 1 pomija zmienną
        limits: zakres [-limit, limit] dla każdej zmiennej
        dense:  gęstszy podział blisko zera dla theta i theta_dot
        """
        if len(bins) != 4 or len(limits) != 4:
            raise ValueError("bins i limits muszą mieć po 4 wartości")
        if min(bins) < 1 or min(limits) <= 0:
            raise ValueError("bins muszą być >= 1, a limits > 0")

        self.bins = tuple(int(n) for n in bins)
        self.limits = tuple(float(v) for v in limits)
        self.dense = bool(dense)
        self.edges = []
        for i, (n, limit) in enumerate(zip(self.bins, self.limits)):
            inner = np.linspace(-1, 1, n + 1)[1:-1]
            if self.dense and i >= 2:
                inner = np.sign(inner) * inner**2
            self.edges.append((inner * limit).tolist())

    def __call__(self, state) -> tuple[int, ...]:
        return tuple(
            bisect_right(edges, value) for edges, value in zip(self.edges, state)
        )
