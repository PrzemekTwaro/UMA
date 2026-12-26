import numpy as np

from discretization import Discretizer


def test_discretizer_clips_extremes_and_ignores_single_bins():
    d = Discretizer((1, 1, 6, 12))
    assert d([-9, -9, -9, -9]) == (0, 0, 0, 0)
    assert d([9, 9, 9, 9]) == (0, 0, 5, 11)


def test_dense_grid_has_narrower_bins_near_zero():
    uniform, dense = Discretizer((1, 1, 6, 12)), Discretizer((1, 1, 6, 12), dense=True)
    for i in (2, 3):
        assert np.all(np.diff(dense.edges[i]) > 0)
        assert np.abs(dense.edges[i]).sum() < np.abs(uniform.edges[i]).sum()
