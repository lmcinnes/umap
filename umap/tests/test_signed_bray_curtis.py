import numpy as np

from umap.distances import bray_curtis, bray_curtis_grad


def test_signed_bray_curtis():
    x = np.array([-3.0, 1.0])
    y = np.array([-1.0, 2.0])
    distance, gradient = bray_curtis_grad(x, y)
    assert np.isclose(distance, bray_curtis(x, y))
    steps = np.eye(2) * 1e-5
    expected = [(bray_curtis(x + h, y) - bray_curtis(x - h, y)) / 2e-5 for h in steps]
    np.testing.assert_allclose(gradient, expected, atol=1e-7)
