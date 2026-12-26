import numpy as np

from umap.distances import standardised_euclidean_grad


def test_standardised_gradient():
    x = np.array([1e-4, 0.0])
    y = np.zeros(2)
    variances = np.array([1e-8, 1.0])
    distance, gradient = standardised_euclidean_grad(x, y, variances)
    np.testing.assert_allclose(distance, 1.0)
    np.testing.assert_allclose(gradient, [1e4, 0.0])
    _, gradient = standardised_euclidean_grad(y, y, variances)
    np.testing.assert_array_equal(gradient, [0.0, 0.0])
