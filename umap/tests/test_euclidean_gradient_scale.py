import numpy as np

from umap.distances import euclidean_grad


def test_euclidean_gradient_scale():
    origin = np.zeros(2)
    for scale in (1.0, 1e-9):
        _, grad = euclidean_grad(scale * np.array([3.0, 4.0]), origin)
        np.testing.assert_allclose(grad, [0.6, 0.8])
    _, grad = euclidean_grad(origin, origin)
    np.testing.assert_array_equal(grad, origin)
