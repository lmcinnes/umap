"""Tests for the helpers in umap.utils."""

import numpy as np
import pytest
from scipy import sparse

from umap.utils import average_nn_distance


def _graph(rows, cols, values, n_samples):
    return sparse.csr_matrix(
        (values, (rows, cols)), shape=(n_samples, n_samples)
    )


def test_average_nn_distance_per_point():
    graph = _graph([0, 0, 1, 1], [0, 1, 0, 1], [1.0, 3.0, 3.0, 1.0], 2)

    distances = average_nn_distance(graph)

    np.testing.assert_allclose(distances, [2.0, 2.0])


def test_average_nn_distance_keeps_trailing_disconnected_vertices():
    # Only the first of three points has graph edges, so the last two are
    # disconnected. They still need an entry in the result.
    graph = _graph([0, 0], [0, 2], [1.0, 0.5], 3)

    with pytest.warns(UserWarning, match="disconnected vertices"):
        distances = average_nn_distance(graph)

    assert distances.shape == (3,)
    assert distances[0] == pytest.approx(0.75)
    assert np.isnan(distances[1:]).all()


def test_average_nn_distance_empty_graph():
    graph = _graph([], [], [], 4)

    with pytest.warns(UserWarning, match="disconnected vertices"):
        distances = average_nn_distance(graph)

    assert distances.shape == (4,)
    assert np.isnan(distances).all()
