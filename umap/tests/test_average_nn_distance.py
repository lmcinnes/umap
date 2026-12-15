import numpy as np
import pytest
from scipy import sparse

from umap.utils import average_nn_distance


def test_average_nn_distance_covers_rows_without_edges():
    # Rows 0 and 1 are joined by one edge; rows 2 and 3 have no edges at all
    # and sit at the end of the graph. The result still has to describe every
    # vertex of the graph, with the disconnected ones reported as NaN.
    graph = sparse.csr_matrix(
        np.array(
            [
                [0.0, 1.0, 0.0, 0.0],
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0],
            ]
        )
    )

    with pytest.warns(UserWarning, match="disconnected"):
        averages = average_nn_distance(graph)

    assert averages.shape == (graph.shape[0],)
    assert averages[0] == pytest.approx(1.0)
    assert averages[1] == pytest.approx(1.0)
    assert np.isnan(averages[2:]).all()


def test_average_nn_distance_averages_each_row_on_its_own():
    graph = sparse.csr_matrix(
        np.array(
            [
                [0.0, 1.0, 3.0],
                [1.0, 0.0, 0.0],
                [3.0, 0.0, 0.0],
            ]
        )
    )

    averages = average_nn_distance(graph)

    assert averages == pytest.approx(np.array([2.0, 1.0, 3.0]))
