import numpy as np
from scipy.sparse import csr_matrix

from umap.utils import csr_unique


def test_csr_unique_ignores_explicit_zeros_and_cancelling_entries():
    matrix = csr_matrix(
        ([2, 0, 2, 2, 3, -3, 4], [0, 1, 0, 0, 1, 1, 1], [0, 2, 3, 6, 7]),
        shape=(4, 2),
    )
    original = matrix.copy()
    indices, inverse, counts = csr_unique(matrix)
    np.testing.assert_array_equal(sorted(counts), [1, 3])
    np.testing.assert_array_equal(matrix[indices][inverse].toarray(), original.toarray())
    for attr in ("data", "indices", "indptr"):
        np.testing.assert_array_equal(getattr(matrix, attr), getattr(original, attr))
