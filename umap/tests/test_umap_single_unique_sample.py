import numba
import numpy as np
import pytest
from scipy import sparse

from umap import UMAP


@pytest.mark.parametrize("as_sparse", [False, True])
@pytest.mark.parametrize("n_components", [2, 3])
@pytest.mark.parametrize("n_samples", [1, 6])
def test_fit_transform_single_unique_sample(as_sparse, n_components, n_samples):
    data = np.tile(np.array([[1.0, 2.0, 3.0]], dtype=np.float32), (n_samples, 1))
    if as_sparse:
        data = sparse.csr_matrix(data)

    model = UMAP(unique=True, n_components=n_components, n_jobs=1, random_state=42)
    embedding = model.fit_transform(data)

    assert embedding.shape == (n_samples, n_components)
    np.testing.assert_array_equal(embedding, np.zeros((n_samples, n_components)))
    np.testing.assert_array_equal(model.embedding_, embedding)
    np.testing.assert_array_equal(
        model._unique_inverse_, np.zeros(n_samples, dtype=int)
    )


@pytest.mark.parametrize("as_sparse", [False, True])
def test_fit_transform_single_sample_without_unique(as_sparse):
    data = np.array([[1.0, 2.0, 3.0]], dtype=np.float32)
    if as_sparse:
        data = sparse.csr_matrix(data)

    embedding = UMAP(unique=False, n_jobs=1, random_state=42).fit_transform(data)

    np.testing.assert_array_equal(embedding, np.zeros((1, 2)))


def test_unique_refit_clears_previous_graph_and_restores_threads():
    X = np.random.RandomState(0).rand(40, 3).astype(np.float32)
    model = UMAP(
        n_neighbors=5, random_state=42, n_jobs=1, unique=True, transform_mode="graph"
    ).fit(X)
    original_threads = numba.get_num_threads()
    graph = model.fit_transform(np.repeat(X[:1], 6, axis=0))
    assert numba.get_num_threads() == original_threads
    assert graph.shape == (1, 1)
    assert graph.nnz == 0
    model.update(X[1:])
    assert model.graph_.shape == (40, 40)
    assert model._raw_data.shape == (45, 3)


def test_invalid_target_restores_threads():
    X = np.random.RandomState(0).rand(40, 3).astype(np.float32)
    original_threads = numba.get_num_threads()
    with pytest.raises(ValueError, match="target_metric_kwds"):
        UMAP(n_jobs=1, target_metric="weighted_minkowski").fit(X, X)
    assert numba.get_num_threads() == original_threads
