from umap.spectral import spectral_layout, tswspectral_layout

import numpy as np
import scipy.sparse
import pytest
import re
from scipy.version import full_version as scipy_full_version_
from warnings import catch_warnings

scipy_full_version = tuple(
    int(n)
    for n in re.findall(r"[0-9]+\.[0-9]+\.?[0-9]*", scipy_full_version_)[0].split(".")
)


@pytest.mark.skipif(
    scipy_full_version < (1, 10) or scipy_full_version >= (1, 15),
    reason="SciPy installing with Python 3.7 does not converge under same circumstances",
)
def test_tsw_spectral_init(iris):
    # create an arbitrary (dense) random affinity matrix
    seed = 42
    rng = np.random.default_rng(seed=seed)
    # matrix must be of sufficient size of lobpcg will refuse to work on it
    n = 20
    graph = rng.standard_normal(n * n).reshape((n, n)) ** 2
    graph = graph.T * graph

    spec = spectral_layout(None, graph, 2, random_state=seed**2)
    tsw_spec = tswspectral_layout(None, graph, 2, random_state=seed**2, tol=1e-8)

    # Make sure the two methods produce similar embeddings.
    rmsd = np.mean(np.sum((spec - tsw_spec) ** 2, axis=1))
    assert (
        rmsd < 1e-6
    ), "tsvd-warmed spectral init insufficiently close to standard spectral init"


@pytest.mark.skipif(
    scipy_full_version < (1, 10),
    reason="SciPy installing with Py 3.7 does not warn reliably on convergence failure",
)
def test_ensure_fallback_to_random_on_spectral_failure():
    dim = 1000
    k = 10
    assert k >= 10
    assert dim // 10 > k
    y = np.eye(dim, k=1)
    u = np.random.random((dim, dim // 10))
    graph = y + y.T + u @ u.T
    with pytest.warns(UserWarning, match="Spectral initialisation failed!"):
        tswspectral_layout(u, graph, k, random_state=42, maxiter=2, method="lobpcg")


@pytest.mark.parametrize("dim", [1, 2, 3])
def test_spectral_layout_small_graph(dim):
    # eigsh cannot compute dim + 1 eigenvectors of a graph with that many nodes
    graph = scipy.sparse.csr_matrix(np.ones((3, 3)) - np.eye(3))
    data = np.random.RandomState(0).rand(3, 4)
    with catch_warnings(record=True):
        layout = spectral_layout(data, graph, dim, random_state=42)
    assert layout.shape == (3, dim)
    assert np.all(np.isfinite(layout))


def test_component_layout_without_data_uses_random_state():
    # more components than 2 * dim and no data: the meta layout is drawn at random
    triangle = scipy.sparse.coo_matrix(np.ones((3, 3)) - np.eye(3))
    graph = scipy.sparse.block_diag([triangle] * 6, format="coo")
    layouts = []
    for global_seed in [1, 2]:
        np.random.seed(global_seed)
        layouts.append(
            spectral_layout(None, graph, 2, random_state=np.random.RandomState(0))
        )
    np.testing.assert_array_equal(layouts[0], layouts[1])


@pytest.mark.parametrize("random_state", [42, None])
def test_component_layout_without_data_accepts_a_seed(random_state):
    # K5 components are large enough to get their own spectral layout
    k5 = scipy.sparse.coo_matrix(np.ones((5, 5)) - np.eye(5))
    graph = scipy.sparse.block_diag([k5] * 6, format="coo")
    with catch_warnings(record=True):
        layout = spectral_layout(None, graph, 2, random_state=random_state)
    assert layout.shape == (30, 2)
    assert np.all(np.isfinite(layout))
