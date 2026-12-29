import numpy as np
import pytest
from scipy.sparse import csr_matrix
from sklearn.metrics import pairwise_distances

from umap import UMAP, umap_

pytestmark = [
    pytest.mark.filterwarnings("ignore:precomputed_knn.*:UserWarning"),
    pytest.mark.filterwarnings("ignore:using precomputed metric.*:UserWarning"),
    pytest.mark.filterwarnings("ignore:A large number of your vertices.*:UserWarning"),
]


@pytest.fixture(scope="module")
def neighbors():
    data = np.random.RandomState(42).normal(size=(96, 4)).astype(np.float32)
    distances = pairwise_distances(data)
    indices = np.argsort(distances, axis=1, kind="stable")[:, :20]
    knn_distances = np.take_along_axis(distances, indices, axis=1)
    return data, distances, indices, knn_distances


def fit_with_neighbors(data, cache, compatibility_layout, **kwargs):
    return UMAP(
        n_neighbors=5,
        n_epochs=0,
        init="random",
        random_state=42,
        n_jobs=1,
        compatibility_layout=compatibility_layout,
        precomputed_knn=cache,
        **kwargs,
    ).fit(data)


@pytest.mark.parametrize("compatibility_layout", [True, False])
@pytest.mark.parametrize("force_approximation", [False, True])
@pytest.mark.parametrize("sliced", [False, True])
def test_precomputed_knn_trims_larger_cache(
    neighbors, compatibility_layout, force_approximation, sliced
):
    data, _, indices, distances = neighbors
    cache = (indices[:, :10], distances[:, :10])
    if not sliced:
        cache = tuple(array.copy() for array in cache)
    actual = fit_with_neighbors(
        data,
        cache,
        compatibility_layout,
        force_approximation_algorithm=force_approximation,
    )
    expected = fit_with_neighbors(
        data,
        (indices[:, :5].copy(), distances[:, :5].copy()),
        compatibility_layout,
        force_approximation_algorithm=force_approximation,
    )

    np.testing.assert_array_equal(actual._knn_indices, indices[:, :5])
    np.testing.assert_array_equal(actual._knn_dists, distances[:, :5])
    np.testing.assert_array_equal(actual.graph_.toarray(), expected.graph_.toarray())


@pytest.mark.parametrize("compatibility_layout", [True, False])
@pytest.mark.parametrize(
    "input_kind", ["features", "dense_distances", "sparse_distances"]
)
@pytest.mark.parametrize("read_only", [False, True])
@pytest.mark.parametrize("disconnect", [False, True])
@pytest.mark.parametrize("sliced", [False, True])
def test_precomputed_knn_preserves_reusable_cache(
    neighbors, compatibility_layout, input_kind, read_only, disconnect, sliced
):
    data, distance_matrix, indices, distances = neighbors
    metric = "euclidean"
    if input_kind != "features":
        metric = "precomputed"
        data = (
            csr_matrix(distance_matrix)
            if input_kind == "sparse_distances"
            else distance_matrix
        )
    cache = (indices.copy()[:, :5], distances.copy()[:, :5])
    if not sliced:
        cache = tuple(array.copy() for array in cache)
    original = tuple(array.copy() for array in cache)
    for array in cache:
        array.flags.writeable = not read_only
    cutoff = float(np.median(cache[1][:, 1:])) if disconnect else np.inf
    model = fit_with_neighbors(
        data,
        cache,
        compatibility_layout,
        metric=metric,
        disconnection_distance=cutoff,
    )

    for actual, expected in zip(cache, original):
        np.testing.assert_array_equal(actual, expected)
        assert actual.flags.writeable == (not read_only)
    if disconnect:
        assert np.any(model._knn_indices == -1)
        assert np.isinf(model._knn_dists).any()
    else:
        np.testing.assert_array_equal(model._knn_indices, original[0])
        np.testing.assert_array_equal(model._knn_dists, original[1])
        assert np.shares_memory(model._knn_indices, cache[0])
        assert np.shares_memory(model._knn_dists, cache[1])

    reused = fit_with_neighbors(data, cache, compatibility_layout, metric=metric)
    fresh = fit_with_neighbors(data, original, compatibility_layout, metric=metric)
    np.testing.assert_array_equal(reused.graph_.toarray(), fresh.graph_.toarray())


@pytest.mark.parametrize("compatibility_layout", [True, False])
@pytest.mark.parametrize("invalid_shape", ["too_few_neighbors", "wrong_sample_count"])
def test_precomputed_knn_invalid_cache_falls_back(
    neighbors, compatibility_layout, invalid_shape
):
    data, _, indices, distances = neighbors
    cache = (
        (indices[:, :4], distances[:, :4])
        if invalid_shape == "too_few_neighbors"
        else (indices[:-1], distances[:-1])
    )
    with pytest.warns(UserWarning, match="precomputed_knn.*ignored"):
        actual = fit_with_neighbors(data, cache, compatibility_layout)
    expected = fit_with_neighbors(data, (None, None, None), compatibility_layout)

    np.testing.assert_array_equal(actual.graph_.toarray(), expected.graph_.toarray())


@pytest.mark.parametrize(
    "case",
    [
        "missing_indices",
        "missing_distances",
        "flat",
        "mismatch",
        "float_indices",
        "bad_distance_dtype",
        "too_negative",
        "too_large",
        "unsigned_overflow",
    ],
)
def test_invalid_neighbors_rejected_before_graph_kernels(neighbors, case, monkeypatch):
    data, _, indices, dists = neighbors
    indices = indices.copy()
    if case == "missing_indices":
        indices = None
    elif case == "missing_distances":
        dists = None
    elif case == "flat":
        indices, dists = indices.ravel(), dists.ravel()
    elif case == "mismatch":
        dists = dists[:, :-1]
    elif case == "float_indices":
        indices = indices.astype(float)
    elif case == "bad_distance_dtype":
        dists = dists.astype(object)
    elif case == "too_negative":
        indices[0, 0] = -2
    elif case == "too_large":
        indices[0, 0] = len(data)
    else:
        indices = indices.astype(np.uint64)
        indices[0, 0] = np.iinfo(np.uint64).max

    def unexpected_dispatch(*args, **kwargs):
        pytest.fail("Invalid input reached a graph kernel")

    monkeypatch.setattr(umap_, "smooth_knn_dist", unexpected_dispatch)
    with pytest.raises(ValueError, match="knn_"):
        fit_with_neighbors(data, (indices, dists), False)
    with pytest.raises(ValueError, match="knn_"):
        umap_.fuzzy_simplicial_set(
            data,
            5,
            None,
            "euclidean",
            knn_indices=indices,
            knn_dists=dists,
            compatibility_layout=False,
        )


def test_unsigned_neighbor_indices_support_pruning(neighbors):
    data, _, indices, distances = neighbors
    cache = (indices.astype(np.uint32), np.ceil(distances).astype(np.int32))
    model = fit_with_neighbors(data, cache, False, disconnection_distance=2.0)
    pruned = cache[1][:, :5] >= 2
    assert pruned.any()
    assert (model._knn_indices[pruned] == -1).all()
    assert np.isinf(model._knn_dists[pruned]).all()


@pytest.mark.parametrize("read_only", [False, True])
def test_dense_precomputed_cutoff_preserves_input(neighbors, read_only):
    _, distances, _, _ = neighbors
    original = distances.copy()
    data = original.copy()
    data.flags.writeable = not read_only
    model = fit_with_neighbors(
        data, (None, None), False, metric="precomputed", disconnection_distance=2.1
    )
    np.testing.assert_array_equal(data, original)
    assert np.all(original[model.graph_.nonzero()] < 2.1)


def test_sparse_precomputed_truncates_neighbors(neighbors):
    data = csr_matrix(neighbors[1][:4, :4])
    with pytest.warns(UserWarning, match="truncating"):
        model = fit_with_neighbors(data, (None, None), False, metric="precomputed")
    assert model._knn_indices.shape == (4, 3)


def assert_sparse_graph_matches_dense(distances, stored, compatibility_layout):
    data = csr_matrix((distances[stored], np.nonzero(stored)), shape=distances.shape)
    sparse, dense = (
        fit_with_neighbors(
            matrix, (None, None), compatibility_layout, metric="precomputed"
        )
        for matrix in (data, distances)
    )
    np.testing.assert_array_equal(sparse.graph_.toarray(), dense.graph_.toarray())


@pytest.mark.parametrize("compatibility_layout", [True, False])
@pytest.mark.parametrize("stored_diagonal", [False, True])
def test_sparse_precomputed_matches_dense(
    neighbors, compatibility_layout, stored_diagonal
):
    # https://github.com/lmcinnes/umap/issues/864
    # The last two samples are duplicates. They are far from the others so that
    # no other sample has them tied for its last neighbor.
    data = np.vstack((neighbors[0], np.full((2, 4), 10, dtype=np.float32)))
    distances = pairwise_distances(data)
    stored = ~np.eye(len(data), dtype=bool) | stored_diagonal
    assert_sparse_graph_matches_dense(distances, stored, compatibility_layout)


@pytest.mark.parametrize("n_samples", [2, 3, 4])
def test_tiny_sparse_precomputed_matches_dense(neighbors, n_samples):
    distances = neighbors[1][:n_samples, :n_samples]
    with pytest.warns(UserWarning, match="truncating"):
        assert_sparse_graph_matches_dense(distances, distances > 0, True)


def test_sparse_precomputed_counts_sample_as_its_own_neighbor():
    # Every row stores 4 distances, in unsorted order, and none to the sample
    # itself, which is the first of its 5 neighbors.
    samples = np.arange(30)[:, None]
    others = (samples + [2, -1, 1, -2]) % 30
    data = csr_matrix(
        (np.tile([2.0, 1.0, 1.0, 2.0], 30), others.ravel(), np.arange(0, 121, 4))
    )
    assert not data.has_sorted_indices

    model = fit_with_neighbors(data, (None, None), True, metric="precomputed")
    np.testing.assert_array_equal(model._knn_indices[:, :1], samples)
    np.testing.assert_array_equal(np.sort(model._knn_indices[:, 1:]), np.sort(others))
    np.testing.assert_array_equal(model._knn_dists, [[0, 1, 1, 2, 2]] * 30)

    too_few = csr_matrix(np.eye(30, k=1) + np.eye(30, k=-1))
    with pytest.raises(ValueError, match="fewer than n_neighbors distances"):
        fit_with_neighbors(too_few, (None, None), True, metric="precomputed")
