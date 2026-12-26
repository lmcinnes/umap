# ===================================================
#  UMAP Fit and Transform Operations Test cases
#  (not really fitting anywhere else)
# ===================================================

from sklearn.datasets import make_blobs
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, pairwise_distances
from sklearn.preprocessing import normalize
from numpy.testing import assert_array_equal
from umap import UMAP
import umap.umap_ as umap_module
from umap.spectral import component_layout
import numpy as np
import scipy.sparse
import pytest
import warnings
from umap.distances import pairwise_special_metric
from umap.utils import disconnected_vertices, fast_knn_indices
from umap.umap_ import init_update
from scipy.sparse import csr_matrix


@pytest.mark.parametrize(
    "data",
    [
        np.arange(120, dtype=np.float32).reshape(24, 5),
        csr_matrix(np.arange(120, dtype=np.float32).reshape(24, 5)),
        csr_matrix((24, 5), dtype=np.float32),
    ],
)
def test_input_data_hash_is_parallel_and_content_deterministic(data):
    single_threaded = umap_module._input_data_hash(data, n_jobs=1, chunk_size=17)
    parallel = umap_module._input_data_hash(data, n_jobs=4, chunk_size=17)
    copied = umap_module._input_data_hash(data.copy(), n_jobs=2, chunk_size=17)

    assert single_threaded == parallel == copied

    changed = data.copy()
    if scipy.sparse.issparse(changed) and changed.nnz == 0:
        changed = csr_matrix(
            ([1.0], ([0], [1])), shape=changed.shape, dtype=changed.dtype
        )
    else:
        changed[0, 1] += 1.0
    assert umap_module._input_data_hash(changed, chunk_size=17) != single_threaded

    if not scipy.sparse.issparse(data):
        reshaped = data.reshape(12, 10)
        converted = data.astype(np.float64)
        assert umap_module._input_data_hash(reshaped) != single_threaded
        assert umap_module._input_data_hash(converted) != single_threaded


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_make_epochs_per_sample_matches_numpy(dtype):
    weights = np.array([0.0, 1e-6, 0.125, 0.5, 1.0], dtype=dtype)
    n_epochs = 17
    expected = np.full(weights.shape[0], -1.0, dtype=np.float64)
    n_samples = n_epochs * (weights / weights.max())
    expected[n_samples > 0.0] = float(n_epochs) / np.float64(n_samples[n_samples > 0.0])

    result = umap_module.make_epochs_per_sample(weights, n_epochs)

    assert result.dtype == np.float64
    np.testing.assert_array_equal(result, expected)


def test_make_epochs_per_sample_handles_empty_and_zero_weights():
    empty = umap_module.make_epochs_per_sample(np.empty(0, dtype=np.float32), 17)
    zeros = umap_module.make_epochs_per_sample(np.zeros(4, dtype=np.float32), 17)

    assert empty.dtype == np.float64
    assert empty.shape == (0,)
    np.testing.assert_array_equal(zeros, -np.ones(4, dtype=np.float64))


@pytest.mark.parametrize("mix_ratio", [0.0, 0.3, 1.0])
def test_fuzzy_set_operation_matches_sparse_expression(mix_ratio):
    graph = csr_matrix(
        np.array(
            [
                [0.0, 0.25, 0.0, 0.5],
                [0.75, 0.0, 0.125, 0.0],
                [0.0, 0.0, 0.0, 1.0],
                [0.25, 0.0, 0.0, 0.0],
            ],
            dtype=np.float32,
        )
    )
    transpose = graph.transpose()
    product = graph.multiply(transpose)
    expected = mix_ratio * (graph + transpose - product) + (1.0 - mix_ratio) * product
    expected.eliminate_zeros()

    result = umap_module._fuzzy_set_operation(graph, mix_ratio)

    assert result.dtype == np.float32
    assert result.has_canonical_format
    np.testing.assert_allclose(result.toarray(), expected.toarray(), rtol=1e-7)


@pytest.mark.parametrize("mix_ratio", [0.0, 0.3, 1.0])
def test_fuzzy_simplicial_set_matches_sparse_expression(mix_ratio):
    knn_indices = np.array(
        [
            [0, 1, 1, -1],
            [1, 0, 2, 3],
            [2, 1, 3, 0],
            [3, 2, 0, 1],
        ],
        dtype=np.int32,
    )
    knn_dists = np.array(
        [
            [0.0, 0.5, 0.75, np.inf],
            [0.0, 0.25, 0.5, 1.0],
            [0.0, 0.25, 0.75, 1.0],
            [0.0, 0.5, 0.75, 1.0],
        ],
        dtype=np.float32,
    )
    data = np.zeros((4, 2), dtype=np.float32)
    sigmas, rhos = umap_module.smooth_knn_dist(
        knn_dists, float(knn_indices.shape[1]), local_connectivity=1.0
    )
    rows, cols, vals, dists = umap_module.compute_membership_strengths(
        knn_indices, knn_dists, sigmas, rhos, return_dists=True
    )
    directed_graph = scipy.sparse.coo_matrix((vals, (rows, cols)), shape=(4, 4))
    directed_graph.eliminate_zeros()
    transpose = directed_graph.transpose()
    product = directed_graph.multiply(transpose)
    expected = (
        mix_ratio * (directed_graph + transpose - product) + (1.0 - mix_ratio) * product
    )
    expected.eliminate_zeros()

    expected_dists = scipy.sparse.coo_matrix((dists, (rows, cols)), shape=(4, 4))
    expected_dists = expected_dists.maximum(expected_dists.transpose()).todok()

    result, _, _, result_dists = umap_module.fuzzy_simplicial_set(
        data,
        knn_indices.shape[1],
        np.random.RandomState(42),
        "euclidean",
        knn_indices=knn_indices,
        knn_dists=knn_dists,
        set_op_mix_ratio=mix_ratio,
        return_dists=True,
    )

    np.testing.assert_allclose(result.toarray(), expected.toarray(), rtol=1e-7)
    np.testing.assert_array_equal(result_dists.toarray(), expected_dists.toarray())


@pytest.mark.parametrize("force_approximation", [False, True])
def test_transform_graph_ignores_distances_above_disconnection_distance(
    force_approximation,
):
    near = np.array([0.03, 0.12, 0.22, 0.37, 0.55], dtype=np.float32)
    far = np.linspace(1.05, 1.35, 7, dtype=np.float32)
    query = np.zeros((1, 1), dtype=np.float32)

    def transform_graph(far_points):
        data = np.concatenate((near, far_points)).reshape(-1, 1)
        model = UMAP(
            n_neighbors=8,
            n_epochs=10,
            n_jobs=1,
            random_state=4,
            init="random",
            compatibility_layout=True,
            force_approximation_algorithm=force_approximation,
            nearest_neighbor_backend="pynndescent",
            disconnection_distance=1.0,
            transform_mode="graph",
        ).fit(data)
        return model.transform(query).toarray()[0]

    close_outliers = transform_graph(far)
    distant_outliers = transform_graph(far + 5)
    assert np.all(close_outliers[: len(near)] > 0)
    assert np.all(close_outliers[len(near) :] == 0)
    np.testing.assert_array_equal(close_outliers, distant_outliers)


def test_transform_cache_uses_equal_input_copy_and_detects_mutation():
    data, _ = make_blobs(
        n_samples=40,
        n_features=4,
        centers=3,
        random_state=42,
    )
    data = data.astype(np.float32)
    model = UMAP(n_neighbors=5, n_epochs=5, random_state=42).fit(data)

    assert model.transform(data.copy()) is model.embedding_

    data[0, 0] += 1.0
    assert model.transform(data) is not model.embedding_


def test_transform_supports_legacy_joblib_input_hash():
    data, _ = make_blobs(
        n_samples=40,
        n_features=4,
        centers=3,
        random_state=42,
    )
    model = UMAP(n_neighbors=5, n_epochs=5, random_state=42).fit(data)
    del model._input_hash_algorithm
    model._input_hash = umap_module.joblib.hash(model._raw_data)

    assert model.transform(model._raw_data.copy()) is model.embedding_


# Transform isn't stable under batching; hard to opt out of this.
# @SkipTest
# def test_scikit_learn_compatibility():
#     check_estimator(UMAP)


# This test is currently to expensive to run when turning
# off numba JITting to detect coverage.
# @SkipTest
# def test_umap_regression_supervision(): # pragma: no cover
#     boston = load_boston()
#     data = boston.data
#     embedding = UMAP(n_neighbors=10,
#                      min_dist=0.01,
#                      target_metric='euclidean',
#                      random_state=42).fit_transform(data, boston.target)
#


# Umap Clusterability
def test_fast_knn_indices_matches_argsort():
    rng = np.random.RandomState(0)
    D = rng.rand(200, 200).astype(np.float32)
    D = (D + D.T) / 2
    np.fill_diagonal(D, 0.0)
    k = 15
    expected = np.argsort(D, axis=1, kind="mergesort")[:, :k]
    result = fast_knn_indices(D, k)
    np.testing.assert_array_equal(result, expected)


def test_fast_knn_indices_matches_argsort_with_ties():
    # Duplicate points produce equal distances at the k-th neighbor; which of the
    # tied points is selected changes the kNN graph and therefore the embedding,
    # so ties must be broken by ascending index exactly like a stable argsort.
    rng = np.random.RandomState(1)
    D = rng.randint(0, 5, size=(150, 150)).astype(np.float32)
    D = np.minimum(D, D.T)
    np.fill_diagonal(D, 0.0)
    k = 15
    expected = np.argsort(D, axis=1, kind="mergesort")[:, :k]
    result = fast_knn_indices(D, k)
    np.testing.assert_array_equal(result, expected)


def test_blobs_cluster():
    data, labels = make_blobs(n_samples=500, n_features=10, centers=5)
    embedding = UMAP(n_epochs=100, compatibility_layout=True).fit_transform(data)
    assert adjusted_rand_score(labels, KMeans(5).fit_predict(embedding)) >= 0.99


# Umap Clusterability
def test_blobs_cluster_adam():
    data, labels = make_blobs(n_samples=500, n_features=10, centers=5)
    embedding = UMAP(n_epochs=100, optimizer="adam").fit_transform(data)
    assert adjusted_rand_score(labels, KMeans(5).fit_predict(embedding)) == 1.0


def test_blobs_cluster_momentum():
    data, labels = make_blobs(n_samples=500, n_features=10, centers=5, random_state=42)
    embedding = UMAP(n_epochs=100, optimizer="momentum", random_state=42).fit_transform(
        data
    )
    assert adjusted_rand_score(labels, KMeans(5).fit_predict(embedding)) == 1.0


@pytest.mark.parametrize("optimizer", ["momentum", "adam"])
def test_modern_hard_negatives_fit_and_transform(optimizer):
    data, _ = make_blobs(
        n_samples=1050,
        n_features=6,
        centers=5,
        random_state=42,
    )
    model = UMAP(
        n_neighbors=10,
        n_epochs=15,
        init="random",
        optimizer=optimizer,
        negative_selection_range=250,
        negative_sample_scale=0.25,
        negative_sample_scale_adaptation_samples=0,
        exclude_graph_neighbors=True,
        random_state=42,
    ).fit(data)

    transformed = model.transform(data[:31] + 0.01)

    assert model.embedding_.shape == (1050, 2)
    assert transformed.shape == (31, 2)
    assert np.isfinite(model.embedding_).all()
    assert np.isfinite(transformed).all()


@pytest.mark.parametrize(
    "optimizer",
    ["standard", "densmap_standard", "densmap_adam", "densmap_momentum"],
)
def test_removed_optimizer_names_are_rejected(optimizer):
    data, _ = make_blobs(n_samples=30, n_features=4, random_state=42)
    with pytest.raises(ValueError, match="Unknown optimizer"):
        UMAP(optimizer=optimizer).fit(data)


def test_hard_negative_scale_adaptation_default():
    assert UMAP().negative_sample_scale_adaptation_samples == 128
    assert (
        UMAP(
            negative_sample_scale_adaptation_samples=0
        ).negative_sample_scale_adaptation_samples
        == 0
    )


# Umap Clusterability
def test_blobs_cluster_compatibility_mode():
    data, labels = make_blobs(n_samples=500, n_features=10, centers=5)
    embedding = UMAP(n_epochs=100, compatibility_layout=True).fit_transform(data)
    assert adjusted_rand_score(labels, KMeans(5).fit_predict(embedding)) == 1.0


# Umap Clusterability
def test_blobs_cluster_compatibility_optimizer():
    data, labels = make_blobs(n_samples=500, n_features=10, centers=5)
    embedding = UMAP(n_epochs=100, optimizer="compatibility").fit_transform(data)
    assert adjusted_rand_score(labels, KMeans(5).fit_predict(embedding)) == 1.0


@pytest.mark.parametrize("output_metric", ["euclidean", "haversine"])
@pytest.mark.parametrize(
    "compatibility_option",
    [{"compatibility_layout": True}, {"optimizer": "compatibility"}],
)
def test_compatibility_fit_and_transform_dispatch(
    iris, output_metric, compatibility_option
):
    common_parameters = {
        "n_neighbors": 10,
        "n_epochs": 30,
        "init": "spectral",
        "output_metric": output_metric,
        "random_state": 42,
    }
    model = UMAP(
        **common_parameters,
        **compatibility_option,
    ).fit(iris.data)

    assert np.isfinite(model.embedding_).all()
    assert np.isfinite(model.transform(iris.data[:10])).all()


# Multi-components Layout
def test_multi_component_layout():
    data, labels = make_blobs(
        100, 2, centers=5, cluster_std=0.5, center_box=(-20, 20), random_state=42
    )

    true_centroids = np.empty((labels.max() + 1, data.shape[1]), dtype=np.float64)

    for label in range(labels.max() + 1):
        true_centroids[label] = data[labels == label].mean(axis=0)

    true_centroids = normalize(true_centroids, norm="l2")

    embedding = UMAP(n_neighbors=4, n_epochs=100).fit_transform(data)
    embed_centroids = np.empty((labels.max() + 1, data.shape[1]), dtype=np.float64)
    embed_labels = KMeans(n_clusters=5).fit_predict(embedding)

    for label in range(embed_labels.max() + 1):
        embed_centroids[label] = data[embed_labels == label].mean(axis=0)

    embed_centroids = normalize(embed_centroids, norm="l2")

    error = np.sum((true_centroids - embed_centroids) ** 2)

    assert error < 15.0, "Multi component embedding to far astray"


# Multi-components Layout
def test_multi_component_layout_precomputed():
    data, labels = make_blobs(
        100, 2, centers=5, cluster_std=0.5, center_box=(-20, 20), random_state=42
    )
    dmat = pairwise_distances(data)

    true_centroids = np.empty((labels.max() + 1, data.shape[1]), dtype=np.float64)

    for label in range(labels.max() + 1):
        true_centroids[label] = data[labels == label].mean(axis=0)

    true_centroids = normalize(true_centroids, norm="l2")

    embedding = UMAP(n_neighbors=4, metric="precomputed", n_epochs=100).fit_transform(
        dmat
    )
    embed_centroids = np.empty((labels.max() + 1, data.shape[1]), dtype=np.float64)
    embed_labels = KMeans(n_clusters=5).fit_predict(embedding)

    for label in range(embed_labels.max() + 1):
        embed_centroids[label] = data[embed_labels == label].mean(axis=0)

    embed_centroids = normalize(embed_centroids, norm="l2")

    error = np.sum((true_centroids - embed_centroids) ** 2)

    assert error < 15.0, "Multi component embedding to far astray"


@pytest.mark.parametrize("num_isolates", [1, 5])
@pytest.mark.parametrize("metric", ["jaccard", "hellinger"])
@pytest.mark.parametrize("force_approximation", [True, False])
def test_disconnected_data(num_isolates, metric, force_approximation):
    options = [False, True]
    disconnected_data = np.random.choice(a=options, size=(10, 30), p=[0.6, 1 - 0.6])
    # Add some disconnected data for the corner case test
    disconnected_data = np.vstack(
        [disconnected_data, np.zeros((num_isolates, 30), dtype="bool")]
    )
    new_columns = np.zeros((num_isolates + 10, num_isolates), dtype="bool")
    for i in range(num_isolates):
        new_columns[10 + i, i] = True
    disconnected_data = np.hstack([disconnected_data, new_columns])

    with warnings.catch_warnings(record=True) as w:
        model = UMAP(
            n_neighbors=3,
            metric=metric,
            force_approximation_algorithm=force_approximation,
        ).fit(disconnected_data)
        assert len(w) >= 1  # at least one warning should be raised here
        # we can't guarantee the order that the warnings will be raised in so check them all.
        flag = 0
        if num_isolates == 1:
            warning_contains = "A few of your vertices"
        elif num_isolates > 1:
            warning_contains = "A large number of your vertices"
        for wn in w:
            flag += warning_contains in str(wn.message)

        isolated_vertices = disconnected_vertices(model)
        assert flag == 1, str(([wn.message for wn in w], isolated_vertices))
        # Check that the first isolate has no edges in our umap.graph_
        assert isolated_vertices[10] == True
        number_of_nan = np.sum(np.isnan(model.embedding_[isolated_vertices]))
        assert number_of_nan >= num_isolates * model.n_components


@pytest.mark.parametrize("force_approximation", [False, True])
def test_update_respects_disconnection_distance(force_approximation):
    rng = np.random.default_rng(12)
    original = rng.normal(scale=0.05, size=(30, 4)).astype(np.float32)
    new = rng.normal(loc=5, scale=0.05, size=(3, 4)).astype(np.float32)
    model = UMAP(
        n_neighbors=10,
        n_epochs=10,
        n_jobs=1,
        random_state=72,
        init="random",
        compatibility_layout=True,
        force_approximation_algorithm=force_approximation,
        nearest_neighbor_backend="pynndescent",
        disconnection_distance=1.0,
    ).fit(original)

    model.update(new)

    boundary = len(original)
    assert model.graph_.shape == (len(original) + len(new),) * 2
    assert model.graph_[:boundary, boundary:].nnz == 0
    assert model.graph_[boundary:, :boundary].nnz == 0
    assert model.graph_[:boundary, :boundary].nnz > 0
    assert model.graph_[boundary:, boundary:].nnz > 0


def test_disconnection_distance_keeps_sigma_finite():
    """A point whose k-nn list mixes kept and pruned neighbours must keep a finite
    sigma, so that its remaining edges are weighted by the usual kernel rather
    than all set to 1.0 (the pruned neighbours used to make the row mean, and
    hence the sigma floor, infinite)."""
    rng = np.random.RandomState(0)
    small = rng.normal(0, 0.3, (8, 5)).astype(np.float32)
    big = (rng.normal(0, 1.0, (300, 5)) + 10.0).astype(np.float32)
    data = np.vstack([small, big])
    for force_approximation in (False, True):
        model = UMAP(
            n_neighbors=15,
            disconnection_distance=5.0,
            random_state=42,
            force_approximation_algorithm=force_approximation,
        ).fit(data)
        assert np.all(np.isfinite(model._sigmas))
        rows = model.graph_.tocsr()[:8].toarray()
        # each small-cluster point keeps its 7 in-cluster edges; the nearest
        # neighbour (and reciprocal nearest neighbours) have strength 1, the
        # others are strictly weaker instead of all being 1.0
        assert np.all((rows > 0.0).sum(axis=1) == 7)
        assert np.all(rows[rows > 0.0] <= 1.0)
        assert np.all((rows == 1.0).sum(axis=1) < (rows > 0.0).sum(axis=1))
        assert np.all([row[row > 0.0].min() < 0.9 for row in rows])


@pytest.mark.parametrize("num_isolates", [1])
@pytest.mark.parametrize("sparse", [True, False])
def test_disconnected_data_precomputed(num_isolates, sparse):
    disconnected_data = np.random.choice(
        a=[False, True], size=(10, 20), p=[0.66, 1 - 0.66]
    )
    # Add some disconnected data for the corner case test
    disconnected_data = np.vstack(
        [disconnected_data, np.zeros((num_isolates, 20), dtype="bool")]
    )
    new_columns = np.zeros((num_isolates + 10, num_isolates), dtype="bool")
    for i in range(num_isolates):
        new_columns[10 + i, i] = True
    disconnected_data = np.hstack([disconnected_data, new_columns])
    dmat = pairwise_special_metric(disconnected_data)
    if sparse:
        dmat = csr_matrix(dmat)
    model = UMAP(n_neighbors=3, metric="precomputed", disconnection_distance=1).fit(
        dmat
    )

    # Check that the first isolate has no edges in our umap.graph_
    isolated_vertices = disconnected_vertices(model)
    assert isolated_vertices[10] == True
    number_of_nan = np.sum(np.isnan(model.embedding_[isolated_vertices]))
    assert number_of_nan >= num_isolates * model.n_components


# ---------------
# Umap Transform
# --------------


def test_bad_transform_data(nn_data):
    u = UMAP().fit([[1, 1, 1, 1]])
    with pytest.raises(ValueError):
        u.transform([[0, 0, 0, 0]])


# Transform Stability
# -------------------
def test_umap_transform_embedding_stability(iris, iris_subset_model, iris_selection):
    """Test that transforming data does not alter the learned embeddings

    Issue #217 describes how using transform to embed new data using a
    trained UMAP transformer causes the fitting embedding matrix to change
    in cases when the new data has the same number of rows as the original
    training data.
    """

    data = iris.data[iris_selection]
    fitter = iris_subset_model
    original_embedding = fitter.embedding_.copy()

    # The important point is that the new data has the same number of rows
    # as the original fit data
    new_data = np.random.random(data.shape)
    _ = fitter.transform(new_data)

    assert_array_equal(
        original_embedding,
        fitter.embedding_,
        "Transforming new data changed the original embeddings",
    )

    # Example from issue #217
    a = np.random.random((100, 10))
    b = np.random.random((100, 5))

    umap = UMAP(n_epochs=100)
    u1 = umap.fit_transform(a[:, :5])
    u1_orig = u1.copy()
    assert_array_equal(u1_orig, umap.embedding_)

    _ = umap.transform(b)
    assert_array_equal(u1_orig, umap.embedding_)


@pytest.mark.parametrize("approximate", [False, True])
@pytest.mark.parametrize("compatibility", [False, True])
def test_unique_transform_matches_deduplicated_fit(approximate, compatibility):
    data = np.random.RandomState(42).normal(size=(80, 4)).astype(np.float32)
    data = np.vstack([data[::-1], data[::3]])
    reference = np.unique(data, axis=0)
    options = dict(
        n_neighbors=5,
        n_epochs=12,
        random_state=42,
        init="random",
        n_jobs=1,
        force_approximation_algorithm=approximate,
        nearest_neighbor_backend="pynndescent",
        compatibility_layout=compatibility,
    )
    model = UMAP(unique=True, **options).fit(data)
    explicit = UMAP(**options).fit(reference)
    queries = data[:12] + 0.01
    np.testing.assert_allclose(model.transform(queries), explicit.transform(queries))
    model.n_epochs = 0
    np.testing.assert_array_equal(model.transform(data[:12]), model.embedding_[:12])
    model.transform_mode = explicit.transform_mode = "graph"
    np.testing.assert_allclose(
        model.transform(queries).toarray(), explicit.transform(queries).toarray()
    )


@pytest.mark.parametrize(
    "sparse, approximate", [(False, False), (False, True), (True, False)]
)
def test_unique_update_preserves_vertex_order(sparse, approximate):
    data = np.random.RandomState(42).normal(size=(80, 4)).astype(np.float32)
    original = np.vstack([data[::-1], data[::3]])
    batch = np.vstack([data[:3] + 0.01, data[0], data[0] + 0.01])
    wrap = csr_matrix if sparse else np.asarray
    model = UMAP(
        unique=True,
        n_neighbors=5,
        n_epochs=0,
        random_state=42,
        n_jobs=1,
        init="random",
        force_approximation_algorithm=approximate,
        nearest_neighbor_backend="pynndescent",
        compatibility_layout=True,
    ).fit(wrap(original))
    initial_order = model._unique_inverse_.copy()
    model.update(wrap(batch))
    assert model.graph_.shape == (83, 83)
    np.testing.assert_array_equal(
        model._unique_inverse_[: len(original)], initial_order
    )
    np.testing.assert_array_equal(model.embedding_[-5], model.embedding_[-1])
    np.testing.assert_array_equal(model.embedding_[-2], model.embedding_[79])
    np.testing.assert_allclose(
        model.transform(wrap(batch)), model.embedding_[-5:], atol=1e-5
    )
    before = model.embedding_.copy()
    model.update(wrap(batch))
    np.testing.assert_array_equal(model.embedding_[:-5], before)
    np.testing.assert_array_equal(model.embedding_[-5:], before[-5:])
    assert model.graph_.shape == (83, 83)
    assert model._raw_data.shape == (len(original) + 10, 4)


@pytest.mark.parametrize("compatibility", [True, False])
@pytest.mark.parametrize("approximate", [True, False])
@pytest.mark.parametrize("existing_outlier", [True, False])
def test_update_masks_only_isolated_points(
    compatibility, approximate, existing_outlier
):
    cluster = (
        np.random.RandomState(42).normal(scale=0.1, size=(80, 4)).astype(np.float32)
    )
    far = cluster[:1] + 100
    model = UMAP(
        n_epochs=12,
        n_neighbors=5,
        n_jobs=1,
        random_state=42,
        init="random",
        disconnection_distance=1.0,
        compatibility_layout=compatibility,
        force_approximation_algorithm=approximate,
        nearest_neighbor_backend="pynndescent",
    ).fit(np.vstack((cluster, far)) if existing_outlier else cluster)
    model.update(cluster[:1] if existing_outlier else far)
    isolated = disconnected_vertices(model)
    assert isolated.sum() == 1
    assert np.isfinite(model.embedding_[~isolated]).all()
    assert np.isnan(model.embedding_[isolated]).all()


@pytest.mark.parametrize("compatibility", [True, False])
def test_densmap_ignores_isolates_in_density_statistics(compatibility):
    data = np.random.RandomState(333).normal(scale=0.1, size=(100, 5)).astype(np.float32)
    data[80] += 100
    model = UMAP(
        n_epochs=40,
        n_neighbors=10,
        n_jobs=1,
        random_state=42,
        init="random",
        disconnection_distance=1.0,
        compatibility_layout=compatibility,
        densmap=True,
        output_dens=True,
    ).fit(data[:81])
    model.update(data[81:])
    isolated = disconnected_vertices(model)
    assert isolated.sum() == 1
    assert np.isnan(model.embedding_[isolated]).all()
    assert np.isfinite(model.embedding_[~isolated]).all()
    assert np.isfinite(model.rad_orig_[~isolated]).all()


@pytest.mark.parametrize("compatibility", [True, False])
def test_fully_disconnected_fit_can_reconnect_on_update(compatibility):
    data = np.arange(10, dtype=np.float32).reshape(-1, 1)
    model = UMAP(
        n_neighbors=3,
        n_epochs=10,
        random_state=42,
        n_jobs=1,
        disconnection_distance=0.5,
        compatibility_layout=compatibility,
    ).fit(data)
    assert np.isnan(model.embedding_).all()
    model.update(data + 0.1)
    assert np.isfinite(model.embedding_).all()


# -----------
# UMAP Update
# -----------
def test_umap_update(iris, iris_subset_model, iris_selection, iris_model):

    new_data = iris.data[~iris_selection]
    new_model = iris_subset_model
    new_model.update(new_data)

    comparison_graph = scipy.sparse.vstack(
        [iris_model.graph_[iris_selection], iris_model.graph_[~iris_selection]]
    )
    comparison_graph = scipy.sparse.hstack(
        [comparison_graph[:, iris_selection], comparison_graph[:, ~iris_selection]]
    )

    error = np.sum(np.abs((new_model.graph_ - comparison_graph).data))

    assert error < 2.10
    assert new_model.transform(new_model._raw_data.copy()) is new_model.embedding_


def test_umap_update_large(
    iris, iris_subset_model_large, iris_selection, iris_model_large
):

    new_data = iris.data[~iris_selection]
    new_model = iris_subset_model_large
    new_model.update(new_data)

    comparison_graph = scipy.sparse.vstack(
        [
            iris_model_large.graph_[iris_selection],
            iris_model_large.graph_[~iris_selection],
        ]
    )
    comparison_graph = scipy.sparse.hstack(
        [comparison_graph[:, iris_selection], comparison_graph[:, ~iris_selection]]
    )

    error = np.sum(np.abs((new_model.graph_ - comparison_graph).data))

    # Higher error tolerance based on approx nearest neighbors; the approximate
    # graphs vary with CPU and thread count (~1.6-3.1 observed, incl. ARM CI).
    assert error < 3.5


def test_init_update_averages_original_neighbors():
    init = np.zeros((4, 2), dtype=np.float32)
    init[0] = [0.0, 0.0]
    init[1] = [2.0, 4.0]
    # point 2 has two original neighbours, point 3 has none
    indices = np.array([[0, 1], [1, 0], [0, 1], [2, 3]])
    init_update(init, 2, indices)
    np.testing.assert_allclose(init[2], [1.0, 2.0])
    # no original neighbours: fall back to the centre of the original embedding
    np.testing.assert_allclose(init[3], [1.0, 2.0])


def test_init_update_skips_missing_neighbors():
    init = np.zeros((3, 2), dtype=np.float32)
    init[0] = [2.0, 4.0]
    init[1] = [6.0, 8.0]
    # -1 is a neighbour that was pruned (e.g. at infinite distance)
    init_update(init, 2, np.array([[0, 1], [1, 0], [-1, 0]]))
    np.testing.assert_allclose(init[2], [2.0, 4.0])


def test_umap_update_new_points_without_original_neighbors(iris):
    # https://github.com/lmcinnes/umap/issues/1075
    # some of the new (virginica) points only have new points as neighbours
    model = UMAP(n_epochs=20, random_state=0).fit(iris.data[:100])
    model.update(iris.data[100:])
    assert model.embedding_.shape == (150, 2)
    assert np.all(np.isfinite(model.embedding_))


@pytest.mark.parametrize("force_approximation_algorithm", [False, True])
def test_umap_update_densmap(iris, force_approximation_algorithm):
    # update() must recompute the graph distances used by densMAP and
    # output_dens for the enlarged dataset instead of reusing the ones from fit
    model = UMAP(
        n_epochs=20,
        densmap=True,
        output_dens=True,
        random_state=42,
        force_approximation_algorithm=force_approximation_algorithm,
    ).fit(iris.data[:100])
    model.update(iris.data[100:])
    assert model.embedding_.shape == (150, 2)
    assert model.graph_dists_.shape == (150, 150)
    assert model.rad_orig_.shape == (150,)
    assert model.rad_emb_.shape == (150,)
    assert np.all(np.isfinite(model.embedding_))
    assert np.all(np.isfinite(model.rad_orig_))
    assert np.all(np.isfinite(model.rad_emb_))


def test_umap_update_init_uses_graph_neighbors_with_ties(monkeypatch):
    # With duplicate points many neighbours tie at the k-th distance; the new
    # points must be initialised from the same neighbours the graph used.
    rng = np.random.default_rng(0)
    data = rng.normal(size=(300, 8)).astype(np.float32)
    data[100:130] = data[0]
    model = UMAP(n_neighbors=10, n_epochs=20, random_state=42).fit(data)

    captured = {}
    original_init_update = umap_module.init_update

    def recording_init_update(current_init, n_original_samples, indices):
        captured["indices"] = np.array(indices)
        return original_init_update(current_init, n_original_samples, indices)

    monkeypatch.setattr(umap_module, "init_update", recording_init_update)
    model.update(np.repeat(data[:1], 5, axis=0))

    for row in range(300, 305):
        assert set(captured["indices"][row]) == set(model.graph_[row].indices)


# -----------------
# UMAP Graph output
# -----------------
def test_umap_graph_layout():
    data, labels = make_blobs(n_samples=500, n_features=10, centers=5)
    model = UMAP(n_epochs=100, transform_mode="graph")
    graph = model.fit_transform(data)
    assert scipy.sparse.issparse(graph)
    nc, cl = scipy.sparse.csgraph.connected_components(graph)
    assert nc == 5

    new_graph = model.transform(data[:10] + np.random.normal(0.0, 0.1, size=(10, 10)))
    assert scipy.sparse.issparse(graph)
    assert new_graph.shape[0] == 10


# ------------------------
# Component layout options
# ------------------------


def test_component_layout_options(nn_data):
    dmat = pairwise_distances(nn_data[:1000])
    n_components = 5
    component_labels = np.repeat(np.arange(5), dmat.shape[0] // 5)
    single = component_layout(
        dmat,
        n_components,
        component_labels,
        2,
        None,
        metric="precomputed",
        metric_kwds={"linkage": "single"},
    )
    average = component_layout(
        dmat,
        n_components,
        component_labels,
        2,
        None,
        metric="precomputed",
        metric_kwds={"linkage": "average"},
    )
    complete = component_layout(
        dmat,
        n_components,
        component_labels,
        2,
        None,
        metric="precomputed",
        metric_kwds={"linkage": "complete"},
    )

    assert single.shape[0] == 5
    assert average.shape[0] == 5
    assert complete.shape[0] == 5

    assert not np.all(single == average)
    assert not np.all(single == complete)
    assert not np.all(average == complete)


@pytest.mark.parametrize("linkage", ["single", "complete"])
def test_component_layout_linkage_input_invariance(nn_data, linkage):
    dmat = pairwise_distances(nn_data[:300])
    n_components = 30
    component_labels = np.arange(dmat.shape[0]) % n_components
    # The same distances as sparse input, as np.matrix, and with samples
    # grouped by label.
    grouped = np.argsort(component_labels, kind="stable")
    inputs = [
        (dmat, component_labels),
        (csr_matrix(dmat), component_labels),
        (np.matrix(dmat), component_labels),
        (dmat[grouped][:, grouped], component_labels[grouped]),
    ]
    layouts = [
        component_layout(
            data,
            n_components,
            labels,
            2,
            np.random.RandomState(42),
            metric="precomputed",
            metric_kwds={"linkage": linkage},
        )
        for data, labels in inputs
    ]
    for layout in layouts[1:]:
        assert_array_equal(layouts[0], layout)


def test_component_layout_average_linkage_sparse_input_with_implicit_zeros(nn_data):
    dmat = pairwise_distances(nn_data[:300])
    n_components = 30
    component_labels = np.arange(dmat.shape[0]) % n_components
    dmat[dmat > np.median(dmat)] = 0.0
    layouts = [
        component_layout(
            data,
            n_components,
            component_labels,
            2,
            np.random.RandomState(42),
            metric="precomputed",
            metric_kwds={"linkage": "average"},
        )
        for data in (dmat, csr_matrix(dmat))
    ]
    np.testing.assert_allclose(layouts[0], layouts[1])


@pytest.fixture
def shared_smooth_knn_solver(monkeypatch):
    # Isolate the set-operation kernels from the per-mode sigma solvers.
    monkeypatch.setattr(
        umap_module,
        "_smooth_knn_dist_newton",
        umap_module._smooth_knn_dist_bisection,
    )


@pytest.mark.usefixtures("shared_smooth_knn_solver")
@pytest.mark.parametrize("set_op_mix_ratio", [1.0, 0.7, 0.5, 0.0])
def test_modern_fuzzy_set_operations_match_legacy(set_op_mix_ratio):
    data = np.random.RandomState(0).rand(200, 5).astype(np.float32)
    graphs = [
        umap_module.fuzzy_simplicial_set(
            data,
            10,
            0,
            "euclidean",
            set_op_mix_ratio=set_op_mix_ratio,
            compatibility_layout=compatibility_layout,
        )[0].tocsr()
        for compatibility_layout in (True, False)
    ]
    assert graphs[1].format == "csr"
    assert graphs[0].nnz == graphs[1].nnz
    # Pure union and intersection are bit-identical; mixtures may differ by
    # float32 rounding of the interpolation.
    tolerance = 0.0 if set_op_mix_ratio in (0.0, 1.0) else 1e-6
    assert abs(graphs[0] - graphs[1]).max() <= tolerance


@pytest.mark.usefixtures("shared_smooth_knn_solver")
def test_modern_fuzzy_set_operations_skip_missing_neighbors():
    knn_indices = np.array([[0, 1, -1], [1, 0, 2], [2, 1, -1]], dtype=np.int32)
    knn_dists = np.array(
        [[0.0, 1.0, np.inf], [0.0, 1.0, 2.0], [0.0, 2.0, np.inf]], dtype=np.float32
    )
    data = np.zeros((3, 2), dtype=np.float32)
    graphs = [
        umap_module.fuzzy_simplicial_set(
            data,
            3,
            0,
            "euclidean",
            knn_indices=knn_indices,
            knn_dists=knn_dists,
            compatibility_layout=compatibility_layout,
        )[0].tocsr()
        for compatibility_layout in (True, False)
    ]
    assert abs(graphs[0] - graphs[1]).max() == 0.0
    assert graphs[1].shape == (3, 3)


def test_fit_with_more_jobs_than_numba_threads():
    import numba

    data, _ = make_blobs(n_samples=100, n_features=4, centers=3, random_state=0)
    original_threads = numba.get_num_threads()
    embedding = UMAP(
        n_neighbors=10,
        n_epochs=10,
        n_jobs=numba.config.NUMBA_NUM_THREADS + 1,
        force_approximation_algorithm=True,
    ).fit_transform(data)

    assert embedding.shape == (100, 2)
    assert numba.get_num_threads() == original_threads


def _scipy_fuzzy_set_operation(graph, mix_ratio):
    # The scipy reference the parallel canonicalise/transpose replaced.
    graph = graph.tocsr()
    graph.sum_duplicates()
    graph.eliminate_zeros()
    graph.sort_indices()
    transpose = graph.transpose().tocsr()
    counts = umap_module._fuzzy_set_operation_counts(
        graph.indptr, graph.indices, transpose.indptr, transpose.indices, mix_ratio
    )
    indptr = np.zeros(graph.shape[0] + 1, dtype=np.int64)
    np.cumsum(counts, out=indptr[1:])
    indices, data = umap_module._fuzzy_set_operation_fill(
        graph.indptr,
        graph.indices,
        graph.data,
        transpose.indptr,
        transpose.indices,
        transpose.data,
        indptr,
        mix_ratio,
    )
    result = csr_matrix((data, indices, indptr), shape=graph.shape)
    result.eliminate_zeros()
    return result


@pytest.mark.parametrize("mix_ratio", [1.0, 0.5, 0.0])
@pytest.mark.parametrize("hubs", [False, True])
def test_fuzzy_set_operation_matches_scipy_reference(mix_ratio, hubs):
    rng = np.random.default_rng(int(hubs))
    n, k = 2000, 15
    # kNN-like rows: distinct columns, unsorted, some zero memberships
    columns = np.array([rng.choice(n, k, replace=False) for _ in range(n)])
    if hubs:
        columns[:, 0] = rng.integers(0, 10, n)  # a few columns with large in-degree
        columns = np.array([
            np.concatenate([[row[0]], rng.choice(np.setdiff1d(np.arange(n), row[:1]), k - 1, replace=False)])
            for row in columns
        ])
    values = rng.random((n, k)).astype(np.float32)
    values[rng.random((n, k)) < 0.1] = 0.0
    graph = csr_matrix(
        (values.ravel(), columns.ravel().astype(np.int32), np.arange(0, n * k + 1, k)),
        shape=(n, n),
    )
    expected = _scipy_fuzzy_set_operation(graph.copy(), mix_ratio)
    result = umap_module._fuzzy_set_operation(graph.copy(), mix_ratio)
    assert_array_equal(result.indptr, expected.indptr)
    assert_array_equal(result.indices, expected.indices)
    assert_array_equal(result.data, expected.data)
    assert result.indptr.dtype == expected.indptr.dtype
    assert result.indices.dtype == expected.indices.dtype


def test_fuzzy_set_operation_sums_duplicate_entries():
    graph = csr_matrix(
        (
            np.array([0.25, 0.5, 0.0, 0.125], dtype=np.float32),
            np.array([2, 1, 0, 1], dtype=np.int32),
            np.array([0, 4, 4, 4]),
        ),
        shape=(3, 3),
    )
    expected = _scipy_fuzzy_set_operation(graph.copy(), 1.0)
    result = umap_module._fuzzy_set_operation(graph.copy(), 1.0)
    assert_array_equal(result.toarray(), expected.toarray())


def test_float32_input_check_matches_scikit_learn():
    from sklearn.utils import check_array

    data = np.random.default_rng(0).random((300, 6)).astype(np.float32)
    assert umap_module._check_float32_input(data, True) is data
    for bad in (np.nan, np.inf, -np.inf):
        broken = data.copy()
        broken[17, 3] = bad
        with pytest.raises(ValueError) as ours:
            umap_module._check_float32_input(broken, True)
        with pytest.raises(ValueError) as theirs:
            check_array(broken, dtype=np.float32, order="C", ensure_all_finite=True)
        assert str(ours.value) == str(theirs.value)
        umap_module._check_float32_input(broken, False)
    with_nan = data.copy()
    with_nan[0, 0] = np.nan
    umap_module._check_float32_input(with_nan, "allow-nan")
    with_inf = data.copy()
    with_inf[0, 0] = np.inf
    with pytest.raises(ValueError):
        umap_module._check_float32_input(with_inf, "allow-nan")
    # Finite rows whose float32 sum would overflow are still accepted.
    umap_module._check_float32_input(np.full((3, 4), 3e38), True)


@pytest.mark.parametrize("compatibility_layout", [True, False])
def test_transform_ignores_disconnected_training_points(compatibility_layout):
    # The outlier is disconnected in fit, so its embedding is NaN. A new point
    # with the outlier among its neighbours should be placed from the others.
    rng = np.random.default_rng(0)
    blob = 0.3 * rng.normal(size=(300, 5))
    outlier = np.array([[5.0, 0.0, 0.0, 0.0, 0.0]])
    data = np.vstack([blob, outlier]).astype(np.float32)
    model = UMAP(
        n_neighbors=10,
        disconnection_distance=4.0,
        n_epochs=30,
        random_state=42,
        compatibility_layout=compatibility_layout,
    ).fit(data)
    assert np.isnan(model.embedding_[-1]).all()

    query = np.array([[3.0, 0.0, 0.0, 0.0, 0.0]], dtype=np.float32)
    assert np.argmin(np.linalg.norm(data - query, axis=1)) == len(data) - 1

    assert np.isfinite(model.transform(query)).all()


@pytest.fixture(scope="module")
def _simplicial_set_embedding_inputs():
    data, _ = make_blobs(n_samples=60, n_features=5, centers=3, random_state=0)
    data = data.astype(np.float32)
    dmat = pairwise_distances(data)
    graph, _, _ = umap_module.fuzzy_simplicial_set(
        dmat, 10, np.random.RandomState(0), "precomputed"
    )
    a, b = umap_module.find_ab_params(1.0, 0.1)
    return data, graph, a, b


def _embed_simplicial_set(inputs, init, random_state, parallel, n_epochs=10):
    data, graph, a, b = inputs
    embedding, _ = umap_module.simplicial_set_embedding(
        data,
        graph,
        2,
        1.0,
        a,
        b,
        1.0,
        5,
        n_epochs,
        init,
        random_state,
        "euclidean",
        {},
        False,
        {},
        False,
        parallel=parallel,
    )
    return embedding


@pytest.mark.parametrize("init", ["random", "spectral", "recursive"])
@pytest.mark.parametrize("parallel", [False, True])
def test_simplicial_set_embedding_accepts_none_and_int_random_state(
    _simplicial_set_embedding_inputs, init, parallel
):
    embedding_none = _embed_simplicial_set(
        _simplicial_set_embedding_inputs, init, None, parallel
    )
    assert embedding_none.shape == (60, 2)
    assert np.isfinite(embedding_none).all()

    embedding_int = _embed_simplicial_set(
        _simplicial_set_embedding_inputs, init, 42, parallel
    )
    assert embedding_int.shape == (60, 2)
    assert np.isfinite(embedding_int).all()

    if not parallel:
        embedding_rs = _embed_simplicial_set(
            _simplicial_set_embedding_inputs,
            init,
            np.random.RandomState(42),
            False,
        )
        np.testing.assert_array_equal(embedding_int, embedding_rs)


@pytest.mark.parametrize("parallel", [False, True])
def test_simplicial_set_embedding_forwards_parallel_with_random_state(
    _simplicial_set_embedding_inputs, monkeypatch, parallel
):
    captured = []
    original = umap_module.optimize_layout_euclidean

    def capture_layout(*args, **kwargs):
        captured.append(kwargs["parallel"])
        return original(*args, **kwargs)

    monkeypatch.setattr(umap_module, "optimize_layout_euclidean", capture_layout)

    _embed_simplicial_set(
        _simplicial_set_embedding_inputs,
        "random",
        np.random.RandomState(42),
        parallel,
        n_epochs=5,
    )

    assert captured == [parallel]
