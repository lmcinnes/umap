# ===============================
#  UMAP fit Parameters Validation
# ===============================

import warnings
import numpy as np
import scipy.sparse
from sklearn.metrics import pairwise_distances
import pytest
import numba
from umap import UMAP
import umap.umap_ as umap_module

# verify that we can import this; potentially for later use
import umap.validation

warnings.filterwarnings("ignore", category=UserWarning)


def test_umap_negative_op(nn_data):
    u = UMAP(set_op_mix_ratio=-1.0)
    with pytest.raises(ValueError):
        u.fit(nn_data)


def test_umap_too_large_op(nn_data):
    u = UMAP(set_op_mix_ratio=1.5)
    with pytest.raises(ValueError):
        u.fit(nn_data)


def test_umap_bad_too_large_min_dist(nn_data):
    u = UMAP(min_dist=2.0)
    # a RuntimeWarning about division by zero in a,b curve fitting is expected
    # caught and ignored for this test
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=RuntimeWarning)
        with pytest.raises(ValueError):
            u.fit(nn_data)


def test_umap_negative_min_dist(nn_data):
    u = UMAP(min_dist=-1)
    with pytest.raises(ValueError):
        u.fit(nn_data)


def test_umap_negative_n_components(nn_data):
    u = UMAP(n_components=-1)
    with pytest.raises(ValueError):
        u.fit(nn_data)


def test_umap_non_integer_n_components(nn_data):
    u = UMAP(n_components=1.5)
    with pytest.raises(ValueError):
        u.fit(nn_data)


def test_umap_too_small_n_neighbours(nn_data):
    u = UMAP(n_neighbors=0.5)
    with pytest.raises(ValueError):
        u.fit(nn_data)


def test_umap_negative_n_neighbours(nn_data):
    u = UMAP(n_neighbors=-1)
    with pytest.raises(ValueError):
        u.fit(nn_data)


def test_umap_bad_metric(nn_data):
    u = UMAP(metric=45)
    with pytest.raises(ValueError):
        u.fit(nn_data)


def test_umap_negative_learning_rate(nn_data):
    u = UMAP(learning_rate=-1.5)
    with pytest.raises(ValueError):
        u.fit(nn_data)


def test_umap_negative_repulsion(nn_data):
    u = UMAP(repulsion_strength=-0.5)
    with pytest.raises(ValueError):
        u.fit(nn_data)


def test_umap_negative_sample_rate(nn_data):
    u = UMAP(negative_sample_rate=-1)
    with pytest.raises(ValueError):
        u.fit(nn_data)


def test_umap_bad_init(nn_data):
    u = UMAP(init="foobar")
    with pytest.raises(ValueError):
        u.fit(nn_data)


@pytest.mark.parametrize("ratio", [1, 5, 3.0, "3", True])
def test_umap_bad_recursive_coarsening_ratio(nn_data, ratio):
    u = UMAP(recursive_coarsening_ratio=ratio)
    with pytest.raises(
        ValueError, match="recursive_coarsening_ratio must be one of 2, 3, or 4"
    ):
        u.fit(nn_data)


@pytest.mark.parametrize("ratio", [2, 3, 4, np.int64(3)])
def test_umap_accepts_recursive_coarsening_ratio(ratio):
    u = UMAP(recursive_coarsening_ratio=ratio)

    assert u.get_params()["recursive_coarsening_ratio"] == ratio


def test_umap_rejects_unknown_coarse_layout_weights(nn_data):
    u = UMAP(coarse_layout_weights="unknown")
    with pytest.raises(ValueError, match="coarse_layout_weights"):
        u.fit(nn_data)


def test_umap_rejects_non_boolean_coarsen_on_layout_weights(nn_data):
    u = UMAP(coarsen_on_layout_weights="yes")
    with pytest.raises(ValueError, match="coarsen_on_layout_weights"):
        u.fit(nn_data)


def test_rescale_embedding_per_axis_matches_existing_rule():
    embedding = np.random.RandomState(42).normal(size=(100, 2)).astype(np.float32)
    result = umap_module._rescale_embedding(embedding, 100, 8.0)
    expected = embedding - embedding.mean(axis=0)
    spread = np.quantile(expected, 0.95, axis=0) - np.quantile(expected, 0.05, axis=0)
    target = np.log10(100) * 3.0 * np.log2(9.0)
    expected *= (target / spread).astype(np.float32)

    assert np.allclose(result, expected)


def test_rescale_embedding_isotropic_preserves_aspect_ratio():
    embedding = np.random.RandomState(42).normal(size=(100, 2)).astype(np.float32)
    embedding[:, 1] *= 4.0
    result = umap_module._rescale_embedding(embedding, 100, 8.0, method="isotropic")
    before = np.quantile(embedding, 0.95, axis=0) - np.quantile(embedding, 0.05, axis=0)
    after = np.quantile(result, 0.95, axis=0) - np.quantile(result, 0.05, axis=0)

    assert after[1] / after[0] == pytest.approx(before[1] / before[0])


def test_rescale_embedding_graph_edge_sets_weighted_median_distance():
    embedding = np.array([[0.0, 0.0], [2.0, 0.0], [8.0, 0.0]], dtype=np.float32)
    graph = scipy.sparse.csr_matrix(
        np.array(
            [[0.0, 3.0, 0.0], [3.0, 0.0, 1.0], [0.0, 1.0, 0.0]],
            dtype=np.float32,
        )
    )
    result = umap_module._rescale_embedding(
        embedding, 3, 8.0, method="graph_edge", scale_factor=1.25, graph=graph
    )

    assert np.linalg.norm(result[0] - result[1]) == pytest.approx(1.25)


def test_rescale_embedding_graph_edge_handles_empty_graph():
    embedding = np.array([[0.0, 0.0], [2.0, 0.0]], dtype=np.float32)
    graph = scipy.sparse.csr_matrix((2, 2), dtype=np.float32)
    result = umap_module._rescale_embedding(
        embedding, 2, 8.0, method="graph_edge", graph=graph
    )

    assert np.allclose(result, embedding - embedding.mean(axis=0))


@pytest.mark.parametrize("method", ["balance", "per_axis", "isotropic", "graph_edge"])
def test_umap_accepts_initialization_rescaling(method):
    u = UMAP(init_rescale=method, init_scale_factor=1.25)

    assert u.get_params()["init_rescale"] == method
    assert u.get_params()["init_scale_factor"] == 1.25


@pytest.mark.parametrize("method", ["unknown", None, 1])
def test_umap_rejects_unknown_initialization_rescaling(nn_data, method):
    with pytest.raises(ValueError, match="init_rescale"):
        UMAP(init_rescale=method).fit(nn_data)


@pytest.mark.parametrize("factor", [0.0, -1.0, np.inf, np.nan, "1", True])
def test_umap_rejects_bad_initialization_scale_factor(nn_data, factor):
    with pytest.raises(ValueError, match="init_scale_factor"):
        UMAP(init_scale_factor=factor).fit(nn_data)


def test_umap_bad_numeric_init(nn_data):
    u = UMAP(init=42)
    with pytest.raises(ValueError):
        u.fit(nn_data)


def test_umap_bad_matrix_init(nn_data):
    u = UMAP(init=np.array([[0, 0, 0], [0, 0, 0]]))
    with pytest.raises(ValueError):
        u.fit(nn_data)


def test_umap_negative_n_epochs(nn_data):
    u = UMAP(n_epochs=-2)
    with pytest.raises(ValueError):
        u.fit(nn_data)


def test_umap_negative_target_n_neighbours(nn_data):
    u = UMAP(target_n_neighbors=1)
    with pytest.raises(ValueError):
        u.fit(nn_data)


def test_umap_bad_output_metric(nn_data):
    u = UMAP(output_metric="foobar")
    with pytest.raises(ValueError):
        u.fit(nn_data)
    u = UMAP(output_metric="precomputed")
    with pytest.raises(ValueError):
        u.fit(nn_data)
    u = UMAP(output_metric="hamming")
    with pytest.raises(ValueError):
        u.fit(nn_data)


def test_haversine_on_highd(nn_data):
    u = UMAP(metric="haversine")
    with pytest.raises(ValueError):
        u.fit(nn_data)


def test_umap_haversine_embed_to_highd(nn_data):
    u = UMAP(n_components=3, output_metric="haversine")
    with pytest.raises((ValueError, SystemError)):
        u.fit(nn_data)


def test_umap_too_many_neighbors_warns(nn_data):
    u = UMAP(a=1.2, b=1.75, n_neighbors=2000, n_epochs=11, init="random")
    u.fit(nn_data[:100,])
    assert u._a == 1.2
    assert u._b == 1.75


def test_densmap_lambda(nn_data):
    u = UMAP(densmap=True, dens_lambda=-1.0)
    with pytest.raises(ValueError):
        u.fit(nn_data)


def test_densmap_var_shift(nn_data):
    u = UMAP(densmap=True, dens_var_shift=-1.0)
    with pytest.raises(ValueError):
        u.fit(nn_data)


def test_densmap_frac(nn_data):
    u = UMAP(densmap=True, dens_frac=-1.0)
    with pytest.raises(ValueError):
        u.fit(nn_data)
    u = UMAP(densmap=True, dens_frac=2.0)
    with pytest.raises(ValueError):
        u.fit(nn_data)


def test_umap_unique_and_precomputed(nn_data):
    u = UMAP(metric="precomputed", unique=True)
    with pytest.raises(ValueError):
        u.fit(nn_data)


def test_densmap_bad_output_metric(nn_data):
    u = UMAP(densmap=True, output_metric="haversine")
    with pytest.raises(ValueError):
        u.fit(nn_data)


def test_umap_bad_n_components(nn_data):
    u = UMAP(n_components=2.3)
    with pytest.raises(ValueError):
        u.fit(nn_data)
    u = UMAP(n_components="23")
    with pytest.raises(ValueError):
        u.fit(nn_data)
    u = UMAP(n_components=np.float64(2.3))
    with pytest.raises(ValueError):
        u.fit(nn_data)


def test_umap_bad_metrics(nn_data):
    u = UMAP(metric="foobar")
    with pytest.raises(ValueError):
        u.fit(nn_data)
    u = UMAP(metric=2.75)
    with pytest.raises(ValueError):
        u.fit(nn_data)
    u = UMAP(output_metric="foobar")
    with pytest.raises(ValueError):
        u.fit(nn_data)
    u = UMAP(output_metric=2.75)
    with pytest.raises(ValueError):
        u.fit(nn_data)
    # u = UMAP(target_metric="foobar")
    # assert_raises(ValueError, u.fit, nn_data)
    # u = UMAP(target_metric=2.75)
    # assert_raises(ValueError, u.fit, nn_data)


def test_umap_bad_n_jobs(nn_data):
    u = UMAP(n_jobs=-2)
    with pytest.raises(ValueError):
        u.fit(nn_data)


def test_umap_bad_nearest_neighbor_backend(nn_data):
    u = UMAP(nearest_neighbor_backend="unknown")
    with pytest.raises(ValueError, match="nearest_neighbor_backend"):
        u.fit(nn_data)
    u = UMAP(n_jobs=0)
    with pytest.raises(ValueError):
        u.fit(nn_data)


def test_umap_custom_distance_w_grad(nn_data):
    @numba.njit()
    def dist1(x, y):
        return np.sum(np.abs(x - y))

    @numba.njit()
    def dist2(x, y):
        return np.sum(np.abs(x - y)), (x - y)

    u = UMAP(metric=dist1, n_epochs=11, compatibility_layout=True)
    with pytest.warns(UserWarning) as warnings:
        u.fit(nn_data[:10])
    assert len(warnings) >= 1

    u = UMAP(metric=dist2, n_epochs=11, compatibility_layout=True)
    with pytest.warns(UserWarning) as warnings:
        u.fit(nn_data[:10])
    assert len(warnings) <= 1


def test_umap_bad_output_metric_no_grad(nn_data):
    @numba.njit()
    def dist1(x, y):
        return np.sum(np.abs(x - y))

    u = UMAP(output_metric=dist1)
    with pytest.raises(ValueError):
        u.fit(nn_data)


def test_umap_bad_hellinger_data(nn_data):
    u = UMAP(metric="hellinger")
    with pytest.raises(ValueError):
        u.fit(-nn_data)


@pytest.mark.parametrize(
    "metric, metric_kwds",
    [
        ("mahalanobis", None),
        ("mahalanobis", {"vinv": np.eye(3)}),
        ("seuclidean", None),
        ("standardised_euclidean", {"sigma": np.ones(4)}),
        ("wminkowski", None),
        ("weighted_minkowski", None),
        ("weighted_minkowski", {"w": np.ones(3)}),
    ],
)
def test_umap_metric_kwds_bad_shape(nn_data, metric, metric_kwds):
    u = UMAP(metric=metric, metric_kwds=metric_kwds)
    with pytest.raises(ValueError, match="metric_kwds"):
        u.fit(nn_data)


@pytest.mark.parametrize(
    "name, dimensions",
    [
        ("spherical_gaussian_energy", 3),
        ("diagonal_gaussian_energy", 4),
        ("gaussian_energy", 5),
    ],
)
def test_gaussian_output_dimensions(nn_data, name, dimensions):
    for size in (dimensions - 1, dimensions + 1):
        with pytest.raises(ValueError, match=f"n_components={dimensions}"):
            UMAP(output_metric=name, n_components=size).fit(nn_data)
    metric = umap_module.dist.named_distances_with_gradients[name]
    _, gradient = metric(np.ones(dimensions), np.ones(dimensions))
    assert gradient.shape == (dimensions,)


def test_weighted_minkowski_output_and_target_dimensions(nn_data):
    with pytest.raises(ValueError, match="output_metric_kwds"):
        UMAP(n_components=3, output_metric="weighted_minkowski").fit(nn_data)
    with pytest.raises(ValueError, match="target_metric_kwds"):
        UMAP(target_metric="weighted_minkowski").fit(nn_data[:40], nn_data[:40, :3])


def test_umap_output_metric_kwds_bad_shape(nn_data):
    u = UMAP(n_components=3, output_metric="mahalanobis")
    with pytest.raises(ValueError, match="output_metric_kwds"):
        u.fit(nn_data)


def test_umap_metric_kwds_matching_shape(nn_data):
    vinv = np.linalg.inv(np.cov(nn_data, rowvar=False))
    u = UMAP(metric="mahalanobis", metric_kwds={"vinv": vinv}, n_epochs=11)
    assert np.all(np.isfinite(u.fit_transform(nn_data[:100])))
    # the 2-dimensional default still applies to 2-dimensional data
    u = UMAP(metric="mahalanobis", n_epochs=11)
    assert np.all(np.isfinite(u.fit_transform(nn_data[:100, :2])))


def test_umap_update_bad_params(nn_data):
    dmat = pairwise_distances(nn_data[:100])
    u = UMAP(metric="precomputed", n_epochs=11)
    u.fit(dmat)
    with pytest.raises(ValueError):
        u.update(dmat)

    u = UMAP(n_epochs=11)
    u.fit(nn_data[:100], y=np.repeat(np.arange(5), 20))
    with pytest.raises(ValueError):
        u.update(nn_data[100:200])


def test_umap_fit_data_and_targets_compliant():
    # x and y are required to be the same length
    u = UMAP()
    x = np.random.uniform(0, 1, (256, 10))
    y = np.random.randint(10, size=(257,))
    with pytest.raises(ValueError):
        u.fit(x, y)

    u = UMAP()
    x = np.random.uniform(0, 1, (256, 10))
    y = np.random.randint(10, size=(255,))
    with pytest.raises(ValueError):
        u.fit(x, y)

    u = UMAP()
    x = np.random.uniform(0, 1, (256, 10))
    with pytest.raises(ValueError):
        u.fit(x, [])


def test_umap_fit_instance_returned():
    # Test that fit returns a new UMAP instance

    # Passing both data and targets
    u = UMAP()
    x = np.random.uniform(0, 1, (256, 10))
    y = np.random.randint(10, size=(256,))
    res = u.fit(x, y)
    assert isinstance(res, UMAP)

    # Passing only data
    u = UMAP()
    x = np.random.uniform(0, 1, (256, 10))
    res = u.fit(x)
    assert isinstance(res, UMAP)


def test_umap_inverse_transform_fails_expectedly(sparse_spatial_data, nn_data):
    u = UMAP(n_epochs=11)
    u.fit(sparse_spatial_data[:100])
    with pytest.raises(ValueError):
        u.inverse_transform(u.embedding_[:10])
    u = UMAP(metric="dice", n_epochs=11)
    u.fit(nn_data[:100])
    with pytest.raises(ValueError):
        u.inverse_transform(u.embedding_[:10])


def test_umap_transform_before_fit_raises_not_fitted():
    # transform/inverse_transform before fit must raise sklearn's NotFittedError,
    # not a raw AttributeError about a private attribute.
    from sklearn.exceptions import NotFittedError

    data = np.random.RandomState(42).rand(10, 5)
    with pytest.raises(NotFittedError):
        UMAP().transform(data)
    with pytest.raises(NotFittedError):
        UMAP().inverse_transform(data[:, :2])
