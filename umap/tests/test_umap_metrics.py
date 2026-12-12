import numpy as np
import numba
import scipy.stats
from numpy.testing import (
    assert_allclose,
    assert_array_almost_equal,
    assert_array_equal,
)
import umap.distances as dist
import umap.sparse as spdist

import re
from sklearn.metrics import pairwise_distances
from sklearn.neighbors import BallTree
from sklearn import __version__ as sklearn_version_
from scipy.version import full_version as scipy_full_version_
import pytest

scipy_full_version = tuple(
    int(n)
    for n in re.findall(r"[0-9]+\.[0-9]+\.?[0-9]*", scipy_full_version_)[0].split(".")
)
sklearn_full_version = tuple(
    int(n)
    for n in re.findall(r"[0-9]+\.[0-9]+\.?[0-9]*", sklearn_version_)[0].split(".")
)
sokalmichener_reference = pytest.mark.skipif(
    scipy_full_version >= (1, 17),
    reason="sokalmichener was deprecated in SciPy 1.15 and removed in 1.17",
)


# ===================================================
#  Metrics Test cases
# ===================================================

# ----------------------------------
# Utility functions for Metric tests
# ----------------------------------


def run_test_metric(metric, test_data, dist_matrix, with_grad=False):
    """Core utility function to test target metric on test data"""
    if with_grad:
        dist_function = dist.named_distances_with_gradients[metric]
    else:
        dist_function = dist.named_distances[metric]
    sample_size = test_data.shape[0]
    test_matrix = [
        [dist_function(test_data[i], test_data[j]) for j in range(sample_size)]
        for i in range(sample_size)
    ]
    if with_grad:
        test_matrix = [d for pairs in test_matrix for d, grad in pairs]

    test_matrix = np.array(test_matrix).reshape(sample_size, sample_size)

    assert_array_almost_equal(
        test_matrix,
        dist_matrix,
        err_msg="Distances don't match " "for metric {}".format(metric),
    )


def spatial_check(metric, spatial_data, spatial_distances, with_grad=False):
    # Check that metric is supported for this test, otherwise, fail!
    assert metric in spatial_distances, f"{metric} not valid for spatial data"
    dist_matrix = pairwise_distances(spatial_data, metric=metric)
    # scipy is bad sometimes
    if metric == "braycurtis":
        dist_matrix[np.where(~np.isfinite(dist_matrix))] = 0.0

    if metric in ("cosine", "correlation"):
        dist_matrix[np.where(~np.isfinite(dist_matrix))] = 1.0
        # And because distance between all zero vectors should be zero
        dist_matrix[10, 11] = 0.0
        dist_matrix[11, 10] = 0.0

    run_test_metric(metric, spatial_data, dist_matrix, with_grad=with_grad)


def _reference_metric(metric):
    # scikit-learn 1.10 dropped "matching", which equals hamming on binary data
    return "hamming" if metric == "matching" else metric


def binary_check(metric, binary_data, binary_distances):
    # Check that metric is supported for this test, otherwise, fail!
    assert metric in binary_distances, f"{metric} not valid for binary data"
    dist_matrix = pairwise_distances(binary_data, metric=_reference_metric(metric))

    if metric in ("jaccard", "dice", "sokalsneath", "yule"):
        dist_matrix[np.where(~np.isfinite(dist_matrix))] = 0.0

    if metric in ("kulsinski", "russellrao"):
        dist_matrix[np.where(~np.isfinite(dist_matrix))] = 0.0
        # And because distance between all zero vectors should be zero
        dist_matrix[10, 11] = 0.0
        dist_matrix[11, 10] = 0.0

    run_test_metric(metric, binary_data, dist_matrix)


def run_test_sparse_metric(metric, sparse_test_data, dist_matrix):
    """Core utility function to run test of target metric on sparse data"""
    dist_function = spdist.sparse_named_distances[metric]
    if metric in spdist.sparse_need_n_features:
        test_matrix = np.array(
            [
                [
                    dist_function(
                        sparse_test_data[i].indices,
                        sparse_test_data[i].data,
                        sparse_test_data[j].indices,
                        sparse_test_data[j].data,
                        sparse_test_data.shape[1],
                    )
                    for j in range(sparse_test_data.shape[0])
                ]
                for i in range(sparse_test_data.shape[0])
            ]
        )
    else:
        test_matrix = np.array(
            [
                [
                    dist_function(
                        sparse_test_data[i].indices,
                        sparse_test_data[i].data,
                        sparse_test_data[j].indices,
                        sparse_test_data[j].data,
                    )
                    for j in range(sparse_test_data.shape[0])
                ]
                for i in range(sparse_test_data.shape[0])
            ]
        )
    assert_array_almost_equal(
        test_matrix,
        dist_matrix,
        err_msg="Sparse distances don't match " "for metric {}".format(metric),
    )


def sparse_spatial_check(metric, sparse_spatial_data):
    # Check that metric is supported for this test, otherwise, fail!
    assert (
        metric in spdist.sparse_named_distances
    ), f"{metric} not supported for sparse data"
    dist_matrix = pairwise_distances(
        np.asarray(sparse_spatial_data.todense()), metric=metric
    )

    if metric in ("braycurtis", "dice", "sokalsneath", "yule"):
        dist_matrix[np.where(~np.isfinite(dist_matrix))] = 0.0

    if metric in ("cosine", "correlation", "kulsinski", "russellrao"):
        dist_matrix[np.where(~np.isfinite(dist_matrix))] = 1.0
        # And because distance between all zero vectors should be zero
        dist_matrix[10, 11] = 0.0
        dist_matrix[11, 10] = 0.0

    run_test_sparse_metric(metric, sparse_spatial_data, dist_matrix)


def sparse_binary_check(metric, sparse_binary_data):
    # Check that metric is supported for this test, otherwise, fail!
    assert (
        metric in spdist.sparse_named_distances
    ), f"{metric} not supported for sparse data"
    dist_matrix = pairwise_distances(
        np.asarray(sparse_binary_data.todense()), metric=_reference_metric(metric)
    )
    if metric in ("jaccard", "dice", "sokalsneath", "yule"):
        dist_matrix[np.where(~np.isfinite(dist_matrix))] = 0.0

    if metric in ("kulsinski", "russellrao"):
        dist_matrix[np.where(~np.isfinite(dist_matrix))] = 1.0
        # And because distance between all zero vectors should be zero
        dist_matrix[10, 11] = 0.0
        dist_matrix[11, 10] = 0.0

    run_test_sparse_metric(metric, sparse_binary_data, dist_matrix)


# --------------------
# Spatial Metric Tests
# --------------------


def test_euclidean(spatial_data, spatial_distances):
    spatial_check("euclidean", spatial_data, spatial_distances)


def test_manhattan(spatial_data, spatial_distances):
    spatial_check("manhattan", spatial_data, spatial_distances)


def test_chebyshev(spatial_data, spatial_distances):
    spatial_check("chebyshev", spatial_data, spatial_distances)


def test_minkowski(spatial_data, spatial_distances):
    spatial_check("minkowski", spatial_data, spatial_distances)


def test_hamming(spatial_data, spatial_distances):
    spatial_check("hamming", spatial_data, spatial_distances)


def test_canberra(spatial_data, spatial_distances):
    spatial_check("canberra", spatial_data, spatial_distances)


def test_braycurtis(spatial_data, spatial_distances):
    spatial_check("braycurtis", spatial_data, spatial_distances)


def test_cosine(spatial_data, spatial_distances):
    spatial_check("cosine", spatial_data, spatial_distances)


def test_correlation(spatial_data, spatial_distances):
    spatial_check("correlation", spatial_data, spatial_distances)


# --------------------
# Binary Metric Tests
# --------------------


def test_jaccard(binary_data, binary_distances):
    binary_check("jaccard", binary_data, binary_distances)


def test_matching(binary_data, binary_distances):
    binary_check("matching", binary_data, binary_distances)


def test_dice(binary_data, binary_distances):
    binary_check("dice", binary_data, binary_distances)


@pytest.mark.skipif(
    scipy_full_version >= (1, 9), reason="deprecated in SciPy 1.9, removed in 1.11"
)
def test_kulsinski(binary_data, binary_distances):
    binary_check("kulsinski", binary_data, binary_distances)


def test_rogerstanimoto(binary_data, binary_distances):
    binary_check("rogerstanimoto", binary_data, binary_distances)


def test_russellrao(binary_data, binary_distances):
    binary_check("russellrao", binary_data, binary_distances)


@sokalmichener_reference
def test_sokalmichener(binary_data, binary_distances):
    binary_check("sokalmichener", binary_data, binary_distances)


def test_sokalsneath(binary_data, binary_distances):
    binary_check("sokalsneath", binary_data, binary_distances)


def test_yule(binary_data, binary_distances):
    binary_check("yule", binary_data, binary_distances)


# ---------------------------
# Sparse Spatial Metric Tests
# ---------------------------


@pytest.mark.parametrize("empty_on_left", [False, True])
def test_arr_union_copies_nonempty_input(empty_on_left):
    indices = np.array([0, 2], dtype=np.int32)
    empty = np.array([], dtype=np.int32)

    result = (
        spdist.arr_union(empty, indices)
        if empty_on_left
        else spdist.arr_union(indices, empty)
    )

    assert_array_equal(result, indices)
    assert result.dtype == indices.dtype
    assert not np.shares_memory(result, indices)


@pytest.mark.parametrize("empty_on_left", [False, True])
def test_sparse_sum_preserves_inputs_when_removing_zeros(empty_on_left):
    indices = np.array([0, 2], dtype=np.int32)
    data = np.array([0.0, 2.0], dtype=np.float32)
    empty_indices = np.array([], dtype=np.int32)
    empty_data = np.array([], dtype=np.float32)
    original_indices = indices.copy()
    original_data = data.copy()

    if empty_on_left:
        result_indices, result_data = spdist.sparse_sum(
            empty_indices, empty_data, indices, data
        )
    else:
        result_indices, result_data = spdist.sparse_sum(
            indices, data, empty_indices, empty_data
        )

    assert_array_equal(indices, original_indices)
    assert_array_equal(data, original_data)
    assert_array_equal(result_indices, np.array([2], dtype=np.int32))
    assert_array_equal(result_data, np.array([2.0], dtype=np.float32))


@pytest.mark.parametrize("empty_on_left", [False, True])
def test_sparse_euclidean_accepts_arrays_captured_by_custom_metric(empty_on_left):
    captured_indices = np.array([0, 2], dtype=np.int32)
    captured_data = np.array([0.0, 2.0], dtype=np.float32)
    empty_indices = np.array([], dtype=np.int32)
    empty_data = np.array([], dtype=np.float32)

    @numba.njit()
    def custom_metric(other_indices, other_data):
        if empty_on_left:
            return spdist.sparse_euclidean(
                other_indices, other_data, captured_indices, captured_data
            )
        return spdist.sparse_euclidean(
            captured_indices, captured_data, other_indices, other_data
        )

    assert custom_metric(empty_indices, empty_data) == 2.0
    assert_array_equal(captured_indices, np.array([0, 2], dtype=np.int32))


def test_sparse_euclidean(sparse_spatial_data):
    sparse_spatial_check("euclidean", sparse_spatial_data)


def test_sparse_manhattan(sparse_spatial_data):
    sparse_spatial_check("manhattan", sparse_spatial_data)


def test_sparse_chebyshev(sparse_spatial_data):
    sparse_spatial_check("chebyshev", sparse_spatial_data)


def test_sparse_minkowski(sparse_spatial_data):
    sparse_spatial_check("minkowski", sparse_spatial_data)


def test_sparse_hamming(sparse_spatial_data):
    sparse_spatial_check("hamming", sparse_spatial_data)


def test_sparse_canberra(sparse_spatial_data):
    sparse_spatial_check("canberra", sparse_spatial_data)


def test_sparse_cosine(sparse_spatial_data):
    sparse_spatial_check("cosine", sparse_spatial_data)


def test_sparse_correlation(sparse_spatial_data):
    sparse_spatial_check("correlation", sparse_spatial_data)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("explicit_zeros", [False, True])
@pytest.mark.parametrize(
    "x,y,expected",
    [
        pytest.param([1, 2, 0], [1, 3, 2], 0.5, id="shared-mean"),
        pytest.param([1, 2, 0], [2, 1, 0], 0.5, id="both-shared-means"),
        pytest.param(
            [1, 2, 0, 0, 2], [3, 0, 1, 0, 1], 1.0, id="implicit-zero-contribution"
        ),
        pytest.param([1, 2, 3], [3, 5, 1], 1.5, id="full-support"),
        pytest.param([1, 1, 1], [1, 2, 0], 1.0, id="constant-row"),
        pytest.param([2, 0, 0], [0, 3, 0], 1.5, id="disjoint-support"),
        pytest.param([0, 0, 0], [1, 2, 0], 1.0, id="empty-row"),
        pytest.param([0, 0, 0], [0, 0, 0], 0.0, id="both-empty"),
        pytest.param([1, 1, 1], [2, 2, 2], 0.0, id="both-constant"),
    ],
)
def test_sparse_correlation_with_centered_zeros(x, y, expected, explicit_zeros, dtype):
    x = np.array(x, dtype=dtype)
    y = np.array(y, dtype=dtype)
    ind1 = np.arange(x.size, dtype=np.int32)
    ind2 = np.arange(y.size, dtype=np.int32)
    if not explicit_zeros:
        ind1 = ind1[x != 0]
        ind2 = ind2[y != 0]
    data1, data2 = x[ind1], y[ind2]

    assert dist.correlation(x, y) == pytest.approx(expected, abs=1e-6)
    for args in (
        (ind1, data1, ind2, data2),
        (ind2, data2, ind1, data1),
    ):
        assert spdist.sparse_named_distances["correlation"](
            *args, x.size
        ) == pytest.approx(expected, abs=1e-6)


def test_sparse_braycurtis(sparse_spatial_data):
    sparse_spatial_check("braycurtis", sparse_spatial_data)


# ---------------------------
# Sparse Binary Metric Tests
# ---------------------------


def test_sparse_jaccard(sparse_binary_data):
    sparse_binary_check("jaccard", sparse_binary_data)


def test_sparse_matching(sparse_binary_data):
    sparse_binary_check("matching", sparse_binary_data)


def test_sparse_dice(sparse_binary_data):
    sparse_binary_check("dice", sparse_binary_data)


@pytest.mark.skipif(
    scipy_full_version >= (1, 9), reason="deprecated in SciPy 1.9, removed in 1.11"
)
def test_sparse_kulsinski(sparse_binary_data):
    sparse_binary_check("kulsinski", sparse_binary_data)


def test_sparse_rogerstanimoto(sparse_binary_data):
    sparse_binary_check("rogerstanimoto", sparse_binary_data)


def test_sparse_russellrao(sparse_binary_data):
    sparse_binary_check("russellrao", sparse_binary_data)


@sokalmichener_reference
def test_sparse_sokalmichener(sparse_binary_data):
    sparse_binary_check("sokalmichener", sparse_binary_data)


@pytest.mark.skipif(sklearn_full_version >= (1, 8), reason="Removed in sklearn 1.8")
def test_sparse_sokalsneath(sparse_binary_data):
    sparse_binary_check("sokalsneath", sparse_binary_data)


# --------------------------------
# Standardised/weighted Distances
# --------------------------------
def test_seuclidean(spatial_data):
    v = np.abs(np.random.randn(spatial_data.shape[1]))
    dist_matrix = pairwise_distances(spatial_data, metric="seuclidean", V=v)
    test_matrix = np.array(
        [
            [
                dist.standardised_euclidean(spatial_data[i], spatial_data[j], v)
                for j in range(spatial_data.shape[0])
            ]
            for i in range(spatial_data.shape[0])
        ]
    )
    assert_array_almost_equal(
        test_matrix,
        dist_matrix,
        err_msg="Distances don't match " "for metric seuclidean",
    )


@pytest.mark.skipif(
    scipy_full_version < (1, 8), reason="incorrect function in scipy<1.8"
)
def test_weighted_minkowski(spatial_data):
    v = np.abs(np.random.randn(spatial_data.shape[1]))
    dist_matrix = pairwise_distances(spatial_data, metric="minkowski", w=v, p=3)
    test_matrix = np.array(
        [
            [
                dist.weighted_minkowski(spatial_data[i], spatial_data[j], v, p=3)
                for j in range(spatial_data.shape[0])
            ]
            for i in range(spatial_data.shape[0])
        ]
    )
    assert_array_almost_equal(
        test_matrix,
        dist_matrix,
        err_msg="Distances don't match " "for metric weighted_minkowski",
    )


def test_mahalanobis(spatial_data):
    v = np.cov(np.transpose(spatial_data))
    dist_matrix = pairwise_distances(spatial_data, metric="mahalanobis", VI=v)
    test_matrix = np.array(
        [
            [
                dist.mahalanobis(spatial_data[i], spatial_data[j], v)
                for j in range(spatial_data.shape[0])
            ]
            for i in range(spatial_data.shape[0])
        ]
    )
    assert_array_almost_equal(
        test_matrix,
        dist_matrix,
        err_msg="Distances don't match " "for metric mahalanobis",
    )


def test_haversine(spatial_data):
    tree = BallTree(spatial_data[:, :2], metric="haversine")
    dist_matrix, _ = tree.query(spatial_data[:, :2], k=spatial_data.shape[0])
    test_matrix = np.array(
        [
            [
                dist.haversine(spatial_data[i, :2], spatial_data[j, :2])
                for j in range(spatial_data.shape[0])
            ]
            for i in range(spatial_data.shape[0])
        ]
    )
    test_matrix.sort(axis=1)
    assert_array_almost_equal(
        test_matrix,
        dist_matrix,
        err_msg="Distances don't match " "for metric haversine",
    )


def _spherical_angle(x, y):
    # Cartesian atan2 reference avoids the haversine arcsin endpoint.
    def unit_vector(point):
        latitude, longitude = np.asarray(point, dtype=np.float64)
        return np.array(
            [
                np.cos(latitude) * np.cos(longitude),
                np.cos(latitude) * np.sin(longitude),
                np.sin(latitude),
            ]
        )

    u, v = unit_vector(x), unit_vector(y)
    return np.arctan2(np.linalg.norm(np.cross(u, v)), np.dot(u, v))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize(
    "x,y",
    [
        ([-89, 15], [89, -165]),
        ([-85, 15], [85, -165]),
        ([-70, 15], [70, -165]),
        ([10, 20], [-10, 200]),
        ([-45, 0], [45, 180]),
        ([0, 0], [0, 180]),
        ([30, 10], [31, 12]),
        ([20, 20], [20, 20]),
    ],
)
def test_haversine_finite_at_antipodes(dtype, x, y):
    x, y = np.deg2rad(np.asarray([x, y], dtype=dtype))
    expected = _spherical_angle(x, y)
    atol = 1e-3 if dtype == np.float32 else 1e-7
    for first, second in [(x, y), (y, x)]:
        result = dist.haversine(first, second)
        assert np.isfinite(result)
        assert 0 <= result <= np.pi
        assert result == pytest.approx(expected, abs=atol)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_haversine_pairwise_antipodes(dtype):
    points = np.deg2rad(
        np.asarray(
            [[-89, 15], [89, -165], [-85, 15], [85, -165], [-70, 15], [70, -165]],
            dtype=dtype,
        )
    )
    expected = np.array([[_spherical_angle(x, y) for y in points] for x in points])
    result = dist.numba_aware_pairwise_distances(points, metric=dist.haversine)
    assert np.isfinite(result).all()
    np.testing.assert_allclose(
        result, expected, rtol=0, atol=1e-3 if dtype == np.float32 else 1e-7
    )


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_haversine_preserves_nan(dtype):
    result = dist.haversine(
        np.array([np.nan, 0], dtype=dtype), np.zeros(2, dtype=dtype)
    )
    assert np.isnan(result)


def test_hellinger(spatial_data):
    hellinger_data = np.abs(spatial_data[:-2].copy())
    hellinger_data = hellinger_data / hellinger_data.sum(axis=1)[:, np.newaxis]
    hellinger_data = np.sqrt(hellinger_data)
    dist_matrix = hellinger_data @ hellinger_data.T
    dist_matrix = 1.0 - dist_matrix
    dist_matrix = np.sqrt(dist_matrix)
    # Correct for nan handling
    dist_matrix[np.isnan(dist_matrix)] = 0.0

    test_matrix = dist.pairwise_special_metric(np.abs(spatial_data[:-2]))

    assert_array_almost_equal(
        test_matrix,
        dist_matrix,
        err_msg="Distances don't match " "for metric hellinger",
    )

    # Ensure ll_dirichlet runs
    test_matrix = dist.pairwise_special_metric(
        np.abs(spatial_data[:-2]), metric="ll_dirichlet"
    )
    assert (
        test_matrix is not None
    ), "Pairwise Special Metric with LL Dirichlet metric failed"


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_hellinger_proportional_inputs(dtype):
    x = np.array([1.0, 2.0], dtype=dtype)
    y = 2.0 * x
    distance = dist.hellinger(x, y)
    tolerance = float(np.sqrt(np.finfo(dtype).eps))

    assert np.isfinite(distance)
    assert distance == pytest.approx(0.0, abs=tolerance)
    assert distance == pytest.approx(dist.hellinger_grad(x, y)[0], abs=1e-6)
    np.testing.assert_allclose(
        dist.pairwise_special_metric(np.stack((x, y)), metric="hellinger"),
        np.zeros((2, 2)),
        atol=tolerance,
    )


def test_sparse_hellinger(sparse_spatial_data):
    dist_matrix = dist.pairwise_special_metric(
        np.abs(sparse_spatial_data[:-2].toarray())
    )
    test_matrix = np.array(
        [
            [
                spdist.sparse_hellinger(
                    np.abs(sparse_spatial_data[i]).indices,
                    np.abs(sparse_spatial_data[i]).data,
                    np.abs(sparse_spatial_data[j]).indices,
                    np.abs(sparse_spatial_data[j]).data,
                )
                for j in range(sparse_spatial_data.shape[0] - 2)
            ]
            for i in range(sparse_spatial_data.shape[0] - 2)
        ]
    )

    assert_array_almost_equal(
        test_matrix,
        dist_matrix,
        err_msg="Sparse distances don't match " "for metric hellinger",
        decimal=3,
    )

    # Ensure ll_dirichlet runs
    test_matrix = np.array(
        [
            [
                spdist.sparse_ll_dirichlet(
                    sparse_spatial_data[i].indices,
                    sparse_spatial_data[i].data,
                    sparse_spatial_data[j].indices,
                    sparse_spatial_data[j].data,
                )
                for j in range(sparse_spatial_data.shape[0])
            ]
            for i in range(sparse_spatial_data.shape[0])
        ]
    )
    assert (
        test_matrix is not None
    ), "Pairwise Special Metric with LL Dirichlet metric failed"


def test_grad_metrics_match_metrics(spatial_data, spatial_distances):
    for metric in dist.named_distances_with_gradients:
        if metric in spatial_distances:
            spatial_check(metric, spatial_data, spatial_distances, with_grad=True)

    # Handle the few special distances separately
    # SEuclidean
    v = np.abs(np.random.randn(spatial_data.shape[1]))
    dist_matrix = pairwise_distances(spatial_data, metric="seuclidean", V=v)
    test_matrix = np.array(
        [
            [
                dist.standardised_euclidean_grad(spatial_data[i], spatial_data[j], v)[0]
                for j in range(spatial_data.shape[0])
            ]
            for i in range(spatial_data.shape[0])
        ]
    )
    assert_array_almost_equal(
        test_matrix,
        dist_matrix,
        err_msg="Distances don't match " "for metric seuclidean",
    )

    if scipy_full_version >= (1, 8):
        # Weighted minkowski
        dist_matrix = pairwise_distances(spatial_data, metric="minkowski", w=v, p=3)
        test_matrix = np.array(
            [
                [
                    dist.weighted_minkowski_grad(
                        spatial_data[i], spatial_data[j], v, p=3
                    )[0]
                    for j in range(spatial_data.shape[0])
                ]
                for i in range(spatial_data.shape[0])
            ]
        )
        assert_array_almost_equal(
            test_matrix,
            dist_matrix,
            err_msg="Distances don't match " "for metric weighted_minkowski",
        )

    # Mahalanobis
    v = np.abs(np.random.randn(spatial_data.shape[1], spatial_data.shape[1]))
    dist_matrix = pairwise_distances(spatial_data, metric="mahalanobis", VI=v)
    test_matrix = np.array(
        [
            [
                dist.mahalanobis_grad(spatial_data[i], spatial_data[j], v)[0]
                for j in range(spatial_data.shape[0])
            ]
            for i in range(spatial_data.shape[0])
        ]
    )
    assert_array_almost_equal(
        test_matrix,
        dist_matrix,
        decimal=5,
        err_msg="Distances don't match " "for metric mahalanobis",
    )

    # Hellinger
    dist_matrix = dist.pairwise_special_metric(
        np.abs(spatial_data[:-2]), np.abs(spatial_data[:-2])
    )
    test_matrix = np.array(
        [
            [
                dist.hellinger_grad(np.abs(spatial_data[i]), np.abs(spatial_data[j]))[0]
                for j in range(spatial_data.shape[0] - 2)
            ]
            for i in range(spatial_data.shape[0] - 2)
        ]
    )
    assert_array_almost_equal(
        test_matrix,
        dist_matrix,
        err_msg="Distances don't match " "for metric hellinger",
    )


# --------------------
# String metric Tests (Levenshtein/edit distances)
# --------------------


@pytest.fixture(params=[dist.levenshtein, dist.levenshtein_myers_ascii])
def levenshtein_fn(request):
    return request.param


CORE_TESTS = [
    # Identical strings
    ("", "", 0),
    ("a", "a", 0),
    ("abc", "abc", 0),
    # Empty vs non-empty
    ("", "a", 1),
    ("a", "", 1),
    ("", "abc", 3),
    # Single edit operations
    ("a", "b", 1),  # substitution
    ("ab", "a", 1),  # deletion
    ("a", "ab", 1),  # insertion
    # Multiple edits
    ("kitten", "sitting", 3),
    ("flaw", "lawn", 2),
    ("gumbo", "gambol", 2),
    # Repeated characters
    ("aaaa", "aaa", 1),
    ("aaaa", "bbbb", 4),
    # Prefix / suffix changes
    ("abc", "zabc", 1),
    ("abc", "abcz", 1),
    ("abc", "zabcz", 2),
    # Mixed operations
    ("abcdef", "azced", 3),
    # Longer strings
    (
        "001122334455667788990a1b2c3d4e5f6g7h8i9j0k",
        "0112x231455667y78390a1b2uc3d4e5f6gvh4i9j0k",
        10,
    ),
]


@pytest.mark.parametrize("x,y,expected", CORE_TESTS)
def test_core_distances(levenshtein_fn, x, y, expected):
    assert levenshtein_fn(x, y) == float(expected)
    assert levenshtein_fn(y, x) == float(expected)


@pytest.mark.parametrize("x,y,expected", [("", "", 0), ("", "a", 1), ("", "abc", 3)])
def test_empty_strings_without_jit(levenshtein_fn, x, y, expected):
    # Compiled results for an empty string can depend on the platform (#1359),
    # while the plain Python version raises on a negative shift.
    assert levenshtein_fn.py_func(x, y) == float(expected)
    assert levenshtein_fn.py_func(y, x) == float(expected)


ASCII_TESTS = [
    ("\x00", "\x00", 0),  # NUL character
    ("\x7f", "\x7f", 0),  # DEL character
    ("\x00", "\x7f", 1),  # different ASCII extremes
    ("ABC", "abc", 3),  # case-sensitive
]


@pytest.mark.parametrize("x,y,expected", ASCII_TESTS)
def test_ascii_boundaries(levenshtein_fn, x, y, expected):
    assert levenshtein_fn(x, y) == float(expected)


def test_length_difference_guard(levenshtein_fn):
    x = "a" * 30
    y = "a"

    d = levenshtein_fn(x, y, max_distance=20)
    assert d == 20.0


def test_length_difference_guard_normalised(levenshtein_fn):
    x = "a" * 30
    y = "a"

    d = levenshtein_fn(x, y, max_distance=20, normalisation=10.0)
    assert d == 2.0


def test_max_dist_guard(levenshtein_fn):
    x = "a" * 25
    y = "b" * 25

    d = levenshtein_fn(x, y, max_distance=10)
    assert d == 10.0


def test_max_dist_guard_normalised(levenshtein_fn):
    x = "a" * 25
    y = "b" * 25

    d = levenshtein_fn(x, y, max_distance=10, normalisation=5.0)
    assert d == 2.0


@pytest.mark.parametrize("normalisation", [1.0, 2.5])
@pytest.mark.parametrize(
    "x,y,cutoff,expected",
    [
        ("ab", "ba", 1, 1),
        ("abc", "cab", 1, 1),
        ("x" * 62 + "ab", "x" * 62 + "ba", 1, 1),
        ("ab", "ba", 1.5, 1.5),
        ("ab", "ba", 2, 2),
        ("ab", "ba", 3, 2),
        ("ab", "ba", 0, 0),
    ],
)
def test_max_distance_caps_final_score(
    levenshtein_fn, x, y, cutoff, expected, normalisation
):
    # Each pair has true edit distance two, including the long Myers fallback.
    for first, second in [(x, y), (y, x)]:
        assert levenshtein_fn(
            first, second, normalisation=normalisation, max_distance=cutoff
        ) == pytest.approx(expected / normalisation)


def test_fallback_path(levenshtein_fn):
    x = "a" * 64
    y = "a" * 64

    d = levenshtein_fn(x, y)
    assert isinstance(d, float)
    assert d == 0.0


# --------------------
# Count metric Tests (Poisson model)
# --------------------


@pytest.mark.parametrize(
    "x,y",
    [(0, 1), (0, 2), (0, 5), (1, 4), (2, 3), (3, 7), (9, 12), (10, 11), (11, 15)],
)
def test_count_distance_sums_poisson_log_pmf(x, y):
    # The count distance from x to y is the sum of the Poisson log
    # probabilities of the counts x, ..., y - 1.
    poisson_lambda = 3.5
    expected = scipy.stats.poisson.logpmf(np.arange(x, y), poisson_lambda).sum()
    for a, b in ((x, y), (y, x)):
        assert_allclose(
            dist.count_distance(a, b, poisson_lambda=poisson_lambda),
            expected,
            rtol=1e-6,
            atol=1e-5,
        )


def test_count_params_finite_with_zero_counts():
    counts = np.array([0.0, 1.0, 2.0, 4.0, 7.0])
    params = dist.get_discrete_params(counts, "count")
    assert np.isfinite(params["normalisation"])
    assert params["normalisation"] != 0.0
    

def test_umap_metric_docs_cover_builtin_metrics_and_kwds():
    import pynndescent.distances as pynn_dist
    from umap import UMAP
    from umap.umap_ import fuzzy_simplicial_set

    builtin_metrics = [
        name for name in dist.named_distances if name not in dist.DISCRETE_METRICS
    ]
    shared_nn_metrics = [
        name for name in builtin_metrics if name in pynn_dist.named_distances
    ]
    umap_only_metrics = [
        name for name in builtin_metrics if name not in pynn_dist.named_distances
    ]

    for doc in (UMAP.__doc__, fuzzy_simplicial_set.__doc__):
        assert doc is not None
        assert "russelrao" not in doc
        assert "cityblock" not in doc

    for metric_name in builtin_metrics + ["precomputed"]:
        assert metric_name in UMAP.__doc__, f"{metric_name} missing from UMAP docstring"
    for kwarg in ("vinv", "sigma", "w", "p", "z", "cost", "max_iter", "regularization"):
        assert f"{kwarg}" in UMAP.__doc__, f"metric_kwds key {kwarg} missing from UMAP docstring"

    for metric_name in shared_nn_metrics + ["precomputed"]:
        assert (
            metric_name in fuzzy_simplicial_set.__doc__
        ), f"{metric_name} missing from fuzzy_simplicial_set docstring"
    for metric_name in umap_only_metrics:
        assert (
            f"* {metric_name}" not in fuzzy_simplicial_set.__doc__
        ), f"UMAP-only metric {metric_name} should not be listed as string bullet in fuzzy_simplicial_set"
    for kwarg in ("vinv", "sigma", "w", "p", "cost", "max_iter", "regularization"):
        assert (
            f"``{kwarg}``" in fuzzy_simplicial_set.__doc__
        ), f"metric_kwds key {kwarg} missing from fuzzy_simplicial_set docstring"
