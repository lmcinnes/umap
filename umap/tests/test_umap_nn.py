import pickle

import numpy as np
import pytest
from numpy.testing import assert_array_almost_equal
from scipy import sparse
from sklearn.neighbors import KDTree
from sklearn.preprocessing import normalize

from umap import distances as dist
from umap import UMAP
from umap import umap_ as umap_module
from umap.umap_ import (
    _rinnd_eligibility,
    nearest_neighbors,
    smooth_knn_dist,
)

# ===================================================
#  Nearest Neighbour Test cases
# ===================================================


# nearest_neighbours metric parameter validation
# -----------------------------------------------
def test_nn_bad_metric(nn_data):
    with pytest.raises(ValueError):
        nearest_neighbors(nn_data, 10, 42, {}, False, np.random)


def test_nn_bad_metric_sparse_data(sparse_nn_data):
    with pytest.raises(ValueError):
        nearest_neighbors(
            sparse_nn_data,
            10,
            "seuclidean",
            {},
            False,
            np.random,
        )


class FakeRINND:
    instances = []

    def __init__(self, data, n_neighbors, **kwargs):
        self.data = data.copy()
        self.kwargs = kwargs
        self.is_prepared = False
        n_samples = data.shape[0]
        offsets = np.arange(1, n_neighbors + 1)
        # Like RINND, the graph never lists a point as its own neighbor.
        self.neighbor_graph = (
            ((np.arange(n_samples)[:, None] + offsets) % n_samples).astype(np.int32),
            np.tile(offsets.astype(np.float32), (n_samples, 1)),
        )
        FakeRINND.instances.append(self)

    def prepare(self):
        self.is_prepared = True

    def query(self, data, k=10, epsilon=0.1):
        return (
            np.tile(np.arange(k, dtype=np.int32), (data.shape[0], 1)),
            np.full((data.shape[0], k), epsilon, dtype=np.float32),
        )


class FakeNNDescent:
    def __init__(self, data, n_neighbors, **kwargs):
        self.kwargs = kwargs
        self.neighbor_graph = (
            np.tile(np.arange(n_neighbors, dtype=np.int32), (data.shape[0], 1)),
            np.zeros((data.shape[0], n_neighbors), dtype=np.float32),
        )


@pytest.fixture
def fake_rinnd(monkeypatch):
    FakeRINND.instances = []
    monkeypatch.setattr(umap_module, "RINND", FakeRINND)
    monkeypatch.setattr(umap_module, "_HAVE_RINND", True)
    monkeypatch.setattr(umap_module, "_RINND_PARAMETERS", {"n_jobs"})
    monkeypatch.setattr(
        umap_module,
        "rinnd_named_distances",
        dict.fromkeys(umap_module.RINND_METRICS, True),
    )
    monkeypatch.setattr(umap_module, "NNDescent", FakeNNDescent)
    return FakeRINND


@pytest.mark.parametrize(
    "metric", ["euclidean", "manhattan", "cosine", "correlation", "jaccard"]
)
def test_rinnd_eligibility_accepts_verified_metrics(fake_rinnd, metric):
    data = np.asfortranarray(np.ones((32, 4), dtype=np.float32))

    eligible, reason = _rinnd_eligibility(data, 10, metric, {}, False)

    assert eligible
    assert reason is None


@pytest.mark.parametrize(
    ("kwargs", "reason"),
    [
        ({"metric": "dot"}, "metric"),
        ({"metric": "russellrao"}, "metric"),
        ({"metric": dist.euclidean}, "metric"),
        ({"metric_kwds": {"p": 2}}, "metric_kwds"),
        ({"compatibility_layout": True}, "compatibility_layout"),
        ({"n_neighbors": 1}, "n_neighbors"),
        ({"X": np.ones((32, 4), dtype=np.float64)}, "float32"),
    ],
)
def test_rinnd_eligibility_rejects_unsupported_parameters(fake_rinnd, kwargs, reason):
    params = {
        "X": np.ones((32, 4), dtype=np.float32),
        "n_neighbors": 10,
        "metric": "euclidean",
        "metric_kwds": {},
        "compatibility_layout": False,
    }
    params.update(kwargs)

    eligible, ineligible_reason = _rinnd_eligibility(**params)

    assert not eligible
    assert reason in ineligible_reason


def test_rinnd_eligibility_rejects_sparse_and_outdated_rinnd(
    fake_rinnd, monkeypatch, sparse_nn_data
):
    assert "sparse" in _rinnd_eligibility(sparse_nn_data, 10, "euclidean", {}, False)[1]

    monkeypatch.setattr(umap_module, "rinnd_named_distances", {"euclidean": True})
    data = np.ones((32, 4), dtype=np.float32)
    assert "installed RINND" in _rinnd_eligibility(data, 10, "cosine", {}, False)[1]

    monkeypatch.setattr(umap_module, "_HAVE_RINND", False)
    assert "0.3.1" in _rinnd_eligibility(data, 10, "euclidean", {}, False)[1]


@pytest.mark.parametrize(
    "width, metric, recent, progressive, handoff, single_pass_rounds",
    [
        (4, "euclidean", True, False, None, None),
        (50, "euclidean", True, True, True, None),
        (50, "euclidean", False, None, None, None),
        (64, "cosine", False, True, None, None),
        (511, "sqeuclidean", True, True, True, None),
        (512, "cosine", True, None, None, 2),
        (1024, "l2", True, None, None, 2),
        (1024, "euclidean", False, None, None, None),
        (512, "manhattan", True, None, None, None),
    ],
)
def test_rinnd_build_options(
    fake_rinnd, width, metric, recent, progressive, handoff, single_pass_rounds
):
    params = umap_module._RINND_PARAMETERS
    params.add("progressive_build")
    if recent:
        params.update(
            ("adaptive_handoff", "initial_single_pass_rounds", "degree_weighting")
        )
    data = np.ones((64, width), dtype=np.float32)
    for k, graph_only in ((15, False), (30, True)):
        nearest_neighbors(
            data,
            k,
            metric,
            {},
            metric == "cosine",
            42,
            nearest_neighbor_backend="rinnd",
            compatibility_layout=False,
            graph_only=graph_only,
        )
        options = fake_rinnd.instances[-1].kwargs
        assert options.get("progressive_build") is progressive
        assert options.get("adaptive_handoff") is handoff
        assert options.get("initial_single_pass_rounds") == single_pass_rounds
        assert options["graph_only"] is graph_only
        if handoff or single_pass_rounds:
            assert options["degree_weighting"]
            assert options["max_candidates"] == max(18, k)
            assert options["delta"] == 0.01
        else:
            assert "degree_weighting" not in options
            assert "delta" not in options
            assert options["max_candidates"] == int(1.5 * k)


def test_rinnd_sparse_auto_and_update(fake_rinnd):
    data = sparse.eye(umap_module.RINND_MIN_SAMPLES, dtype=np.float32, format="csr")

    def build(metric):
        return nearest_neighbors(
            data, 5, metric, {}, True, 42, compatibility_layout=False
        )[2]

    assert isinstance(build("cosine"), FakeNNDescent)
    umap_module._RINND_PARAMETERS.update(
        (
            "progressive_build",
            "adaptive_handoff",
            "initial_single_pass_rounds",
            "degree_weighting",
        )
    )
    for metric in ("jensen_shannon", "symmetric_kl"):
        assert isinstance(build(metric), FakeNNDescent)
    index = build("cosine")
    assert isinstance(index, umap_module._RINNDIndex)
    index.update(data[:2])
    assert index._raw_data.shape[0] == data.shape[0] + 2
    for native in fake_rinnd.instances:
        assert sparse.isspmatrix_csr(native.data)
        assert not {
            "normalize",
            "input_normalized",
            "progressive_build",
            "adaptive_handoff",
            "initial_single_pass_rounds",
            "degree_weighting",
            "delta",
        }.intersection(native.kwargs)


def test_nearest_neighbors_rinnd_honors_n_jobs_and_includes_self(fake_rinnd):
    data = np.arange(128, dtype=np.float32).reshape(32, 4) + 1.0
    original_data = data.copy()

    indices, dists, index = nearest_neighbors(
        data,
        5,
        "cosine",
        {},
        True,
        np.random.RandomState(42),
        n_jobs=3,
        nearest_neighbor_backend="rinnd",
        compatibility_layout=False,
    )
    built = fake_rinnd.instances[-1]

    np.testing.assert_array_equal(data, original_data)
    assert built.kwargs["n_jobs"] == 3
    assert built.kwargs["normalize"]
    assert "input_normalized" not in built.kwargs
    assert not built.kwargs["graph_only"]
    assert "progressive_build" not in built.kwargs
    assert "adaptive_handoff" not in built.kwargs
    assert built.neighbor_graph[0].shape == (32, 5)
    np.testing.assert_array_equal(indices[:, 0], np.arange(32))
    np.testing.assert_array_equal(indices[:, 1:], built.neighbor_graph[0][:, :4])
    np.testing.assert_array_equal(dists[:, 0], 0.0)
    assert indices.shape == dists.shape == (32, 5)
    assert index._angular_trees


@pytest.mark.parametrize("graph_only", [False, True])
def test_rinnd_delegates_cosine_normalization(fake_rinnd, graph_only):
    data = normalize(np.random.RandomState(0).normal(size=(32, 50))).astype(np.float32)
    nearest_neighbors(
        data,
        5,
        "cosine",
        {},
        True,
        42,
        nearest_neighbor_backend="rinnd",
        compatibility_layout=False,
        graph_only=graph_only,
    )

    options = fake_rinnd.instances[-1].kwargs
    assert options["normalize"]
    assert "input_normalized" not in options


def test_nearest_neighbors_graph_only_returns_no_index(fake_rinnd):
    data = np.ones((32, 4), dtype=np.float32)

    indices, _, index = nearest_neighbors(
        data,
        5,
        "euclidean",
        {},
        False,
        42,
        nearest_neighbor_backend="rinnd",
        compatibility_layout=False,
        graph_only=True,
    )

    assert index is None
    assert fake_rinnd.instances[-1].kwargs["graph_only"]
    assert "normalize" not in fake_rinnd.instances[-1].kwargs
    assert indices.shape == (32, 5)


def test_rinnd_index_pickles_without_rebuilding_until_queried(fake_rinnd):
    data = np.arange(128, dtype=np.float32).reshape(32, 4) + 1.0
    _, _, index = nearest_neighbors(
        data,
        5,
        "euclidean",
        {},
        False,
        42,
        nearest_neighbor_backend="rinnd",
        compatibility_layout=False,
    )
    n_builds = len(fake_rinnd.instances)

    restored = pickle.loads(pickle.dumps(index))

    assert len(fake_rinnd.instances) == n_builds
    np.testing.assert_array_equal(restored.neighbor_graph[0], index.neighbor_graph[0])
    indices, _ = restored.query(data[:3], 2, epsilon=0.25)
    assert len(fake_rinnd.instances) == n_builds + 1
    assert indices.shape == (3, 2)


def test_rinnd_index_prepare_delegates_and_rebuilds_after_unpickle(fake_rinnd):
    data = np.arange(128, dtype=np.float32).reshape(32, 4) + 1.0
    _, _, index = nearest_neighbors(
        data,
        5,
        "euclidean",
        {},
        False,
        42,
        nearest_neighbor_backend="rinnd",
        compatibility_layout=False,
    )

    assert not index._index.is_prepared
    index.prepare()
    assert index._index.is_prepared

    restored = pickle.loads(pickle.dumps(index))
    n_builds = len(fake_rinnd.instances)
    restored.prepare()

    assert len(fake_rinnd.instances) == n_builds + 1
    assert restored._index.is_prepared


def test_rinnd_index_update_rebuilds_with_appended_data(fake_rinnd):
    data = normalize(np.random.RandomState(0).normal(size=(32, 4))).astype(np.float32)
    _, _, index = nearest_neighbors(
        data,
        5,
        "cosine",
        {},
        True,
        42,
        nearest_neighbor_backend="rinnd",
        compatibility_layout=False,
    )

    index.update(4.0 * data[:4])

    assert index._raw_data.shape == (36, 4)
    assert index.neighbor_graph[0].shape == (36, 5)
    assert fake_rinnd.instances[-1].kwargs["normalize"]
    assert "input_normalized" not in fake_rinnd.instances[-1].kwargs
    assert not index._index.is_prepared


def test_nearest_neighbors_auto_selects_rinnd_by_size(fake_rinnd):
    small = np.ones((32, 4), dtype=np.float32)
    large = np.ones((umap_module.RINND_MIN_SAMPLES, 4), dtype=np.float32)

    _, _, small_index = nearest_neighbors(
        small, 5, "euclidean", {}, False, 42, compatibility_layout=False
    )
    _, _, large_index = nearest_neighbors(
        large, 5, "euclidean", {}, False, 42, n_jobs=2, compatibility_layout=False
    )

    assert isinstance(small_index, FakeNNDescent)
    assert isinstance(large_index, umap_module._RINNDIndex)
    assert fake_rinnd.instances[-1].kwargs["n_jobs"] == 2


def test_nearest_neighbors_forced_rinnd_reports_unsupported_parameter(fake_rinnd):
    data = np.ones((32, 4), dtype=np.float32)

    with pytest.raises(ValueError, match="metric_kwds"):
        nearest_neighbors(
            data,
            5,
            "euclidean",
            {"p": 2},
            False,
            42,
            nearest_neighbor_backend="rinnd",
            compatibility_layout=False,
        )


def test_nearest_neighbors_explicit_pynndescent(fake_rinnd):
    large = np.ones((umap_module.RINND_MIN_SAMPLES, 4), dtype=np.float32)

    _, _, index = nearest_neighbors(
        large,
        5,
        "euclidean",
        {},
        False,
        42,
        nearest_neighbor_backend="pynndescent",
        compatibility_layout=False,
    )

    assert isinstance(index, FakeNNDescent)
    assert not fake_rinnd.instances


@pytest.mark.skipif(not umap_module._HAVE_RINND, reason="requires RINND >= 0.3.1")
@pytest.mark.parametrize(
    "metric, width",
    [("euclidean", 50), ("cosine", 8), ("cosine", 512), ("euclidean", 1024)],
)
def test_real_rinnd_graph_matches_pynndescent_layout(metric, width):
    rng = np.random.RandomState(0)
    data = rng.normal(size=(600, 8))
    if width != 8:
        data = data @ rng.normal(size=(8, width))
    data = data.astype(np.float32)

    indices, dists, index = nearest_neighbors(
        data,
        10,
        metric,
        {},
        metric == "cosine",
        42,
        n_jobs=2,
        nearest_neighbor_backend="rinnd",
        compatibility_layout=False,
    )
    graph_indices, _, graph_index = nearest_neighbors(
        data,
        10,
        metric,
        {},
        metric == "cosine",
        42,
        n_jobs=2,
        nearest_neighbor_backend="rinnd",
        compatibility_layout=False,
        graph_only=True,
    )

    np.testing.assert_array_equal(indices[:, 0], np.arange(600))
    np.testing.assert_array_equal(dists[:, 0], 0.0)
    assert np.all(np.diff(dists, axis=1) >= 0)
    assert graph_index is None
    assert graph_indices.shape == indices.shape
    query_indices, _ = index.query(data[:5], 3)
    np.testing.assert_array_equal(query_indices[:, 0], np.arange(5))


@pytest.mark.skipif(not umap_module._HAVE_RINND, reason="requires RINND >= 0.3.1")
@pytest.mark.parametrize("graph_only", [False, True])
def test_real_rinnd_cosine_normalizes_nearly_unit_rows(graph_only):
    unit = normalize(np.random.RandomState(42).uniform(size=(300, 50))).astype(
        np.float32
    )
    # The former tolerance on squared norms misclassified these rows as unit length.
    data = unit * np.float32(0.9996)
    indices, dists, _ = nearest_neighbors(
        data,
        15,
        "cosine",
        {},
        True,
        42,
        n_jobs=2,
        nearest_neighbor_backend="rinnd",
        compatibility_layout=False,
        graph_only=graph_only,
    )
    expected = 1 - np.einsum("ij,ikj->ik", unit, unit[indices])
    np.testing.assert_allclose(dists, expected, atol=2e-6)
    np.testing.assert_array_equal(data, unit * np.float32(0.9996))


@pytest.mark.skipif(
    "adaptive_handoff" not in umap_module._RINND_PARAMETERS,
    reason="requires RINND with sparse support",
)
@pytest.mark.parametrize("metric", ["euclidean", "cosine"])
def test_real_rinnd_sparse_graph_and_transform(sparse_nn_data, metric):
    data = sparse_nn_data[:320].astype(np.float32)
    model = UMAP(
        metric=metric,
        n_neighbors=10,
        n_jobs=2,
        random_state=42,
        force_approximation_algorithm=True,
        nearest_neighbor_backend="rinnd",
        compatibility_layout=False,
        transform_mode="graph",
    ).fit(data[:300])
    indices, dists = model._knn_search_index.neighbor_graph
    np.testing.assert_array_equal(indices[:, 0], np.arange(300))
    np.testing.assert_array_equal(dists[:, 0], 0.0)
    rows = data[:300].toarray()
    if metric == "cosine":
        rows = normalize(rows)
        expected = 1 - (rows[:, None, :] * rows[indices]).sum(axis=2)
    else:
        expected = np.linalg.norm(rows[:, None, :] - rows[indices], axis=2)
    np.testing.assert_allclose(dists, expected, atol=1e-5)
    reloaded = pickle.loads(pickle.dumps(model))
    transformed = reloaded.transform(data[300:])
    assert transformed.shape == (20, 300)
    assert np.all(transformed.getnnz(axis=1) > 0)


@pytest.mark.skipif(not umap_module._HAVE_RINND, reason="requires RINND >= 0.3.1")
def test_real_rinnd_prepares_lazily_and_update_skips_prepare(monkeypatch):
    data = np.random.RandomState(0).normal(size=(300, 8)).astype(np.float32)
    model = UMAP(
        n_neighbors=10,
        n_epochs=10,
        force_approximation_algorithm=True,
        nearest_neighbor_backend="rinnd",
        compatibility_layout=False,
    ).fit(data[:250])
    index = model._knn_search_index

    assert not index._index.is_prepared
    index.prepare()
    assert index._index.is_prepared

    def fail_prepare(self):
        raise AssertionError("RINND indexes are rebuilt, so update must not prepare")

    monkeypatch.setattr(umap_module._RINNDIndex, "prepare", fail_prepare)
    model.update(data[250:])

    assert model.embedding_.shape == (300, 2)
    assert not model._knn_search_index._index.is_prepared


# -------------------------------------------------
#  Utility functions for Nearest Neighbour
# -------------------------------------------------


def knn(indices, nn_data):  # pragma: no cover
    tree = KDTree(nn_data)
    true_indices = tree.query(nn_data, 10, return_distance=False)
    num_correct = 0.0
    for i in range(nn_data.shape[0]):
        num_correct += np.sum(np.isin(true_indices[i], indices[i]))
    return num_correct / (nn_data.shape[0] * 10)


def smooth_knn(nn_data, local_connectivity=1.0, compatibility_layout=True):
    knn_indices, knn_dists, _ = nearest_neighbors(
        nn_data, 10, "euclidean", {}, False, np.random
    )
    sigmas, rhos = smooth_knn_dist(
        knn_dists,
        10.0,
        local_connectivity=local_connectivity,
        compatibility_layout=compatibility_layout,
    )
    shifted_dists = knn_dists - rhos[:, np.newaxis]
    shifted_dists[shifted_dists < 0.0] = 0.0
    vals = np.exp(-(shifted_dists / sigmas[:, np.newaxis]))
    norms = np.sum(vals, axis=1)
    return norms


NN_ACCURACY_CASES = [
    pytest.param(True, "pynndescent", id="compatibility"),
    pytest.param(False, "pynndescent", id="modern-pynndescent"),
    pytest.param(
        False,
        "rinnd",
        id="modern-rinnd",
        marks=pytest.mark.skipif(
            not umap_module._HAVE_RINND, reason="requires RINND >= 0.3.1"
        ),
    ),
]


@pytest.mark.parametrize("compatibility_layout, backend", NN_ACCURACY_CASES)
@pytest.mark.parametrize("metric", ["euclidean", "cosine"])
def test_nn_descent_neighbor_accuracy(nn_data, compatibility_layout, backend, metric):
    data = nn_data.astype(np.float32)
    knn_indices, _, _ = nearest_neighbors(
        data,
        10,
        metric,
        {},
        metric == "cosine",
        np.random.RandomState(0),
        compatibility_layout=compatibility_layout,
        nearest_neighbor_backend=backend,
    )
    reference = normalize(data) if metric == "cosine" else data
    assert knn(knn_indices, reference) >= 0.95


@pytest.mark.parametrize("compatibility_layout", [True, False])
@pytest.mark.parametrize("metric", ["euclidean", "cosine"])
def test_sparse_nn_descent_neighbor_accuracy(
    sparse_nn_data, compatibility_layout, metric
):
    knn_indices, _, _ = nearest_neighbors(
        sparse_nn_data,
        20,
        metric,
        {},
        metric == "cosine",
        np.random.RandomState(0),
        compatibility_layout=compatibility_layout,
    )
    reference = sparse_nn_data.toarray()
    if metric == "cosine":
        reference = normalize(reference)
    assert knn(knn_indices, reference) >= 0.9


def test_nn_descent_neighbor_accuracy_callable_metric(nn_data):
    knn_indices, _, _ = nearest_neighbors(
        nn_data,
        10,
        dist.euclidean,
        {},
        False,
        np.random.RandomState(0),
    )
    assert knn(knn_indices, nn_data) >= 0.95


@pytest.mark.parametrize("compatibility_layout", [True, False])
def test_smooth_knn_dist_l1norms(nn_data, compatibility_layout):
    norms = smooth_knn(nn_data, compatibility_layout=compatibility_layout)
    assert_array_almost_equal(
        norms,
        1.0 + np.log2(10) * np.ones(norms.shape[0]),
        decimal=3,
        err_msg="Smooth knn-dists does not give expected" "norms",
    )


@pytest.mark.parametrize("compatibility_layout", [True, False])
def test_smooth_knn_dist_l1norms_w_connectivity(nn_data, compatibility_layout):
    norms = smooth_knn(
        nn_data, local_connectivity=1.75, compatibility_layout=compatibility_layout
    )
    assert_array_almost_equal(
        norms,
        1.0 + np.log2(10) * np.ones(norms.shape[0]),
        decimal=3,
        err_msg="Smooth knn-dists does not give expected"
        "norms for local_connectivity=1.75",
    )


@pytest.mark.parametrize("compatibility_layout", [True, False])
def test_smooth_knn_dist_disconnected_neighbors(compatibility_layout):
    """Neighbours pruned by disconnection_distance carry an inf distance. They
    must not enter the MIN_K_DIST_SCALE floor (np.mean of a row with inf is
    inf), which previously made sigma inf and every remaining edge of such a
    point a membership strength of exactly 1.0."""
    rng = np.random.RandomState(0)
    k = 10
    dists = np.sort(rng.uniform(0.5, 2.0, size=(20, k)), axis=1).astype(np.float32)
    dists[:, 0] = 0.0  # self
    dists[:10, 7:] = np.inf  # three pruned neighbours in the first ten rows
    sigmas, rhos = smooth_knn_dist(
        dists, float(k), compatibility_layout=compatibility_layout
    )
    assert np.all(np.isfinite(sigmas)), "sigma is inf for rows with pruned neighbours"
    # rho is still the distance to the nearest (finite) neighbour
    assert_array_almost_equal(rhos, dists[:, 1])
    # the kernel over the finite non-self neighbours still sums to log2(k)
    shifted = dists[:, 1:] - rhos[:, np.newaxis]
    shifted[shifted < 0.0] = 0.0
    vals = np.exp(-(shifted / sigmas[:, np.newaxis]))
    vals[~np.isfinite(dists[:, 1:])] = 0.0
    assert_array_almost_equal(
        np.sum(vals, axis=1),
        np.log2(k) * np.ones(dists.shape[0]),
        decimal=3,
        err_msg="Smooth knn-dists does not give expected norms with pruned neighbours",
    )
    # and the finite rows are untouched by the change
    sigmas_finite, rhos_finite = smooth_knn_dist(
        dists[10:], float(k), compatibility_layout=compatibility_layout
    )
    assert_array_almost_equal(sigmas[10:], sigmas_finite, decimal=5)


@pytest.mark.parametrize("error", [TypeError, ValueError])
def test_auto_backend_falls_back_when_rinnd_rejects_parameters(
    fake_rinnd, monkeypatch, error
):
    def reject(*args, **kwargs):
        raise error("unsupported option")

    monkeypatch.setattr(umap_module, "RINND", reject)
    large = np.ones((umap_module.RINND_MIN_SAMPLES, 4), dtype=np.float32)

    _, _, index = nearest_neighbors(
        large, 5, "euclidean", {}, False, 42, compatibility_layout=False
    )

    assert isinstance(index, FakeNNDescent)


def test_forced_rinnd_reports_rejected_parameters(fake_rinnd, monkeypatch):
    def reject(*args, **kwargs):
        raise TypeError("unsupported option")

    monkeypatch.setattr(umap_module, "RINND", reject)
    with pytest.raises(ValueError, match="RINND backend rejected"):
        nearest_neighbors(
            np.ones((32, 4), dtype=np.float32),
            5,
            "euclidean",
            {},
            False,
            42,
            nearest_neighbor_backend="rinnd",
            compatibility_layout=False,
        )


def test_forced_rinnd_with_compatibility_layout_explains_fix(fake_rinnd):
    with pytest.raises(ValueError, match="compatibility_layout=False"):
        nearest_neighbors(
            np.ones((32, 4), dtype=np.float32),
            5,
            "euclidean",
            {},
            False,
            42,
            nearest_neighbor_backend="rinnd",
            compatibility_layout=True,
        )


def test_rinnd_index_query_without_rinnd_raises(fake_rinnd, monkeypatch):
    data = np.arange(128, dtype=np.float32).reshape(32, 4) + 1.0
    _, _, index = nearest_neighbors(
        data,
        5,
        "euclidean",
        {},
        False,
        42,
        nearest_neighbor_backend="rinnd",
        compatibility_layout=False,
    )
    restored = pickle.loads(pickle.dumps(index))
    monkeypatch.setattr(umap_module, "_HAVE_RINND", False)
    with pytest.raises(ImportError, match="RINND"):
        restored.query(data[:2], 2)


@pytest.mark.parametrize(
    "kwargs, expected",
    [
        (dict(compatibility_layout=True), "0.5.x settings"),
        (
            dict(compatibility_layout=False, nearest_neighbor_backend="pynndescent"),
            "nearest_neighbor_backend='pynndescent'",
        ),
    ],
)
def test_verbose_reports_nearest_neighbor_backend(capsys, kwargs, expected):
    data = np.random.RandomState(0).normal(size=(200, 4)).astype(np.float32)
    nearest_neighbors(data, 5, "euclidean", {}, False, 42, verbose=True, **kwargs)
    output = capsys.readouterr().out
    assert "Using PyNNDescent" in output
    assert expected in output


def test_verbose_reports_rinnd_backend(fake_rinnd, capsys):
    data = np.ones((32, 4), dtype=np.float32)
    nearest_neighbors(
        data,
        5,
        "euclidean",
        {},
        False,
        42,
        verbose=True,
        nearest_neighbor_backend="rinnd",
        compatibility_layout=False,
    )
    assert "Using RINND" in capsys.readouterr().out


@pytest.mark.parametrize("compatibility_layout", [True, False])
def test_smooth_knn_dist_zero_connectivity_without_positive_neighbors(
    compatibility_layout,
):
    distances = np.array([[0, 0, 0], [np.inf, np.inf, np.inf]], dtype=np.float32)
    kernel = (
        umap_module._smooth_knn_dist_bisection
        if compatibility_layout
        else umap_module._smooth_knn_dist_newton
    )
    # Python indexing also checks bounds when Numba bounds checks are disabled.
    for implementation in (kernel.py_func, kernel):
        sigma, rho = implementation(distances, 3.0, 64, 0.0, 1.0)
        np.testing.assert_array_equal(rho, [0, 0])
        assert np.isfinite(sigma).all()
