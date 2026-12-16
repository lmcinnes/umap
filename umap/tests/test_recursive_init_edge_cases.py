"""Edge cases and helper-level tests for recursive (label propagation) init."""

import numpy as np
import pytest
import scipy.sparse
from sklearn.datasets import make_blobs

from umap import UMAP
from umap import label_prop
from umap.init_balance import pressure_over_tension
from umap.umap_ import fuzzy_simplicial_set

_COARSE_LAYOUT = label_prop.optimize_layout_euclidean_coarse


def _fit(data, **kwargs):
    kwargs.setdefault("n_epochs", 30)
    kwargs.setdefault("random_state", 0)
    return UMAP(compatibility_layout=False, init="recursive", **kwargs).fit_transform(
        data
    )


@pytest.fixture(scope="module")
def multi_level_blobs():
    # Large enough (> base_init_threshold=1024 at two levels) to recurse.
    data, _ = make_blobs(6000, n_features=10, centers=8, random_state=0)
    return data.astype(np.float32)


@pytest.mark.slow
@pytest.mark.parametrize("ratio", [2, 3, 4])
@pytest.mark.parametrize("weights", ["transition", "fuzzy_union"])
def test_multi_level_recursive_init(multi_level_blobs, ratio, weights):
    embedding = _fit(
        multi_level_blobs,
        recursive_coarsening_ratio=ratio,
        coarse_layout_weights=weights,
    )
    assert embedding.shape == (multi_level_blobs.shape[0], 2)
    assert np.all(np.isfinite(embedding))


@pytest.mark.slow
def test_multi_level_recursive_init_is_reproducible(multi_level_blobs):
    graph = fuzzy_simplicial_set(
        multi_level_blobs, 15, 0, "euclidean", compatibility_layout=False
    )[0].tocsr()
    first, second = (
        label_prop.recursive_init(
            graph, multi_level_blobs, 1.6, 0.9, random_state=np.random.RandomState(3)
        )
        for _ in range(2)
    )
    np.testing.assert_array_equal(first, second)


@pytest.mark.slow
def test_multi_level_without_recursive_coarse_init(multi_level_blobs):
    graph = fuzzy_simplicial_set(
        multi_level_blobs, 15, 0, "euclidean", compatibility_layout=False
    )[0].tocsr()
    anchor, mask = label_prop._anchor_reference(
        graph, multi_level_blobs, 2, "sampled_pca", 16384, np.random.RandomState(0)
    )
    result = label_prop.label_propagation_init(
        graph,
        anchor,
        mask,
        1.6,
        0.9,
        random_state=np.random.RandomState(0),
        recursive_init=False,
    )
    assert result.shape == (multi_level_blobs.shape[0], 2)
    assert np.all(np.isfinite(result))


@pytest.mark.parametrize(
    "name, kwargs",
    [
        ("three_components", dict(n_components=3)),
        ("float64", dict()),
        ("tiny", dict(n_neighbors=5)),
    ],
)
def test_recursive_init_variants(name, kwargs):
    data, _ = make_blobs(300, n_features=6, centers=3, random_state=1)
    if name == "tiny":
        data = data[:30]
    if name != "float64":
        data = data.astype(np.float32)
    embedding = _fit(data, **kwargs)
    assert embedding.shape == (data.shape[0], kwargs.get("n_components", 2))
    assert np.all(np.isfinite(embedding))


def test_recursive_init_identical_points():
    embedding = _fit(np.ones((300, 5), dtype=np.float32))
    assert np.all(np.isfinite(embedding))


def test_recursive_init_disconnected_components():
    data, _ = make_blobs(400, n_features=6, centers=2, random_state=2)
    data = np.vstack([data, data + 1000.0]).astype(np.float32)
    embedding = _fit(data)
    assert np.all(np.isfinite(embedding))


# ---------------------------------------------------------------------------
# Helper functions on hand-built graphs
# ---------------------------------------------------------------------------


def _path_graph(n):
    rows = np.concatenate([np.arange(n - 1), np.arange(1, n)])
    cols = np.concatenate([np.arange(1, n), np.arange(n - 1)])
    graph = scipy.sparse.csr_matrix(
        (np.ones(rows.shape[0], dtype=np.float32), (rows, cols)), shape=(n, n)
    )
    graph.sort_indices()
    return graph


def test_fill_unsampled_uses_weighted_sampled_neighbours():
    graph = _path_graph(4)
    graph.data[:] = 1.0
    subset_mask = np.array([True, False, True, False])
    data = np.array([[0.0, 0.0], [4.0, 2.0]], dtype=np.float32)

    result = label_prop._fill_unsampled(graph, data, subset_mask)

    np.testing.assert_allclose(result[1], [2.0, 1.0])  # mean of nodes 0 and 2
    np.testing.assert_allclose(result[3], [4.0, 2.0])  # only node 2 is sampled


def test_fill_unsampled_falls_back_for_zero_weight_neighbours():
    graph = _path_graph(3)
    graph.data[:] = 0.0
    subset_mask = np.array([True, False, True])
    data = np.array([[0.0, 0.0], [2.0, 2.0]], dtype=np.float32)

    result = label_prop._fill_unsampled(graph, data, subset_mask)

    np.testing.assert_allclose(result[1], [1.0, 1.0])
    assert np.all(np.isfinite(result))


def test_remap_labels_makes_labels_contiguous_and_labels_outliers():
    labels = np.array([5, -1, 9, 5, -1], dtype=np.int32)
    result = label_prop.remap_labels(labels.copy())
    np.testing.assert_array_equal(result, [0, 2, 1, 0, 3])


def test_remap_labels_all_unlabelled():
    result = label_prop.remap_labels(np.full(3, -1, dtype=np.int32))
    np.testing.assert_array_equal(result, [0, 1, 2])


def test_label_prop_iteration_spreads_hub_labels():
    graph = _path_graph(5)
    graph.data[:] = 2.0
    labels = np.array([0, -1, -1, -1, 1], dtype=np.int32)
    rng_state = np.array([1, 2, 3], dtype=np.int64)
    for _ in range(4):
        labels = label_prop.label_prop_iteration(
            graph.indptr, graph.indices, graph.data, labels, rng_state
        )
    assert np.all(labels >= 0)
    assert labels[0] == 0 and labels[4] == 1


def test_label_outliers_assigns_reachable_label():
    graph = _path_graph(4)
    labels = np.array([-1, -1, -1, 3], dtype=np.int32)
    rng_state = np.array([1, 2, 3], dtype=np.int64)
    result = label_prop.label_outliers(graph.indptr, graph.indices, labels, rng_state)
    np.testing.assert_array_equal(result, [3, 3, 3, 3])


def test_procrustes_align_handles_collapsed_configuration():
    e1 = np.random.RandomState(0).normal(size=(10, 2)).astype(np.float32)
    rotation = label_prop.procrustes_align(e1, np.zeros_like(e1))
    np.testing.assert_array_equal(rotation, np.eye(2, dtype=np.float32))


def test_procrustes_align_recovers_rotation():
    e1 = np.random.RandomState(0).normal(size=(50, 2))
    theta = 0.7
    rot = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    e2 = e1 @ rot
    aligned = e2 @ label_prop.procrustes_align(e1, e2)
    np.testing.assert_allclose(aligned, e1, atol=1e-8)


def test_coarse_layout_graph_sums_weights_between_parts():
    graph = _path_graph(4)
    labels = np.array([0, 0, 1, 1])
    reduction_map, _ = label_prop._coarsen_graph(graph, labels)
    summed = label_prop._coarse_layout_graph(graph, reduction_map, "transition")
    np.testing.assert_allclose(summed.toarray(), [[2.0, 1.0], [1.0, 2.0]])
    with pytest.raises(ValueError, match="coarse_layout_weights"):
        label_prop._coarse_layout_graph(graph, reduction_map, "bogus")


def test_invalid_hub_selection_rejected():
    graph = _path_graph(2000)
    data = np.random.RandomState(0).normal(size=(2000, 2)).astype(np.float32)
    with pytest.raises(ValueError, match="hub_selection must be"):
        label_prop.label_propagation_init(
            graph,
            data,
            np.ones(2000, dtype=bool),
            1.6,
            0.9,
            random_state=np.random.RandomState(0),
            hub_selection="bogus",
        )


def _recursive_init_recording_starts(monkeypatch, graph, data, **kwargs):
    """Run recursive_init; also return what each coarse layout started from."""
    starts = []

    def spy(head, indptr, indices, weights, n_epochs, n_vertices, *rest):
        _, a, b, gamma, _, rate, _, _, window = rest
        edges = scipy.sparse.csr_matrix(
            (weights, indices, indptr), shape=(n_vertices, n_vertices)
        )
        settings = dict(
            a=a,
            b=b,
            gamma=gamma,
            negative_sample_rate=rate,
            negative_selection_range=window,
            n_epochs=n_epochs,
        )
        starts.append((head.copy(), edges, settings))
        return _COARSE_LAYOUT(
            head, indptr, indices, weights, n_epochs, n_vertices, *rest
        )

    monkeypatch.setattr(label_prop, "optimize_layout_euclidean_coarse", spy)
    init = label_prop.recursive_init(
        graph, data, 1.6, 0.9, random_state=np.random.RandomState(3), **kwargs
    )
    return init, starts


def test_coarse_layout_rescale_starts_every_level_at_its_balance_scale(
    multi_level_blobs, monkeypatch
):
    graph = fuzzy_simplicial_set(
        multi_level_blobs, 15, 0, "euclidean", compatibility_layout=False
    )[0].tocsr()
    plain, plain_starts = _recursive_init_recording_starts(
        monkeypatch, graph, multi_level_blobs
    )
    explicit, _ = _recursive_init_recording_starts(
        monkeypatch, graph, multi_level_blobs, coarse_layout_rescale=None
    )
    balanced, starts = _recursive_init_recording_starts(
        monkeypatch, graph, multi_level_blobs, coarse_layout_rescale="balance"
    )

    # Off by default, and the same hierarchy either way.
    np.testing.assert_array_equal(plain, explicit)
    sizes = [head.shape[0] for head, _, _ in starts]
    assert sizes == [head.shape[0] for head, _, _ in plain_starts]
    # One level on the small-input kernel and one on the windowed kernel.
    assert len(sizes) == 2 and sizes[0] <= 1024 < sizes[1]

    for head, edges, settings in starts:
        ratio, _ = pressure_over_tension(head, edges, **settings)
        assert ratio == pytest.approx(1.0, rel=0.02)
    # The first coarse layout is the same in both until it is rescaled.
    np.testing.assert_allclose(
        starts[0][0] / np.abs(starts[0][0]).max(),
        plain_starts[0][0] / np.abs(plain_starts[0][0]).max(),
        rtol=1e-5,
        atol=1e-6,
    )
    # As it is handed over, that layout is some way from its balance scale.
    head, edges, settings = plain_starts[0]
    assert abs(np.log(pressure_over_tension(head, edges, **settings)[0])) > 0.2

    assert balanced.shape == plain.shape and balanced.dtype == np.float32
    assert np.all(np.isfinite(balanced))
    assert not np.array_equal(balanced, plain)


def test_coarse_layout_rescale_leaves_levels_without_a_balance_scale(
    multi_level_blobs,
):
    graph = fuzzy_simplicial_set(
        multi_level_blobs, 15, 0, "euclidean", compatibility_layout=False
    )[0].tocsr()
    # Without repulsion no scale balances the forces.
    plain, balanced = (
        label_prop.recursive_init(
            graph,
            multi_level_blobs,
            1.6,
            0.9,
            random_state=np.random.RandomState(3),
            recursive_repulsion_strength=0.0,
            coarse_layout_rescale=rescale,
        )
        for rescale in (None, "balance")
    )
    np.testing.assert_array_equal(plain, balanced)

    layout = np.random.RandomState(0).normal(size=(50, 2)).astype(np.float32)
    empty = scipy.sparse.csr_matrix((50, 50), dtype=np.float32)
    assert (
        label_prop._balance_coarse_layout(layout, empty, 1.6, 0.9, 4.0, 1, 25, 50)
        is layout
    )


def test_coarse_layout_rescale_rejects_unknown_values(multi_level_blobs):
    graph = _path_graph(2000)
    data = np.random.RandomState(0).normal(size=(2000, 2)).astype(np.float32)
    with pytest.raises(ValueError, match="coarse_layout_rescale must be"):
        label_prop.recursive_init(graph, data, 1.6, 0.9, coarse_layout_rescale="span")
    with pytest.raises(ValueError, match="coarse_layout_rescale must be"):
        _fit(
            multi_level_blobs[:1500],
            recursive_init_kwds=dict(coarse_layout_rescale=True),
        )


def test_umap_forwards_coarse_layout_rescale(multi_level_blobs, monkeypatch, capsys):
    calls = []
    inner = label_prop._balance_coarse_layout

    def spy(layout, *args, **kwargs):
        calls.append(layout.shape[0])
        return inner(layout, *args, **kwargs)

    monkeypatch.setattr(label_prop, "_balance_coarse_layout", spy)
    data = multi_level_blobs[:3000]

    _fit(data, n_epochs=5)
    assert calls == []

    embedding = _fit(
        data,
        n_epochs=5,
        verbose=True,
        recursive_init_kwds=dict(coarse_layout_rescale="balance"),
    )
    assert len(calls) >= 1
    assert np.all(np.isfinite(embedding))
    assert "rescaled from a span of" in capsys.readouterr().out


@pytest.mark.parametrize("hub_selection", ["degree", "diverse", "random"])
def test_recursive_init_kwds_forwarded(hub_selection):
    data, _ = make_blobs(2500, n_features=6, centers=4, random_state=0)
    embedding = _fit(
        data.astype(np.float32),
        recursive_init_kwds=dict(
            hub_selection=hub_selection,
            base_init_threshold=512,
            anchor_method="full_pca",
        ),
    )
    assert np.all(np.isfinite(embedding))


def test_recursive_init_kwds_rejects_unknown_keys():
    data, _ = make_blobs(100, n_features=4, random_state=0)
    with pytest.raises(ValueError, match="Unknown recursive_init_kwds"):
        _fit(data, recursive_init_kwds=dict(coarsening_ratio=2))
    with pytest.raises(ValueError, match="must be a dict"):
        _fit(data, recursive_init_kwds=[("hub_selection", "random")])


@pytest.mark.parametrize(
    "n_samples, n_features, n_components",
    [
        (6, 50, 7),  # more components than samples
        (200, 3, 5),  # more components than features
    ],
)
@pytest.mark.parametrize("anchor_method", ["sampled_pca", "projected_pca", "full_pca"])
def test_recursive_init_more_components_than_pca_axes(
    n_samples, n_features, n_components, anchor_method
):
    # PCA can only provide min(n_samples, n_features) axes for the anchor;
    # the embedding must still have the requested number of components.
    data = np.random.RandomState(0).normal(size=(n_samples, n_features))
    embedding = _fit(
        data.astype(np.float32),
        n_components=n_components,
        n_neighbors=min(15, n_samples - 1),
        recursive_init_kwds={"anchor_method": anchor_method},
    )
    assert embedding.shape == (n_samples, n_components)
    assert np.all(np.isfinite(embedding))


def _random_symmetric_graph(n, density, seed):
    graph = scipy.sparse.random(
        n, n, density=density, format="csr", random_state=seed, dtype=np.float32
    )
    graph = (graph + graph.T).tocsr()
    graph.sort_indices()
    return graph


@pytest.mark.parametrize("unsorted", [False, True])
def test_coarse_layout_graph_matches_sparse_product(unsorted):
    rng = np.random.RandomState(1)
    graph = _random_symmetric_graph(600, 0.03, 2)
    if unsorted:
        for row in range(0, 600, 7):
            span = slice(graph.indptr[row], graph.indptr[row + 1])
            order = rng.permutation(span.stop - span.start)
            graph.indices[span] = graph.indices[span][order]
            graph.data[span] = graph.data[span][order]
        graph.has_sorted_indices = False
    labels = rng.randint(0, 37, 600)
    labels[:37] = np.arange(37)
    reduction_map = label_prop._reduction_map(labels)
    expected = (reduction_map.T @ graph @ reduction_map).toarray()
    summed = label_prop._coarse_layout_graph(graph, reduction_map, "transition")
    assert summed.dtype == np.float64 and summed.has_sorted_indices
    np.testing.assert_allclose(summed.toarray(), expected, rtol=1e-12)


def test_coarse_layout_graph_handles_non_partition_maps():
    graph = _random_symmetric_graph(50, 0.2, 3)
    reduction_map = scipy.sparse.random(50, 6, density=0.5, format="csr", random_state=4)
    expected = (reduction_map.T @ graph @ reduction_map).toarray()
    summed = label_prop._coarse_layout_graph(graph, reduction_map, "transition")
    np.testing.assert_allclose(summed.toarray(), expected, rtol=1e-12)


def test_normalised_layout_edges_match_sparse_algebra():
    graph = _random_symmetric_graph(400, 0.05, 5)
    labels = np.random.RandomState(6).randint(0, 60, 400)
    labels[:60] = np.arange(60)
    summed = label_prop._coarse_layout_graph(
        graph, label_prop._reduction_map(labels), "transition"
    )
    edges = label_prop._normalised_layout_edges(None, summed, "transition")
    expected = label_prop._normalised_layout_edges_sparse(summed)
    assert edges.dtype == np.float32
    np.testing.assert_array_equal(edges.indptr, expected.indptr)
    np.testing.assert_array_equal(edges.indices, expected.indices)
    np.testing.assert_array_equal(edges.data, expected.data)


def test_normalised_layout_edges_fall_back_for_asymmetric_patterns():
    summed = scipy.sparse.csr_matrix(
        np.array([[1.0, 2.0, 0.0], [0.0, 1.0, 3.0], [4.0, 0.0, 1.0]])
    )
    edges = label_prop._normalised_layout_edges(None, summed, "transition")
    expected = label_prop._normalised_layout_edges_sparse(summed)
    np.testing.assert_array_equal(edges.toarray(), expected.toarray())


def test_label_propagation_init_restores_thread_count(multi_level_blobs):
    import numba

    before = numba.get_num_threads()
    _fit(multi_level_blobs[:3000], n_epochs=5)
    assert numba.get_num_threads() == before


class _FakeLib:
    def __init__(self, internal_api, num_threads, user_api="blas"):
        self.internal_api = internal_api
        self.num_threads = num_threads
        self.user_api = user_api


@pytest.mark.parametrize(
    "libs, spins",
    [
        ([], False),  # e.g. Apple Accelerate, which threadpoolctl cannot see
        ([_FakeLib("openblas", 8)], True),
        ([_FakeLib("openblas", 1)], False),
        ([_FakeLib("mkl", 4)], True),
        ([_FakeLib("blis", 2)], True),
        ([_FakeLib("openmp", 8, user_api="openmp")], False),
        ([_FakeLib("openblas", 1), _FakeLib("openblas", 12)], True),
    ],
)
def test_blas_threads_spin(monkeypatch, libs, spins):
    from types import SimpleNamespace

    from umap import layouts

    monkeypatch.setattr(
        layouts, "_BLAS_CONTROLLER", SimpleNamespace(lib_controllers=libs)
    )
    assert layouts._blas_threads_spin() is spins


@pytest.mark.parametrize("method", ["sampled_pca", "projected_pca", "full_pca"])
@pytest.mark.parametrize("n_samples", [500, 3000])
def test_anchor_reference_numba_and_blas_paths_agree(monkeypatch, method, n_samples):
    data = np.random.RandomState(0).normal(size=(n_samples, 30)).astype(np.float32)
    results = {}
    for spins in (True, False):
        monkeypatch.setattr(label_prop, "_blas_threads_spin", lambda: spins)
        random_state = np.random.RandomState(1)
        anchor, mask = label_prop._anchor_reference(
            None, data, 2, method, 1000, random_state
        )
        results[spins] = anchor, mask, random_state.randint(1 << 30)
    numba_anchor, numba_mask, numba_next = results[True]
    blas_anchor, blas_mask, blas_next = results[False]
    np.testing.assert_allclose(numba_anchor, blas_anchor, rtol=1e-4, atol=1e-5)
    np.testing.assert_array_equal(numba_mask, blas_mask)
    # Both paths consume the same random draws, so later levels are unaffected.
    assert numba_next == blas_next
