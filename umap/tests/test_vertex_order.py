"""Vertex renumbering for the layout (graph-driven, block-diagonal CSR)."""

import numpy as np
import pytest
import scipy.sparse as sp

from umap import layouts
from umap.umap_ import make_epochs_per_sample


def _random_graph(n, k, seed=0, hub_degree=0):
    rng = np.random.RandomState(seed)
    rows = np.repeat(np.arange(n), k)
    cols = rng.randint(0, n, n * k)
    # Optionally one hub row, long enough for the permutation's argsort path.
    hub_cols = rng.choice(np.arange(1, n), hub_degree, replace=False)
    rows = np.concatenate([rows, np.zeros(hub_degree, dtype=rows.dtype)])
    cols = np.concatenate([cols, hub_cols])
    weights = rng.uniform(0.05, 1.0, rows.shape[0]).astype(np.float32)
    graph = sp.coo_matrix((weights, (rows, cols)), shape=(n, n)).tocsr()
    graph = graph.maximum(graph.T).tocsr()
    graph.setdiag(0)
    graph.eliminate_zeros()
    graph.sort_indices()
    return graph


@pytest.mark.parametrize("hub_degree", [0, 300])
def test_permute_layout_graph_round_trip(hub_degree):
    graph = _random_graph(500, 6, hub_degree=hub_degree)
    eps = make_epochs_per_sample(graph.data, 200)
    perm = np.random.RandomState(1).permutation(500)
    indptr, indices, new_eps, data, inverse = layouts._permute_layout_graph(
        perm, graph.indptr, graph.indices, eps, graph.data
    )
    permuted = sp.csr_matrix((data, indices, indptr), shape=graph.shape)
    expected = graph[perm][:, perm].tocsr()
    expected.sort_indices()
    np.testing.assert_array_equal(permuted.indptr, expected.indptr)
    np.testing.assert_array_equal(permuted.indices, expected.indices)
    np.testing.assert_array_equal(permuted.data, expected.data)
    assert layouts._csr_rows_sorted(indptr, indices)
    # epochs_per_sample travels with its edge.
    eps_matrix = sp.csr_matrix((eps, graph.indices, graph.indptr), shape=graph.shape)
    expected_eps = eps_matrix[perm][:, perm].tocsr()
    expected_eps.sort_indices()
    np.testing.assert_array_equal(new_eps, expected_eps.data)
    np.testing.assert_array_equal(perm[inverse], np.arange(500))


def test_hierarchy_vertex_order_keeps_parts_contiguous():
    rng = np.random.RandomState(2)
    n = 1000
    fine = rng.randint(0, 200, n)
    coarse_of_fine = rng.randint(0, 30, 200)
    coarsest_of_coarse = rng.randint(0, 4, 30)
    levels = [fine, coarse_of_fine[fine], coarsest_of_coarse[coarse_of_fine[fine]]]
    order = layouts.hierarchy_vertex_order(levels)
    np.testing.assert_array_equal(np.sort(order), np.arange(n))
    for membership in levels:
        ordered = membership[order]
        # Each part appears as one run.
        starts = np.flatnonzero(np.diff(ordered)) + 1
        runs = np.split(ordered, starts)
        assert len({run[0] for run in runs}) == len(runs)


def _start_positions():
    return np.random.RandomState(4).normal(scale=5.0, size=(5000, 2)).astype(np.float32)


def _layout(order, epochs=30):
    graph = _random_graph(5000, 8, seed=3)
    eps = make_epochs_per_sample(graph.data, 200)
    head = _start_positions()
    result = layouts.optimize_layout_euclidean(
        head, head, None, None, epochs, 5000, eps, 1.577, 0.895,
        np.array([1, 2, 3], dtype=np.int64), parallel=True,
        csr_indptr=graph.indptr, csr_indices=graph.indices, csr_data=graph.data,
        random_state=np.random.RandomState(5), _vertex_order=order,
    )
    return head, result


def test_identity_vertex_order_is_bit_identical():
    head_plain, plain = _layout(None)
    head_ordered, ordered = _layout(np.arange(5000))
    np.testing.assert_array_equal(plain, ordered)
    np.testing.assert_array_equal(head_plain, head_ordered)


def test_vertex_order_maps_result_back():
    perm = np.random.RandomState(6).permutation(5000)
    head, result = _layout(perm, epochs=0)
    # No epochs: every vertex comes back to its own start position, in place.
    assert result is head
    np.testing.assert_array_equal(result, _start_positions())


def test_vertex_order_maps_snapshots_back():
    perm = np.random.RandomState(6).permutation(5000)
    head, snapshots = _layout(perm, epochs=[1, 2])
    assert len(snapshots) == 2
    np.testing.assert_array_equal(snapshots[-1], head)
    # Two epochs move each vertex a little; mapped back, every snapshot row
    # must still sit near that vertex's own start.
    for snapshot in snapshots:
        moved = np.linalg.norm(snapshot - _start_positions(), axis=1)
        assert np.max(moved) < 5.0


def test_unpermute_rows_matches_fancy_indexing():
    rng = np.random.RandomState(7)
    perm = rng.permutation(5000)
    inverse = np.argsort(perm)
    original = rng.normal(size=(5000, 2)).astype(np.float32)
    out = np.empty_like(original)
    layouts._scatter_rows(original, perm, out)
    np.testing.assert_array_equal(out, original[inverse])
    in_place = original.copy()
    layouts._unpermute_rows_inplace(in_place, perm, np.empty_like(original))
    np.testing.assert_array_equal(in_place, original[inverse])


def test_rcm_vertex_order_is_a_permutation():
    graph = _random_graph(800, 5)
    order = layouts.rcm_vertex_order(graph.indptr, graph.indices)
    np.testing.assert_array_equal(np.sort(order), np.arange(800))


def test_fit_uses_recursive_init_hierarchy(monkeypatch):
    from sklearn.datasets import make_blobs

    from umap import UMAP
    import umap.umap_ as umap_module

    seen = {}
    original = umap_module.optimize_layout_euclidean

    def spy(*args, **kwargs):
        seen["order"] = kwargs.get("_vertex_order")
        return original(*args, **kwargs)

    monkeypatch.setattr(umap_module, "optimize_layout_euclidean", spy)
    X, y = make_blobs(n_samples=6000, centers=6, n_features=10, random_state=0)
    embedding = UMAP(n_epochs=50, compatibility_layout=False).fit_transform(X)
    order = seen["order"]
    assert order is not None
    np.testing.assert_array_equal(np.sort(order), np.arange(6000))
    # Blobs stay separated: nearest embedded neighbour shares the label.
    from sklearn.neighbors import NearestNeighbors

    ind = NearestNeighbors(n_neighbors=2).fit(embedding).kneighbors(embedding)[1][:, 1]
    assert np.mean(y[ind] == y) > 0.99


@pytest.mark.parametrize("hub_degree", [0, 300])
def test_permute_to_rates_matches_permute_then_convert(hub_degree):
    graph = _random_graph(700, 6, seed=11, hub_degree=hub_degree)
    eps = make_epochs_per_sample(graph.data, 200)
    perm = np.random.RandomState(12).permutation(700)
    indptr, indices, new_eps, _, inverse = layouts._permute_layout_graph(
        perm, graph.indptr, graph.indices, eps, graph.data
    )
    r_indptr, r_indices, rates, r_inverse = layouts._permute_layout_graph_to_rates(
        perm, graph.indptr, graph.indices, eps
    )
    np.testing.assert_array_equal(r_indptr, indptr)
    np.testing.assert_array_equal(r_indices, indices)
    np.testing.assert_array_equal(r_inverse, inverse)
    np.testing.assert_array_equal(rates, layouts._edge_firing_rates(new_eps))
    # And back: epochs_per_sample recovered from rates fires on the same epochs.
    recovered = layouts._edge_firing_rates(layouts._epochs_per_sample_from_rates(rates))
    assert np.max(np.abs(recovered.astype(np.int64) - rates.astype(np.int64))) <= 1


def _argsort_hierarchy_order(memberships):
    # The argsort formulation the counting sort replaced.
    rank = np.arange(int(np.max(memberships[-1])) + 1, dtype=np.int64)
    for level in range(len(memberships) - 2, -1, -1):
        member = np.asarray(memberships[level], dtype=np.int64)
        n_parts = int(member.max()) + 1
        parent_of_part = np.zeros(n_parts, dtype=np.int64)
        parent_of_part[member] = np.asarray(memberships[level + 1], dtype=np.int64)
        key = rank[parent_of_part] * n_parts + np.arange(n_parts)
        order = np.argsort(key, kind="stable")
        rank = np.empty(n_parts, dtype=np.int64)
        rank[order] = np.arange(n_parts)
    finest = np.asarray(memberships[0], dtype=np.int64)
    n = finest.shape[0]
    return np.argsort(rank[finest] * n + np.arange(n), kind="stable")


@pytest.mark.parametrize("seed", range(5))
def test_hierarchy_vertex_order_matches_argsort(seed):
    rng = np.random.default_rng(seed)
    n = 5000
    _, parts = np.unique(rng.integers(0, n // 4, n), return_inverse=True)
    memberships = [parts]
    for _ in range(int(rng.integers(0, 4))):
        n_parts = parts.max() + 1
        _, parent = np.unique(rng.integers(0, max(1, n_parts // 4), n_parts), return_inverse=True)
        parts = parent[parts]
        memberships.append(parts)
    assert_order = layouts.hierarchy_vertex_order(memberships)
    np.testing.assert_array_equal(assert_order, _argsort_hierarchy_order(memberships))
