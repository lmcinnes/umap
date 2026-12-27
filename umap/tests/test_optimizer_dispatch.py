"""Cross-cutting verification for optimizer dispatch boundaries.

These tests fill combinations not exercised by the focused kernel suites. Some
matrix dimensions are intentionally not parametrized: inverse transform has a
dedicated optimizer-independent objective, aligned UMAP has one established
optimizer, and DensMAP is only implemented for Euclidean output embeddings.
"""

import numpy as np
import pytest
import scipy.sparse
from sklearn.datasets import make_blobs

from umap import UMAP
import umap.umap_ as umap_module

MODERN_OPTIMIZERS = ("adam", "momentum")


@pytest.mark.parametrize("n_epochs", [0, 2, [0, 2]])
@pytest.mark.parametrize("compatibility_layout", [True, False])
def test_zero_transform_epochs_preserve_initial_embedding(
    monkeypatch, n_epochs, compatibility_layout
):
    rng = np.random.default_rng(54)
    data = rng.normal(size=(32, 4))
    query = rng.normal(size=(4, 4))
    model = UMAP(
        n_epochs=n_epochs,
        n_neighbors=6,
        init="random",
        random_state=19,
        n_jobs=1,
        compatibility_layout=compatibility_layout,
    ).fit(data)
    initial_embeddings = []
    init = umap_module.init_graph_transform

    def capture_initialization(graph, embedding):
        initial = init(graph, embedding)
        initial_embeddings.append(initial.copy())
        return initial

    monkeypatch.setattr(umap_module, "init_graph_transform", capture_initialization)
    with np.errstate(divide="raise", invalid="raise"):
        transformed = model.transform(query)

    (initial,) = initial_embeddings
    assert transformed.dtype == query.dtype
    np.testing.assert_array_equal(transformed, initial)


def sparse_blobs(n_samples):
    data, _ = make_blobs(
        n_samples=n_samples,
        n_features=24,
        centers=6,
        random_state=42,
    )
    data[np.abs(data) < 4.0] = 0.0
    return scipy.sparse.csr_matrix(data.astype(np.float32))


@pytest.mark.parametrize("optimizer", MODERN_OPTIMIZERS)
def test_modern_densmap_memberships_follow_csr_order(monkeypatch, optimizer):
    captured = {}

    def capture_layout(head_embedding, *args, **kwargs):
        captured["memberships"] = kwargs["densmap_kwds"]["mu"].copy()
        captured["csr_data"] = kwargs["csr_data"].copy()
        return head_embedding

    monkeypatch.setattr(umap_module, "optimize_layout_euclidean", capture_layout)
    data, _ = make_blobs(
        n_samples=80,
        n_features=6,
        centers=4,
        random_state=42,
    )

    UMAP(
        n_neighbors=10,
        n_epochs=20,
        init="random",
        optimizer=optimizer,
        densmap=True,
        random_state=42,
    ).fit(data)

    np.testing.assert_array_equal(captured["memberships"], captured["csr_data"])


@pytest.mark.parametrize("optimizer", MODERN_OPTIMIZERS)
def test_large_sparse_hard_negative_fit_and_transform(optimizer):
    data = sparse_blobs(1050)
    model = UMAP(
        n_neighbors=10,
        n_epochs=10,
        init="random",
        optimizer=optimizer,
        negative_selection_range=250,
        negative_sample_scale_adaptation_samples=0,
        exclude_graph_neighbors=True,
        random_state=42,
    ).fit(data)

    transformed = model.transform(data[:25])

    assert model.embedding_.shape == (1050, 2)
    assert transformed.shape == (25, 2)
    assert np.isfinite(model.embedding_).all()
    assert np.isfinite(transformed).all()


@pytest.mark.parametrize("optimizer", MODERN_OPTIMIZERS)
def test_large_generic_fit_and_transform(optimizer):
    data, _ = make_blobs(
        n_samples=1060,
        n_features=8,
        centers=6,
        random_state=42,
    )
    model = UMAP(
        n_neighbors=10,
        n_epochs=10,
        init="random",
        output_metric="haversine",
        optimizer=optimizer,
        negative_selection_range=265,
        random_state=42,
    ).fit(data[:1030])

    transformed = model.transform(data[1030:])

    assert model.embedding_.shape == (1030, 2)
    assert transformed.shape == (30, 2)
    assert np.isfinite(model.embedding_).all()
    assert np.isfinite(transformed).all()


@pytest.mark.parametrize("optimizer", MODERN_OPTIMIZERS)
def test_large_densmap_fit_produces_finite_density_radii(optimizer):
    data, _ = make_blobs(
        n_samples=1030,
        n_features=8,
        centers=6,
        cluster_std=[0.2, 0.4, 0.8, 1.2, 1.8, 2.5],
        random_state=42,
    )
    model = UMAP(
        n_neighbors=10,
        n_epochs=10,
        init="random",
        optimizer=optimizer,
        densmap=True,
        output_dens=True,
        random_state=42,
    ).fit(data)

    assert model.embedding_.shape == (1030, 2)
    assert np.isfinite(model.embedding_).all()
    assert np.isfinite(model.rad_orig_).all()
    assert np.isfinite(model.rad_emb_).all()


@pytest.mark.parametrize("optimizer", MODERN_OPTIMIZERS)
def test_unseeded_parallel_fit_is_finite(optimizer):
    data, _ = make_blobs(
        n_samples=180,
        n_features=6,
        centers=4,
        random_state=42,
    )
    embedding = UMAP(
        n_neighbors=10,
        n_epochs=10,
        init="random",
        optimizer=optimizer,
        random_state=None,
        n_jobs=2,
    ).fit_transform(data)

    assert embedding.shape == (180, 2)
    assert np.isfinite(embedding).all()


def test_sparse_compatibility_fit_and_transform():
    data = sparse_blobs(180)
    model = UMAP(
        n_neighbors=10,
        n_epochs=15,
        init="random",
        optimizer="compatibility",
        random_state=42,
    ).fit(data[:150])

    transformed = model.transform(data[150:])

    assert model.embedding_.shape == (150, 2)
    assert transformed.shape == (30, 2)
    assert np.isfinite(model.embedding_).all()
    assert np.isfinite(transformed).all()


@pytest.mark.parametrize("optimizer", ["adam", "momentum"])
def test_transform_many_points_into_tiny_reference_embedding(optimizer):
    # More than 1024 query points selects the large-input kernels while the
    # reference embedding holds fewer points than the minimum negative window.
    rng = np.random.RandomState(0)
    model = UMAP(
        n_neighbors=5,
        n_epochs=30,
        optimizer=optimizer,
        compatibility_layout=False,
        random_state=0,
    ).fit(rng.normal(size=(60, 8)).astype(np.float32))

    embedding = model.transform(rng.normal(size=(1500, 8)).astype(np.float32))

    assert embedding.shape == (1500, 2)
    assert np.all(np.isfinite(embedding))


@pytest.mark.parametrize("n_epochs", [30, 150, 500])
def test_momentum_schedules_decay_within_short_runs(n_epochs):
    from umap.layouts import _create_alpha_schedule, _create_momentum_schedule

    alpha = _create_alpha_schedule("momentum", n_epochs, 1.0, True)
    momentum = _create_momentum_schedule("momentum", n_epochs, True)
    assert alpha.shape == momentum.shape == (n_epochs,)
    # The warm-up must finish within the run so the step size reaches its floor.
    assert alpha[-1] < 0.25 * alpha[0]
    assert momentum[-1] > momentum[0]


def test_csr_row_sort_check():
    from umap.layouts import _csr_rows_sorted

    graph = scipy.sparse.random(40, 40, density=0.2, format="csr", random_state=0)
    graph.sort_indices()
    assert _csr_rows_sorted(graph.indptr, graph.indices)
    row = slice(graph.indptr[5], graph.indptr[6])
    graph.indices[row] = graph.indices[row][::-1].copy()
    assert not _csr_rows_sorted(graph.indptr, graph.indices)


@pytest.mark.parametrize("n_points", [1000, 40_007])
@pytest.mark.parametrize("with_ties", [False, True])
def test_projection_order_is_near_exact(n_points, with_ties):
    from umap.layouts import (
        PROJECTION_MAX_BUCKET,
        PROJECTION_POINTS_PER_BUCKET,
        _projection_order_and_source_ranks,
    )

    embedding = np.random.RandomState(0).randn(n_points, 2).astype(np.float32)
    if with_ties:
        embedding[n_points // 2 :] = embedding[: n_points - n_points // 2]
    random_state = np.random.RandomState(1)
    expected_state = np.random.RandomState(1)
    direction = expected_state.randn(2)
    direction /= np.linalg.norm(direction)
    projection = np.dot(embedding, direction)
    exact_ranks = np.empty(n_points, dtype=np.int64)
    exact_ranks[np.argsort(projection, kind="stable")] = np.arange(n_points)

    order, ranks = _projection_order_and_source_ranks(
        embedding, embedding, random_state
    )

    assert order.dtype == np.int32 and ranks.dtype == np.int32
    np.testing.assert_array_equal(np.sort(order), np.arange(n_points))
    np.testing.assert_array_equal(ranks[order], np.arange(n_points))
    # Only order within a bucket is lost, so ranks stay close to exact.
    assert np.abs(ranks - exact_ranks).max() <= PROJECTION_MAX_BUCKET
    assert np.abs(ranks - exact_ranks).max() <= 64
    # Out-of-order neighbours share a bucket, so they differ by under its width.
    bucket_width = np.ptp(projection) / (n_points // PROJECTION_POINTS_PER_BUCKET)
    assert np.all(np.diff(projection[order]) >= -bucket_width * (1 + 1e-9))
    assert random_state.randint(2**31) == expected_state.randint(2**31)


def test_projection_order_falls_back_to_exact_sort_for_outliers():
    from umap.layouts import _projection_order_and_source_ranks

    embedding = np.random.RandomState(2).randn(5000, 2).astype(np.float32)
    embedding[17] = 1e6  # squeezes every other point into a few buckets
    random_state = np.random.RandomState(3)
    direction = np.random.RandomState(3).randn(2)
    direction /= np.linalg.norm(direction)
    order, ranks = _projection_order_and_source_ranks(
        embedding, embedding, random_state
    )
    np.testing.assert_array_equal(order, np.argsort(np.dot(embedding, direction)))
    np.testing.assert_array_equal(ranks[order], np.arange(5000))


def test_projection_ranks_for_transform_are_near_insertion_points():
    from umap.layouts import _projection_order_and_source_ranks

    rng = np.random.RandomState(5)
    tail = rng.randn(20_000, 2).astype(np.float32)
    head = rng.randn(3_000, 2).astype(np.float32) * 1.5
    random_state = np.random.RandomState(6)
    direction = np.random.RandomState(6).randn(2)
    direction /= np.linalg.norm(direction)
    order, ranks = _projection_order_and_source_ranks(head, tail, random_state)
    np.testing.assert_array_equal(np.sort(order), np.arange(20_000))
    exact = np.minimum(
        np.searchsorted(np.sort(np.dot(tail, direction)), np.dot(head, direction)),
        19_999,
    )
    assert ranks.shape == (3_000,) and ranks.min() >= 0 and ranks.max() <= 19_999
    assert np.abs(ranks.astype(np.int64) - exact).max() <= 64


@pytest.mark.parametrize("n_chunks", [1, 3, 12])
@pytest.mark.parametrize("kind", ["normal", "clustered", "ties"])
def test_parallel_argsort_matches_numpy(n_chunks, kind):
    from umap.layouts import _parallel_argsort_if_distinct

    rng = np.random.RandomState(4)
    if kind == "normal":
        values = rng.normal(size=50_000)
    elif kind == "clustered":
        values = np.concatenate(
            [rng.normal(loc=c, scale=1e-3, size=5_000) for c in range(10)]
        )
    else:
        values = np.round(rng.normal(size=50_000), 2)
    order, all_distinct = _parallel_argsort_if_distinct(values, n_chunks)
    assert all_distinct == (kind != "ties")
    np.testing.assert_array_equal(np.sort(order), np.arange(values.shape[0]))
    assert np.all(np.diff(values[order]) >= 0)
    if all_distinct:
        np.testing.assert_array_equal(order, np.argsort(values))


def test_parallel_random_permutation_is_valid_deterministic_and_uniform():
    from collections import Counter

    from umap.layouts import _parallel_random_permutation

    for n_values in (1, 2, 511, 70_000):
        permutation = _parallel_random_permutation(7, n_values, 4)
        assert permutation.dtype == np.int32
        np.testing.assert_array_equal(np.sort(permutation), np.arange(n_values))
    reference = _parallel_random_permutation(123, 70_000, 12)
    for n_chunks in (1, 3, 7):
        np.testing.assert_array_equal(
            reference, _parallel_random_permutation(123, 70_000, n_chunks)
        )
    assert not np.array_equal(reference, _parallel_random_permutation(124, 70_000, 12))
    counts = Counter(
        tuple(_parallel_random_permutation(seed, 3, 2)) for seed in range(30_000)
    )
    assert len(counts) == 6
    assert all(abs(c / 30_000 - 1 / 6) < 0.01 for c in counts.values())
    # Two buckets: every value should be equally likely to come first.
    first = np.bincount(
        [_parallel_random_permutation(seed, 1030, 3)[0] for seed in range(20_000)],
        minlength=1030,
    )
    halves = first[:515].sum(), first[515:].sum()
    assert abs(halves[0] - halves[1]) < 600


def test_unsorted_graph_rejected_when_excluding_neighbors():
    from umap.layouts import optimize_layout_euclidean

    graph = scipy.sparse.random(40, 40, density=0.2, format="csr", random_state=0)
    graph = (graph + graph.T).tocsr()
    graph.sort_indices()
    row = slice(graph.indptr[5], graph.indptr[6])
    graph.indices[row] = graph.indices[row][::-1].copy()
    embedding = np.random.RandomState(0).normal(size=(40, 2)).astype(np.float32)
    with pytest.raises(ValueError, match="sorted"):
        optimize_layout_euclidean(
            embedding,
            embedding,
            None,
            None,
            5,
            40,
            np.ones(graph.nnz),
            1.0,
            1.0,
            np.array([1, 2, 3], dtype=np.int64),
            csr_indptr=graph.indptr,
            csr_indices=graph.indices,
            csr_data=graph.data.astype(np.float32),
            exclude_graph_neighbors=True,
        )


def test_aligned_kernel_is_compiled_once():
    from umap.layouts import _get_aligned_epoch_fn

    assert _get_aligned_epoch_fn(True) is _get_aligned_epoch_fn(True)
    assert _get_aligned_epoch_fn(False) is not _get_aligned_epoch_fn(True)


@pytest.mark.parametrize("n_points", [600, 1500])
@pytest.mark.parametrize("adaptation_samples", [0, 128])
def test_fused_coarse_layout_matches_epoch_loop(n_points, adaptation_samples):
    from umap.layouts import optimize_layout_euclidean, optimize_layout_euclidean_coarse
    from umap.umap_ import fuzzy_simplicial_set, make_epochs_per_sample

    data, _ = make_blobs(n_samples=n_points, centers=5, random_state=0)
    graph = fuzzy_simplicial_set(data, 10, 0, "euclidean")[0].tocsr()
    graph.sort_indices()
    init = np.random.RandomState(1).normal(size=(n_points, 2)).astype(np.float32)
    epochs = 60
    epochs_per_sample = make_epochs_per_sample(graph.data, epochs)
    common = (epochs, n_points, epochs_per_sample, 1.2, 0.95)
    selection_range = n_points // 2

    expected_state = np.random.RandomState(2)
    expected_embedding = init.copy()
    expected = optimize_layout_euclidean(
        expected_embedding, expected_embedding, None, None, *common, None,
        4.0, 0.5, 1,
        csr_indptr=graph.indptr, csr_indices=graph.indices,
        csr_data=graph.data, random_state=expected_state, optimizer="adam",
        good_initialization=True, negative_selection_range=selection_range,
        negative_sample_scale_adaptation_samples=adaptation_samples,
    )
    fused_state = np.random.RandomState(2)
    fused = optimize_layout_euclidean_coarse(
        init.copy(), graph.indptr, graph.indices, graph.data, *common, 4.0,
        0.5, 1, fused_state, True, selection_range, adaptation_samples,
    )

    np.testing.assert_array_equal(fused, expected)
    # The caller's random stream continues as it would after the epoch loop.
    assert fused_state.randint(2**31) == expected_state.randint(2**31)


@pytest.mark.parametrize("with_outlier", [False, True])
def test_projection_ranks_for_equal_size_transform_match_insertion_points(with_outlier):
    from umap.layouts import _projection_order_and_source_ranks

    rng = np.random.RandomState(11)
    n = 2_000
    tail = rng.randn(n, 2).astype(np.float32)
    if with_outlier:
        tail[17] = 1e6  # trigger exact-argsort fallback
    # Shift head away from tail so symmetric tail ranks cannot match insertion ranks.
    head = (rng.randn(n, 2) + 3.0).astype(np.float32)
    head_plus_1 = np.vstack([head, head[:1]])

    direction = np.random.RandomState(12).randn(2)
    direction /= np.linalg.norm(direction)
    exact = np.minimum(
        np.searchsorted(np.sort(np.dot(tail, direction)), np.dot(head, direction)),
        n - 1,
    )

    order, ranks = _projection_order_and_source_ranks(
        head, tail, np.random.RandomState(12)
    )
    ref_order, ref_ranks = _projection_order_and_source_ranks(
        head_plus_1, tail, np.random.RandomState(12)
    )

    np.testing.assert_array_equal(order, ref_order)
    np.testing.assert_array_equal(ranks, ref_ranks[:n])
    if with_outlier:
        np.testing.assert_array_equal(ranks, exact)
    else:
        assert np.abs(ranks.astype(np.int64) - exact).max() <= 64


@pytest.mark.parametrize("use_radial_table", [True, False])
def test_equal_size_adam_transform_matches_larger_batch(monkeypatch, use_radial_table):
    from umap import layouts

    n_train = 1100
    X_all, _ = make_blobs(
        n_samples=2 * n_train + 1,
        n_features=6,
        centers=5,
        random_state=42,
    )
    X_all = X_all.astype(np.float32)
    X_train = X_all[:n_train]
    X_test_plus_1 = X_all[n_train:]
    X_test = X_test_plus_1[:n_train]

    # b=2.0 disables the radial table so both large Adam kernels are covered.
    extra = {} if use_radial_table else {"a": 1.5, "b": 2.0}
    model = UMAP(
        n_neighbors=10,
        n_epochs=60,
        init="random",
        optimizer="adam",
        compatibility_layout=False,
        negative_selection_range=250,
        exclude_graph_neighbors=True,
        random_state=42,
        transform_seed=42,
        **extra,
    ).fit(X_train)

    adaptation_calls = []
    original_ratio = layouts._sample_negative_force_ratio

    def spy_ratio(*args, **kwargs):
        adaptation_calls.append(len(args[0]))
        return original_ratio(*args, **kwargs)

    monkeypatch.setattr(layouts, "_sample_negative_force_ratio", spy_ratio)

    emb_equal = model.transform(X_test)
    assert adaptation_calls == []

    emb_plus_1 = model.transform(X_test_plus_1)
    assert adaptation_calls == []
    np.testing.assert_array_equal(emb_equal, emb_plus_1[:n_train])


@pytest.mark.parametrize(
    "kernel_name",
    [
        "large_momentum",
        "small_momentum",
        "large_adam",
        "small_adam",
        "radial_table_adam",
    ],
)
def test_equal_size_transform_kernels_match_larger_batch(kernel_name):
    from umap import layouts

    is_small = kernel_name.startswith("small_")
    n = 12 if is_small else 220
    dim = 2
    rng = np.random.RandomState(23)
    tail = rng.normal(scale=2.0, size=(n, dim)).astype(np.float32)
    head_base = (rng.normal(scale=2.0, size=(n + 1, dim)) + 1.5).astype(np.float32)

    # Single directed edge per source to (i + 1) % n so reference vertex i is
    # never a graph neighbor of source i and must remain eligible as a negative.
    def build_graph(n_from):
        indptr = np.arange(n_from + 1, dtype=np.int32)
        indices = np.array([(i + 1) % n for i in range(n_from)], dtype=np.int32)
        data = np.ones(n_from, dtype=np.float32)
        eps = np.ones(n_from, dtype=np.float64)
        return indptr, indices, data, eps

    to_order = np.arange(n - 1, -1, -1, dtype=np.int32)
    ranks_full = np.full(n + 1, n // 2, dtype=np.int32)
    a, b, gamma = 1.577, 0.895, 1.0
    # Enough negatives per firing that self-index collisions (to_node == from_node)
    # occur across sources when exclude_graph_neighbors=True.
    epoch = 10
    neg_rate = 30.0

    def run_once(n_from):
        head = head_base[:n_from].copy()
        indptr, indices, data, eps = build_graph(n_from)
        epn = eps / neg_rate
        next_neg = epn.copy()
        next_sample = eps.copy()
        updates = np.zeros((n_from, dim), dtype=np.float32)
        adam_m = np.zeros_like(updates)
        adam_v = np.zeros_like(updates)
        from_order = np.arange(n_from, dtype=np.int32)
        ranks = ranks_full[:n_from].copy()

        if kernel_name == "large_momentum":
            layouts.optimize_layout_euclidean_single_epoch_momentum(
                head,
                tail,
                indptr,
                indices,
                n,
                eps,
                a,
                b,
                gamma,
                dim,
                1.0,
                epn,
                next_neg,
                next_sample,
                epoch,
                updates,
                from_order,
                to_order,
                ranks,
                n_from,
                n,
                1.0,
                True,
                layouts._NO_REPULSION_TABLE,
            )
        elif kernel_name == "small_momentum":
            layouts.optimize_small_layout_euclidean_single_epoch_momentum(
                head,
                tail,
                indptr,
                indices,
                data,
                n,
                eps,
                a,
                b,
                gamma,
                dim,
                1.0,
                epn,
                next_neg,
                next_sample,
                epoch,
                updates,
                from_order,
                to_order,
                True,
            )
        elif kernel_name == "large_adam":
            layouts.optimize_layout_euclidean_single_epoch_adam(
                head,
                tail,
                indptr,
                indices,
                n,
                eps,
                a,
                b,
                gamma,
                dim,
                1.0,
                epn,
                next_neg,
                next_sample,
                epoch,
                updates,
                adam_m,
                adam_v,
                0.9,
                0.99,
                from_order,
                to_order,
                ranks,
                n_from,
                n,
                1.0,
                True,
            )
        elif kernel_name == "small_adam":
            layouts.optimize_small_layout_euclidean_single_epoch_adam(
                head,
                tail,
                indptr,
                indices,
                data,
                n,
                eps,
                a,
                b,
                gamma,
                dim,
                1.0,
                epn,
                next_neg,
                next_sample,
                epoch,
                updates,
                adam_m,
                adam_v,
                0.9,
                0.99,
                from_order,
                to_order,
                True,
            )
        elif kernel_name == "radial_table_adam":
            rates = layouts._edge_firing_rates(eps)
            rep_table = layouts._make_repulsion_table(a, b, gamma, 1.0, 9)
            att_table = layouts._make_attraction_table(a, b)
            layouts._radial_table_adam_epoch(
                head,
                tail,
                indptr,
                indices,
                rates,
                n,
                a,
                b,
                gamma,
                dim,
                1.0,
                neg_rate,
                epoch,
                updates,
                adam_m,
                adam_v,
                0.9,
                0.99,
                to_order,
                ranks,
                n,
                1.0,
                True,
                rep_table,
                att_table,
                1,
                77,
                np.zeros((0, dim), dtype=np.float32),
            )
        return head

    out_equal = run_once(n)
    out_plus_1 = run_once(n + 1)
    assert not np.array_equal(out_equal, head_base[:n])
    np.testing.assert_array_equal(out_equal, out_plus_1[:n])


@pytest.mark.parametrize(
    "n_train,negative_selection_range",
    [(80, 1.0), (1100, 1.0), (1100, 250)],
)
def test_equal_size_momentum_transform_uses_transform_mode(
    monkeypatch, n_train, negative_selection_range
):
    from umap import layouts

    X_all, _ = make_blobs(
        n_samples=2 * n_train + 1,
        n_features=6,
        centers=5,
        random_state=42,
    )
    X_all = X_all.astype(np.float32)
    X_train = X_all[:n_train]
    X_test_plus_1 = X_all[n_train:]
    X_test = X_test_plus_1[:n_train]

    model = UMAP(
        n_neighbors=10,
        n_epochs=15,
        init="random",
        optimizer="momentum",
        compatibility_layout=False,
        negative_selection_range=negative_selection_range,
        exclude_graph_neighbors=True,
        random_state=42,
        transform_seed=42,
    ).fit(X_train)

    observed = []
    if n_train <= 1024:
        kernel_attr = "optimize_small_layout_euclidean_single_epoch_momentum"
        from_idx, to_idx, ranks_idx = 17, 18, None
    else:
        kernel_attr = "optimize_layout_euclidean_single_epoch_momentum"
        from_idx, to_idx, ranks_idx = 16, 17, 18

    original_kernel = getattr(layouts, kernel_attr)

    def spy_kernel(*args, **kwargs):
        from_order = args[from_idx]
        to_order = args[to_idx]
        ranks = args[ranks_idx].copy() if ranks_idx is not None else None
        observed.append(
            (from_order is to_order, from_order.copy(), to_order.copy(), ranks)
        )
        return original_kernel(*args, **kwargs)

    monkeypatch.setattr(layouts, kernel_attr, spy_kernel)

    emb_equal = model.transform(X_test)
    assert np.isfinite(emb_equal).all()
    equal_calls = list(observed)
    observed.clear()

    emb_plus_1 = model.transform(X_test_plus_1)
    assert np.isfinite(emb_plus_1).all()
    plus_1_calls = list(observed)

    assert len(equal_calls) >= 2
    assert all(not aliased for aliased, _, _, _ in equal_calls)
    if negative_selection_range == 1.0:
        # After epoch 0, full-range transform shuffles from_node_order and
        # to_node_order independently.
        _, from_1, to_1, _ = equal_calls[1]
        assert not np.array_equal(from_1, to_1)
    else:
        # Epoch 0 uses initial projection ranks before any node_order shuffle.
        _, _, _, ranks_equal_0 = equal_calls[0]
        _, _, _, ranks_plus_1_0 = plus_1_calls[0]
        np.testing.assert_array_equal(ranks_equal_0, ranks_plus_1_0[:n_train])


@pytest.mark.parametrize("optimizer", MODERN_OPTIMIZERS)
def test_equal_size_generic_transform_separates_node_orders(monkeypatch, optimizer):
    from umap import layouts

    n_train = 80
    X_all, _ = make_blobs(
        n_samples=2 * n_train,
        n_features=6,
        centers=4,
        random_state=42,
    )
    X_all = X_all.astype(np.float32)
    X_train = X_all[:n_train]
    X_test = X_all[n_train:]

    kernel_attr = f"_optimize_layout_generic_single_epoch_{optimizer}"
    from_idx, to_idx = (18, 19) if optimizer == "momentum" else (22, 23)
    original_kernel = getattr(layouts, kernel_attr)
    observed = []

    def spy_kernel(*args, **kwargs):
        from_order = args[from_idx]
        to_order = args[to_idx]
        observed.append((from_order is to_order, from_order.copy(), to_order.copy()))
        return original_kernel(*args, **kwargs)

    monkeypatch.setattr(layouts, kernel_attr, spy_kernel)

    model = UMAP(
        n_neighbors=10,
        n_epochs=15,
        init="random",
        output_metric="manhattan",
        optimizer=optimizer,
        compatibility_layout=False,
        random_state=42,
        transform_seed=42,
    ).fit(X_train)

    assert observed and all(aliased for aliased, _, _ in observed)
    observed.clear()

    transformed = model.transform(X_test)
    assert transformed.shape == (n_train, 2)
    assert np.isfinite(transformed).all()
    assert observed
    assert all(not aliased for aliased, _, _ in observed)
    assert not np.array_equal(observed[0][1], observed[0][2])
