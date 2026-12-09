"""Focused checks for the eligible 2D Adam radial lookup path."""

import numpy as np
import pytest

from umap import UMAP, layouts


@pytest.fixture
def traced_layout(monkeypatch):
    calls, keys = [], []
    epoch, make = layouts._l9_single_epoch_adam, layouts._l9_make_table

    def traced_epoch(*args, **kwargs):
        calls.append(int(args[11]))
        return epoch(*args, **kwargs)

    def traced_make(*args, **kwargs):
        keys.append(tuple(args))
        return make(*args, **kwargs)

    monkeypatch.setattr(layouts, "_l9_single_epoch_adam", traced_epoch)
    monkeypatch.setattr(layouts, "_l9_make_table", traced_make)
    return calls, keys


def test_l9_lookup_support_and_accuracy():
    a, b, gamma, scale = 1.5, 0.9, 1.0, 0.75
    table = layouts._l9_make_table(a, b, gamma, scale, 9)
    assert table.shape == (60 * 513,)
    assert np.isfinite(table).all()
    for value in (np.float32(0), np.float32(2.0**-41), np.float32(2.0**20), np.float32(np.inf)):
        assert layouts._l9_lookup(value, table, 9) == -1.0
    for value in np.geomspace(2.0**-39, 2.0**19, 500).astype(np.float32):
        radius = np.sqrt(float(value))
        c = scale * 2 * gamma * b / ((0.001 + value) * (1 + a * float(value)**b))
        expected = min(gamma, 16.0) * np.tanh(c * radius / gamma) / radius
        assert layouts._l9_lookup(value, table, 9) == pytest.approx(expected, rel=1e-5)


def test_l9_final_fit_rebuild_and_transform(traced_layout):
    calls, keys = traced_layout
    x = np.random.RandomState(17).normal(size=(1300, 4)).astype(np.float32)
    model = UMAP(compatibility_layout=False, optimizer="adam", init="random", n_neighbors=10,
                 n_epochs=50, n_jobs=1, random_state=42, negative_selection_range=200)
    y = model.fit_transform(x)
    assert y.shape == (1300, 2) and np.isfinite(y).all()
    assert calls == list(range(50))
    assert len(keys) > 1 and len(set(keys)) == len(keys)
    before = len(calls)
    assert np.isfinite(model.transform(x[:5])).all()  # small batch: native kernel
    assert len(calls) == before
    assert np.isfinite(model.transform(x + 0.01)).all()
    assert len(calls) > before


@pytest.mark.parametrize("overrides,size", [
    ({}, 500),
    ({"a": 1.5, "b": 2.0}, 1300),
    ({"repulsion_strength": 0.0}, 1300),
    ({"densmap": True}, 1300),
])
def test_l9_ineligible_fit_uses_native(traced_layout, overrides, size):
    calls, keys = traced_layout
    x = np.random.RandomState(31).normal(size=(size, 4)).astype(np.float32)
    params = dict(compatibility_layout=False, optimizer="adam", init="random", n_neighbors=10,
                  n_epochs=12, n_jobs=1, random_state=42)
    y = UMAP(**(params | overrides)).fit_transform(x)
    assert np.isfinite(y).all()
    assert calls == [] and keys == []


@pytest.mark.parametrize("overrides", [
    {"n_components": 3},
    {"exclude_graph_neighbors": True},
    {"optimizer": "momentum"},
])
def test_l9_extended_fit_uses_table(traced_layout, overrides):
    calls, keys = traced_layout
    x = np.random.RandomState(31).normal(size=(1300, 4)).astype(np.float32)
    params = dict(compatibility_layout=False, optimizer="adam", init="random", n_neighbors=10,
                  n_epochs=12, n_jobs=1, random_state=42)
    y = UMAP(**(params | overrides)).fit_transform(x)
    assert np.isfinite(y).all()
    assert keys
    if overrides.get("optimizer") != "momentum":
        assert calls == list(range(12))


def _two_epoch_layouts(optimizer, n_components, transform):
    rng = np.random.RandomState(5)
    n_tail = 1500
    n_head = 1200 if transform else n_tail
    tail = rng.normal(scale=3.0, size=(n_tail, n_components)).astype(np.float32)
    head = (
        rng.normal(scale=3.0, size=(n_head, n_components)).astype(np.float32)
        if transform else tail
    )
    k = 8
    indices = np.sort(
        np.stack([rng.choice(n_tail, k, replace=False) for _ in range(n_head)]), axis=1
    ).astype(np.int32).ravel()
    indptr = np.arange(0, n_head * k + 1, k, dtype=np.int32)
    data = rng.uniform(0.1, 1.0, n_head * k).astype(np.float32)
    epochs_per_sample = np.ones(n_head * k, dtype=np.float64)
    results = []
    make_table = layouts._l9_make_table
    for use_table in (False, True):
        h = head.copy()
        t = h if not transform else tail.copy()
        enable = use_table
        if optimizer == "adam" and not use_table:
            # Same kernel and negatives, but every lookup misses (-1), so each
            # repulsion is computed directly.
            enable = True
            layouts._l9_make_table = lambda *args: np.full_like(make_table(*args), -1.0)
        try:
            out = layouts.optimize_layout_euclidean(
                h, t, None, None, 2, n_tail, epochs_per_sample, 1.577, 0.895,
                np.zeros(3, dtype=np.int64), 1.0, 1.0, 5.0,
                tqdm_kwds={"disable": True}, csr_indptr=indptr, csr_indices=indices,
                csr_data=data, optimizer=optimizer,
                random_state=np.random.RandomState(0), _enable_l9=enable,
            )
        finally:
            layouts._l9_make_table = make_table
        results.append((head, out.copy()))
    return results


@pytest.mark.parametrize("optimizer", ["adam", "momentum"])
@pytest.mark.parametrize("n_components,transform", [(2, False), (3, False), (2, True)])
def test_l9_table_matches_direct_repulsion(traced_layout, optimizer, n_components, transform):
    calls, keys = traced_layout
    (start, direct), (_, tabled) = _two_epoch_layouts(optimizer, n_components, transform)
    assert keys  # the table path ran for the _enable_l9=True layout
    assert bool(calls) == (optimizer == "adam")
    step_direct = direct - start
    step_tabled = tabled - start
    assert np.abs(step_direct).max() > 0
    np.testing.assert_allclose(step_tabled, step_direct, rtol=1e-3, atol=1e-5)


def _random_l9_graph(rng, n, k, dim):
    embedding = rng.normal(scale=3.0, size=(n, dim)).astype(np.float32)
    indices = np.sort(
        np.stack([rng.choice(n, k, replace=False) for _ in range(n)]), axis=1
    ).astype(np.int32).ravel()
    indptr = np.arange(0, n * k + 1, k, dtype=np.int32)
    epochs_per_sample = rng.uniform(1.0, 3.0, n * k)
    return embedding, indptr, layouts._l9_edges(indices, epochs_per_sample)


def _l9_epochs(embedding, indptr, edges, n_epochs, n_workers, table, *,
               selection_range=None, window=None, exclude=False, hash_key=-1,
               projection_state=None):
    n, dim = embedding.shape
    e = embedding.copy()
    updates = np.zeros((n, dim), dtype=np.float32)
    adam_m = np.zeros((n, dim), dtype=np.float32)
    adam_v = np.zeros((n, dim), dtype=np.float32)
    identity = np.arange(n, dtype=np.int32)
    for epoch in range(n_epochs):
        to_order, source_ranks, positions = identity, identity, np.zeros((0, dim), np.float32)
        if projection_state is not None:
            to_order, source_ranks = layouts._projection_order_and_source_ranks(
                e, e, projection_state
            )
            if window:
                positions = np.empty_like(e)
                layouts._gather_rows(e, to_order, positions)
        layouts._l9_single_epoch_adam(
            e, e, indptr, edges, n, 1.577, 0.895, 1.0, dim, 1.0, 5 / 1.5, epoch,
            updates, adam_m, adam_v, 0.9, 0.99, to_order, source_ranks,
            n if selection_range is None else selection_range, -1.0, exclude, table,
            layouts._l9_make_attraction_table(1.577, 0.895), n_workers, hash_key,
            positions,
        )
        updates[:] = 0.0
    return e


@pytest.mark.parametrize("hash_key", [-1, 99])
@pytest.mark.parametrize("dim", [2, 3])
def test_l9_result_ignores_worker_split(dim, hash_key):
    # Sources are claimed dynamically across workers; the gradient pass only
    # reads the embeddings and each source writes only its own row, so the
    # result must not depend on the worker split.
    rng = np.random.RandomState(3)
    embedding, indptr, edges = _random_l9_graph(rng, 1500, 8, dim)
    table = layouts._l9_make_table(1.577, 0.895, 1.0, 1.0, 9)
    one = _l9_epochs(embedding, indptr, edges, 4, 1, table, hash_key=hash_key)
    four = _l9_epochs(embedding, indptr, edges, 4, 4, table, hash_key=hash_key)
    assert not np.array_equal(one, embedding)
    np.testing.assert_array_equal(one, four)


@pytest.mark.parametrize("exclude", [False, True])
@pytest.mark.parametrize("dim", [2, 3])
def test_l9_window_copy_matches_indirect_negatives(dim, exclude):
    # Reading the hard-negative window from a projection-ordered copy of the
    # embedding must give exactly the indirect to_node_order result.
    rng = np.random.RandomState(5)
    n, window = 3000, 400
    embedding, indptr, edges = _random_l9_graph(rng, n, 8, dim)
    table = layouts._l9_make_table(1.577, 0.895, 1.0, window / n, 9)
    results = [
        _l9_epochs(
            embedding, indptr, edges, 4, 4, table, selection_range=window, window=use_window,
            exclude=exclude, projection_state=np.random.RandomState(11),
        )
        for use_window in (False, True)
    ]
    assert not np.array_equal(results[0], embedding)
    np.testing.assert_array_equal(results[0], results[1])


@pytest.mark.parametrize("kind", ["normal", "outliers", "ties", "nan"])
@pytest.mark.parametrize("symmetric", [True, False])
@pytest.mark.parametrize("n", [1, 37, 5000, 70000])
def test_parallel_projection_sort_matches_serial(n, symmetric, kind):
    rng = np.random.default_rng(n)
    tail = rng.normal(size=n)
    if kind == "outliers":
        tail[: max(1, n // 1000)] = 1e6
    elif kind == "ties":
        tail = np.round(tail, 1)
    elif kind == "nan":
        tail[::97] = np.nan
    head = tail[:0] if symmetric else rng.normal(size=max(1, n // 3))
    serial = layouts._bucket_projection_order(tail, head, symmetric)
    for shift in (0, 6, 12):
        parallel = layouts._parallel_bucket_projection_order(
            tail, head, symmetric, 7, shift
        )
        for expected, actual in zip(serial, parallel):
            np.testing.assert_array_equal(actual, expected)


def test_projection_order_dispatch_is_size_independent(monkeypatch):
    rng = np.random.RandomState(0)
    embedding = rng.normal(size=(40000, 2)).astype(np.float32)
    serial = layouts._projection_order_and_source_ranks(
        embedding, embedding, np.random.RandomState(1)
    )
    monkeypatch.setattr(layouts, "PARALLEL_PROJECTION_SORT_MIN_SIZE", 1000)
    parallel = layouts._projection_order_and_source_ranks(
        embedding, embedding, np.random.RandomState(1)
    )
    for expected, actual in zip(serial, parallel):
        np.testing.assert_array_equal(actual, expected)


def _stateful_replay(epochs_per_sample, n_epochs, negative_sample_rate=5.0):
    epn = epochs_per_sample / negative_sample_rate * 1.5
    next_sample = epochs_per_sample.copy()
    next_negative = epn.copy()
    fired = np.zeros((n_epochs, epochs_per_sample.shape[0]), dtype=bool)
    negatives = np.zeros(epochs_per_sample.shape[0], dtype=np.int64)
    for n in range(n_epochs):
        active = next_sample <= n
        fired[n] = active
        next_sample[active] += epochs_per_sample[active]
        k = ((n - next_negative[active]) / epn[active]).astype(np.int64)
        negatives[active] += k
        next_negative[active] += k * epn[active]
    return fired, negatives


def test_l9_stateless_schedule_matches_stateful():
    rng = np.random.RandomState(7)
    epochs_per_sample = np.concatenate(
        [np.ones(50), rng.uniform(1.0, 200.0, 4000), [2.0, 3.0, 4.0, 1.5, 2.5]]
    )
    edges = layouts._l9_edges(np.zeros(epochs_per_sample.shape[0], np.int32), epochs_per_sample)
    n_epochs = 200
    fired, negatives = _stateful_replay(epochs_per_sample, n_epochs)
    stateless_fired = np.zeros_like(fired)
    stateless_negatives = np.zeros_like(negatives)
    for n in range(n_epochs):
        for k in range(edges.shape[0]):
            count = layouts._l9_firing(np.float64(edges[k]["rate"]), n)
            if count:
                stateless_fired[n, k] = True
                stateless_negatives[k] += layouts._l9_negatives_for_firing(count, 5 / 1.5)
    # Same firing epochs except at rare rounding boundaries.
    assert np.mean(fired != stateless_fired) < 1e-4
    np.testing.assert_array_equal(fired.sum(axis=0)[:50], stateless_fired.sum(axis=0)[:50])
    # Negatives are counted at ideal firing times: a few per edge at most.
    assert np.abs(negatives - stateless_negatives).max() <= 4
    assert abs(stateless_negatives.sum() / negatives.sum() - 1.0) < 0.01


def test_l9_stateful_schedule_at_agrees_with_firing():
    rng = np.random.RandomState(8)
    epochs_per_sample = rng.uniform(1.0, 50.0, 3000)
    edges = layouts._l9_edges(np.zeros(3000, np.int32), epochs_per_sample)
    for n in (0, 1, 7, 50, 123):
        _, _, next_sample = layouts._stateful_schedule_at(epochs_per_sample, 5.0, n)
        due = next_sample <= n
        fires = np.array(
            [layouts._l9_firing(np.float64(r), n) > 0 for r in edges["rate"]]
        )
        assert np.mean(due != fires) < 1e-3


@pytest.mark.parametrize("b", [0.6, 0.895, 1.2])
def test_l9_attraction_table_matches_direct(b):
    a = 1.577
    table = layouts._l9_make_attraction_table(a, b)
    attraction = -2.0 * a * b
    empty = np.zeros(0, dtype=np.float32)
    t = np.float32(2.0) ** np.random.RandomState(0).uniform(-34, 14, 20000).astype(np.float32)
    tabled = np.array([layouts._l9_attraction(x, a, b, attraction, table) for x in t])
    direct = np.array([layouts._l9_attraction(x, a, b, attraction, empty) for x in t])
    np.testing.assert_allclose(tabled, direct, rtol=2e-4)
    # Outside the table the coefficient is computed directly.
    for x in (np.float32(2.0**-33), np.float32(2.0**12)):
        assert layouts._l9_attraction(x, a, b, attraction, table) == layouts._l9_attraction(
            x, a, b, attraction, empty
        )
    assert layouts._l9_attraction(np.float32(0.0), a, b, attraction, table) == 0.0


_MASK64 = (1 << 64) - 1


def _reference_source_gradient(
    source, embedding, indptr, edges, n, epoch, a, b, gamma, rate_ratio, order, ranks,
    selection_range, scaling, exclude, table, attraction_table, hash_key,
    negative_positions, use_window,
):
    """Plain-Python statement of the l9 event sequence and forces."""
    dim = embedding.shape[1]
    hash_negatives = hash_key is not None
    start = layouts.get_range_limits(ranks[source], selection_range, n)
    lo, hi = indptr[source], indptr[source + 1]
    row_targets = edges["to"][lo:hi]
    positives, negatives = [], []
    for e in range(lo, hi):
        fired = layouts._l9_firing(np.float64(edges[e]["rate"]), epoch)
        if fired == 0:
            continue
        positives.append(int(edges[e]["to"]))
        count = layouts._l9_negatives_for_firing(fired, rate_ratio)
        stream = int(layouts._splitmix64(np.uint64(
            (int(hash_key) ^ ((e * 0xD1B54A32D192ED03) & _MASK64)) & _MASK64
        ))) if hash_negatives else 0
        selection, step = (e * epoch) % selection_range, e % selection_range
        for _ in range(count):
            if hash_negatives:
                stream = (stream * 6364136223846793005 + 1442695040888963407) & _MASK64
                row = ((stream >> 32) * n) >> 32
                node = row
            else:
                selection = (selection + step) % selection_range
                row = start + selection
                node = int(order[row])
                if not use_window:
                    row = node
            if exclude and (node == source or node in row_targets):
                continue
            negatives.append(row)
    attraction = -2.0 * a * b
    gradient = np.zeros(dim, dtype=np.float32)
    current = embedding[source]
    for row in positives:
        delta = current - embedding[row]
        coeff = layouts._l9_attraction(
            np.float32(np.dot(delta, delta)), a, b, attraction, attraction_table
        )
        gradient += np.float32(coeff) * delta
    for row in negatives:
        delta = current - negative_positions[row]
        coeff = layouts._l9_repulsion(
            np.float32(np.dot(delta, delta)), table, scaling, gamma, a, b
        )
        gradient += np.float32(coeff) * delta
    return gradient


@pytest.mark.parametrize("exclude", [False, True])
@pytest.mark.parametrize("hash_key", [None, 99])
@pytest.mark.parametrize("dim", [2, 3])
def test_l9_source_gradient_matches_reference(dim, hash_key, exclude):
    rng = np.random.RandomState(9)
    n, window, a, b, gamma, rate_ratio = 1200, 300, 1.577, 0.895, 1.0, 5 / 1.5
    embedding, indptr, edges = _random_l9_graph(rng, n, 12, dim)
    scaling = window / n
    table = layouts._l9_make_table(a, b, gamma, scaling, 9)
    attraction_table = layouts._l9_make_attraction_table(a, b)
    order, ranks = layouts._projection_order_and_source_ranks(
        embedding, embedding, np.random.RandomState(2)
    )
    use_window = hash_key is None
    positions = np.empty_like(embedding)
    layouts._gather_rows(embedding, order, positions)
    negative_positions = positions if use_window else embedding
    selection_range = window if use_window else n
    key = np.uint64(layouts._splitmix64(np.uint64(hash_key or 0)))
    slots = int(np.floor(rate_ratio)) + 1
    scratch = (
        np.empty(64, np.intp), np.empty(64, np.int64), np.empty(64, np.intp),
        np.empty(64 * slots, np.intp),
    )
    for epoch in (0, 2, 3, 7):
        updates = np.zeros((n, dim), dtype=np.float32)
        for source in range(0, n, 7):
            layouts._l9_source_gradient(
                source, embedding, embedding, indptr, edges, a, b, gamma,
                rate_ratio, epoch, updates, order, ranks, selection_range,
                scaling, False, exclude, table, attraction_table, not use_window, key,
                negative_positions, use_window, *scratch,
            )
            expected = _reference_source_gradient(
                source, embedding, indptr, edges, n, epoch, a, b, gamma, rate_ratio,
                order, ranks, selection_range, scaling, exclude, table,
                attraction_table, None if use_window else key, negative_positions,
                use_window,
            )
            np.testing.assert_allclose(updates[source], expected, rtol=1e-4, atol=1e-5)
        if epoch:
            assert np.abs(updates).max() > 0
