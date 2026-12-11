"""Checks for the radial-table Adam kernel: lookup tables, the stateless
firing schedule, negative sampling and the epoch kernel."""

import numpy as np
import pytest

from umap import UMAP, layouts


@pytest.fixture
def traced_layout(monkeypatch):
    calls, keys = [], []
    epoch, make = layouts._radial_table_adam_epoch, layouts._make_repulsion_table

    def traced_epoch(*args, **kwargs):
        calls.append(int(args[12]))
        return epoch(*args, **kwargs)

    def traced_make(*args, **kwargs):
        keys.append(tuple(args))
        return make(*args, **kwargs)

    monkeypatch.setattr(layouts, "_radial_table_adam_epoch", traced_epoch)
    monkeypatch.setattr(layouts, "_make_repulsion_table", traced_make)
    return calls, keys


def test_repulsion_table_support_and_accuracy():
    a, b, gamma, scale = 1.5, 0.9, 1.0, 0.75
    table = layouts._make_repulsion_table(a, b, gamma, scale, 9)
    assert table.shape == (60 * 513,)
    assert np.isfinite(table).all()
    for value in (np.float32(0), np.float32(2.0**-41), np.float32(2.0**20), np.float32(np.inf)):
        assert layouts._repulsion_table_lookup(value, table, 9) == -1.0
    for value in np.geomspace(2.0**-39, 2.0**19, 500).astype(np.float32):
        radius = np.sqrt(float(value))
        c = scale * 2 * gamma * b / ((0.001 + value) * (1 + a * float(value)**b))
        expected = min(gamma, 16.0) * np.tanh(c * radius / gamma) / radius
        assert layouts._repulsion_table_lookup(value, table, 9) == pytest.approx(expected, rel=1e-5)


def test_radial_tables_rebuilt_for_final_fit_and_transform(traced_layout):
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
def test_ineligible_fit_computes_forces_directly(traced_layout, overrides, size):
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
def test_extended_fit_uses_radial_tables(traced_layout, overrides):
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
    make_table = layouts._make_repulsion_table
    for use_table in (False, True):
        h = head.copy()
        t = h if not transform else tail.copy()
        enable = use_table
        if optimizer == "adam" and not use_table:
            # Same kernel and negatives, but every lookup misses (-1), so each
            # repulsion is computed directly.
            enable = True
            layouts._make_repulsion_table = lambda *args: np.full_like(make_table(*args), -1.0)
        try:
            out = layouts.optimize_layout_euclidean(
                h, t, None, None, 2, n_tail, epochs_per_sample, 1.577, 0.895,
                np.zeros(3, dtype=np.int64), 1.0, 1.0, 5.0,
                tqdm_kwds={"disable": True}, csr_indptr=indptr, csr_indices=indices,
                csr_data=data, optimizer=optimizer,
                random_state=np.random.RandomState(0), _enable_radial_tables=enable,
            )
        finally:
            layouts._make_repulsion_table = make_table
        results.append((head, out.copy()))
    return results


@pytest.mark.parametrize("optimizer", ["adam", "momentum"])
@pytest.mark.parametrize("n_components,transform", [(2, False), (3, False), (2, True)])
def test_repulsion_table_matches_direct(traced_layout, optimizer, n_components, transform):
    calls, keys = traced_layout
    (start, direct), (_, tabled) = _two_epoch_layouts(optimizer, n_components, transform)
    assert keys  # the table path ran for the _enable_radial_tables=True layout
    assert bool(calls) == (optimizer == "adam")
    step_direct = direct - start
    step_tabled = tabled - start
    assert np.abs(step_direct).max() > 0
    # Absolute tolerance relative to the step scale: a coordinate whose
    # gradient nearly cancels turns the table's 1e-4 relative error per term
    # into a large relative error of a tiny step.
    np.testing.assert_allclose(
        step_tabled, step_direct, rtol=1e-3, atol=1e-3 * np.abs(step_direct).max()
    )


def _random_table_graph(rng, n, k, dim):
    embedding = rng.normal(scale=3.0, size=(n, dim)).astype(np.float32)
    indices = np.sort(
        np.stack([rng.choice(n, k, replace=False) for _ in range(n)]), axis=1
    ).astype(np.int32).ravel()
    indptr = np.arange(0, n * k + 1, k, dtype=np.int32)
    epochs_per_sample = rng.uniform(1.0, 3.0, n * k)
    # The kernel's view of the graph: targets and fixed-point firing rates.
    return embedding, indptr, (indices, layouts._edge_firing_rates(epochs_per_sample))


def _radial_table_adam_epochs(embedding, indptr, edges, n_epochs, n_workers, table, *,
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
        layouts._radial_table_adam_epoch(
            e, e, indptr, *edges, n, 1.577, 0.895, 1.0, dim, 1.0, 5 / 1.5, epoch,
            updates, adam_m, adam_v, 0.9, 0.99, to_order, source_ranks,
            n if selection_range is None else selection_range, -1.0, exclude, table,
            layouts._make_attraction_table(1.577, 0.895), n_workers, hash_key,
            positions,
        )
        updates[:] = 0.0
    return e


@pytest.mark.parametrize("hash_key", [-1, 99])
@pytest.mark.parametrize("dim", [2, 3])
def test_radial_table_adam_ignores_worker_split(dim, hash_key):
    # Sources are claimed dynamically across workers; the gradient pass only
    # reads the embeddings and each source writes only its own row, so the
    # result must not depend on the worker split.
    rng = np.random.RandomState(3)
    embedding, indptr, edges = _random_table_graph(rng, 1500, 8, dim)
    table = layouts._make_repulsion_table(1.577, 0.895, 1.0, 1.0, 9)
    one = _radial_table_adam_epochs(embedding, indptr, edges, 4, 1, table, hash_key=hash_key)
    four = _radial_table_adam_epochs(embedding, indptr, edges, 4, 4, table, hash_key=hash_key)
    assert not np.array_equal(one, embedding)
    np.testing.assert_array_equal(one, four)


@pytest.mark.parametrize("exclude", [False, True])
@pytest.mark.parametrize("dim", [2, 3])
def test_window_copy_matches_indirect_negatives(dim, exclude):
    # Reading the hard-negative window from a projection-ordered copy of the
    # embedding must give exactly the indirect to_node_order result.
    rng = np.random.RandomState(5)
    n, window = 3000, 400
    embedding, indptr, edges = _random_table_graph(rng, n, 8, dim)
    table = layouts._make_repulsion_table(1.577, 0.895, 1.0, window / n, 9)
    results = [
        _radial_table_adam_epochs(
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


def test_stateless_schedule_matches_stateful():
    rng = np.random.RandomState(7)
    epochs_per_sample = np.concatenate(
        [np.ones(50), rng.uniform(1.0, 200.0, 4000), [2.0, 3.0, 4.0, 1.5, 2.5]]
    )
    firing_rates = layouts._edge_firing_rates(epochs_per_sample)
    n_epochs = 200
    fired, negatives = _stateful_replay(epochs_per_sample, n_epochs)
    stateless_fired = np.zeros_like(fired)
    stateless_negatives = np.zeros_like(negatives)
    for n in range(n_epochs):
        for k in range(firing_rates.shape[0]):
            count = layouts._edge_firing(firing_rates[k], n)
            if count:
                stateless_fired[n, k] = True
                stateless_negatives[k] += layouts._negatives_for_firing(count, 5 / 1.5)
    # Same firing epochs except at rare rounding boundaries.
    assert np.mean(fired != stateless_fired) < 1e-4
    np.testing.assert_array_equal(fired.sum(axis=0)[:50], stateless_fired.sum(axis=0)[:50])
    # Negatives are counted at ideal firing times: a few per edge at most.
    assert np.abs(negatives - stateless_negatives).max() <= 4
    assert abs(stateless_negatives.sum() / negatives.sum() - 1.0) < 0.01


def test_stateful_schedule_at_agrees_with_firing():
    rng = np.random.RandomState(8)
    epochs_per_sample = rng.uniform(1.0, 50.0, 3000)
    firing_rates = layouts._edge_firing_rates(epochs_per_sample)
    for n in (0, 1, 7, 50, 123):
        _, _, next_sample = layouts._stateful_schedule_at(epochs_per_sample, 5.0, n)
        due = next_sample <= n
        fires = np.array(
            [layouts._edge_firing(r, n) > 0 for r in firing_rates]
        )
        assert np.mean(due != fires) < 1e-3


def test_ineligible_fit_builds_stateful_schedule_once(monkeypatch):
    # Rebuilding every epoch would redraw negatives already drawn at late
    # firings (~10% extra repulsion); the general kernel must carry it forward.
    built = []
    schedule_at = layouts._stateful_schedule_at

    def traced(*args):
        built.append(args[2])
        return schedule_at(*args)

    monkeypatch.setattr(layouts, "_stateful_schedule_at", traced)
    x = np.random.RandomState(31).normal(size=(1300, 4)).astype(np.float32)
    y = UMAP(compatibility_layout=False, optimizer="adam", init="random", n_neighbors=10,
             n_epochs=12, n_jobs=1, random_state=42, a=1.5, b=2.0).fit_transform(x)
    assert np.isfinite(y).all()
    assert built == [0]

@pytest.mark.parametrize("b", [0.6, 0.895, 1.2])
def test_attraction_table_matches_direct(b):
    a = 1.577
    table = layouts._make_attraction_table(a, b)
    attraction = -2.0 * a * b
    empty = np.zeros(0, dtype=np.float32)
    t = np.float32(2.0) ** np.random.RandomState(0).uniform(-34, 14, 20000).astype(np.float32)
    tabled = np.array([layouts._attraction_coefficient(x, a, b, attraction, table) for x in t])
    direct = np.array([layouts._attraction_coefficient(x, a, b, attraction, empty) for x in t])
    np.testing.assert_allclose(tabled, direct, rtol=2e-4)
    # Outside the table the coefficient is computed directly.
    for x in (np.float32(2.0**-33), np.float32(2.0**12)):
        assert layouts._attraction_coefficient(x, a, b, attraction, table) == layouts._attraction_coefficient(
            x, a, b, attraction, empty
        )
    assert layouts._attraction_coefficient(np.float32(0.0), a, b, attraction, table) == 0.0


_MASK64 = (1 << 64) - 1
_MASK32 = (1 << 32) - 1


def _reference_source_gradient(
    source, embedding, indptr, edges, n, epoch, a, b, gamma, rate_ratio, order, ranks,
    selection_range, scaling, exclude, table, attraction_table, hash_key, hash_negatives,
    negative_positions, use_window,
):
    """Plain-Python statement of the radial-table sampling and forces for one source."""
    dim = embedding.shape[1]
    lo, hi = indptr[source], indptr[source + 1]
    indices, firing_rates = edges
    row_targets = set(int(t) for t in indices[lo:hi])
    positives, total = [], 0
    for e in range(lo, hi):
        rate = int(firing_rates[e])
        if epoch < 1 or (epoch * rate) % (1 << 31) >= rate:
            continue
        positives.append(int(indices[e]))
        total += layouts._negatives_for_firing((epoch * rate) >> 31, rate_ratio)
    if hash_negatives:
        start, span = 0, n
    else:
        start, span = layouts.get_range_limits(ranks[source], selection_range, n), selection_range
    x = int(layouts._splitmix64(np.uint64(
        int(hash_key)
        ^ ((source * 0x9E3779B97F4A7C15) & _MASK64)
        ^ ((epoch * 0xD1B54A32D192ED03) & _MASK64)
    )))
    negatives = []
    for _ in range(total):
        x = (x + 0x9E3779B9) & _MASK32
        row = start + ((x * span) >> 32)
        node = row if hash_negatives else int(order[row])
        if not hash_negatives and not use_window:
            row = node
        if exclude and (node == source or node in row_targets):
            continue
        negatives.append(row)
    attraction = -2.0 * a * b
    gradient = np.zeros(dim, dtype=np.float32)
    current = embedding[source]
    for row in positives:
        delta = current - embedding[row]
        coeff = layouts._attraction_coefficient(
            np.float32(np.dot(delta, delta)), a, b, attraction, attraction_table
        )
        gradient += np.float32(coeff) * delta
    for row in negatives:
        delta = current - negative_positions[row]
        coeff = layouts._repulsion_coefficient(
            np.float32(np.dot(delta, delta)), table, scaling, gamma, a, b
        )
        gradient += np.float32(coeff) * delta
    return gradient, len(positives), len(negatives)


@pytest.mark.parametrize("mode", ["window", "indirect", "hash"])
@pytest.mark.parametrize("exclude", [False, True])
@pytest.mark.parametrize("dim", [2, 3])
def test_source_samples_and_forces_match_reference(dim, exclude, mode):
    rng = np.random.RandomState(9)
    n, window, a, b, gamma, rate_ratio = 1200, 300, 1.577, 0.895, 1.0, 5 / 1.5
    embedding, indptr, edges = _random_table_graph(rng, n, 12, dim)
    scaling = window / n
    table = layouts._make_repulsion_table(a, b, gamma, scaling, 9)
    attraction_table = layouts._make_attraction_table(a, b)
    order, ranks = layouts._projection_order_and_source_ranks(
        embedding, embedding, np.random.RandomState(2)
    )
    hash_negatives = mode == "hash"
    use_window = mode == "window"
    positions = np.empty_like(embedding)
    layouts._gather_rows(embedding, order, positions)
    negative_positions = positions if use_window else embedding
    selection_range = n if hash_negatives else window
    key = np.uint64(layouts._splitmix64(np.uint64(99)))
    slots = int(np.floor(rate_ratio)) + 1
    fired_edges = np.empty(64, np.intp)
    positive_rows = np.empty(64, np.intp)
    negative_rows = np.empty(64 * slots, np.intp)
    for epoch in (0, 2, 3, 7):
        updates = np.zeros((n, dim), dtype=np.float32)
        for source in range(0, n, 7):
            n_pos, n_neg = layouts._resolve_source_samples(
                source, embedding, indptr, *edges, rate_ratio, epoch, order, ranks,
                selection_range, False, exclude, hash_negatives, key,
                negative_positions, use_window, fired_edges, positive_rows,
                negative_rows,
            )
            layouts._source_forces(
                source, embedding, embedding, a, b, gamma, updates, scaling, table,
                attraction_table, negative_positions, n_pos, n_neg, positive_rows,
                negative_rows,
            )
            expected, e_pos, e_neg = _reference_source_gradient(
                source, embedding, indptr, edges, n, epoch, a, b, gamma, rate_ratio,
                order, ranks, selection_range, scaling, exclude, table,
                attraction_table, key, hash_negatives, negative_positions, use_window,
            )
            assert (n_pos, n_neg) == (e_pos, e_neg)
            np.testing.assert_allclose(updates[source], expected, rtol=1e-4, atol=1e-5)
        if epoch:
            assert np.abs(updates).max() > 0


def test_weyl_negatives_cover_the_window_evenly():
    # A source's negatives are quantiles x / 2^32 of a golden-ratio sequence:
    # any 25 consecutive ones leave no gap wider than about a fifth of the
    # window, and the epoch-to-epoch starts are well mixed.
    step, span = 0x9E3779B9, 100_000
    for seed in (0, 12345, 2**31 + 7):
        x, rows = seed & _MASK32, []
        for _ in range(25):
            x = (x + step) & _MASK32
            rows.append((x * span) >> 32)
        gaps = np.diff(np.sort(np.concatenate([[0], rows, [span]])))
        assert gaps.max() < 0.2 * span
    starts = [
        int(layouts._splitmix64(np.uint64(((7 * 0x9E3779B97F4A7C15) & _MASK64) ^ ((e * 0xD1B54A32D192ED03) & _MASK64)))) & _MASK32
        for e in range(1, 2001)
    ]
    counts = np.histogram(np.array(starts) / 2.0**32, bins=10, range=(0, 1))[0]
    assert counts.min() > 150
