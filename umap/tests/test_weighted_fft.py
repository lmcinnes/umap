"""The FFT must follow Adam's actual window and repulsion strength."""

import pickle

import numba
import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree
import pytest
from sklearn.base import clone

from umap import UMAP, layouts
from umap import _fft_repulsion as fft


def layout(
    size=2048, epochs=5, method="weighted_fft", init=None, random_state=None, **kwargs
):
    """A fixed graph and seed exercise the actual layout loop without kNN."""
    if init is None:
        init = np.random.default_rng(72).normal(size=(size, 2)).astype(np.float32)
    y = init.copy()
    return layouts.optimize_layout_euclidean(
        y,
        y,
        None,
        None,
        epochs,
        size,
        np.ones(size, dtype=np.float64),
        1.57,
        0.89,
        np.array([1, 2, 3], np.int64),
        csr_indptr=np.arange(size + 1, dtype=np.int32),
        csr_indices=np.roll(np.arange(size, dtype=np.int32), -1),
        random_state=np.random.RandomState(42)
        if random_state is None
        else random_state,
        repulsion_method=method,
        **kwargs,
    )


@pytest.fixture
def fields(monkeypatch):
    calls = []
    field = fft.WeightedRepulsion.epoch_field

    def capture(self, y, epoch, width, scale, *params):
        result = field(self, y, epoch, width, scale, *params)
        calls.append((epoch, width, scale, self.band))
        return result

    monkeypatch.setattr(fft.WeightedRepulsion, "epoch_field", capture)
    return calls


@pytest.mark.parametrize(
    "size,selection,expected",
    [
        (1999, "auto", 1999),
        (2000, "auto", 1000),
        (8000, "auto", 1200),
        (2048, 0.25, 512),
        (2048, 400, 400),
        (2048, 1, 200),
        (2048, 0.0001, 200),
        (2048, 1.0, 2048),
        (2048, 9000, 2048),
    ],
)
def test_selection_and_plain_scale(fields, size, selection, expected):
    y = layout(
        size,
        negative_selection_range=selection,
        negative_sample_scale_adaptation_samples=0,
    )
    assert np.isfinite(y).all()
    assert len(fields) == 4
    for epoch, width, scale, band in fields:
        assert width == expected and scale == expected / size
        assert (band is None) == (width == size)


def test_explicit_scale_applies_to_global_and_local(fields):
    for selection in (1.0, 0.25):
        fields.clear()
        layout(negative_selection_range=selection, negative_sample_scale=0.37)
        assert [scale for _, _, scale, _ in fields] == [0.37] * 4


def test_scale_prior_uses_resolved_range_before_kernel_minimum(fields):
    layout(negative_selection_range=50)
    assert fields[0][1] == 200
    assert fields[0][2] == pytest.approx((50 / 2048) ** 0.75)


def test_changes_recalibrate_immediately(fields, monkeypatch):
    original = layouts._create_adam_schedules

    def varying(*args):
        result = original(*args)
        result[-1][:] = [2048, 300, 300, 800, 2048, 800, 5]
        return result

    monkeypatch.setattr(layouts, "_create_adam_schedules", varying)
    layout(epochs=7, negative_sample_scale_adaptation_samples=0)
    assert [w for _, w, _, _ in fields] == [300, 300, 800, 2048, 800, 200]
    assert [s for _, _, s, _ in fields] == [w / 2048 for _, w, _, _ in fields]
    bands = [b for _, _, _, b in fields]
    assert bands[0] == bands[1] and bands[2] > bands[1]
    assert bands[3] is None and bands[4] is not None and bands[5] < bands[4]


def test_adaptation_and_projection_work(fields, monkeypatch):
    ratios = iter([1.0, 2.0])
    monkeypatch.setattr(
        layouts, "_sample_negative_force_ratio", lambda *args: next(ratios)
    )
    projections = []
    project = layouts._projection_order_for_direction

    def count(*args):
        projections.append(len(fields) + 1)
        return project(*args)

    monkeypatch.setattr(layouts, "_projection_order_for_direction", count)
    layout(epochs=40, negative_selection_range=0.25)
    prior = 0.25**0.75
    assert projections == [10, 20]
    assert len(fields) == 39
    for epoch, _, scale, _ in fields:
        assert scale == pytest.approx(prior if epoch < 20 else prior * 1.1**0.1)


@pytest.mark.parametrize("selection", [1.0, "auto", 0.25, 50])
def test_grid_limit_preserves_the_sampled_schedule(monkeypatch, selection):
    def fail(*args, **kwargs):
        raise fft.GridLimit()

    monkeypatch.setattr(fft.Mesh, "field", fail)
    settings = dict(epochs=40, negative_selection_range=selection)
    with pytest.warns(RuntimeWarning, match="grid budget") as seen:
        actual = layout(**settings)
    assert len(seen) == 1
    np.testing.assert_array_equal(actual, layout(method="sampled", **settings))


@pytest.mark.parametrize("dim", [2, 3])
def test_outliers_preserve_sampled_layout_and_caller_rng(dim):
    # Exercise a real budget failure without mocking the field or allocating
    # the oversized grid. Every epoch should reproduce the sampled control.
    y = np.random.default_rng(103).normal(size=(2048, dim)).astype("f")
    y[::101] *= 10000
    state = np.random.RandomState(42)
    reference = np.random.RandomState(42)
    stats = layouts._new_fft_stats(dim, "auto", None)
    with pytest.warns(RuntimeWarning, match="epoch 1.*padded grid") as caught:
        actual = layout(init=y, random_state=state, _fft_stats=stats)
    assert len(caught) == 1
    assert stats["fallback_epochs"] == 4
    assert stats["fft_epochs"] == stats["peak_cells"] == 0
    control = layout(init=y, method="sampled", random_state=reference)
    np.testing.assert_array_equal(actual, control)
    np.testing.assert_array_equal(state.randn(8), reference.randn(8))


def test_table_ineligible_falls_back():
    with pytest.warns(RuntimeWarning, match="radial tables"):
        y = layout(negative_sample_scale=0.0)
    np.testing.assert_array_equal(
        y, layout(method="sampled", negative_sample_scale=0.0)
    )


def test_small_input_uses_sampled_adam():
    # The small kernel needs the CSR edge weights as well.
    kwargs = dict(size=128, csr_data=np.ones(128, dtype=np.float32))
    with pytest.warns(RuntimeWarning, match="1,024"):
        y = layout(**kwargs)
    np.testing.assert_array_equal(y, layout(method="sampled", **kwargs))


@pytest.mark.parametrize("init", ["random", "recursive"])
def test_public_estimator_snapshots_and_transform(fields, init):
    x = np.random.default_rng(5).normal(size=(1300, 5)).astype(np.float32)
    model = UMAP(
        repulsion_method="weighted_fft",
        negative_selection_range=0.25,
        random_state=42,
        n_jobs=1,
        init=init,
        n_epochs=[0, 3, 9],
    )
    model.fit(x)
    assert model._optimizer == "adam" and not model._compatibility_layout
    copied = clone(model)
    assert copied.repulsion_method == "weighted_fft"
    assert copied.negative_selection_range == 0.25
    assert copied.optimizer is None and copied.compatibility_layout is None
    assert len(fields) == 8 and {row[1] for row in fields} == {325}
    np.testing.assert_array_equal(model.embedding_list_[-1], model.embedding_)
    assert np.isfinite(model.transform(x + 0.01)).all()
    assert len(fields) == 8
    repeated = copied.set_params(
        optimizer="adam", n_epochs=9, negative_selection_range=325
    )
    np.testing.assert_array_equal(repeated.fit_transform(x), model.embedding_)


@pytest.mark.parametrize(
    "params",
    [
        {"repulsion_method": "other"},
        {"n_components": 4},
        {"optimizer": "momentum"},
        {"optimizer": "compatibility"},
        {"exclude_graph_neighbors": True},
        {"output_metric": "manhattan"},
        {"densmap": True},
        {"umato": True},
    ],
)
def test_invalid_combinations(params):
    with pytest.raises(ValueError, match="repulsion_method"):
        UMAP(**({"repulsion_method": "weighted_fft"} | params)).fit(
            np.ones((12, 4), dtype=np.float32)
        )


def test_weighted_kernel_against_direct_sum():
    # On mesh nodes the interpolation is exact. Include a duplicate with
    # zero displacement, which should only affect the denominator.
    y = np.array([[0, 0], [0, 0], [0.25, 0.5], [0.75, 0.25], [2, 1]], np.float32)
    repulsion = fft.WeightedRepulsion(h=0.125)
    a, b, gamma, scale = 1.57, 0.89, 1.4, 0.35
    actual = repulsion.epoch_field(y, 1, 3, scale, a, b, gamma)
    delta = y[:, None].astype(float) - y
    r = np.linalg.norm(delta, axis=-1)
    w = (2 / np.pi) * np.arcsin(repulsion.band / np.maximum(r, repulsion.band))
    unit = delta / np.where(r > 0, r, 1.0)[:, :, None]
    length = gamma * np.tanh(
        2 * b * scale * r / ((0.001 + r**2) * (1 + a * r ** (2 * b)))
    )
    expected = ((length * w)[:, :, None] * unit).sum(axis=1) / w.sum(axis=1)[:, None]
    np.testing.assert_allclose(actual, expected, atol=1e-6)


def test_weighted_fft_is_opt_in():
    assert UMAP().repulsion_method == "sampled"
    baseline = layout(method="sampled")
    assert not np.array_equal(baseline, layout())


@pytest.mark.parametrize("order", [2, 3])
@pytest.mark.parametrize("band", [None, 0.35])
def test_grid3_matches_direct_on_nodes(order, band):
    # Include a coincident pair and a long lag along z to test the padding.
    y = np.array(
        [
            [0, 0, 0],
            [0, 0, 0],
            [0.25, 0.5, 0.25],
            [0.75, 0.25, -0.25],
            [2, 1, 0.5],
            [0, 0, 5.25],
        ],
        np.float32,
    )
    a, b, gamma, scale = 1.57, 0.89, 1.4, 0.35
    delta = y[:, None].astype(float) - y
    r = np.linalg.norm(delta, axis=-1)
    weight = np.ones_like(r) if band is None else band / np.maximum(r, band)
    unit = delta / np.where(r > 0, r, 1.0)[:, :, None]
    length = gamma * np.tanh(
        2 * b * scale * r / ((0.001 + r**2) * (1 + a * r ** (2 * b)))
    )
    ref = ((length * weight)[:, :, None] * unit).sum(1) / weight.sum(1)[:, None]
    for workers in (1, min(2, numba.get_num_threads())):
        mesh = fft.Mesh(h=0.125, order=order, workers=workers)
        for shift in (0.0, 0.625):
            got = mesh.field(y + shift, a, b, gamma, scale=scale, band=band)
            np.testing.assert_allclose(got, ref, atol=2e-6)
            assert mesh.mass.sum() == pytest.approx(len(y))
        assert mesh.rebuilds == 1


@pytest.mark.parametrize("order", [2, 3])
def test_3d_parallel_and_serial_agree_off_grid(order):
    rng = np.random.default_rng(202)
    y = rng.normal(size=(3001, 3)).astype("f")
    mesh = fft.WeightedRepulsion(h=0.2, order=order)
    got = mesh.epoch_field(y, 1, 750, 0.35, 1.57, 0.89, 1.0).copy()
    held = rng.integers(len(y), size=(2, 100000))
    r = np.linalg.norm(y[held[0]] - y[held[1]], axis=1)
    assert np.mean(fft.strip_probability(r, mesh.band, 3)) == pytest.approx(
        0.25, abs=0.01
    )
    serial = fft.WeightedRepulsion(h=0.2, order=order)
    serial.mesh._lanes = lambda block: 1
    ref = serial.epoch_field(y, 1, 750, 0.35, 1.57, 0.89, 1.0)
    np.testing.assert_allclose(got, ref, atol=1e-6)
    np.testing.assert_array_equal(
        got, mesh.epoch_field(y, 2, 750, 0.35, 1.57, 0.89, 1.0)
    )
    # The padded budget is a volume, even for strongly elongated clouds.
    with pytest.raises(fft.GridLimit):
        mesh.epoch_field(100 * y, 3, 750, 0.35, 1.57, 0.89, 1.0)


def test_grid3_estimator_and_schedule(monkeypatch):
    x = np.random.default_rng(24).normal(size=(2100, 5)).astype(np.float32)

    def estimator(**opts):
        return UMAP(
            n_components=3,
            random_state=42,
            n_jobs=1,
            n_epochs=[0, 5, 10],
            repulsion_method="weighted_fft",
            init="random",
            **opts,
        )

    events = []
    calculate = fft.WeightedRepulsion.epoch_field

    def record(self, y, epoch, width, scale, *params):
        events.append((width, self.mesh.h, self.mesh.quadratic))
        return calculate(self, y, epoch, width, scale, *params)

    monkeypatch.setattr(fft.WeightedRepulsion, "epoch_field", record)
    linear = estimator().fit(x)
    assert events == [(1000, 0.2, False)] * 9
    events.clear()
    quad = estimator(fft_interpolation="quadratic", fft_grid_spacing=0.2).fit(x)
    assert events == [(1000, 0.2, True)] * 9
    for model in (linear, quad):
        assert model.embedding_.shape == (len(x), 3)
        assert np.isfinite(model.embedding_).all()
        np.testing.assert_array_equal(model.embedding_list_[-1], model.embedding_)
    np.testing.assert_array_equal(linear.embedding_list_[0], quad.embedding_list_[0])
    assert not np.array_equal(linear.embedding_[:, 2], quad.embedding_[:, 2])
    np.testing.assert_array_equal(clone(linear).fit_transform(x), linear.embedding_)
    events.clear()
    estimator(fft_grid_spacing=0.25, negative_selection_range=1.0).fit(x)
    assert events == [(2100, 0.25, False)] * 9


@pytest.mark.parametrize(
    "setting,value",
    [
        ("fft_grid_spacing", 0),
        ("fft_grid_spacing", True),
        ("fft_grid_spacing", np.nan),
        ("fft_grid_spacing", np.inf),
        ("fft_grid_spacing", "0.2"),
        ("fft_interpolation", "cubic"),
    ],
)
def test_invalid_fft_options(setting, value):
    with pytest.raises(ValueError, match=setting):
        UMAP(repulsion_method="weighted_fft", **{setting: value}).fit(
            np.ones((24, 3), np.float32)
        )


THREADS = min(6, numba.config.NUMBA_NUM_THREADS)


@pytest.mark.skipif(THREADS < 2, reason="needs two Numba threads")
@pytest.mark.parametrize("dim, order", [(2, 2), (2, 3), (3, 2), (3, 3)])
def test_grid_reproducible_across_thread_counts(dim, order):
    points = np.random.default_rng(11).normal(size=(8192, dim)).astype("f")
    old = numba.get_num_threads()
    try:

        def run(workers):
            numba.set_num_threads(workers)
            field = fft.WeightedRepulsion(
                h=0.1 if dim == 2 else 0.2, order=order, workers=workers
            )
            return field.epoch_field(points, 1, 1000, 0.35, 1.57, 0.89, 1.0)

        np.testing.assert_array_equal(run(1), run(THREADS))
    finally:
        numba.set_num_threads(old)


@pytest.mark.skipif(THREADS < 2, reason="needs two Numba threads")
@pytest.mark.parametrize("dim, init", [(2, "recursive"), (3, "random")])
def test_estimator_reproducible_across_thread_counts(dim, init):
    # Above the vertex-reordering threshold. Fix the graph inputs to isolate layout.
    x = np.random.default_rng(11).normal(size=(4200, 5)).astype("f")
    d, i = cKDTree(x).query(x, k=15)

    def fit(workers):
        return UMAP(
            n_components=dim,
            n_jobs=workers,
            n_epochs=[0, 5, 20, 40],
            init=init,
            random_state=17,
            repulsion_method="weighted_fft",
            precomputed_knn=(i.astype("i"), d.astype("f"), None),
        ).fit(x)

    old = numba.get_num_threads()
    one, many = fit(1), fit(THREADS)
    assert numba.get_num_threads() == old
    np.testing.assert_array_equal(one.embedding_list_, many.embedding_list_)
    np.testing.assert_array_equal(one.embedding_, many.embedding_)
    assert one.fft_stats_ == many.fft_stats_
    assert one.fft_stats_["fft_epochs"] == 39
    assert one.fft_stats_["fallback_epochs"] == 0
    assert one.fft_stats_["interpolation"] == ("linear" if dim == 3 else "quadratic")


def test_sampled_default_never_creates_grid(monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("Sampled UMAP must not allocate an FFT grid")

    monkeypatch.setattr(fft, "WeightedRepulsion", unexpected)
    assert UMAP().get_params()["repulsion_method"] == "sampled"
    x = np.random.default_rng(91).normal(size=(1210, 4)).astype("f")
    model = UMAP(optimizer="adam", n_epochs=6, n_jobs=1, random_state=7, init="random")
    control = model.fit_transform(x)
    model.set_params(fft_interpolation="linear", fft_grid_spacing=0.25)
    np.testing.assert_array_equal(control, model.fit_transform(x))
    assert not hasattr(model, "fft_stats_")


def test_fft_stats_update_refit_and_pickle(monkeypatch):
    x = np.random.default_rng(127).normal(size=(1300, 4)).astype("f")
    model = UMAP(
        repulsion_method="weighted_fft",
        n_epochs=6,
        n_jobs=1,
        init="random",
        random_state=33,
    )
    seen = []
    original = fft.WeightedRepulsion.epoch_field

    def record(self, y, *args):
        seen.append((len(y), numba.get_num_threads()))
        return original(self, y, *args)

    monkeypatch.setattr(fft.WeightedRepulsion, "epoch_field", record)
    old = numba.get_num_threads()
    model.fit(x[:1200])
    assert model.fft_stats_["interpolation"] == "quadratic"
    assert model.fft_stats_["grid_spacing"] == 0.1
    assert model.fft_stats_["peak_bytes"] > model.fft_stats_["peak_cells"] > 0
    saved = pickle.loads(pickle.dumps(model))
    assert saved.fft_stats_ == model.fft_stats_
    saved.update(x[1200:])
    assert seen == [(1200, 1)] * 5 + [(1300, 1)] * 5
    assert numba.get_num_threads() == old
    assert saved.fft_stats_["fft_epochs"] == 5
    assert saved.fft_stats_["fallback_reasons"] == {}
    assert saved.embedding_.shape == (1300, 2)
    saved.set_params(repulsion_method="sampled").fit(x)
    assert not hasattr(saved, "fft_stats_")


def test_fft_early_exits_and_small_unique_fit():
    x = np.random.default_rng(8).normal(size=(600, 3)).astype("f")
    model = UMAP(
        repulsion_method="weighted_fft",
        n_jobs=1,
        random_state=0,
        init="random",
        n_epochs=7,
        unique=True,
    )
    with pytest.warns(RuntimeWarning, match="1,024") as caught:
        model.fit(np.vstack([x, x]))
    assert len(caught) == 1
    assert model.fft_stats_["fft_epochs"] == 0
    assert model.fft_stats_["fallback_epochs"] == 6
    np.testing.assert_array_equal(model.embedding_[:600], model.embedding_[600:])
    for data, overrides in [
        (x[:1], {}),
        (x, dict(disconnection_distance=0.0)),
        (x, dict(transform_mode="graph")),
    ]:
        fresh = clone(model).set_params(**overrides).fit(data)
        assert (
            fresh.fft_stats_["fft_epochs"] == fresh.fft_stats_["fallback_epochs"] == 0
        )
        assert fresh.fft_stats_["peak_cells"] == 0


def test_sparse_supervised_and_isolates():
    x = np.random.default_rng(43).normal(size=(1180, 4)).astype("f")
    x[-1] = 100.0
    model = UMAP(
        repulsion_method="weighted_fft",
        init="random",
        n_epochs=6,
        n_jobs=1,
        random_state=31,
        disconnection_distance=10.0,
    )
    model.fit(sparse.csr_matrix(x), np.arange(len(x)) % 3)
    assert model.fft_stats_["fft_epochs"] == 5
    assert np.isnan(model.embedding_[-1]).all()
    assert np.isfinite(model.embedding_[:-1]).all()


def test_weighted_first_active_epoch_and_moments(monkeypatch):
    # One unit-rate edge i -> i+1 per row, two scheduled draws on its first firing.
    original = layouts._radial_table_adam_epoch
    captured = {}

    def check(*args):
        n, updates, m, v = args[12:16]
        if n != 1:
            return original(*args)
        points, a, b = args[0].copy(), args[6], args[7]
        assert args[11] == 0  # the kernel must not draw a second time
        np.testing.assert_array_equal(updates, 2 * captured["field"])
        delta = points - np.roll(points, -1, axis=0)
        sq = (delta**2).sum(1)
        # Use Adam's actual lookup table. The analytic law differs at
        # the table's interpolation tolerance even on the sampled path.
        coef = np.asarray(
            [
                layouts._attraction_coefficient(t, a, b, -2 * a * b, args[24])
                for t in sq
            ],
            dtype=np.float32,
        )
        expected = updates + delta * coef[:, None]
        original(*args)
        np.testing.assert_allclose(updates, expected, rtol=1e-6, atol=3e-7)
        np.testing.assert_allclose(m, (1 - args[16]) * updates, rtol=1e-6)
        np.testing.assert_allclose(v, (1 - args[17]) * updates**2, rtol=1e-6)
        captured["checked"] = True

    calculate = fft.WeightedRepulsion.epoch_field

    def field(self, *args):
        result = calculate(self, *args)
        captured["field"] = result.copy()
        return result

    monkeypatch.setattr(fft.WeightedRepulsion, "epoch_field", field)
    monkeypatch.setattr(layouts, "_radial_table_adam_epoch", check)
    layout(epochs=3)
    assert captured["checked"]


def test_intermittent_grid_failure_preserves_state(monkeypatch):
    original = fft.WeightedRepulsion.epoch_field
    kernel = layouts._radial_table_adam_epoch
    history = []
    moments = []

    def fail(self, y, epoch, *args):
        if epoch in (3, 10):  # ordinary and scale-adaptation epochs
            raise fft.GridLimit("test limit")
        return original(self, y, epoch, *args)

    def record(*args):
        history.append(args[11] > 0)
        if moments:
            np.testing.assert_array_equal(moments[-1][0], args[14])
            np.testing.assert_array_equal(moments[-1][1], args[15])
        kernel(*args)
        moments.append((args[14].copy(), args[15].copy()))

    monkeypatch.setattr(fft.WeightedRepulsion, "epoch_field", fail)
    monkeypatch.setattr(layouts, "_radial_table_adam_epoch", record)
    x = np.random.default_rng(5).normal(size=(1400, 4)).astype("f")
    model = UMAP(
        repulsion_method="weighted_fft",
        n_epochs=20,
        n_jobs=1,
        init="random",
        random_state=8,
        negative_selection_range=0.25,
    )
    with pytest.warns(RuntimeWarning, match="epoch 3") as caught:
        model.fit(x)
    assert len(caught) == 1
    assert np.flatnonzero(history).tolist() == [3, 10]
    assert model.fft_stats_["fft_epochs"] == 17
    assert model.fft_stats_["fallback_epochs"] == 2
    assert model.fft_stats_["fallback_reasons"] == {"test limit": 2}
    assert np.isfinite(model.embedding_).all()


def test_preflight_checks_memory_before_allocating(monkeypatch):
    y = np.array([[0, 0, 0], [1, 1, 1]], np.float32)
    mesh = fft.Mesh(max_bytes=100)

    def unexpected(*a, **kw):
        pytest.fail("Grid was allocated before its size was checked")

    monkeypatch.setattr(fft.fft, "rfftn", unexpected)
    with pytest.raises(fft.GridLimit, match="bytes"):
        mesh.field(y, 1.57, 0.89, 1.0)
    assert mesh.out.size == 0
    assert mesh.key is None
    with pytest.raises(ValueError, match="non-finite"):
        mesh.field(y * np.nan, 1.57, 0.89, 1.0)


@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("bad", [np.inf, np.nan, -1.0])
def test_invalid_mass_cannot_reach_adam(monkeypatch, dim, bad):
    def invalid_mass(self):
        return [np.zeros(self.shape, "f") for _ in range(dim)], np.full(
            self.shape, bad, "f"
        )

    monkeypatch.setattr(fft.Mesh, "_convolve", invalid_mass)
    y = np.random.default_rng(3).normal(size=(1050, dim)).astype("f")
    updates = np.full_like(y, 7)
    repulsion = fft.WeightedRepulsion(h=0.25)
    with pytest.warns(RuntimeWarning, match="invalid"):
        ok = repulsion.accumulate(
            y,
            1,
            500,
            (1.5, 0.8, 1.0, 0.2),
            updates,
            np.arange(1051, dtype="i"),
            np.ones(1050, dtype=np.uint32),
            5 / 1.5,
        )
    assert not ok
    assert np.all(updates == 7)


@pytest.mark.parametrize("dim", [2, 3])
def test_nonfinite_global_field_is_rejected(monkeypatch, dim):
    def broken(self):
        return [np.full(self.shape, np.nan, "f") for _ in range(dim)], None

    monkeypatch.setattr(fft.Mesh, "_convolve", broken)
    y = np.random.default_rng(3).normal(size=(51, dim)).astype("f")
    with pytest.raises(fft.GridLimit, match="invalid"):
        fft.Mesh(h=0.25).field(y, 1.5, 0.8, 1.0)


@pytest.mark.skipif(THREADS < 2, reason="needs two Numba threads")
def test_seeded_fft_fixes_neighbor_search_but_parallelizes_layout(monkeypatch):
    # Exercise actual approximate kNN. PyNNDescent partitions its candidates
    # differently when the number of graph workers changes.
    x = np.random.default_rng(2).normal(size=(5400, 8)).astype("f")
    workers = []
    original = fft.WeightedRepulsion.epoch_field

    def record(self, *args):
        workers.append(numba.get_num_threads())
        return original(self, *args)

    monkeypatch.setattr(fft.WeightedRepulsion, "epoch_field", record)
    model = UMAP(
        repulsion_method="weighted_fft",
        n_epochs=8,
        n_jobs=1,
        random_state=42,
        nearest_neighbor_backend="pynndescent",
    )
    model.fit(x)
    parallel = clone(model).set_params(n_jobs=THREADS).fit(x)
    assert (model.graph_ != parallel.graph_).nnz == 0
    assert workers == [1] * 7 + [THREADS] * 7
    assert parallel.n_jobs == THREADS
    np.testing.assert_array_equal(model.embedding_, parallel.embedding_)

    # NNDescent.update uses the ambient Numba mask. Vary that as well as
    # the estimator parameter and check that the mask is restored.
    added = np.random.default_rng(3).normal(size=(100, 8)).astype("f")
    old = numba.get_num_threads()
    workers.clear()
    try:
        for fitted in (model, parallel):
            numba.set_num_threads(fitted.n_jobs)
            fitted.update(added)
            assert numba.get_num_threads() == fitted.n_jobs
    finally:
        numba.set_num_threads(old)
    assert workers == [1] * 7 + [THREADS] * 7
    assert (model.graph_ != parallel.graph_).nnz == 0
    np.testing.assert_array_equal(model.embedding_, parallel.embedding_)
