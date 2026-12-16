"""The force-balance scale of a layout, and ``init_rescale="balance"``."""

import numpy as np
import pytest
import scipy.sparse

import umap.umap_ as umap_module
from umap import UMAP
from umap.init_balance import balance_scale, pressure_over_tension
from umap.umap_ import find_ab_params, fuzzy_simplicial_set

A, B = find_ab_params(1.0, 0.1)


def _blobs(n, seed=0, dim=2):
    rng = np.random.RandomState(seed)
    centres = rng.normal(scale=6.0, size=(6, dim))
    points = centres[rng.randint(6, size=n)] + rng.normal(size=(n, dim))
    return points.astype(np.float32)


def _graph(points, n_neighbors=10):
    from sklearn.neighbors import NearestNeighbors

    dists, inds = NearestNeighbors(n_neighbors=n_neighbors).fit(points).kneighbors()
    graph = fuzzy_simplicial_set(
        points,
        n_neighbors,
        np.random.RandomState(0),
        "euclidean",
        knn_indices=np.hstack([np.arange(len(points))[:, None], inds[:, :-1]]),
        knn_dists=np.hstack([np.zeros((len(points), 1)), dists[:, :-1]]).astype(
            np.float32
        ),
    )[0]
    return graph.tocsr()


@pytest.fixture(scope="module")
def layout():
    """A 2-D point set and its own neighbour graph; hard negatives are on."""
    points = _blobs(3000)
    return points, _graph(points)


@pytest.fixture(scope="module")
def small_layout():
    """Small enough for the small-input kernels, with hard negatives off."""
    points = _blobs(600, seed=1)
    return points, _graph(points)


@pytest.mark.parametrize("which", ["layout", "small_layout"])
def test_pressure_equals_tension_at_the_balance_scale(which, request):
    points, graph = request.getfixturevalue(which)
    found = balance_scale(points, graph, A, B)
    m = found["multiplier"]

    assert m is not None and np.isfinite(m) and m > 0.0
    assert found["span"] == pytest.approx(m * found["init_span"])

    ratio, tension = pressure_over_tension(points * np.float32(m), graph, A, B)
    assert ratio == pytest.approx(1.0, rel=0.01)
    assert tension == pytest.approx(found["tension"], rel=0.01)
    # Smaller than balance: under net pressure. Larger: under net tension.
    assert pressure_over_tension(points * np.float32(0.7 * m), graph, A, B)[0] > 1.0
    assert pressure_over_tension(points * np.float32(1.4 * m), graph, A, B)[0] < 1.0


def test_balance_scale_follows_the_size_of_the_layout(layout):
    points, graph = layout
    found = balance_scale(points, graph, A, B)
    tripled = balance_scale(points * np.float32(3.0), graph, A, B)

    assert tripled["multiplier"] == pytest.approx(found["multiplier"] / 3.0, rel=1e-3)
    assert tripled["span"] == pytest.approx(found["span"], rel=1e-3)


def test_balance_scale_is_deterministic(layout):
    points, graph = layout
    first = balance_scale(points, graph, A, B)
    second = balance_scale(points, graph, A, B)
    reseeded = balance_scale(points, graph, A, B, params={"seed": 1})

    assert first["multiplier"] == second["multiplier"]
    assert reseeded["multiplier"] == pytest.approx(first["multiplier"], rel=0.05)


def test_more_repulsion_balances_at_a_larger_scale(layout):
    points, graph = layout
    base = balance_scale(points, graph, A, B)["multiplier"]

    assert balance_scale(points, graph, A, B, gamma=4.0)["multiplier"] > base
    assert (
        balance_scale(points, graph, A, B, negative_sample_rate=20)["multiplier"] > base
    )
    # The kernels cap repulsion strength at 16.
    assert (
        balance_scale(points, graph, A, B, gamma=16.0)["multiplier"]
        == balance_scale(points, graph, A, B, gamma=64.0)["multiplier"]
    )


def test_balance_scale_uses_the_layouts_window_and_repulsion_scale(layout):
    points, graph = layout
    n = points.shape[0]
    found = balance_scale(points, graph, A, B)
    assert found["window"] == 1000
    assert found["negative_sample_scale"] == pytest.approx((1000 / n) ** 0.75)

    off = balance_scale(points, graph, A, B, negative_selection_range=1.0)
    assert off["window"] == n
    assert off["negative_sample_scale"] == 1.0

    # Without adaptation the kernels start from the plain range correction.
    plain = balance_scale(
        points, graph, A, B, negative_sample_scale_adaptation_samples=0
    )
    assert plain["negative_sample_scale"] == pytest.approx(1000 / n)

    # The kernels never use a window of fewer than 200 points.
    tiny = balance_scale(points, graph, A, B, negative_selection_range=50)
    assert tiny["window"] == 200
    assert tiny["negative_sample_scale"] == pytest.approx((50 / n) ** 0.75)

    given = balance_scale(points, graph, A, B, negative_sample_scale=0.5)
    assert given["negative_sample_scale"] == 0.5
    assert given["multiplier"] > found["multiplier"]


def _exact_small_layout_ratio(points, graph, a, b, gamma, rate, n_epochs):
    """Pressure over tension of a small layout, from every edge and every pair.

    As the small-input kernels apply the forces: each stored edge at its
    sampling rate with half-strength attraction, and negatives drawn from every
    point at full strength.
    """
    pruned = graph.tocsr(copy=True)
    pruned.data[pruned.data < pruned.data.max() / n_epochs] = 0.0
    pruned.eliminate_zeros()
    edges = pruned.tocoo()
    x = points.astype(np.float64)
    d = np.linalg.norm(x[edges.row] - x[edges.col], axis=1)
    t = a * d ** (2.0 * b)
    tension = 0.5 * np.sum(edges.data * t / (1.0 + t)) / edges.data.sum()
    pair = np.sqrt(((x[:, None, :] - x[None, :, :]) ** 2).sum(axis=-1))
    h = 2.0 * b * pair / ((0.001 + pair**2) * (1.0 + a * pair ** (2.0 * b)))
    work = (np.tanh(h) * pair / (2.0 * b)).mean(axis=1)  # the source included
    rows = np.asarray(pruned.sum(axis=1)).ravel()
    pressure = (rate / 1.5) * min(gamma, 16.0) * np.sum(rows * work) / rows.sum()
    return pressure / tension


@pytest.mark.parametrize(
    "gamma,rate,n_epochs", [(1.0, 5, 500), (4.0, 1, 138), (30.0, 5, 200)]
)
def test_small_layout_balance_matches_the_small_kernels_forces(
    small_layout, gamma, rate, n_epochs
):
    points, graph = small_layout
    found = balance_scale(
        points,
        graph,
        A,
        B,
        gamma=gamma,
        negative_sample_rate=rate,
        negative_selection_range=300,  # the small kernels have no window
        n_epochs=n_epochs,
    )
    ratio = _exact_small_layout_ratio(
        points * found["multiplier"], graph, A, B, gamma, rate, n_epochs
    )
    assert ratio == pytest.approx(1.0, rel=0.05)


def test_small_layouts_ignore_the_window_settings(small_layout):
    points, graph = small_layout
    n = points.shape[0]
    plain = balance_scale(points, graph, A, B)
    assert plain["window"] == n
    assert plain["negative_sample_scale"] == 1.0
    for settings in (
        dict(negative_selection_range=250),
        dict(negative_selection_range=0.3),
        dict(negative_sample_scale=0.4),
        dict(negative_sample_scale_adaptation_samples=0),
    ):
        found = balance_scale(points, graph, A, B, **settings)
        assert found["window"] == n
        assert found["negative_sample_scale"] == 1.0
        assert found["multiplier"] == plain["multiplier"]
    with pytest.raises(ValueError, match="negative_selection_range"):
        balance_scale(points, graph, A, B, negative_selection_range=0)


def test_balance_scale_prunes_the_graph_as_the_layout_does(layout):
    points, graph = layout
    pruned = graph.copy()
    pruned.data[pruned.data < pruned.data.max() / 500.0] = 0.0
    pruned.eliminate_zeros()

    assert pruned.nnz < graph.nnz
    assert (
        balance_scale(points, graph, A, B)["multiplier"]
        == balance_scale(points, pruned, A, B, prune=False)["multiplier"]
    )
    assert (
        balance_scale(points, graph, A, B, n_epochs=[100, 500])["multiplier"]
        == balance_scale(points, pruned, A, B, prune=False)["multiplier"]
    )
    # The caller's graph is left alone.
    assert graph.nnz > pruned.nnz


@pytest.mark.parametrize("dim", [1, 3, 5])
def test_balance_scale_in_other_dimensions(dim):
    points = _blobs(1500, seed=2, dim=dim)
    graph = _graph(points)
    found = balance_scale(points, graph, A, B, negative_selection_range=500)

    assert found["n_components"] == dim
    assert found["window"] == 500
    assert found["multiplier"] is not None
    ratio, _ = pressure_over_tension(
        points * np.float32(found["multiplier"]),
        graph,
        A,
        B,
        negative_selection_range=500,
    )
    assert ratio == pytest.approx(1.0, rel=0.02)


def test_balance_scale_accepts_other_array_and_graph_types(small_layout):
    points, graph = small_layout
    expected = balance_scale(points, graph, A, B)["multiplier"]

    assert balance_scale(points.astype(np.float64), graph.tocoo(), A, B)[
        "multiplier"
    ] == pytest.approx(expected, rel=1e-5)
    assert balance_scale(np.asfortranarray(points), graph, A, B)[
        "multiplier"
    ] == pytest.approx(expected, rel=1e-5)


def test_no_balance_scale(small_layout):
    points, graph = small_layout
    n = points.shape[0]
    empty = scipy.sparse.csr_matrix((n, n), dtype=np.float32)

    assert balance_scale(points, graph, A, B, gamma=0.0)["multiplier"] is None
    assert (
        balance_scale(points, graph, A, B, negative_sample_rate=0)["multiplier"] is None
    )
    assert balance_scale(points, empty, A, B)["multiplier"] is None
    assert balance_scale(np.zeros_like(points), graph, A, B)["multiplier"] is None
    assert (
        balance_scale(points[:1], scipy.sparse.csr_matrix((1, 1)), A, B)["multiplier"]
        is None
    )
    assert pressure_over_tension(points, empty, A, B) == (np.inf, 0.0)


def test_balance_scale_rejects_mismatched_inputs(small_layout):
    points, graph = small_layout
    with pytest.raises(ValueError, match="number of points"):
        balance_scale(points[:-1], graph, A, B)
    with pytest.raises(ValueError, match="2-dimensional"):
        balance_scale(points[:, 0], graph, A, B)


def test_rescale_embedding_balance(layout):
    points, graph = layout
    stretched = points * np.array([5.0, 20.0], dtype=np.float32) + 7.0
    kwds = dict(a=A, b=B)
    result = umap_module._rescale_embedding(
        stretched, len(points), 1.0, method="balance", graph=graph, balance_kwds=kwds
    )

    assert result.dtype == np.float32
    assert np.allclose(result.mean(axis=0), 0.0, atol=1e-3)
    before = np.quantile(stretched, 0.95, axis=0) - np.quantile(stretched, 0.05, axis=0)
    after = np.quantile(result, 0.95, axis=0) - np.quantile(result, 0.05, axis=0)
    assert after[1] / after[0] == pytest.approx(before[1] / before[0], rel=1e-4)
    # The result is at balance already.
    assert balance_scale(result, graph, A, B, prune=False)[
        "multiplier"
    ] == pytest.approx(1.0, rel=0.01)

    larger = umap_module._rescale_embedding(
        stretched,
        len(points),
        1.0,
        method="balance",
        scale_factor=1.5,
        graph=graph,
        balance_kwds=kwds,
    )
    assert np.allclose(larger, 1.5 * result, rtol=1e-5, atol=1e-5)


def test_rescale_embedding_balance_falls_back_to_the_target_span(layout):
    points, graph = layout
    # No repulsion: there is no balance scale.
    result = umap_module._rescale_embedding(
        points,
        len(points),
        0.0,
        method="balance",
        graph=graph,
        balance_kwds=dict(a=A, b=B),
    )
    expected = umap_module._rescale_embedding(
        points, len(points), 0.0, method="isotropic"
    )
    assert np.array_equal(result, expected)

    empty = scipy.sparse.csr_matrix(graph.shape, dtype=np.float32)
    result = umap_module._rescale_embedding(
        points,
        len(points),
        1.0,
        method="balance",
        graph=empty,
        balance_kwds=dict(a=A, b=B),
    )
    expected = umap_module._rescale_embedding(
        points, len(points), 1.0, method="isotropic"
    )
    assert np.array_equal(result, expected)


def test_rescale_embedding_balance_needs_the_graph_and_kernel(layout):
    points, graph = layout
    with pytest.raises(ValueError, match="balance"):
        umap_module._rescale_embedding(points, len(points), 1.0, method="balance")
    with pytest.raises(ValueError, match="balance"):
        umap_module._rescale_embedding(
            points, len(points), 1.0, method="balance", graph=graph
        )


def test_umap_defaults_to_the_balance_rescale():
    assert UMAP().get_params()["init_rescale"] == "balance"


@pytest.mark.parametrize(
    "settings, expected",
    [
        ({}, "balance"),
        ({"optimizer": "momentum"}, "balance"),
        ({"init": "spectral"}, "balance"),
        ({"init_rescale": "isotropic"}, "isotropic"),
        # Layouts the calculation does not model keep the target span.
        ({"output_metric": "haversine"}, "isotropic"),
        ({"densmap": True}, "isotropic"),
        ({"optimizer": "compatibility"}, "isotropic"),
    ],
)
def test_umap_routes_the_balance_rescale(monkeypatch, settings, expected):
    captured = {}
    original = umap_module._rescale_embedding

    def capture_rescaling(*args, **kwargs):
        captured.update(kwargs)
        start = original(*args, **kwargs)
        captured["start"] = start.copy()  # the layout then moves it in place
        return start

    monkeypatch.setattr(umap_module, "_rescale_embedding", capture_rescaling)
    data = np.random.RandomState(42).normal(size=(80, 4)).astype(np.float32)

    model = UMAP(
        compatibility_layout=False,
        n_neighbors=5,
        n_epochs=20,
        negative_sample_rate=7,
        negative_selection_range=60,
        random_state=42,
        **settings,
    ).fit(data)

    assert captured["method"] == expected
    assert captured["graph"].shape == (80, 80)
    kwds = captured["balance_kwds"]
    assert kwds["a"] == model._a and kwds["b"] == model._b
    assert kwds["negative_sample_rate"] == 7
    assert kwds["negative_selection_range"] == 60
    assert kwds["negative_sample_scale"] is None
    assert kwds["negative_sample_scale_adaptation_samples"] == 128
    assert np.all(np.isfinite(model.embedding_))
    if expected == "balance":
        # The layout starts where its own forces balance.
        found = balance_scale(captured["start"], captured["graph"], prune=False, **kwds)
        assert found["multiplier"] == pytest.approx(1.0, rel=0.02)


def test_umap_init_scale_factor_multiplies_the_balance_scale(monkeypatch):
    starts = []
    original = umap_module._rescale_embedding

    def capture_rescaling(*args, **kwargs):
        start = original(*args, **kwargs)
        starts.append(start.copy())  # the layout then moves it in place
        return start

    monkeypatch.setattr(umap_module, "_rescale_embedding", capture_rescaling)
    data = np.random.RandomState(42).normal(size=(80, 4)).astype(np.float32)
    for factor in (1.0, 2.0):
        UMAP(
            compatibility_layout=False,
            n_neighbors=5,
            n_epochs=5,
            init_scale_factor=factor,
            random_state=42,
        ).fit(data)

    assert np.allclose(starts[1], 2.0 * starts[0], rtol=1e-4, atol=1e-4)
