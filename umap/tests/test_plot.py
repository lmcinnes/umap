import numpy as np
import pytest
import umap

# Globals, used for all the tests
SEED = 189212  # 0b101110001100011100
np.random.seed(SEED)

try:
    from umap import plot

    IMPORT_PLOT = True
except ImportError:
    IMPORT_PLOT = False

plot_only = pytest.mark.skipif(not IMPORT_PLOT, reason="umap plot not found.")


@pytest.fixture(scope="session")
def mapper(iris):
    return umap.UMAP(n_epochs=100).fit(iris.data)


# These tests requires revision: Refactoring is
# needed as there is no assertion nor
# property verification.
@plot_only
def test_plot_runs_at_all(mapper, iris, iris_selection):
    from umap import plot as umap_plot

    umap_plot.points(mapper)
    umap_plot.points(mapper, labels=iris.target)
    umap_plot.points(mapper, values=iris.data[:, 0])
    umap_plot.points(mapper, labels=iris.target, subset_points=iris_selection)
    umap_plot.points(mapper, values=iris.data[:, 0], subset_points=iris_selection)
    umap_plot.points(mapper, theme="fire")
    umap_plot.diagnostic(mapper, diagnostic_type="all")
    umap_plot.diagnostic(mapper, diagnostic_type="neighborhood")
    umap_plot.connectivity(mapper)
    umap_plot.connectivity(mapper, theme="fire")
    umap_plot.connectivity(mapper, edge_bundling="hammer")
    umap_plot.interactive(mapper)
    umap_plot.interactive(mapper, labels=iris.target)
    umap_plot.interactive(mapper, values=iris.data[:, 0])
    umap_plot.interactive(mapper, labels=iris.target, subset_points=iris_selection)
    umap_plot.interactive(mapper, values=iris.data[:, 0], subset_points=iris_selection)
    umap_plot.interactive(mapper, theme="fire")
    umap_plot._datashade_points(mapper.embedding_)
    umap_plot._datashade_points(mapper.embedding_, labels=iris.target)
    umap_plot._datashade_points(mapper.embedding_, values=iris.data[:, 0])


@plot_only
@pytest.mark.parametrize("interactive_text_search", [False, True])
def test_show_interactive_plot(mapper, iris, monkeypatch, interactive_text_search):
    from umap import plot as umap_plot

    displayed = []
    monkeypatch.setattr(umap_plot, "show_interactive", displayed.append)
    result = umap_plot.interactive(
        mapper,
        labels=iris.target,
        interactive_text_search=interactive_text_search,
    )

    umap_plot.show(result)

    assert displayed == [result]


@plot_only
@pytest.mark.parametrize("metric", ["cosine", "manhattan"])
@pytest.mark.parametrize("sparse_input", [False, True])
def test_nhood_search_uses_model_metric(metric, sparse_input):
    from scipy import sparse
    from sklearn.metrics import pairwise_distances
    from umap import plot as umap_plot

    rng = np.random.RandomState(42)
    # Rows with very different norms, so neighbours depend on the metric
    data = rng.normal(size=(200, 8)) * rng.uniform(0.1, 10.0, size=(200, 1))
    if sparse_input:
        data = sparse.csr_matrix(data)
    model = umap.UMAP(metric=metric, n_epochs=10).fit(data)
    indices, dists = umap_plot._nhood_search(model, 10)

    true_dmat = pairwise_distances(data, metric=metric)
    true_indices = np.argsort(true_dmat, axis=1)[:, :10]
    np.testing.assert_array_equal(indices, true_indices)
    np.testing.assert_allclose(
        dists, np.take_along_axis(true_dmat, true_indices, axis=1), atol=1e-5
    )


@plot_only
def test_datashade_values_keep_colormap_position_with_empty_bins():
    import matplotlib.pyplot as plt
    from umap import plot as umap_plot

    # 400 distinct values (so the binned branch is used) that leave most of
    # the 256 bins empty: everything is in [0, 0.2] or [0.9, 1.0].
    n = 400
    points = np.column_stack([np.linspace(0, 10, n), np.tile([0.0, 10.0], n // 2)])
    values = np.concatenate([np.linspace(0, 0.2, 300), np.linspace(0.9, 1.0, 100)])

    image = umap_plot._datashade_points(
        points, values=values, cmap="viridis", background=None, width=400, height=50
    )
    pixels = np.asarray(image.data)
    drawn = (pixels >> 24) != 0  # pixels without points are fully transparent
    drawn_columns = np.nonzero(drawn.any(axis=0))[0]

    def rgb(column):
        pixel = int(pixels[:, column][drawn[:, column]][0])
        return (pixel & 0xFF, (pixel >> 8) & 0xFF, (pixel >> 16) & 0xFF)

    def cmap_rgb(position):
        return tuple(int(round(c * 255)) for c in plt.get_cmap("viridis")(position)[:3])

    # The smallest value sits at the left edge, the largest at the right edge
    assert rgb(drawn_columns[0]) == cmap_rgb(0.0)
    assert rgb(drawn_columns[-1]) == cmap_rgb(1.0)
