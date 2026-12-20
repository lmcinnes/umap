import numpy as np
import pytest
from sklearn.datasets import load_digits, make_blobs

from umap import UMAP


@pytest.fixture(scope="module")
def inverse_model():
    data, _ = make_blobs(
        n_samples=120,
        n_features=4,
        centers=4,
        random_state=42,
    )
    return UMAP(n_epochs=30, random_state=42, transform_seed=42).fit(data)


def test_inverse_transform_is_reproducible(inverse_model):
    query = np.mean(inverse_model.embedding_[:5], axis=0, keepdims=True)

    first = inverse_model.inverse_transform(query)
    second = inverse_model.inverse_transform(query)

    np.testing.assert_allclose(first, second)
    assert np.isfinite(first).all()


def test_inverse_transform_outside_hull_uses_finite_extrapolation(inverse_model):
    embedding = inverse_model.embedding_
    query = np.max(embedding, axis=0) + 10.0 * np.ptp(embedding, axis=0)

    with pytest.warns(UserWarning, match="outside the embedding convex hull"):
        result = inverse_model.inverse_transform(query.reshape(1, -1))

    assert result.shape == (1, inverse_model._raw_data.shape[1])
    assert np.isfinite(result).all()


def test_inverse_transform_rejects_wrong_embedding_dimension(inverse_model):
    query = np.zeros((1, inverse_model.embedding_.shape[1] + 1), dtype=np.float32)

    with pytest.raises(ValueError, match="same number of dimensions"):
        inverse_model.inverse_transform(query)


def test_inverse_transform_with_unique_matches_deduplicated_fit():
    # With unique=True the sigmas and rhos belong to the deduplicated rows,
    # while embedding_ and _raw_data keep every input row, so indexing one with
    # the other read past the end of the sigmas and gave NaN or garbage.
    data = load_digits().data[:400].astype(np.float32)
    data = np.vstack([data, data[:200]])
    unique_model = UMAP(
        n_epochs=30, random_state=42, transform_seed=42, unique=True
    ).fit(data)
    unique_index = np.unique(unique_model._unique_inverse_, return_index=True)[1]
    dedup_model = UMAP(n_epochs=30, random_state=42, transform_seed=42).fit(
        data[unique_index]
    )
    np.testing.assert_array_equal(
        unique_model.embedding_[unique_index], dedup_model.embedding_
    )

    query = dedup_model.embedding_[:10]
    result = unique_model.inverse_transform(query)

    assert np.isfinite(result).all()
    np.testing.assert_allclose(result, dedup_model.inverse_transform(query))


def test_inverse_transform_skips_disconnected_vertices():
    # A point further than disconnection_distance from everything else gets a
    # NaN embedding, and the Delaunay triangulation used to fail on it.
    rng = np.random.default_rng(0)
    blob = 0.3 * rng.normal(size=(300, 5))
    outlier = np.array([[5.0, 0.0, 0.0, 0.0, 0.0]])
    data = np.vstack([blob, outlier]).astype(np.float32)
    model = UMAP(
        n_neighbors=10,
        disconnection_distance=4.0,
        n_epochs=30,
        random_state=42,
        transform_seed=42,
    ).fit(data)
    assert np.isnan(model.embedding_[-1]).all()
    assert np.isfinite(model.embedding_[:-1]).all()

    result = model.inverse_transform(model.embedding_[:10])

    assert np.isfinite(result).all()
    # The points come from the blob, not from the disconnected outlier
    assert np.abs(result).max() < 2.0


def test_inverse_transform_on_a_line():
    data, _ = make_blobs(n_samples=80, n_features=4, random_state=42)
    model = UMAP(n_components=1, n_epochs=30, random_state=42).fit(data)
    low, high = model.embedding_.min(), model.embedding_.max()
    query = np.array([[low], [(low + high) / 2], [high]])

    result = model.inverse_transform(query)

    assert result.shape == (3, data.shape[1])
    assert np.isfinite(result).all()
    np.testing.assert_allclose(result, model.inverse_transform(query))
    with pytest.warns(UserWarning, match="2 inverse-transform point"):
        mixed = model.inverse_transform([[low - 1], [low], [high], [high + 1]])
    assert np.isfinite(mixed).all()


def test_inverse_transform_on_a_line_finds_neighbors_on_the_same_side():
    # One inverse epoch leaves the initial weighted interpolation unchanged.
    data = np.arange(24, dtype=np.float32).reshape(8, 3)
    model = UMAP(
        n_components=1, n_neighbors=3, n_epochs=3, a=1, b=1, random_state=42
    ).fit(data)
    positions = np.array([10, -30, 2, -10, 3, -20, 1, -40], dtype=np.float32)
    model.embedding_ = positions[:, None]

    # The three nearest positions to 0 are 1, 2 and 3, with weights 1/(1+d²).
    expected = np.average(data[[6, 2, 4]], axis=0, weights=[1 / 2, 1 / 5, 1 / 10])
    result = model.inverse_transform([[0.0]])
    np.testing.assert_allclose(result[0], expected, rtol=1e-6)
