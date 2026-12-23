import numpy as np
import pytest
from sklearn.datasets import load_digits, make_blobs

from umap import UMAP
from umap.distances import haversine, haversine_latitude_grad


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


def test_inverse_transform_haversine_input():
    # The gradient took the latitudes for angles from a pole, so points near
    # the equator were moved far away from the data.
    rng = np.random.default_rng(42)
    data = rng.uniform(-0.4, 0.4, size=(300, 2)).astype(np.float32)
    model = UMAP(metric="haversine", random_state=42, transform_seed=42).fit(data)

    result = model.inverse_transform(model.embedding_[:50])

    errors = [haversine(x, y) for x, y in zip(result, data[:50])]
    assert np.median(errors) < 0.1


def test_inverse_transform_haversine_output():
    # The neighbors in the embedding were ranked and weighted with a distance
    # for latitudes, while the embedding has angles from a pole.
    data, _ = make_blobs(n_samples=300, n_features=6, centers=6, random_state=0)
    model = UMAP(output_metric="haversine", random_state=0, transform_seed=42)
    model.fit(data)

    result = model.inverse_transform(model.embedding_[:100])

    errors = np.linalg.norm(result - data[:100], axis=1)
    spread = np.linalg.norm(data - data.mean(axis=0), axis=1).mean()
    assert np.mean(errors) < 0.55 * spread


def test_haversine_latitude_grad():
    x, y = np.array([0.3, -0.8]), np.array([-0.2, 0.5])
    distance, grad = haversine_latitude_grad(x, y)
    numeric_grad = [
        (haversine(x + step, y) - haversine(x - step, y)) / 2e-6
        for step in 1e-6 * np.eye(2)
    ]
    np.testing.assert_allclose(distance, haversine(x, y))
    np.testing.assert_allclose(grad, numeric_grad, atol=1e-5)
