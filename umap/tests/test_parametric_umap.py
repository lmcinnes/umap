import numpy as np
import pytest
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from sklearn.metrics import pairwise_distances

try:
    import tensorflow as tf

    IMPORT_TF = True
except ImportError:
    IMPORT_TF = False
else:
    from umap.parametric_umap import ParametricUMAP, load_ParametricUMAP

tf_only = pytest.mark.skipif(not IMPORT_TF, reason="TensorFlow >= 2.0 is not installed")


@tf_only
@pytest.mark.parametrize("a,b", [(1.0, 1.0), (1.577, 0.895)])
@pytest.mark.parametrize("graph_probability", [0.0, 0.25, 1.0])
@pytest.mark.parametrize("repulsion_strength", [0.0, 1.0, 2.0])
def test_cross_entropy_matches_umap_kernel(a, b, graph_probability, repulsion_strength):
    from umap.parametric_umap import (
        compute_cross_entropy,
        convert_distance_to_log_probability,
    )

    distances = np.array([0.0, 0.1, 1.0, 10.0, 100.0], dtype=np.float64)
    log_probabilities = convert_distance_to_log_probability(distances, a, b)
    attraction, repulsion, total = compute_cross_entropy(
        graph_probability, log_probabilities, repulsion_strength=repulsion_strength
    )

    probabilities = 1.0 / (1.0 + a * distances ** (2 * b))
    expected_attraction = -graph_probability * np.log(probabilities)
    expected_repulsion = (
        -(1.0 - graph_probability)
        * np.log(np.maximum(1.0 - probabilities, 1e-4))
        * repulsion_strength
    )
    np.testing.assert_allclose(attraction, expected_attraction, atol=1e-12)
    np.testing.assert_allclose(repulsion, expected_repulsion, atol=1e-12)
    np.testing.assert_allclose(
        total, expected_attraction + expected_repulsion, atol=1e-12
    )


@tf_only
def test_cross_entropy_repulsion_near_unit_probability():
    from umap.parametric_umap import compute_cross_entropy

    # 1 - exp(log_probability) rounds to zero in float32 for this input.
    log_probability = tf.constant([-1e-8], dtype=tf.float32)
    _, repulsion, _ = compute_cross_entropy(0.0, log_probability, EPS=1e-12)
    expected = -np.log(-np.expm1(-1e-8))
    np.testing.assert_allclose(repulsion, [expected], rtol=1e-6)


@tf_only
@pytest.mark.parametrize("graph_probability", [0.0, 0.25, 1.0])
def test_cross_entropy_finite_gradients_at_zero_distance(graph_probability):
    from umap.parametric_umap import (
        compute_cross_entropy,
        convert_distance_to_log_probability,
    )

    distances = tf.Variable([0.0, 1e-6, 0.1, 1.0, 10.0], dtype=tf.float32)
    with tf.GradientTape() as tape:
        log_probabilities = convert_distance_to_log_probability(distances)
        _, _, total = compute_cross_entropy(graph_probability, log_probabilities)
        loss = tf.reduce_sum(total)

    assert np.all(np.isfinite(total))
    gradient = tape.gradient(loss, distances)
    assert gradient is not None
    assert np.all(np.isfinite(gradient))


@pytest.fixture(scope="session")
def moon_dataset():
    X, _ = make_moons(200)
    return X


@tf_only
def test_create_model(moon_dataset):
    """test a simple parametric UMAP network"""
    embedder = ParametricUMAP()
    embedding = embedder.fit_transform(moon_dataset)
    # completes successfully
    assert embedding is not None
    assert embedding.shape == (moon_dataset.shape[0], 2)


@tf_only
def test_global_loss(moon_dataset):
    """test a simple parametric UMAP network"""
    embedder = ParametricUMAP(global_correlation_loss_weight=1.0)
    embedding = embedder.fit_transform(moon_dataset)
    # completes successfully
    assert embedding is not None
    assert embedding.shape == (moon_dataset.shape[0], 2)


@tf_only
@pytest.mark.parametrize("repulsion_strength", [0.0, 5.0])
def test_repulsion_strength_reaches_loss(moon_dataset, repulsion_strength):
    embedder = ParametricUMAP(n_epochs=50, repulsion_strength=repulsion_strength)
    embedder.fit(moon_dataset)

    # All "from" points coincide, so shuffling the negatives changes nothing.
    distances = np.array([0.5, 1.0, 2.0, 4.0], dtype=np.float32)
    y_pred = {
        "embedding_to": np.stack([distances, np.zeros_like(distances)], axis=1),
        "embedding_from": np.zeros((4, 2), dtype=np.float32),
    }
    loss = embedder.parametric_model.compute_loss(y={}, y_pred=y_pred)

    probabilities = 1.0 / (1.0 + embedder._a * distances ** (2 * embedder._b))
    attraction = -np.log(probabilities)
    repulsion = -np.log(1.0 - probabilities) * embedder.negative_sample_rate
    expected = np.mean(attraction + repulsion_strength * repulsion) / (
        1 + embedder.negative_sample_rate
    )
    np.testing.assert_allclose(loss, expected, rtol=1e-5)


@tf_only
def test_inverse_transform(moon_dataset):
    """tests inverse_transform"""

    def norm(x):
        return (x - np.min(x)) / (np.max(x) - np.min(x))

    X = norm(moon_dataset)
    embedder = ParametricUMAP(parametric_reconstruction=True)
    Z = embedder.fit_transform(X)
    X_r = embedder.inverse_transform(Z)
    # completes successfully
    assert X_r is not None
    assert X_r.shape == X.shape


@tf_only
def test_custom_encoder_decoder(moon_dataset):
    """test using a custom encoder / decoder"""
    dims = (2,)
    n_components = 2
    encoder = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=dims),
            tf.keras.layers.Flatten(),
            tf.keras.layers.Dense(units=100, activation="relu"),
            tf.keras.layers.Dense(units=100, activation="relu"),
            tf.keras.layers.Dense(units=100, activation="relu"),
            tf.keras.layers.Dense(units=int(n_components), name="z"),
        ]
    )

    decoder = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(n_components,)),
            tf.keras.layers.Dense(units=100, activation="relu"),
            tf.keras.layers.Dense(units=100, activation="relu"),
            tf.keras.layers.Dense(units=100, activation="relu"),
            tf.keras.layers.Dense(
                units=int(np.prod(dims)), name="recon", activation=None
            ),
            tf.keras.layers.Reshape(dims),
        ]
    )

    embedder = ParametricUMAP(
        encoder=encoder,
        decoder=decoder,
        dims=dims,
        parametric_reconstruction=True,
        verbose=True,
    )
    embedding = embedder.fit_transform(moon_dataset)
    # completes successfully
    assert embedding is not None
    assert embedding.shape == (moon_dataset.shape[0], 2)


@tf_only
def test_validation(moon_dataset):
    """tests adding a validation dataset"""
    X_train, X_valid = train_test_split(moon_dataset, train_size=0.5)
    embedder = ParametricUMAP(
        parametric_reconstruction=True, reconstruction_validation=X_valid, verbose=True
    )
    embedding = embedder.fit_transform(X_train)
    # completes successfully
    assert embedding is not None
    assert embedding.shape == (X_train.shape[0], 2)


@tf_only
@pytest.mark.parametrize("reconstruct", [True, False])
def test_save_load(tmp_path, reconstruct):
    X = np.random.RandomState(42).rand(100, 4).astype(np.float32)
    model = ParametricUMAP(
        parametric_reconstruction=reconstruct,
        n_epochs=10,
        batch_size=32,
        n_jobs=1,
        keras_fit_kwargs={"verbose": 0},
    ).fit(X)
    embedding = model.transform(X)
    model.save(tmp_path, verbose=False, exclude_raw_data=reconstruct)
    restored = load_ParametricUMAP(tmp_path, verbose=False)
    np.testing.assert_allclose(restored.transform(X), embedding, atol=1e-5)
    assert restored.parametric_model.encoder is restored.encoder
    assert restored.parametric_model.decoder is restored.decoder
    if reconstruct:
        assert not hasattr(restored, "_raw_data")
        np.testing.assert_allclose(
            restored.inverse_transform(embedding),
            model.inverse_transform(embedding),
            atol=1e-5,
        )
    else:
        np.testing.assert_array_equal(restored._raw_data, X)
        restored.fit(X)
        np.testing.assert_allclose(
            restored.transform(X), restored.embedding_, atol=1e-5
        )


@tf_only
@pytest.mark.parametrize("mode", ["embedding", "graph"])
def test_fit_transform_precomputed(mode):
    X = np.random.RandomState(31).rand(100, 4)
    distances = pairwise_distances(X)
    model = ParametricUMAP(
        metric="precomputed",
        transform_mode=mode,
        n_epochs=10,
        n_jobs=1,
        keras_fit_kwargs={"verbose": 0},
    )
    result = model.fit_transform(X, precomputed_distances=distances)
    assert model._X is X
    np.testing.assert_allclose(model._raw_data, distances, atol=1e-6)
    if mode == "embedding":
        assert result.dtype == X.dtype
        np.testing.assert_allclose(result, model.transform(X), atol=1e-5)
    else:
        assert result is model.graph_


@tf_only
@pytest.mark.parametrize("precomputed", [True, False])
def test_exclude_raw_data(tmp_path, precomputed):
    X = np.random.RandomState(42).rand(160, 5).astype(np.float32)
    model = ParametricUMAP(
        transform_mode="graph",
        metric="precomputed" if precomputed else "euclidean",
        force_approximation_algorithm=True,
        nearest_neighbor_backend="pynndescent",
        n_jobs=1,
        reconstruction_validation=X,
        keras_fit_kwargs={"validation_data": X},
    )
    model.fit(X, precomputed_distances=pairwise_distances(X) if precomputed else None)
    model.prev_epoch_X = X[:10]
    original = model._raw_data
    index = model._knn_search_index
    if not precomputed:
        # Exercise both the fitted index and the user-provided cache aliases.
        model.knn_search_index = index
        model.precomputed_knn = (model._knn_indices, model._knn_dists, index)
    model.save(tmp_path, verbose=False, exclude_raw_data=True)
    restored = load_ParametricUMAP(tmp_path, verbose=False)
    for name in (
        "_raw_data",
        "_X",
        "_knn_search_index",
        "knn_search_index",
        "prev_epoch_X",
        "reconstruction_validation",
        "_knn_indices",
        "_knn_dists",
        "knn_indices",
        "knn_dists",
    ):
        assert getattr(restored, name, None) is None
    assert restored.precomputed_knn == (None, None, None)
    assert not restored.keras_fit_kwargs
    assert model._raw_data is original
    assert model._knn_search_index is index
    assert model.reconstruction_validation is X
    if precomputed:
        assert model._X is X
    else:
        assert model.precomputed_knn[2] is index
        assert index._raw_data.shape == X.shape


@tf_only
def test_failed_save_keeps_training_data(tmp_path, monkeypatch):
    X = np.random.RandomState(42).rand(50, 4).astype(np.float32)
    model = ParametricUMAP(transform_mode="graph", n_jobs=1).fit(X)
    original = model._raw_data

    def fail(*args):
        raise OSError("save failed")

    monkeypatch.setattr("umap.parametric_umap.pickle.dump", fail)
    with pytest.raises(OSError, match="save failed"):
        model.save(tmp_path, verbose=False, exclude_raw_data=True)
    assert model._raw_data is original


@tf_only
def test_landmark_retraining_no_nan():
    """Retrain with landmarks should not produce NaN loss."""
    from sklearn.datasets import load_digits

    X, y = load_digits(return_X_y=True)
    x1, x2 = X[y != 9], X[y == 9]
    p = ParametricUMAP(n_epochs=50)
    p.fit(x1)
    p.add_landmarks(x1, sample_pct=0.05, landmark_loss_weight=0.01)
    p.fit(x2)
    assert not np.any(np.isnan(p._history["loss"][-5:]))
    assert p.parametric_model.landmark_loss_weight == 0.01


@tf_only
def test_umap_loss_grads_finite_under_xla():
    """UMAP loss must not give NaN gradients when two embeddings coincide.

    jit_compile is forced on so that CPU-only CI exercises the GPU path: Keras
    resolves jit_compile="auto" to True whenever a GPU is visible.
    """
    from umap.parametric_umap import UMAPModel, prepare_networks

    batch_size, dims = 128, 16
    encoder, decoder = prepare_networks(None, None, 2, [dims], batch_size, False)
    model = UMAPModel(1.577, 0.895, 5, encoder, decoder)

    to_x = np.random.RandomState(42).rand(batch_size, dims).astype(np.float32)
    # roll rather than randomise, so coincident pairs are guaranteed every run
    from_x = np.roll(to_x, batch_size // 2, axis=0)

    @tf.function(jit_compile=True)
    def grads():
        with tf.GradientTape() as tape:
            loss = model._umap_loss(model((to_x, from_x)))
        return tape.gradient(loss, model.trainable_variables)

    # the loss value stays finite while the gradients are already NaN, so this
    # has to assert on the gradients
    for g in grads():
        assert g is not None
        assert not np.any(np.isnan(np.asarray(g))), "NaN gradient under XLA"


class _LargeArray(np.ndarray):
    """Exercise the large-array branch without allocating half a gigabyte."""

    @property
    def nbytes(self):
        return 500_000_001


@tf_only
@pytest.mark.parametrize("dims", [(4,), (2, 2, 1)])
@pytest.mark.parametrize(
    "large_data,large_landmarks",
    [(True, False), (False, True), (True, True), (False, False)],
)
def test_edge_dataset_static_shapes(dims, large_data, large_landmarks):
    from scipy.sparse import coo_matrix
    from umap.parametric_umap import construct_edge_dataset

    X = np.arange(8 * np.prod(dims), dtype=np.float32).reshape((8,) + dims)
    landmarks = np.arange(16, dtype=np.float32).reshape(8, 2)
    if large_data:
        X = X.view(_LargeArray)
    if large_landmarks:
        landmarks = landmarks.view(_LargeArray)
    graph = coo_matrix(
        (np.ones(8), (np.arange(8), np.roll(np.arange(8), 1))), shape=(8, 8)
    )
    dataset, *_ = construct_edge_dataset(X, graph, 2, 4, True, 1.0, landmarks)
    inputs, outputs = dataset.element_spec
    assert inputs[0].shape == tf.TensorShape((4,) + dims)
    assert inputs[1].shape == tf.TensorShape((4,) + dims)
    assert outputs["reconstruction"].shape == inputs[0].shape
    assert outputs["global_correlation"].shape == inputs[0].shape
    assert outputs["landmark_to"].shape == tf.TensorShape((4, 2))
    options = tf.data.Options()
    options.threading.private_threadpool_size = 1
    (head, tail), values = next(iter(dataset.with_options(options)))
    # The feature's first value encodes its row, so check the sampled landmarks.
    rows = np.asarray(head).reshape(4, -1)[:, 0].astype(int) // np.prod(dims)
    np.testing.assert_array_equal(values["landmark_to"], landmarks[rows])
    np.testing.assert_array_equal(values["reconstruction"], head)
    np.testing.assert_array_equal(values["global_correlation"], head)
    assert tail.shape == head.shape


@tf_only
@pytest.mark.parametrize(
    "large_data,large_landmarks",
    [(True, False), (False, True), (True, True), (False, False)],
)
def test_large_edge_dataset_trains(large_data, large_landmarks):
    from scipy.sparse import coo_matrix
    from umap.parametric_umap import construct_edge_dataset, UMAPModel

    X = np.linspace(0, 1, 32, dtype=np.float32).reshape(8, 4)
    landmarks = np.zeros((8, 2), dtype=np.float32)
    if large_data:
        X = X.view(_LargeArray)
    if large_landmarks:
        landmarks = landmarks.view(_LargeArray)
    graph = coo_matrix(
        (np.ones(8), (np.arange(8), np.roll(np.arange(8), 1))), shape=(8, 8)
    )
    dataset, *_ = construct_edge_dataset(X, graph, 2, 4, False, 0.0, landmarks)
    options = tf.data.Options()
    options.threading.private_threadpool_size = 1
    dataset = dataset.with_options(options)
    encoder = tf.keras.Sequential(
        [tf.keras.layers.Input(shape=(4,)), tf.keras.layers.Dense(2)]
    )
    model = UMAPModel(1.0, 1.0, 2, encoder, None)
    history = model.fit(dataset, epochs=1, steps_per_epoch=2, verbose=0)
    assert np.isfinite(history.history["loss"]).all()
