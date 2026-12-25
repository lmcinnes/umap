import pickle
import warnings
import pytest
from umap import AlignedUMAP
from umap.aligned_umap import expand_relations
from sklearn.metrics import pairwise_distances
from sklearn.cluster import KMeans
import numpy as np
from sklearn.metrics import adjusted_rand_score

# ===============================
# Test AlignedUMAP on sliced iris
# ===============================


def nn_accuracy(true_nn, embd_nn):
    num_correct = 0.0
    for i in range(true_nn.shape[0]):
        num_correct += np.sum(np.isin(true_nn[i], embd_nn[i]))
    return num_correct / true_nn.size


def test_neighbor_local_neighbor_accuracy(aligned_iris, aligned_iris_model):
    data, target = aligned_iris
    for i, slice in enumerate(data):
        data_dmat = pairwise_distances(slice)
        true_nn = np.argsort(data_dmat, axis=1)[:, :10]
        embd_dmat = pairwise_distances(aligned_iris_model.embeddings_[i])
        embd_nn = np.argsort(embd_dmat, axis=1)[:, :10]
        assert nn_accuracy(true_nn, embd_nn) >= 0.65


def test_local_clustering(aligned_iris, aligned_iris_model):
    data, target = aligned_iris

    embd = aligned_iris_model.embeddings_[1]
    clusters = KMeans(n_clusters=2).fit_predict(embd)
    ari = adjusted_rand_score(target[1], clusters)
    assert ari >= 0.75

    embd = aligned_iris_model.embeddings_[3]
    clusters = KMeans(n_clusters=2).fit_predict(embd)
    ari = adjusted_rand_score(target[3], clusters)
    assert ari >= 0.40


def test_aligned_update(aligned_iris, aligned_iris_relations):
    data, target = aligned_iris
    small_aligned_model = AlignedUMAP()
    small_aligned_model.fit(data[:3], relations=aligned_iris_relations[:2])
    small_aligned_model.update(data[3], relations=aligned_iris_relations[2])
    for i, slice in enumerate(data[:4]):
        data_dmat = pairwise_distances(slice)
        true_nn = np.argsort(data_dmat, axis=1)[:, :10]
        embd_dmat = pairwise_distances(small_aligned_model.embeddings_[i])
        embd_nn = np.argsort(embd_dmat, axis=1)[:, :10]
        assert nn_accuracy(true_nn, embd_nn) >= 0.45


@pytest.mark.parametrize("compatibility_layout", [True, False])
def test_aligned_pickle_round_trip(
    aligned_iris, aligned_iris_relations, compatibility_layout
):
    data, _ = aligned_iris
    model = AlignedUMAP(
        n_neighbors=5,
        n_epochs=12,
        random_state=42,
        compatibility_layout=compatibility_layout,
    ).fit(data[:2], relations=aligned_iris_relations[:1])
    original_container = model.embeddings_
    original_embeddings = [embedding.copy() for embedding in original_container]

    restored = pickle.loads(pickle.dumps(model))

    assert model.embeddings_ is original_container
    assert len(restored.embeddings_) == 2
    for actual, expected in zip(restored.embeddings_, original_embeddings):
        np.testing.assert_array_equal(actual, expected)

    restored.update(data[2], relations=aligned_iris_relations[1])
    assert [embedding.shape for embedding in restored.embeddings_] == [(50, 2)] * 3
    assert np.isfinite(restored.embeddings_[-1]).all()
    for actual, expected in zip(restored.embeddings_[:2], original_embeddings):
        np.testing.assert_array_equal(actual, expected)

    restored_again = pickle.loads(pickle.dumps(restored))
    assert len(restored_again.embeddings_) == 3
    for actual, expected in zip(restored_again.embeddings_, restored.embeddings_):
        np.testing.assert_array_equal(actual, expected)


def test_unfitted_aligned_pickle_round_trip():
    model = AlignedUMAP(n_neighbors=5, compatibility_layout=False)

    restored = pickle.loads(pickle.dumps(model))

    assert restored.get_params() == model.get_params()
    assert not hasattr(restored, "embeddings_")


def test_aligned_update_params(aligned_iris, aligned_iris_relations):
    data, target = aligned_iris
    n_neighbors = [15, 15, 15, 15, 15]
    small_aligned_model = AlignedUMAP(
        n_neighbors=n_neighbors[:3], recursive_coarsening_ratio=3
    )
    small_aligned_model.fit(data[:3], relations=aligned_iris_relations[:2])
    assert all(
        mapper.recursive_coarsening_ratio == 3
        for mapper in small_aligned_model.mappers_
    )
    small_aligned_model.update(
        data[3], relations=aligned_iris_relations[2], n_neighbors=n_neighbors[3]
    )
    assert small_aligned_model.mappers_[-1].recursive_coarsening_ratio == 3
    for i, slice in enumerate(data[:4]):
        data_dmat = pairwise_distances(slice)
        true_nn = np.argsort(data_dmat, axis=1)[:, :10]
        embd_dmat = pairwise_distances(small_aligned_model.embeddings_[i])
        embd_nn = np.argsort(embd_dmat, axis=1)[:, :10]
        assert nn_accuracy(true_nn, embd_nn) >= 0.45


def test_aligned_update_does_not_mutate_inputs(aligned_iris, aligned_iris_relations):
    data, target = aligned_iris
    relations = aligned_iris_relations[:2]
    n_neighbors = [10, 10, 10]
    model = AlignedUMAP(n_neighbors=n_neighbors, n_epochs=20)
    model.fit(data[:3], relations=relations)
    other_model = AlignedUMAP(n_epochs=20).fit(data[:3], relations=relations)
    model.update(data[3], relations=aligned_iris_relations[2], n_neighbors=10)
    assert len(relations) == 2
    assert n_neighbors == [10, 10, 10]
    # A second model fitted with the same relations list can still be updated
    other_model.update(data[3], relations=aligned_iris_relations[2])
    assert len(other_model.embeddings_) == 4


def test_aligned_per_model_n_epochs(aligned_iris, aligned_iris_relations):
    data, target = aligned_iris
    model = AlignedUMAP(n_epochs=[10, 20, 30])
    model.fit(data[:3], relations=aligned_iris_relations[:2])
    assert [embedding.shape for embedding in model.embeddings_] == [(50, 2)] * 3
    model.update(data[3], relations=aligned_iris_relations[2], n_epochs=15)
    assert [embedding.shape for embedding in model.embeddings_] == [(50, 2)] * 4


def test_aligned_update_with_new_n_epochs(aligned_iris, aligned_iris_relations):
    data, target = aligned_iris
    model = AlignedUMAP(n_epochs=20)
    model.fit(data[:3], relations=aligned_iris_relations[:2])
    model.update(data[3], relations=aligned_iris_relations[2], n_epochs=30)
    assert len(model.embeddings_) == 4
    assert model.mappers_[-1].n_epochs == 30


def mean_nn_distance(embedding):
    dmat = pairwise_distances(embedding)
    np.fill_diagonal(dmat, np.inf)
    return dmat.min(axis=1).mean()


@pytest.mark.parametrize(
    "tight, spread_out",
    [
        ({"min_dist": 0.0}, {"min_dist": 0.99}),
        ({"spread": 1.0}, {"spread": 3.0}),
        ({"a": 10.0, "b": 0.9}, {"a": 0.1, "b": 0.9}),
    ],
)
def test_aligned_layout_uses_curve_params(
    aligned_iris, aligned_iris_relations, tight, spread_out
):
    data, _ = aligned_iris
    tight_model, spread_model = [
        AlignedUMAP(random_state=42, n_epochs=100, **params).fit(
            data[:3], relations=aligned_iris_relations[:2]
        )
        for params in (tight, spread_out)
    ]
    for i in range(3):
        assert mean_nn_distance(spread_model.embeddings_[i]) > 1.2 * mean_nn_distance(
            tight_model.embeddings_[i]
        )


def test_aligned_per_model_min_dist(aligned_iris, aligned_iris_relations):
    data, _ = aligned_iris
    params = {"random_state": 42, "n_epochs": 100}
    uniform = AlignedUMAP(min_dist=0.0, **params).fit(
        data[:3], relations=aligned_iris_relations[:2]
    )
    mixed = AlignedUMAP(min_dist=[0.0, 0.0, 0.99], **params).fit(
        data[:3], relations=aligned_iris_relations[:2]
    )
    assert mean_nn_distance(mixed.embeddings_[2]) > 1.2 * mean_nn_distance(
        uniform.embeddings_[2]
    )

    uniform.update(data[3], relations=aligned_iris_relations[2])
    spread_out = pickle.loads(pickle.dumps(uniform))
    # Same fitted slices, different min_dist for the appended one only
    uniform.update(data[4], relations=aligned_iris_relations[3])
    spread_out.update(data[4], relations=aligned_iris_relations[3], min_dist=0.99)
    assert mean_nn_distance(spread_out.embeddings_[4]) > 1.2 * mean_nn_distance(
        uniform.embeddings_[4]
    )


@pytest.mark.skip(reason="Temporarily disable")
def test_aligned_update_array_error(aligned_iris, aligned_iris_relations):
    data, target = aligned_iris
    n_neighbors = [15, 15, 15, 15, 15]
    small_aligned_model = AlignedUMAP(n_neighbors=n_neighbors[:3])
    small_aligned_model.fit(data[:3], relations=aligned_iris_relations[:2])

    with pytest.raises(ValueError):
        small_aligned_model.update(
            data[3:], relations=aligned_iris_relations[2:], n_neighbors=n_neighbors[3:]
        )


# ===============================
# Test expand_relations (characterization / regression)
# ===============================

# Multi-slice relations with non-identity mappings and missing keys, chosen so
# that forward/backward window chaining of depth > 1 produces -1 sentinels.
_EXPAND_RELATIONS_INPUT = [
    {0: 1, 1: 2, 2: 0, 3: 3},
    {0: 0, 2: 1, 3: 2},
    {1: 0, 2: 3},
]

_EXPAND_RELATIONS_WS3 = np.array(
    [
        [
            [-1, -1, -1, -1],
            [-1, -1, -1, -1],
            [-1, -1, -1, -1],
            [-1, -1, -1, -1],
            [1, 2, 0, 3],
            [-1, 1, 0, 2],
            [-1, -1, -1, -1],
        ],
        [
            [-1, -1, -1, -1],
            [-1, -1, -1, -1],
            [2, 0, 1, 3],
            [-1, -1, -1, -1],
            [0, -1, 1, 2],
            [-1, -1, -1, -1],
            [-1, -1, -1, -1],
        ],
        [
            [-1, -1, -1, -1],
            [2, 1, 3, -1],
            [0, 2, 3, -1],
            [-1, -1, -1, -1],
            [-1, -1, -1, -1],
            [-1, -1, -1, -1],
            [-1, -1, -1, -1],
        ],
        [
            [1, -1, -1, 3],
            [2, -1, -1, 3],
            [1, -1, -1, 2],
            [-1, -1, -1, -1],
            [-1, -1, -1, -1],
            [-1, -1, -1, -1],
            [-1, -1, -1, -1],
        ],
    ],
    dtype=np.int32,
)


def test_expand_relations_golden_ws3():
    result = expand_relations(_EXPAND_RELATIONS_INPUT, window_size=3)
    assert result.dtype == np.int32
    np.testing.assert_array_equal(result, _EXPAND_RELATIONS_WS3)


@pytest.mark.parametrize(
    "window_size,shape,total",
    [(1, (4, 3, 4), -9), (2, (4, 5, 4), -19), (3, (4, 7, 4), -45)],
)
def test_expand_relations_shape_and_sum(window_size, shape, total):
    result = expand_relations(_EXPAND_RELATIONS_INPUT, window_size=window_size)
    assert result.shape == shape
    assert int(result.sum()) == total


@pytest.mark.parametrize("compatibility_layout", [True, False])
def test_aligned_compatibility_layout_resolution(
    aligned_iris, aligned_iris_relations, compatibility_layout
):
    data, target = aligned_iris
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        model = AlignedUMAP(
            n_epochs=20, random_state=1, compatibility_layout=compatibility_layout
        ).fit(data, relations=aligned_iris_relations)
    assert model._compatibility_layout is compatibility_layout
    assert all(
        mapper._compatibility_layout is compatibility_layout
        for mapper in model.mappers_
    )
    for embedding in model.embeddings_:
        assert np.all(np.isfinite(embedding))


def test_aligned_default_warns_once(aligned_iris, aligned_iris_relations):
    data, target = aligned_iris
    with pytest.warns(FutureWarning) as record:
        AlignedUMAP(n_epochs=20, random_state=1).fit(
            data, relations=aligned_iris_relations
        )
    assert sum(issubclass(w.category, FutureWarning) for w in record) == 1
