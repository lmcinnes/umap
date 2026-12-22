import operator

import numpy as np
import scipy.sparse
from umap import UMAP
from umap.umap_ import general_simplicial_set_intersection
import pytest

try:
    # works for sklearn>=0.22
    from sklearn.manifold import trustworthiness
except ImportError:
    # this is to comply with requirements (scikit-learn>=0.20)
    # More recent versions of sklearn have exposed trustworthiness
    # in top level module API
    # see: https://github.com/scikit-learn/scikit-learn/pull/15337
    from sklearn.manifold.t_sne import trustworthiness


def test_composite_trustworthiness(nn_data, iris_model):
    data = nn_data[:50]
    model1 = UMAP(n_neighbors=10, min_dist=0.01, random_state=42, n_epochs=50).fit(data)
    model2 = UMAP(
        n_neighbors=30,
        min_dist=0.01,
        random_state=42,
        n_epochs=50,
        init=model1.embedding_,
    ).fit(data)
    model3 = model1 * model2
    trust = trustworthiness(data, model3.embedding_, n_neighbors=10)
    assert (
        trust >= 0.80
    ), "Insufficiently trustworthy embedding for" "nn dataset: {}".format(trust)
    model4 = model1 + model2
    trust = trustworthiness(data, model4.embedding_, n_neighbors=10)
    assert (
        trust >= 0.80
    ), "Insufficiently trustworthy embedding for" "nn dataset: {}".format(trust)

    with pytest.raises(ValueError):
        _ = model1 + iris_model

    with pytest.raises(ValueError):
        _ = model1 * iris_model

    with pytest.raises(ValueError):
        _ = model1 - iris_model


@pytest.mark.skip(reason="Marked as Skipped test")
def test_composite_trustworthiness_random_init(nn_data):  # pragma: no cover
    data = nn_data[:50]
    model1 = UMAP(
        n_neighbors=10,
        min_dist=0.01,
        random_state=42,
        n_epochs=50,
        init="random",
    ).fit(data)
    model2 = UMAP(
        n_neighbors=30,
        min_dist=0.01,
        random_state=42,
        n_epochs=50,
        init="random",
    ).fit(data)
    model3 = model1 * model2
    trust = trustworthiness(data, model3.embedding_, n_neighbors=10)
    assert (
        trust >= 0.82
    ), "Insufficiently trustworthy embedding for" "nn dataset: {}".format(trust)
    model4 = model1 + model2
    trust = trustworthiness(data, model4.embedding_, n_neighbors=10)
    assert (
        trust >= 0.82
    ), "Insufficiently trustworthy embedding for" "nn dataset: {}".format(trust)


def test_composite_trustworthiness_on_iris(iris):
    iris_model1 = UMAP(
        n_neighbors=10,
        min_dist=0.01,
        random_state=42,
        n_epochs=100,
    ).fit(iris.data[:, :2])
    iris_model2 = UMAP(
        n_neighbors=10,
        min_dist=0.01,
        random_state=42,
        n_epochs=100,
    ).fit(iris.data[:, 2:])
    embedding = (iris_model1 + iris_model2).embedding_
    trust = trustworthiness(iris.data, embedding, n_neighbors=10)
    assert (
        trust >= 0.82
    ), "Insufficiently trustworthy embedding for" "iris dataset: {}".format(trust)
    embedding = (iris_model1 * iris_model2).embedding_
    trust = trustworthiness(iris.data, embedding, n_neighbors=10)
    assert (
        trust >= 0.82
    ), "Insufficiently trustworthy embedding for" "iris dataset: {}".format(trust)


def test_contrastive_trustworthiness_on_iris(iris):
    iris_model1 = UMAP(
        n_neighbors=10,
        min_dist=0.01,
        random_state=42,
        n_epochs=100,
    ).fit(iris.data[:, :2])
    iris_model2 = UMAP(
        n_neighbors=10,
        min_dist=0.01,
        random_state=42,
        n_epochs=100,
    ).fit(iris.data[:, 2:])
    embedding = (iris_model1 - iris_model2).embedding_
    trust = trustworthiness(iris.data, embedding, n_neighbors=10)
    assert (
        trust >= 0.75
    ), "Insufficiently trustworthy embedding for" "iris dataset: {}".format(trust)


@pytest.mark.parametrize("op", [operator.mul, operator.add, operator.sub])
def test_composite_densmap_models(iris, op):
    iris_model1 = UMAP(n_neighbors=10, random_state=42, n_epochs=50, densmap=True).fit(
        iris.data[:, :2]
    )
    iris_model2 = UMAP(
        n_neighbors=10, random_state=42, n_epochs=50, output_dens=True
    ).fit(iris.data[:, 2:])
    with pytest.warns(UserWarning, match="densMAP is not supported for combined"):
        combined = op(iris_model1, iris_model2)
    assert combined.embedding_.shape == (iris.data.shape[0], 2)
    assert not combined.densmap
    assert not combined.output_dens


def test_set_difference_keeps_edges_missing_from_right():
    # Node 0 has three edges on the left: missing, weak and strong on the right.
    left = np.zeros((4, 4), dtype=np.float32)
    left[0, 1:] = left[1:, 0] = 0.8
    right = np.zeros((4, 4), dtype=np.float32)
    right[0, 2:] = right[2:, 0] = [0.1, 0.9]

    result = general_simplicial_set_intersection(
        scipy.sparse.csr_matrix(left),
        scipy.sparse.csr_matrix(right),
        weight=0.5,
        right_complement=True,
    )

    np.testing.assert_allclose(result.toarray(), left * (1.0 - right), rtol=1e-5)
