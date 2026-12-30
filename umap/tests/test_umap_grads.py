import numpy as np
import pytest

import umap.distances as dist


def numerical_gradient(f, x, eps=1e-6, forward_only=False):
    """
    Finite-difference gradient of scalar function f at x.

    Parameters
    ----------
    f : callable
        Scalar function f(x).
    x : ndarray
        Point at which to evaluate the gradient.
    eps : float
        Finite-difference step size.
    forward_only : bool, default=False
        If True, use forward differences only:
            (f(x + eps) - f(x)) / eps
        Otherwise, use central differences.
    """
    grad = np.zeros_like(x, dtype=np.float32)

    fx = f(x) if forward_only else None

    for i in range(x.size):
        x_fwd = x.copy()
        x_fwd[i] += eps

        if forward_only:
            grad[i] = (f(x_fwd) - fx) / eps
        else:
            x_bwd = x.copy()
            x_bwd[i] -= eps
            grad[i] = (f(x_fwd) - f(x_bwd)) / (2.0 * eps)

    return grad


def numerical_grad_x(dist, x, y, eps=1e-6, dist_kwargs=None, forward_only=False):
    """
    Numerical gradient of dist(x, y) with respect to x only.
    """
    return numerical_gradient(lambda z: dist(z, y, **dist_kwargs), x, eps, forward_only)


def sample_normal_pairs(n, d, rng=None):
    if rng is None:
        rng = np.random.default_rng()

    x = rng.normal(size=(n, d))
    y = rng.normal(size=(n, d))
    return x, y


def sample_dirichlet_pairs(n, d, alpha=1.0, rng=None):
    # For hellinger
    if rng is None:
        rng = np.random.default_rng()
    x = rng.dirichlet(alpha=np.full(d, alpha), size=n)
    y = rng.dirichlet(alpha=np.full(d, alpha), size=n)
    return x, y


def sample_abundance_pairs(n, d, shape=2.0, scale=1.0, rng=None):
    # For bray curtis
    if rng is None:
        rng = np.random.default_rng()
    x = rng.gamma(shape=shape, scale=scale, size=(n, d))
    y = rng.gamma(shape=shape, scale=scale, size=(n, d))
    return x, y


def assert_gradient_matches_finite_diff(
    dist,
    grad,
    dist_kwargs=None,
    sampler=sample_normal_pairs,
    dim=8,
    n_samples=1_00,
    forward_only=False,
    skip_close_coords=False,
    max_tol=1e-5,
    mean_tol=1e-6,
):

    rng = np.random.default_rng(0)
    x, y = sampler(n_samples, dim, rng=rng)

    if dist_kwargs is None:
        dist_kwargs = dict()

    numeric_grad = np.vstack(
        [
            numerical_grad_x(
                dist, x[i], y[i], dist_kwargs=dist_kwargs, forward_only=forward_only
            )
            for i in range(len(x))
        ]
    )

    analytic_dist, analytic_grad = zip(
        *[grad(x[i], y[i], **dist_kwargs) for i in range(len(x))]
    )

    analytic_dist = np.hstack(analytic_dist)
    analytic_grad = np.vstack(analytic_grad)

    ### Check Close to Finite Difference

    if skip_close_coords:
        # Skip coords near zero for distances like Hellinger
        close_coords = (np.abs(x) < 1e-3) | (np.abs(y) < 1e-3)
        numeric_grad[close_coords] = 0
        analytic_grad[close_coords] = 0

    coord_errors = np.abs(numeric_grad - analytic_grad)

    assert coord_errors.max() < max_tol, f"Max tol exceeded: {coord_errors.max()}"
    assert coord_errors.mean() < mean_tol, f"Mean tol exceeded: {coord_errors.mean()}"

    ### Check grad dists match with non-grad dists
    true_dist = np.array([dist(x[i], y[i], **dist_kwargs) for i in range(len(x))])
    assert np.max(np.abs(true_dist - analytic_dist)) < 1e-6, "Distance mismatch"


@pytest.mark.parametrize("dim", [4, 16, 64])
def test_euclidean_gradient(
    dim,
):
    assert_gradient_matches_finite_diff(
        dist.euclidean,
        dist.euclidean_grad,
        sampler=sample_normal_pairs,
        dim=dim,
    )


@pytest.mark.parametrize("dim", [4, 16, 64])
@pytest.mark.parametrize("p", [1, 2, 3, 4])
def test_minkowski_gradient(dim, p):
    assert_gradient_matches_finite_diff(
        dist.minkowski,
        dist.minkowski_grad,
        sampler=sample_normal_pairs,
        dim=dim,
        dist_kwargs={"p": p},
        forward_only=p == 1,
    )


@pytest.mark.parametrize("dim", [4, 16, 64])
@pytest.mark.parametrize("p", [1, 2, 3, 4])
def test_weighted_minkowski_gradient(dim, p):
    rng = np.random.default_rng(0)
    assert_gradient_matches_finite_diff(
        dist.weighted_minkowski,
        dist.weighted_minkowski_grad,
        sampler=sample_normal_pairs,
        dim=dim,
        dist_kwargs={"p": p, "w": rng.uniform(size=dim)},
        forward_only=p == 1,
    )


@pytest.mark.parametrize("dim", [4, 16, 64])
def test_cosine_gradient(
    dim,
):
    assert_gradient_matches_finite_diff(
        dist.cosine,
        dist.cosine_grad,
        sampler=sample_normal_pairs,
        dim=dim,
    )


@pytest.mark.parametrize("dim", [4, 16, 64])
def test_manhattan_gradient(
    dim,
):
    assert_gradient_matches_finite_diff(
        dist.manhattan,
        dist.manhattan_grad,
        sampler=sample_normal_pairs,
        dim=dim,
        forward_only=True,
        # skip_close_coords=True,
    )


@pytest.mark.parametrize("dim", [4, 16, 64])
def test_chebyshev_gradient(
    dim,
):
    assert_gradient_matches_finite_diff(
        dist.chebyshev,
        dist.chebyshev_grad,
        sampler=sample_normal_pairs,
        dim=dim,
    )


@pytest.mark.parametrize("dim", [4, 16, 64])
def test_correlation_gradient(
    dim,
):
    assert_gradient_matches_finite_diff(
        dist.correlation,
        dist.correlation_grad,
        sampler=sample_normal_pairs,
        dim=dim,
    )


@pytest.mark.parametrize("dim", [4, 16, 64])
def test_braycurtis_gradient(
    dim,
):
    assert_gradient_matches_finite_diff(
        dist.bray_curtis,
        dist.bray_curtis_grad,
        sampler=sample_abundance_pairs,
        dim=dim,
    )


@pytest.mark.parametrize("dim", [4, 16, 64])
def test_hellinger_gradient(dim):
    assert_gradient_matches_finite_diff(
        dist.hellinger,
        dist.hellinger_grad,
        sampler=sample_dirichlet_pairs,
        dim=dim,
        skip_close_coords=True,
    )


@pytest.mark.parametrize("dim", [4, 16, 64])
def test_standardised_euclidean_gradient(dim):
    rng = np.random.default_rng(0)
    sigma = rng.uniform(low=0.5, high=2.0, size=dim).astype(np.float64)
    assert_gradient_matches_finite_diff(
        dist.standardised_euclidean,
        dist.standardised_euclidean_grad,
        sampler=sample_normal_pairs,
        dim=dim,
        dist_kwargs={"sigma": sigma},
    )


@pytest.mark.parametrize("dim", [4, 16, 64])
def test_mahalanobis_gradient(dim):
    rng = np.random.default_rng(0)
    diag = rng.uniform(low=0.5, high=2.0, size=dim).astype(np.float64)
    vinv = np.diag(diag)
    # require float64 mahalanobis accuracy for finite difference method
    assert_gradient_matches_finite_diff(
        dist.mahalanobis_f64,
        dist.mahalanobis_grad,
        sampler=sample_normal_pairs,
        dim=dim,
        dist_kwargs={"vinv": vinv},
    )


def test_mahalanobis_gradient_at_small_distance():
    vinv = np.array([[4.0, 1.0], [1.0, 2.0]])
    x = np.array([1e-7, 0.0])
    y = np.zeros(2)

    distance, grad = dist.mahalanobis_grad(x, y, vinv)
    expected = numerical_grad_x(
        dist.mahalanobis_f64, x, y, eps=1e-12, dist_kwargs={"vinv": vinv}
    )
    np.testing.assert_allclose(distance, 2e-7)
    np.testing.assert_allclose(grad, expected, rtol=1e-6)


def test_mahalanobis_gradient_at_coincident_points():
    x = np.array([1.0, 2.0])
    distance, grad = dist.mahalanobis_grad(x, x, np.eye(2))
    assert distance == 0.0
    np.testing.assert_array_equal(grad, np.zeros_like(x))


@pytest.mark.parametrize("dim", [4, 16, 64])
def test_softmax_hellinger_gradient(
    dim,
):
    assert_gradient_matches_finite_diff(
        dist.softmax_hellinger,
        dist.softmax_hellinger_grad,
        sampler=sample_normal_pairs,
        dim=dim,
    )


@pytest.mark.parametrize("dim", [4, 16, 64])
def test_symmetric_kl_gradient(dim):
    assert_gradient_matches_finite_diff(
        dist.symmetric_kl,
        dist.symmetric_kl_grad,
        sampler=sample_abundance_pairs,
        dim=dim,
    )


@pytest.mark.parametrize("func", [dist.symmetric_kl, dist.symmetric_kl_grad])
def test_symmetric_kl_does_not_modify_inputs(func):
    x, y = sample_abundance_pairs(1, 8, rng=np.random.default_rng(0))
    x, y = x[0], y[0]
    x_orig, y_orig = x.copy(), y.copy()
    func(x, y)
    np.testing.assert_array_equal(x, x_orig)
    np.testing.assert_array_equal(y, y_orig)


@pytest.mark.parametrize(
    "x,y",
    [
        ([0, 0, 1, 2, 0], [0, 0, 3, 4, 0]),
        ([0, 0, 1, 2, 0.4], [0, 0, 3, 4, -0.3]),
        ([1, -2, 0.7, 2.4, 0.6], [-0.5, 1, 1.3, 0.9, -0.4]),
        ([-1, 0.5, 2, 0.8, -0.7], [2, -0.5, 0.6, 1.7, 0.2]),
        # Angles outside the principal branch covered by arcsin(sin(theta)).
        # grad[4] must include the d(arcsin(sin(t)))/dt = sign(cos(t)) chain.
        ([0, 0, 1, 2, 2.29], [0, 0, 3, 4, -1.2]),
        ([1, -2, 0.7, 2.4, -2.29], [-0.5, 1, 1.3, 0.9, 2.6]),
        ([0, 0, 1, 2, 3.0], [0, 0, 3, 4, 0.0]),
    ],
)
def test_gaussian_energy_gradient(x, y):
    x, y = np.array(x, dtype=np.float64), np.array(y, dtype=np.float64)
    _, analytic_grad = dist.gaussian_energy_grad(x.copy(), y.copy())
    numeric_grad = numerical_gradient(
        lambda z: dist.gaussian_energy_grad(z, y.copy())[0], x
    )
    np.testing.assert_allclose(analytic_grad, numeric_grad, rtol=1e-5, atol=1e-6)


# TODO
# canberra
# haversine
# hyperboloid
# spherical_gaussian_energy
# diagonal_gaussian_energy
