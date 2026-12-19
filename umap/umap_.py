# Author: Leland McInnes <leland.mcinnes@gmail.com>
#
# License: BSD 3 clause
from __future__ import print_function

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import hashlib
import inspect
import locale
import struct
from collections import deque
from warnings import warn
import time

from scipy.optimize import curve_fit
from sklearn.base import BaseEstimator, ClassNamePrefixFeaturesOutMixin
from sklearn.utils import check_array, check_random_state
from sklearn.utils.validation import check_is_fitted
from sklearn.preprocessing import normalize

try:
    import joblib
except ImportError:
    # sklearn.externals.joblib is deprecated in 0.21, will be removed in 0.23
    from sklearn.externals import joblib

import numpy as np
import scipy.sparse
from scipy.sparse import tril as sparse_tril, triu as sparse_triu
import scipy.sparse.csgraph
import numba

import umap.distances as dist

import umap.sparse as sparse

from umap.utils import (
    FASTMATH_FLAGS,
    _validate_knn_indices,
    submatrix,
    ts,
    csr_unique,
    fast_knn_indices,
    make_epochs_per_sample,
)
from umap.spectral import spectral_layout, tswspectral_layout
from umap.layouts import (
    VERTEX_ORDER_MIN_SIZE,
    _atomic_fetch_add_at,
    _new_fft_stats,
    _validate_repulsion_method,
    hierarchy_vertex_order,
    optimize_layout_euclidean,
    rcm_vertex_order,
    optimize_layout_generic,
    optimize_layout_inverse,
    resolve_negative_selection_range,
    validate_optimizer,
)
from umap.label_prop import label_propagation_init, recursive_init
from umap.init_balance import balance_scale

from pynndescent import NNDescent
from pynndescent.distances import named_distances as pynn_named_distances
from pynndescent.sparse import sparse_named_distances as pynn_sparse_named_distances

try:
    from rinnd import RINND
    from rinnd import named_distances as rinnd_named_distances
except ImportError:
    RINND = None
    rinnd_named_distances = {}

# rinnd.version() is not a reliable feature check. Inspect the API once, and
# only pass build options supported by the installed wheel.
_RINND_PARAMETERS = (
    frozenset(inspect.signature(RINND).parameters) if RINND is not None else frozenset()
)
_HAVE_RINND = "n_jobs" in _RINND_PARAMETERS

locale.setlocale(locale.LC_NUMERIC, "C")

INT32_MIN = np.iinfo(np.int32).min + 1
INT32_MAX = np.iinfo(np.int32).max - 1

SMOOTH_K_TOLERANCE = 1e-5
MIN_K_DIST_SCALE = 1e-3
NPY_INFINITY = np.inf
NPY_FLOATMAX = np.finfo(np.float32).max
RINND_MIN_SAMPLES = 4096

MODERN_OPTIMIZERS = ("adam", "momentum")

# Advanced recursive-initialization controls accepted via recursive_init_kwds.
RECURSIVE_INIT_KWDS = frozenset(
    (
        "base_init_threshold",
        "n_embedding_epochs",
        "approx_n_parts",
        "curve_schedule",
        "good_initialization_policy",
        "hub_selection",
        "remove_coarse_diagonal",
        "anchor_method",
        "anchor_sample_size",
        "recursive_repulsion_strength",
        "recursive_negative_sample_rate",
        "recursive_negative_selection_range_mode",
        "recursive_negative_selection_range_scale",
        "label_propagation_share",
    )
)
DEFAULT_MODERN_OPTIMIZER = "adam"
COMPATIBILITY_LAYOUT_DEFAULT_WARNING = (
    "compatibility_layout was not set, so UMAP is using the legacy (0.5.x) "
    "nearest-neighbor, initialization and layout pipeline. In a future release "
    "the default will change to compatibility_layout=False, which uses "
    "recursive initialization and the Adam optimizer and produces different "
    "embeddings. Set compatibility_layout=True to keep the current behavior and "
    "silence this warning, or compatibility_layout=False (or optimizer='adam') "
    "to adopt the new behavior now."
)
UMATO_COMPATIBILITY_LAYOUT_DEFAULT_WARNING = (
    "compatibility_layout was not set, so UMATO is using the legacy (0.5.x) "
    "nearest-neighbor search and graph construction, and the local update of "
    "the original UMATO implementation. In a future release the default will "
    "change to compatibility_layout=False, which can change the nearest "
    "neighbors and the graph of large datasets, and uses the Adam optimizer "
    "in the UMATO local phase, so it produces different embeddings. Set "
    "compatibility_layout=True to keep the current behavior and silence this "
    "warning, or compatibility_layout=False (or optimizer='adam') to adopt "
    "the new behavior now."
)

# Metrics whose RINND distances were verified against PyNNDescent. Excludes "dot"
# (PyNNDescent normalizes the data first) and "russellrao" (differs on zero rows).
RINND_METRICS = frozenset(
    (
        "euclidean",
        "l2",
        "sqeuclidean",
        "manhattan",
        "taxicab",
        "l1",
        "chebyshev",
        "linfinity",
        "linfty",
        "linf",
        "canberra",
        "braycurtis",
        "cosine",
        "correlation",
        "hamming",
        "jaccard",
        "dice",
        "matching",
        "kulsinski",
        "rogerstanimoto",
        "sokalsneath",
        "sokalmichener",
        "yule",
        "hellinger",
        "jensen_shannon",
        "symmetric_kl",
    )
)
# Sparse divergences use different smoothing in the two libraries.
RINND_SPARSE_METRICS = RINND_METRICS.intersection(pynn_sparse_named_distances) - {
    "jensen_shannon",
    "symmetric_kl",
}
RINND_PROGRESSIVE_METRICS = frozenset(("euclidean", "l2", "sqeuclidean", "cosine"))

_INPUT_HASH_ALGORITHM = "blake2b-tree-v1"
_INPUT_HASH_CHUNK_SIZE = 16 * 1024 * 1024

DISCONNECTION_DISTANCES = {
    "correlation": 2,
    "cosine": 2,
    "hellinger": 1,
    "jaccard": 1,
    "bit_jaccard": 1,
    "dice": 1,
}

# Metrics whose first keyword argument holds one value per feature (or per
# pair of features). Their defaults in umap.distances are 2-dimensional
# placeholders, so on data with any other number of features the compiled
# metric would read past the end of the placeholder.
FEATURE_SHAPED_METRIC_KWDS = {
    "mahalanobis": ("vinv", 2),
    "seuclidean": ("sigma", 1),
    "standardised_euclidean": ("sigma", 1),
    "wminkowski": ("w", 1),
    "weighted_minkowski": ("w", 1),
}

OUTPUT_METRIC_DIMENSIONS = {
    "spherical_gaussian_energy": 3,
    "diagonal_gaussian_energy": 4,
    "gaussian_energy": 5,
}


def _check_metric_kwds_shape(metric, metric_kwds, n_features, kwds_name):
    if not isinstance(metric, str) or metric not in FEATURE_SHAPED_METRIC_KWDS:
        return
    param, ndim = FEATURE_SHAPED_METRIC_KWDS[metric]
    expected_shape = (n_features,) * ndim
    if metric_kwds:
        # metric_kwds are passed on to the metric positionally
        shape = np.shape(next(iter(metric_kwds.values())))
    else:
        shape = (2,) * ndim
    if shape != expected_shape:
        message = (
            f"metric '{metric}' needs {kwds_name}={{'{param}': ...}} with an "
            f"array of shape {expected_shape}"
        )
        if metric_kwds:
            message += f", got shape {shape}"
        raise ValueError(message)


def _input_hash_chunk(chunk):
    return hashlib.blake2b(chunk, digest_size=32, person=b"umap-chunk-v1").digest()


def _update_input_hash(hasher, tag, array, n_jobs, chunk_size):
    array = np.asarray(array)
    if not array.flags.c_contiguous:
        raise ValueError("Input hash arrays must be C-contiguous")

    encoded_tag = tag.encode("ascii")
    encoded_dtype = array.dtype.str.encode("ascii")
    hasher.update(struct.pack("<Q", len(encoded_tag)))
    hasher.update(encoded_tag)
    hasher.update(struct.pack("<Q", array.ndim))
    for dimension in array.shape:
        hasher.update(struct.pack("<Q", dimension))
    hasher.update(struct.pack("<Q", len(encoded_dtype)))
    hasher.update(encoded_dtype)
    for stride in array.strides:
        hasher.update(struct.pack("<Q", stride))
    hasher.update(struct.pack("<Q", array.nbytes))
    byte_view = memoryview(array).cast("B")
    chunk_starts = range(0, byte_view.nbytes, chunk_size)
    hasher.update(len(chunk_starts).to_bytes(8, "little"))

    chunks = (
        byte_view[start : min(start + chunk_size, byte_view.nbytes)]
        for start in chunk_starts
    )
    if n_jobs == 1:
        digests = map(_input_hash_chunk, chunks)
        for digest in digests:
            hasher.update(digest)
    else:
        with ThreadPoolExecutor(max_workers=n_jobs) as executor:
            for digest in executor.map(_input_hash_chunk, chunks):
                hasher.update(digest)


def _input_data_hash(data, n_jobs=-1, chunk_size=_INPUT_HASH_CHUNK_SIZE):
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")

    n_jobs = joblib.effective_n_jobs(n_jobs)
    hasher = hashlib.blake2b(digest_size=32, person=b"umap-input-v1")
    if scipy.sparse.isspmatrix_csr(data):
        hasher.update(b"csr")
        hasher.update(struct.pack("<QQ", *data.shape))
        _update_input_hash(hasher, "data", data.data, n_jobs, chunk_size)
        _update_input_hash(hasher, "indices", data.indices, n_jobs, chunk_size)
        _update_input_hash(hasher, "indptr", data.indptr, n_jobs, chunk_size)
    else:
        _update_input_hash(hasher, "dense", data, n_jobs, chunk_size)
    return hasher.hexdigest()


def flatten_iter(container):
    for i in container:
        if isinstance(i, (list, tuple)):
            for j in flatten_iter(i):
                yield j
        else:
            yield i


def flattened(container):
    return tuple(flatten_iter(container))


def _disable_densmap_for_combined_model(model):
    # densMAP needs the input space distances of the graph edges (``graph_dists_``),
    # which a combined graph doesn't have: the models may even use different
    # metrics or features. Combined models are therefore embedded without densMAP.
    if np.any(model.densmap) or np.any(model.output_dens):
        warn(
            "densMAP is not supported for combined models; "
            "the combined model is embedded without densMAP."
        )
    model.densmap = False
    model.output_dens = False


def breadth_first_search(adjmat, start, min_vertices):
    explored = []
    queue = deque([start])
    levels = {start: 0}
    max_level = np.inf
    visited = np.zeros(adjmat.shape[0], dtype=np.bool_)
    visited[start] = True
    indptr, indices = adjmat.indptr, adjmat.indices

    while queue:
        node = queue.popleft()
        explored.append(node)
        if max_level == np.inf and len(explored) > min_vertices:
            max_level = max(levels.values())

        if levels[node] + 1 < max_level:
            neighbors = indices[indptr[node] : indptr[node + 1]]
            for neighbour in neighbors:
                if not visited[neighbour]:
                    queue.append(neighbour)
                    visited[neighbour] = True

                    levels[neighbour] = levels[node] + 1

    return np.array(explored)


def raise_disconnected_warning(
    edges_removed,
    vertices_disconnected,
    disconnection_distance,
    total_rows,
    threshold=0.1,
    verbose=False,
):
    """A simple wrapper function to avoid large amounts of code repetition."""
    if verbose & (vertices_disconnected == 0) & (edges_removed > 0):
        print(
            f"Disconnection_distance = {disconnection_distance} has removed {edges_removed} edges.  "
            f"This is not a problem as no vertices were disconnected."
        )
    elif (vertices_disconnected > 0) & (
        vertices_disconnected <= threshold * total_rows
    ):
        warn(
            f"A few of your vertices were disconnected from the manifold.  This shouldn't cause problems.\n"
            f"Disconnection_distance = {disconnection_distance} has removed {edges_removed} edges.\n"
            f"It has only fully disconnected {vertices_disconnected} vertices.\n"
            f"Use umap.utils.disconnected_vertices() to identify them.",
        )
    elif vertices_disconnected > threshold * total_rows:
        warn(
            f"A large number of your vertices were disconnected from the manifold.\n"
            f"Disconnection_distance = {disconnection_distance} has removed {edges_removed} edges.\n"
            f"It has fully disconnected {vertices_disconnected} vertices.\n"
            f"You might consider using find_disconnected_points() to find and remove these points from your data.\n"
            f"Use umap.utils.disconnected_vertices() to identify them.",
        )


@numba.njit(
    locals={
        "psum": numba.types.float32,
        "lo": numba.types.float32,
        "mid": numba.types.float32,
        "hi": numba.types.float32,
    },
    parallel=True,
    fastmath=FASTMATH_FLAGS,
    cache=True,
)
def _smooth_knn_dist_bisection(distances, k, n_iter, local_connectivity, bandwidth):
    target = np.log2(k) * bandwidth
    rho = np.zeros(distances.shape[0], dtype=np.float32)
    result = np.zeros(distances.shape[0], dtype=np.float32)

    # Neighbours pruned by disconnection_distance (or inf entries of a
    # precomputed distance matrix) arrive here as inf. They must be excluded
    # from rho and from the MIN_K_DIST_SCALE floor: the mean of a row that
    # contains inf is inf, which made sigma inf for every point with a pruned
    # neighbour and gave all of its remaining edges membership strength 1.0.
    flat_distances = distances.ravel()
    finite_distances = flat_distances[np.isfinite(flat_distances)]
    if finite_distances.shape[0] > 0:
        mean_distances = np.mean(finite_distances)
    else:
        mean_distances = 0.0

    for i in numba.prange(distances.shape[0]):
        lo = 0.0
        hi = NPY_FLOATMAX
        mid = 1.0

        # TODO: This is very inefficient, but will do for now. FIXME
        ith_distances = distances[i]
        finite_ith_distances = ith_distances[np.isfinite(ith_distances)]
        non_zero_dists = finite_ith_distances[finite_ith_distances > 0.0]
        if non_zero_dists.shape[0] >= local_connectivity:
            index = int(np.floor(local_connectivity))
            interpolation = local_connectivity - index
            if index > 0:
                rho[i] = non_zero_dists[index - 1]
                if interpolation > SMOOTH_K_TOLERANCE:
                    rho[i] += interpolation * (
                        non_zero_dists[index] - non_zero_dists[index - 1]
                    )
            elif local_connectivity > 0.0:
                rho[i] = interpolation * non_zero_dists[0]
        elif non_zero_dists.shape[0] > 0:
            rho[i] = np.max(non_zero_dists)

        for n in range(n_iter):

            psum = 0.0
            for j in range(1, distances.shape[1]):
                d = distances[i, j] - rho[i]
                if d > 0:
                    psum += np.exp(-(d / mid))
                else:
                    psum += 1.0

            if np.fabs(psum - target) < SMOOTH_K_TOLERANCE:
                break

            if psum > target:
                hi = mid
                mid = (lo + hi) / 2.0
            else:
                lo = mid
                if hi >= NPY_FLOATMAX:
                    mid *= 2
                else:
                    mid = (lo + hi) / 2.0

        result[i] = mid

        # TODO: This is very inefficient, but will do for now. FIXME
        if rho[i] > 0.0:
            mean_ith_distances = np.mean(finite_ith_distances)
            if result[i] < MIN_K_DIST_SCALE * mean_ith_distances:
                result[i] = MIN_K_DIST_SCALE * mean_ith_distances
        else:
            if result[i] < MIN_K_DIST_SCALE * mean_distances:
                result[i] = MIN_K_DIST_SCALE * mean_distances

    return result, rho


@numba.njit(
    locals={
        "psum": numba.types.float32,
        "lo": numba.types.float32,
        "mid": numba.types.float32,
        "hi": numba.types.float32,
    },
    parallel=True,
    fastmath=FASTMATH_FLAGS,
    cache=True,
)
def _smooth_knn_dist_newton(distances, k, n_iter, local_connectivity, bandwidth):
    target = np.log2(k) * bandwidth
    rho = np.zeros(distances.shape[0], dtype=np.float32)
    result = np.zeros(distances.shape[0], dtype=np.float32)

    # Neighbours pruned by disconnection_distance (or inf entries of a
    # precomputed distance matrix) arrive here as inf. They must be excluded
    # from rho and from the MIN_K_DIST_SCALE floor: the mean of a row that
    # contains inf is inf, which made sigma inf for every point with a pruned
    # neighbour and gave all of its remaining edges membership strength 1.0.
    flat_distances = distances.ravel()
    finite_distances = flat_distances[np.isfinite(flat_distances)]
    if finite_distances.shape[0] > 0:
        mean_distances = np.mean(finite_distances)
    else:
        mean_distances = 0.0

    for i in numba.prange(distances.shape[0]):
        lo = 0.0
        hi = NPY_FLOATMAX
        mid = 1.0

        # TODO: This is very inefficient, but will do for now. FIXME
        ith_distances = distances[i]
        finite_ith_distances = ith_distances[np.isfinite(ith_distances)]
        non_zero_dists = finite_ith_distances[finite_ith_distances > 0.0]
        if non_zero_dists.shape[0] >= local_connectivity:
            index = int(np.floor(local_connectivity))
            interpolation = local_connectivity - index
            if index > 0:
                rho[i] = non_zero_dists[index - 1]
                if interpolation > SMOOTH_K_TOLERANCE:
                    rho[i] += interpolation * (
                        non_zero_dists[index] - non_zero_dists[index - 1]
                    )
            elif local_connectivity > 0.0:
                rho[i] = interpolation * non_zero_dists[0]
        elif non_zero_dists.shape[0] > 0:
            rho[i] = np.max(non_zero_dists)

        # Safeguarded Newton iteration. In terms of beta = 1 / sigma the row
        # sum f(beta) = sum_j exp(-beta * d_j) is convex and decreasing, so
        # Newton steps in beta converge quickly and monotonically once below
        # the root. The [lo, hi] bisection bracket on sigma is maintained and
        # used as a fallback whenever a Newton step leaves it.
        for n in range(n_iter):

            psum = 0.0
            dpsum = 0.0  # -df/dbeta = sum_j d_j * exp(-beta * d_j)
            for j in range(1, distances.shape[1]):
                d = distances[i, j] - rho[i]
                if d > 0:
                    w = np.exp(-(d / mid))
                    psum += w
                    # Skip w == 0 so inf distances don't produce inf * 0
                    if w > 0.0:
                        dpsum += d * w
                else:
                    psum += 1.0

            if np.fabs(psum - target) < SMOOTH_K_TOLERANCE:
                break

            if psum > target:
                hi = mid
            else:
                lo = mid

            candidate = -1.0
            if dpsum > 0.0:
                beta = 1.0 / mid + (psum - target) / dpsum
                if beta > 0.0:
                    candidate = 1.0 / beta

            if lo < candidate < hi:
                mid = candidate
            elif hi >= NPY_FLOATMAX:
                mid *= 2
            else:
                mid = (lo + hi) / 2.0

        result[i] = mid

        # TODO: This is very inefficient, but will do for now. FIXME
        if rho[i] > 0.0:
            mean_ith_distances = np.mean(finite_ith_distances)
            if result[i] < MIN_K_DIST_SCALE * mean_ith_distances:
                result[i] = MIN_K_DIST_SCALE * mean_ith_distances
        else:
            if result[i] < MIN_K_DIST_SCALE * mean_distances:
                result[i] = MIN_K_DIST_SCALE * mean_distances

    return result, rho


def smooth_knn_dist(
    distances,
    k,
    n_iter=64,
    local_connectivity=1.0,
    bandwidth=1.0,
    compatibility_layout=True,
):
    """Compute a continuous version of the distance to the kth nearest
    neighbor. That is, this is similar to knn-distance but allows continuous
    k values rather than requiring an integral k. In essence we are simply
    computing the distance such that the cardinality of fuzzy set we generate
    is k.

    Parameters
    ----------
    distances: array of shape (n_samples, n_neighbors)
        Distances to nearest neighbors for each sample. Each row should be a
        sorted list of distances to a given samples nearest neighbors.

    k: float
        The number of nearest neighbors to approximate for.

    n_iter: int (optional, default 64)
        The maximum number of iterations to use in the search for the
        correct distance value.

    local_connectivity: int (optional, default 1)
        The local connectivity required -- i.e. the number of nearest
        neighbors that should be assumed to be connected at a local level.
        The higher this value the more connected the manifold becomes
        locally. In practice this should be not more than the local intrinsic
        dimension of the manifold.

    bandwidth: float (optional, default 1)
        The target bandwidth of the kernel, larger values will produce
        larger return values.

    compatibility_layout: bool (optional, default True)
        Whether to reproduce umap-learn 0.5.x exactly by using the original
        bisection search. ``False`` uses a safeguarded Newton iteration that
        converges in far fewer iterations to the same tolerance.

    Returns
    -------
    knn_dist: array of shape (n_samples,)
        The distance to kth nearest neighbor, as suitably approximated.

    nn_dist: array of shape (n_samples,)
        The distance to the 1st nearest neighbor for each point.
    """
    if compatibility_layout:
        kernel = _smooth_knn_dist_bisection
    else:
        kernel = _smooth_knn_dist_newton
    return kernel(
        distances, k, int(n_iter), float(local_connectivity), float(bandwidth)
    )


def _rinnd_eligibility(X, n_neighbors, metric, metric_kwds, compatibility_layout):
    if not _HAVE_RINND:
        return False, "RINND >= 0.3.1 is not installed"
    if compatibility_layout:
        return (
            False,
            "compatibility_layout=True always uses PyNNDescent; set "
            "compatibility_layout=False to use RINND",
        )
    is_sparse = scipy.sparse.issparse(X)
    if is_sparse and "adaptive_handoff" not in _RINND_PARAMETERS:
        # Sparse input arrived with the 0.5.3 API. Older wheels only accept
        # ndarrays and do not expose a separate sparse capability flag.
        return False, "the installed RINND does not support sparse input"
    if not (is_sparse or isinstance(X, np.ndarray)) or X.ndim != 2:
        return False, "RINND requires a two-dimensional array"
    if X.dtype != np.float32:
        return False, "RINND requires float32 input"
    metrics = RINND_SPARSE_METRICS if is_sparse else RINND_METRICS
    if not isinstance(metric, str) or metric not in metrics:
        return False, "metric is not enabled for the RINND backend"
    if metric not in rinnd_named_distances:
        return False, "metric is not supported by the installed RINND"
    if metric_kwds:
        return False, "RINND does not support metric_kwds"
    if n_neighbors < 2:
        return False, "RINND requires n_neighbors of at least 2"
    return True, None


def _rinnd_build_options(n_features, n_neighbors):
    """Tune progressive dense builds for graph recall and construction time."""
    # RINND disables integer dot products above this width to avoid overflow.
    if "progressive_build" not in _RINND_PARAMETERS or n_features > 65_793:
        return {}
    if n_features < 8:
        # Short float distances are cheap and quantization can collapse
        # many distinct neighbors into ties, especially in 2D.
        return {"progressive_build": False}

    if n_features < 512:
        if "adaptive_handoff" not in _RINND_PARAMETERS:
            # RINND 0.5.1 and 0.5.2 only auto-select SQ8 at 512 features.
            return {"progressive_build": True} if n_features >= 64 else {}
        # Use RINND's graph-only schedule even when transform needs an index.
        options = dict(progressive_build=True, adaptive_handoff=True)
    elif "initial_single_pass_rounds" in _RINND_PARAMETERS:
        # Wide SQ8 builds benefit from fewer retries in the expensive first
        # rounds. Keep retries and convergence-based stopping for refinement.
        options = dict(initial_single_pass_rounds=2)
    else:
        return {}

    # Recent RINND uses max_candidates as given. Retain extra breadth for
    # small k and favor underrepresented candidates to limit recall loss.
    options.update(max_candidates=max(18, min(60, n_neighbors)), delta=0.01)
    if "degree_weighting" in _RINND_PARAMETERS:
        options["degree_weighting"] = True
    return options


def _build_rinnd(data, n_neighbors, graph_only=False, **kwargs):
    metric = kwargs["metric"]
    if not scipy.sparse.issparse(data) and metric in RINND_PROGRESSIVE_METRICS:
        if metric == "cosine":
            # RINND normalizes rows in parallel while copying the input.
            kwargs["normalize"] = True
        kwargs.update(_rinnd_build_options(data.shape[1], n_neighbors))
    # RINND omits each point from its own neighbor list; it is added back below.
    return RINND(data, n_neighbors=n_neighbors, graph_only=graph_only, **kwargs)


def _rinnd_neighbor_graph(index):
    # Requesting n_neighbors and dropping the farthest gives better recall than k - 1.
    indices, dists = index.neighbor_graph
    n_samples = indices.shape[0]
    self_indices = np.arange(n_samples, dtype=indices.dtype)[:, None]
    self_dists = np.zeros((n_samples, 1), dtype=dists.dtype)
    return (
        np.hstack((self_indices, indices[:, :-1])),
        np.hstack((self_dists, dists[:, :-1])),
    )


class _RINNDIndex:
    """Queryable RINND index exposing the parts of the NNDescent API UMAP uses."""

    def __init__(self, data, n_neighbors, angular, **kwargs):
        self._data = data
        self._n_neighbors = n_neighbors
        self._angular_trees = angular
        self._kwargs = kwargs
        self._build()

    def _build(self):
        self._index = _build_rinnd(self._data, self._n_neighbors, **self._kwargs)
        self.neighbor_graph = _rinnd_neighbor_graph(self._index)

    @property
    def _raw_data(self):
        return self._data

    def _native_index(self):
        if self._index is None:
            if not _HAVE_RINND:
                raise ImportError("RINND >= 0.3.1 is required to query this index")
            self._index = _build_rinnd(self._data, self._n_neighbors, **self._kwargs)
        return self._index

    def query(self, X, k=10, epsilon=0.1):
        return self._native_index().query(X, k=k, epsilon=epsilon)

    def prepare(self):
        self._native_index().prepare()

    def update(self, X):
        if scipy.sparse.issparse(self._data):
            self._data = scipy.sparse.vstack((self._data, X), format="csr")
        else:
            self._data = np.vstack((self._data, X))
        self._build()

    # Omit native state to avoid duplicating the data and to support older wheels.
    def __getstate__(self):
        state = self.__dict__.copy()
        state["_index"] = None
        return state


def nearest_neighbors(
    X,
    n_neighbors,
    metric,
    metric_kwds,
    angular,
    random_state,
    low_memory=True,
    use_pynndescent=True,
    n_jobs=-1,
    compatibility_layout=True,
    verbose=False,
    nearest_neighbor_backend="auto",
    graph_only=False,
):
    """Compute the ``n_neighbors`` nearest points for each data point in ``X``
    under ``metric``. This may be exact, but more likely is approximated via
    nearest neighbor descent.

    Parameters
    ----------
    X: array or sparse matrix of shape (n_samples, n_features)
        The input data to compute the k-neighbor graph of.

    n_neighbors: int
        The number of nearest neighbors to compute for each sample in ``X``.

    metric: string or callable
        The metric to use for the computation.

    metric_kwds: dict
        Any arguments to pass to the metric computation function.

    angular: bool
        Whether to use angular rp trees in NN approximation.

    random_state: np.random state
        The random state to use for approximate NN computations.

    low_memory: bool (optional, default True)
        Whether to pursue lower memory NNdescent. Only used when
        ``compatibility_layout=True``; otherwise low-memory mode is always used.

    use_pynndescent: bool (optional, default True)
        Retained for backwards compatibility; nearest-neighbor descent is
        always used for non-precomputed metrics.

    n_jobs: int (optional, default -1)
        The number of threads to use for nearest-neighbor construction. A value
        of -1 uses all available cores.

    compatibility_layout: bool (optional, default True)
        Whether to use the umap-learn 0.5.x nearest-neighbor descent settings
        (and never RINND). ``False`` selects the faster 0.6 settings and allows
        the RINND backend.

    verbose: bool (optional, default False)
        Whether to print status data during the computation.

    nearest_neighbor_backend: string (optional, default "auto")
        Backend used for approximate nearest-neighbor construction. Valid values
        are "auto", "pynndescent", and "rinnd". The "auto" setting uses RINND
        when it is installed and all supplied parameters are supported.

    graph_only: bool (optional, default False)
        Whether only the k-nearest-neighbor graph is needed. If True no search
        index is returned, which allows RINND to skip building query structures.

    Returns
    -------
    knn_indices: array of shape (n_samples, n_neighbors)
        The indices on the ``n_neighbors`` closest points in the dataset.

    knn_dists: array of shape (n_samples, n_neighbors)
        The distances to the ``n_neighbors`` closest points in the dataset.

    knn_search_index: search index or None
        The index used for searching, or None if ``graph_only`` is True or the
        metric is precomputed.
    """
    if verbose:
        print(ts(), "Finding Nearest Neighbors")

    if nearest_neighbor_backend not in ("auto", "pynndescent", "rinnd"):
        raise ValueError(
            "nearest_neighbor_backend must be one of "
            "{'auto', 'pynndescent', 'rinnd'}"
        )

    if metric == "precomputed":
        if X.ndim != 2 or X.shape[0] != X.shape[1]:
            raise ValueError("Precomputed distance matrix must be square")
        # Note that this does not support sparse distance matrices yet ...
        # Compute indices of n nearest neighbors
        knn_indices = fast_knn_indices(X, n_neighbors)
        # knn_indices = np.argsort(X)[:, :n_neighbors]
        # Compute the nearest neighbor distances
        #   (equivalent to np.sort(X)[:,:n_neighbors])
        # Advanced indexing already returns a fresh contiguous array, so no
        # extra .copy() is needed here.
        knn_dists = X[np.arange(X.shape[0])[:, None], knn_indices]
        # Prune any nearest neighbours that are infinite distance apart.
        disconnected_index = knn_dists == np.inf
        knn_indices[disconnected_index] = -1

        knn_search_index = None
    else:
        _check_metric_kwds_shape(metric, metric_kwds, X.shape[1], "metric_kwds")
        rinnd_eligible, rinnd_reason = _rinnd_eligibility(
            X, n_neighbors, metric, metric_kwds, compatibility_layout
        )
        if nearest_neighbor_backend == "rinnd" and not rinnd_eligible:
            raise ValueError(f"RINND backend cannot be used: {rinnd_reason}")
        if nearest_neighbor_backend == "auto":
            use_rinnd = rinnd_eligible and X.shape[0] >= RINND_MIN_SAMPLES
            if not rinnd_eligible:
                skip_reason = rinnd_reason
            elif not use_rinnd:
                skip_reason = f"fewer than {RINND_MIN_SAMPLES} samples"
        else:
            use_rinnd = nearest_neighbor_backend == "rinnd"
            skip_reason = "nearest_neighbor_backend='pynndescent'"

        n_iters = max(5, int(round(np.log2(X.shape[0]))))
        if compatibility_layout:
            n_trees = min(64, 5 + int(round((X.shape[0]) ** 0.5 / 20.0)))
            max_candidates = 60
        else:
            n_trees = max(4, min(8, 5 + int(round((X.shape[0]) ** 0.5 / 20.0))))
            max_candidates = max(20, min(60, int(1.5 * n_neighbors)))
        if verbose:
            if use_rinnd:
                print(ts(), "Using RINND to find nearest neighbors")
            else:
                settings = "0.5.x" if compatibility_layout else "0.6"
                print(
                    ts(),
                    f"Using PyNNDescent with {settings} settings to find nearest "
                    f"neighbors (RINND not used: {skip_reason})",
                )

        knn_search_index = None
        if use_rinnd:
            rinnd_kwargs = dict(
                metric=metric,
                random_state=check_random_state(random_state).randint(INT32_MAX),
                n_trees=n_trees,
                n_iters=n_iters,
                max_candidates=max_candidates,
                n_jobs=n_jobs,
                verbose=verbose,
            )
            try:
                if graph_only:
                    knn_indices, knn_dists = _rinnd_neighbor_graph(
                        _build_rinnd(X, n_neighbors, graph_only=True, **rinnd_kwargs)
                    )
                else:
                    knn_search_index = _RINNDIndex(
                        X, n_neighbors, angular, **rinnd_kwargs
                    )
                    knn_indices, knn_dists = knn_search_index.neighbor_graph
            except (TypeError, ValueError) as error:
                if nearest_neighbor_backend == "rinnd":
                    raise ValueError(
                        f"RINND backend rejected the supplied parameters: {error}"
                    ) from error
                use_rinnd = False
                if verbose:
                    print(
                        ts(),
                        f"RINND rejected this input ({error}); falling back to "
                        "PyNNDescent",
                    )
        if not use_rinnd:
            knn_search_index = NNDescent(
                X,
                n_neighbors=n_neighbors,
                metric=metric,
                metric_kwds=metric_kwds,
                random_state=random_state,
                n_trees=n_trees,
                n_iters=n_iters,
                max_candidates=max_candidates,
                # Only the compatibility parameters have ever honored low_memory.
                low_memory=low_memory if compatibility_layout else True,
                n_jobs=n_jobs,
                verbose=verbose,
                compressed=False,
            )
            knn_indices, knn_dists = knn_search_index.neighbor_graph
        if graph_only:
            knn_search_index = None

    if verbose:
        print(ts(), "Finished Nearest Neighbor Search")
    return knn_indices, knn_dists, knn_search_index


@numba.njit(
    locals={
        # Accept read-only precomputed distances without copying them merely
        # for writability; Numba also accepts writable arrays with this type.
        "knn_dists": numba.types.Array(numba.types.float32, 2, "C", readonly=True),
        "sigmas": numba.types.float32[::1],
        "rhos": numba.types.float32[::1],
        "val": numba.types.float32,
    },
    parallel=True,
    fastmath=FASTMATH_FLAGS,
    cache=True,
)
def compute_membership_strengths(
    knn_indices,
    knn_dists,
    sigmas,
    rhos,
    return_dists=False,
    bipartite=False,
):
    """Construct the membership strength data for the 1-skeleton of each local
    fuzzy simplicial set -- this is formed as a sparse matrix where each row is
    a local fuzzy simplicial set, with a membership strength for the
    1-simplex to each other data point.

    Parameters
    ----------
    knn_indices: array of shape (n_samples, n_neighbors)
        The indices on the ``n_neighbors`` closest points in the dataset.

    knn_dists: array of shape (n_samples, n_neighbors)
        The distances to the ``n_neighbors`` closest points in the dataset.

    sigmas: array of shape(n_samples)
        The normalization factor derived from the metric tensor approximation.

    rhos: array of shape(n_samples)
        The local connectivity adjustment.

    return_dists: bool (optional, default False)
        Whether to return the pairwise distance associated with each edge.

    bipartite: bool (optional, default False)
        Does the nearest neighbour set represent a bipartite graph? That is, are the
        nearest neighbour indices from the same point set as the row indices?

    Returns
    -------
    rows: array of shape (n_samples * n_neighbors)
        Row data for the resulting sparse matrix (coo format)

    cols: array of shape (n_samples * n_neighbors)
        Column data for the resulting sparse matrix (coo format)

    vals: array of shape (n_samples * n_neighbors)
        Entries for the resulting sparse matrix (coo format)

    dists: array of shape (n_samples * n_neighbors)
        Distance associated with each entry in the resulting sparse matrix
    """
    n_samples = knn_indices.shape[0]
    n_neighbors = knn_indices.shape[1]

    if (
        knn_dists.shape != knn_indices.shape
        or len(sigmas) != n_samples
        or len(rhos) != n_samples
    ):
        raise ValueError("Neighbor distances and bandwidths must match knn_indices")
    rows = np.zeros(knn_indices.size, dtype=np.int32)
    cols = np.zeros(knn_indices.size, dtype=np.int32)
    vals = np.zeros(knn_indices.size, dtype=np.float32)
    if return_dists:
        dists = np.zeros(knn_indices.size, dtype=np.float32)
    else:
        dists = None

    for i in range(n_samples):
        for j in range(n_neighbors):
            if knn_indices[i, j] == -1:
                continue  # We didn't get the full knn for i
            # If applied to an adjacency matrix points shouldn't be similar to themselves.
            # If applied to an incidence matrix (or bipartite) then the row and column indices are different.
            if (bipartite == False) & (knn_indices[i, j] == i):
                val = 0.0
            elif knn_dists[i, j] - rhos[i] <= 0.0 or sigmas[i] == 0.0:
                val = 1.0
            else:
                val = np.exp(-((knn_dists[i, j] - rhos[i]) / (sigmas[i])))

            rows[i * n_neighbors + j] = i
            cols[i * n_neighbors + j] = knn_indices[i, j]
            vals[i * n_neighbors + j] = val
            if return_dists:
                dists[i * n_neighbors + j] = knn_dists[i, j]

    return rows, cols, vals, dists


@numba.njit(parallel=True, cache=True)
def _fuzzy_set_operation_counts(
    indptr, indices, transpose_indptr, transpose_indices, mix_ratio
):
    n_rows = indptr.shape[0] - 1
    counts = np.zeros(n_rows, dtype=np.int64)
    for row in numba.prange(n_rows):
        left = indptr[row]
        left_end = indptr[row + 1]
        right = transpose_indptr[row]
        right_end = transpose_indptr[row + 1]
        count = 0
        while left < left_end and right < right_end:
            left_column = indices[left]
            right_column = transpose_indices[right]
            if left_column == right_column:
                count += 1
                left += 1
                right += 1
            elif left_column < right_column:
                if mix_ratio > 0.0:
                    count += 1
                left += 1
            else:
                if mix_ratio > 0.0:
                    count += 1
                right += 1
        if mix_ratio > 0.0:
            count += left_end - left
            count += right_end - right
        counts[row] = count
    return counts


@numba.njit(parallel=True, cache=True)
def _fuzzy_set_operation_fill(
    indptr,
    indices,
    data,
    transpose_indptr,
    transpose_indices,
    transpose_data,
    result_indptr,
    mix_ratio,
):
    result_indices = np.empty(result_indptr[-1], dtype=np.int32)
    result_data = np.empty(result_indptr[-1], dtype=np.float32)
    for row in numba.prange(indptr.shape[0] - 1):
        left = indptr[row]
        left_end = indptr[row + 1]
        right = transpose_indptr[row]
        right_end = transpose_indptr[row + 1]
        output = result_indptr[row]
        while left < left_end and right < right_end:
            left_column = indices[left]
            right_column = transpose_indices[right]
            if left_column == right_column:
                left_value = data[left]
                right_value = transpose_data[right]
                product = left_value * right_value
                result_indices[output] = left_column
                result_data[output] = (
                    mix_ratio * (left_value + right_value - product)
                    + (1.0 - mix_ratio) * product
                )
                output += 1
                left += 1
                right += 1
            elif left_column < right_column:
                if mix_ratio > 0.0:
                    result_indices[output] = left_column
                    result_data[output] = mix_ratio * data[left]
                    output += 1
                left += 1
            else:
                if mix_ratio > 0.0:
                    result_indices[output] = right_column
                    result_data[output] = mix_ratio * transpose_data[right]
                    output += 1
                right += 1
        if mix_ratio > 0.0:
            while left < left_end:
                result_indices[output] = indices[left]
                result_data[output] = mix_ratio * data[left]
                output += 1
                left += 1
            while right < right_end:
                result_indices[output] = transpose_indices[right]
                result_data[output] = mix_ratio * transpose_data[right]
                output += 1
                right += 1
    return result_indices, result_data


@numba.njit(inline="always")
def _sort_csr_segment(indices, data, start, end):
    """Sort indices[start:end] ascending, carrying data along."""
    if end - start <= 32:
        for i in range(start + 1, end):
            column = indices[i]
            value = data[i]
            j = i - 1
            while j >= start and indices[j] > column:
                indices[j + 1] = indices[j]
                data[j + 1] = data[j]
                j -= 1
            indices[j + 1] = column
            data[j + 1] = value
    else:
        order = np.argsort(indices[start:end], kind="mergesort")
        sorted_indices = indices[start:end][order]
        sorted_data = data[start:end][order]
        indices[start:end] = sorted_indices
        data[start:end] = sorted_data


@numba.njit(cache=True)
def _exclusive_cumsum(counts):
    offsets = np.empty(counts.shape[0] + 1, dtype=np.int64)
    offsets[0] = 0
    for i in range(counts.shape[0]):
        offsets[i + 1] = offsets[i] + counts[i]
    return offsets


@numba.njit(parallel=True, cache=True)
def _canonical_csr(indptr, indices, data):
    """Rows sorted by column, duplicates summed, zeros dropped.

    The same result as scipy's ``sum_duplicates()`` then ``eliminate_zeros()``,
    computed in parallel over rows.
    """
    n_rows = indptr.shape[0] - 1
    work_indices = indices.astype(np.int32)
    work_data = data.copy()
    counts = np.zeros(n_rows, dtype=np.int64)
    for row in numba.prange(n_rows):
        start = indptr[row]
        end = indptr[row + 1]
        _sort_csr_segment(work_indices, work_data, start, end)
        output = start
        position = start
        while position < end:
            column = work_indices[position]
            value = work_data[position]
            position += 1
            while position < end and work_indices[position] == column:
                value += work_data[position]
                position += 1
            if value != 0:
                work_indices[output] = column
                work_data[output] = value
                output += 1
        counts[row] = output - start
    result_indptr = _exclusive_cumsum(counts)
    result_indices = np.empty(result_indptr[n_rows], dtype=np.int32)
    result_data = np.empty(result_indptr[n_rows], dtype=data.dtype)
    for row in numba.prange(n_rows):
        source = indptr[row]
        target = result_indptr[row]
        for offset in range(counts[row]):
            result_indices[target + offset] = work_indices[source + offset]
            result_data[target + offset] = work_data[source + offset]
    return result_indptr, result_indices, result_data


@numba.njit(parallel=True, cache=True)
def _csr_transpose(indptr, indices, data, n_columns):
    """Transpose of a CSR matrix, as CSR with sorted rows, in parallel.

    Entries are scattered into their columns with atomic cursors and each
    column is then sorted, so the result does not depend on thread timing.
    """
    n_rows = indptr.shape[0] - 1
    counts = np.zeros(n_columns, dtype=np.int64)
    for row in numba.prange(n_rows):
        for position in range(indptr[row], indptr[row + 1]):
            _atomic_fetch_add_at(counts, indices[position], 1)
    result_indptr = _exclusive_cumsum(counts)
    cursors = result_indptr[:n_columns].copy()
    result_indices = np.empty(result_indptr[n_columns], dtype=np.int32)
    result_data = np.empty(result_indptr[n_columns], dtype=data.dtype)
    for row in numba.prange(n_rows):
        for position in range(indptr[row], indptr[row + 1]):
            target = _atomic_fetch_add_at(cursors, indices[position], 1)
            result_indices[target] = row
            result_data[target] = data[position]
    for column in numba.prange(n_columns):
        _sort_csr_segment(
            result_indices, result_data, result_indptr[column], result_indptr[column + 1]
        )
    return result_indptr, result_indices, result_data


@numba.njit(parallel=True, cache=True)
def _count_zeros(values):
    zeros = 0
    for i in numba.prange(values.shape[0]):
        if values[i] == 0:
            zeros += 1
    return zeros


def _fuzzy_set_operation(graph, set_op_mix_ratio):
    graph = graph.tocsr()
    n_rows, n_columns = graph.shape
    # Parallel equivalents of sum_duplicates, eliminate_zeros, sort_indices
    # and transpose().tocsr(), which are single-threaded in scipy.
    indptr, indices, data = _canonical_csr(
        graph.indptr.astype(np.int64), graph.indices, graph.data
    )
    transpose_indptr, transpose_indices, transpose_data = _csr_transpose(
        indptr, indices, data, n_columns
    )
    row_counts = _fuzzy_set_operation_counts(
        indptr,
        indices,
        transpose_indptr,
        transpose_indices,
        set_op_mix_ratio,
    )
    result_indptr = _exclusive_cumsum(row_counts)
    result_indices, result_data = _fuzzy_set_operation_fill(
        indptr,
        indices,
        data,
        transpose_indptr,
        transpose_indices,
        transpose_data,
        result_indptr,
        set_op_mix_ratio,
    )
    result = scipy.sparse.csr_matrix(
        (result_data, result_indices, result_indptr), shape=graph.shape
    )
    if _count_zeros(result.data) > 0:
        result.eliminate_zeros()
    return result


@numba.njit(parallel=True, cache=True)
def _all_rows_finite(X):
    """Whether every value of a 2-D array is finite, checked in parallel.

    Each row is summed in float64, so a row with a NaN or infinity reports
    non-finite; a false alarm (a finite row whose sum overflows) only sends
    the caller to the exact check.
    """
    bad_rows = 0
    for row in numba.prange(X.shape[0]):
        total = 0.0
        for column in range(X.shape[1]):
            total += X[row, column]
        if not np.isfinite(total):
            bad_rows += 1
    return bad_rows == 0


def _check_float32_input(X, ensure_all_finite):
    """``check_array`` for float32 input, with a parallel finite check.

    scikit-learn's finite check is a single-threaded pass over the whole
    array. Dense input is converted without it and then checked in parallel;
    only if that check fails (or the input is sparse) does scikit-learn's own
    check run, so error messages are unchanged.
    """
    X = check_array(
        X, dtype=np.float32, accept_sparse="csr", order="C", ensure_all_finite=False
    )
    if ensure_all_finite and (scipy.sparse.issparse(X) or not _all_rows_finite(X)):
        X = check_array(
            X,
            dtype=np.float32,
            accept_sparse="csr",
            order="C",
            ensure_all_finite=ensure_all_finite,
        )
    return X


def _check_knn_arrays(indices, distances):
    if not isinstance(indices, np.ndarray) or not isinstance(distances, np.ndarray):
        raise ValueError("knn_indices and knn_dists must both be numpy arrays")
    if indices.ndim != 2 or indices.shape != distances.shape:
        raise ValueError(
            "knn_indices and knn_dists must be 2D arrays of the same shape"
        )
    if distances.dtype.kind not in "iuf":
        raise ValueError("knn_dists must contain real numeric distances")


def fuzzy_simplicial_set(
    X,
    n_neighbors,
    random_state,
    metric,
    metric_kwds={},
    knn_indices=None,
    knn_dists=None,
    angular=False,
    set_op_mix_ratio=1.0,
    local_connectivity=1.0,
    apply_set_operations=True,
    verbose=False,
    return_dists=None,
    compatibility_layout=True,
    n_jobs=-1,
):
    """Given a set of data X, a neighborhood size, and a measure of distance
    compute the fuzzy simplicial set (here represented as a fuzzy graph in
    the form of a sparse matrix) associated to the data. This is done by
    locally approximating geodesic distance at each point, creating a fuzzy
    simplicial set for each such point, and then combining all the local
    fuzzy simplicial sets into a global one via a fuzzy union.

    Parameters
    ----------
    X: array of shape (n_samples, n_features)
        The data to be modelled as a fuzzy simplicial set.

    n_neighbors: int
        The number of neighbors to use to approximate geodesic distance.
        Larger numbers induce more global estimates of the manifold that can
        miss finer detail, while smaller values will focus on fine manifold
        structure to the detriment of the larger picture.

    random_state: numpy RandomState or equivalent
        A state capable being used as a numpy random state.

    metric: string or function (optional, default 'euclidean')
        The metric to use to compute distances in high dimensional space.
        If a string is passed it must match a valid predefined metric. If
        a general metric is required a function that takes two 1d arrays and
        returns a float can be provided. For performance purposes it is
        required that this be a numba jit'd function. Valid string metrics
        include:

        * euclidean (or l2)
        * manhattan (or l1, taxicab)
        * chebyshev (or linfinity, linfty, linf)
        * minkowski
        * mahalanobis
        * wminkowski (or weighted_minkowski)
        * seuclidean (or standardised_euclidean)
        * braycurtis
        * canberra
        * haversine
        * hellinger
        * symmetric_kl
        * correlation
        * cosine
        * dice
        * hamming
        * jaccard
        * kulsinski
        * matching
        * rogerstanimoto
        * russellrao
        * sokalmichener
        * sokalsneath
        * yule
        * precomputed

        Additional string metrics defined in ``pynndescent.distances.named_distances``
        (including ``sqeuclidean``, ``jensen_shannon``, ``spearmanr``,
        ``direct_cosine``, ``dot``, ``inner_product``, ``true_angular``, ``tsss``,
        ``bit_hamming``, ``bit_jaccard``, ``wasserstein``, ``wasserstein_1d``,
        ``kantorovich``, ``kantorovich_1d``, ``circular_wasserstein``,
        ``circular_kantorovich``, and ``sinkhorn``) are also supported. UMAP-only
        metrics in ``umap.distances`` (such as ``poincare``, ``softmax_hellinger``,
        and ``ll_dirichlet``) should be passed as callables.

        String metrics that accept parameters via ``metric_kwds`` are:

        * ``minkowski``: ``p`` (float, default 2)
        * ``wminkowski`` / ``weighted_minkowski``: ``w`` (1D weight array of
          shape ``(n_features,)``, default ones), ``p`` (float, default 2)
        * ``seuclidean`` / ``standardised_euclidean``: ``sigma`` (1D per-feature
          variance array of shape ``(n_features,)``, default ones)
        * ``mahalanobis``: ``vinv`` (2D inverse covariance array of shape
          ``(n_features, n_features)``, default identity)
        * ``wasserstein`` / ``kantorovich``: ``cost`` (2D cost array),
          ``max_iter`` (int, default 100000)
        * ``sinkhorn``: ``cost`` (2D cost array), ``regularization`` (float,
          default 1.0)
        * ``wasserstein_1d`` / ``kantorovich_1d`` / ``circular_wasserstein`` /
          ``circular_kantorovich``: ``p`` (float, default 1)

        Dictionary keys in ``metric_kwds`` must follow the parameter order
        listed above because nearest-neighbor search passes ``metric_kwds``
        values positionally.

    metric_kwds: dict (optional, default {})
        Arguments to pass on to the metric, such as ``{"p": 3}`` for
        ``minkowski`` or ``{"vinv": inv_cov}`` for ``mahalanobis``. See
        ``metric`` above for the built-in metrics that accept keyword
        arguments and their parameter names.

    knn_indices: array of shape (n_samples, n_neighbors) (optional)
        If the k-nearest neighbors of each point has already been calculated
        you can pass them in here to save computation time. This should be
        an array with the indices of the k-nearest neighbors as a row for
        each data point.

    knn_dists: array of shape (n_samples, n_neighbors) (optional)
        If the k-nearest neighbors of each point has already been calculated
        you can pass them in here to save computation time. This should be
        an array with the distances of the k-nearest neighbors as a row for
        each data point.

    angular: bool (optional, default False)
        Whether to use angular/cosine distance for the random projection
        forest for seeding NN-descent to determine approximate nearest
        neighbors.

    set_op_mix_ratio: float (optional, default 1.0)
        Interpolate between (fuzzy) union and intersection as the set operation
        used to combine local fuzzy simplicial sets to obtain a global fuzzy
        simplicial sets. Both fuzzy set operations use the product t-norm.
        The value of this parameter should be between 0.0 and 1.0; a value of
        1.0 will use a pure fuzzy union, while 0.0 will use a pure fuzzy
        intersection.

    local_connectivity: int (optional, default 1)
        The local connectivity required -- i.e. the number of nearest
        neighbors that should be assumed to be connected at a local level.
        The higher this value the more connected the manifold becomes
        locally. In practice this should be not more than the local intrinsic
        dimension of the manifold.

    verbose: bool (optional, default False)
        Whether to report information on the current progress of the algorithm.

    return_dists: bool or None (optional, default None)
        Whether to return the pairwise distance associated with each edge.

    apply_set_operations: bool (optional, default True)
        Whether to combine the directed local fuzzy sets with the fuzzy
        union/intersection controlled by ``set_op_mix_ratio``. If False the
        directed membership graph is returned.

    compatibility_layout: bool (optional, default True)
        Whether to build the graph exactly as umap-learn 0.5.x did. ``False``
        uses the 0.6 nearest-neighbor settings and a parallel CSR kernel for
        the set operations.

    n_jobs: int (optional, default -1)
        Worker count for the neighbor search when neighbors are not provided.

    Returns
    -------
    fuzzy_simplicial_set: scipy.sparse matrix
        A fuzzy simplicial set represented as a sparse matrix. The (i,
        j) entry of the matrix represents the membership strength of the
        1-simplex between the ith and jth sample points. With
        ``apply_set_operations=True`` this is CSR; otherwise it is COO.
    """
    if knn_indices is None and knn_dists is None:
        knn_indices, knn_dists, _ = nearest_neighbors(
            X,
            n_neighbors,
            metric,
            metric_kwds,
            angular,
            random_state,
            n_jobs=n_jobs,
            verbose=verbose,
            compatibility_layout=compatibility_layout,
            graph_only=True,
        )

    _check_knn_arrays(knn_indices, knn_dists)
    _validate_knn_indices(knn_indices, X.shape[0])
    knn_dists = np.ascontiguousarray(knn_dists, dtype=np.float32)

    sigmas, rhos = smooth_knn_dist(
        knn_dists,
        float(n_neighbors),
        local_connectivity=float(local_connectivity),
        compatibility_layout=compatibility_layout,
    )

    rows, cols, vals, dists = compute_membership_strengths(
        knn_indices, knn_dists, sigmas, rhos, return_dists
    )

    if return_dists:
        distance_graph = scipy.sparse.coo_matrix(
            (dists, (rows, cols)), shape=(X.shape[0], X.shape[0])
        )
        result_dists = distance_graph.maximum(distance_graph.transpose()).todok()
    else:
        result_dists = None

    if apply_set_operations and not compatibility_layout:
        membership_indptr = np.arange(
            0,
            vals.shape[0] + 1,
            knn_indices.shape[1],
            dtype=np.int64,
        )
        directed_graph = scipy.sparse.csr_matrix(
            (vals, cols, membership_indptr), shape=(X.shape[0], X.shape[0])
        )
        result = _fuzzy_set_operation(directed_graph, set_op_mix_ratio)
    else:
        result = scipy.sparse.coo_matrix(
            (vals, (rows, cols)), shape=(X.shape[0], X.shape[0])
        )
        result.eliminate_zeros()
        if apply_set_operations:
            # Kept operation-for-operation identical to 0.5.x for exact
            # reproducibility of compatibility layouts.
            transpose = result.transpose()
            prod_matrix = result.multiply(transpose)
            if set_op_mix_ratio == 1.0:
                result = result + transpose - prod_matrix
            elif set_op_mix_ratio == 0.0:
                result = prod_matrix
            else:
                result = (
                    set_op_mix_ratio * (result + transpose - prod_matrix)
                    + (1.0 - set_op_mix_ratio) * prod_matrix
                )
        result.eliminate_zeros()

    if return_dists is None:
        return result, sigmas, rhos
    else:
        return result, sigmas, rhos, result_dists


@numba.njit()
def fast_intersection(rows, cols, values, target, unknown_dist=1.0, far_dist=5.0):
    """Under the assumption of categorical distance for the intersecting
    simplicial set perform a fast intersection.

    Parameters
    ----------
    rows: array
        An array of the row of each non-zero in the sparse matrix
        representation.

    cols: array
        An array of the column of each non-zero in the sparse matrix
        representation.

    values: array
        An array of the value of each non-zero in the sparse matrix
        representation.

    target: array of shape (n_samples)
        The categorical labels to use in the intersection.

    unknown_dist: float (optional, default 1.0)
        The distance an unknown label (-1) is assumed to be from any point.

    far_dist float (optional, default 5.0)
        The distance between unmatched labels.

    Returns
    -------
    None
    """
    for nz in range(rows.shape[0]):
        i = rows[nz]
        j = cols[nz]
        if (target[i] == -1) or (target[j] == -1):
            values[nz] *= np.exp(-unknown_dist)
        elif target[i] != target[j]:
            values[nz] *= np.exp(-far_dist)

    return


@numba.njit()
def fast_metric_intersection(
    rows, cols, values, discrete_space, metric, metric_args, scale
):
    """Under the assumption of categorical distance for the intersecting
    simplicial set perform a fast intersection.

    Parameters
    ----------
    rows: array
        An array of the row of each non-zero in the sparse matrix
        representation.

    cols: array
        An array of the column of each non-zero in the sparse matrix
        representation.

    values: array of shape
        An array of the values of each non-zero in the sparse matrix
        representation.

    discrete_space: array of shape (n_samples, n_features)
        The vectors of categorical labels to use in the intersection.

    metric: numba function
        The function used to calculate distance over the target array.

    scale: float
        A scaling to apply to the metric.

    Returns
    -------
    None
    """
    for nz in range(rows.shape[0]):
        i = rows[nz]
        j = cols[nz]
        dist = metric(discrete_space[i], discrete_space[j], *metric_args)
        values[nz] *= np.exp(-(scale * dist))

    return


@numba.njit()
def reprocess_row(probabilities, k=15, n_iters=32):
    target = np.log2(k)

    lo = 0.0
    hi = NPY_INFINITY
    mid = 1.0

    for n in range(n_iters):

        psum = 0.0
        for j in range(probabilities.shape[0]):
            psum += pow(probabilities[j], mid)

        if np.fabs(psum - target) < SMOOTH_K_TOLERANCE:
            break

        if psum < target:
            hi = mid
            mid = (lo + hi) / 2.0
        else:
            lo = mid
            if hi == NPY_INFINITY:
                mid *= 2
            else:
                mid = (lo + hi) / 2.0

    return np.power(probabilities, mid)


@numba.njit()
def reset_local_metrics(simplicial_set_indptr, simplicial_set_data):
    for i in range(simplicial_set_indptr.shape[0] - 1):
        simplicial_set_data[simplicial_set_indptr[i] : simplicial_set_indptr[i + 1]] = (
            reprocess_row(
                simplicial_set_data[
                    simplicial_set_indptr[i] : simplicial_set_indptr[i + 1]
                ]
            )
        )
    return


def reset_local_connectivity(simplicial_set, reset_local_metric=False):
    """Reset the local connectivity requirement -- each data sample should
    have complete confidence in at least one 1-simplex in the simplicial set.
    We can enforce this by locally rescaling confidences, and then remerging the
    different local simplicial sets together.

    Parameters
    ----------
    simplicial_set: sparse matrix
        The simplicial set for which to recalculate with respect to local
        connectivity.

    Returns
    -------
    simplicial_set: sparse_matrix
        The recalculated simplicial set, now with the local connectivity
        assumption restored.
    """
    simplicial_set = normalize(simplicial_set, norm="max")
    if reset_local_metric:
        simplicial_set = simplicial_set.tocsr()
        reset_local_metrics(simplicial_set.indptr, simplicial_set.data)
        simplicial_set = simplicial_set.tocoo()
    transpose = simplicial_set.transpose()
    prod_matrix = simplicial_set.multiply(transpose)
    simplicial_set = simplicial_set + transpose - prod_matrix
    simplicial_set.eliminate_zeros()

    return simplicial_set


def discrete_metric_simplicial_set_intersection(
    simplicial_set,
    discrete_space,
    unknown_dist=1.0,
    far_dist=5.0,
    metric=None,
    metric_kws={},
    metric_scale=1.0,
):
    """Combine a fuzzy simplicial set with another fuzzy simplicial set
    generated from discrete metric data using discrete distances. The target
    data is assumed to be categorical label data (a vector of labels),
    and this will update the fuzzy simplicial set to respect that label data.

    TODO: optional category cardinality based weighting of distance

    Parameters
    ----------
    simplicial_set: sparse matrix
        The input fuzzy simplicial set.

    discrete_space: array of shape (n_samples)
        The categorical labels to use in the intersection.

    unknown_dist: float (optional, default 1.0)
        The distance an unknown label (-1) is assumed to be from any point.

    far_dist: float (optional, default 5.0)
        The distance between unmatched labels.

    metric: str (optional, default None)
        If not None, then use this metric to determine the
        distance between values.

    metric_scale: float (optional, default 1.0)
        If using a custom metric scale the distance values by
        this value -- this controls the weighting of the
        intersection. Larger values weight more toward target.

    Returns
    -------
    simplicial_set: sparse matrix
        The resulting intersected fuzzy simplicial set.
    """
    simplicial_set = simplicial_set.tocoo()

    if metric is not None:
        # We presume target is now a 2d array, with each row being a
        # vector of target info
        if metric in dist.named_distances:
            metric_func = dist.named_distances[metric]
        else:
            raise ValueError("Discrete intersection metric is not recognized")

        fast_metric_intersection(
            simplicial_set.row,
            simplicial_set.col,
            simplicial_set.data,
            discrete_space,
            metric_func,
            tuple(metric_kws.values()),
            metric_scale,
        )
    else:
        fast_intersection(
            simplicial_set.row,
            simplicial_set.col,
            simplicial_set.data,
            discrete_space,
            unknown_dist,
            far_dist,
        )

    simplicial_set.eliminate_zeros()

    return reset_local_connectivity(simplicial_set)


def general_simplicial_set_intersection(
    simplicial_set1, simplicial_set2, weight=0.5, right_complement=False
):

    if right_complement:
        result = simplicial_set1.tocoo()
    else:
        result = (simplicial_set1 + simplicial_set2).tocoo()
    left = simplicial_set1.tocsr()
    right = simplicial_set2.tocsr()

    sparse.general_sset_intersection(
        left.indptr,
        left.indices,
        left.data,
        right.indptr,
        right.indices,
        right.data,
        result.row,
        result.col,
        result.data,
        mix_weight=weight,
        right_complement=right_complement,
    )

    return result


def general_simplicial_set_union(simplicial_set1, simplicial_set2):
    result = (simplicial_set1 + simplicial_set2).tocoo()
    left = simplicial_set1.tocsr()
    right = simplicial_set2.tocsr()

    sparse.general_sset_union(
        left.indptr,
        left.indices,
        left.data,
        right.indptr,
        right.indices,
        right.data,
        result.row,
        result.col,
        result.data,
    )

    return result


# scale coords so that the largest coordinate is max_coords, then add normal-distributed
# noise with standard deviation noise
def noisy_scale_coords(coords, random_state, max_coord=10.0, noise=0.0001):
    expansion = max_coord / np.abs(coords).max()
    coords = (coords * expansion).astype(np.float32)
    return coords + random_state.normal(scale=noise, size=coords.shape).astype(
        np.float32
    )


INIT_RESCALE_METHODS = ("balance", "isotropic", "per_axis", "graph_edge")


def _rescale_embedding(
    embedding,
    n_vertices,
    gamma,
    method="per_axis",
    scale_factor=1.0,
    graph=None,
    balance_kwds=None,
    verbose=False,
):
    """Center and robustly scale an initialization before optimization.

    ``method="balance"`` applies one multiplier that puts the initialization at
    its force-balance scale (:func:`umap.init_balance.balance_scale`), times
    ``scale_factor``. It needs the pruned layout ``graph`` and, in
    ``balance_kwds``, the kernel parameters ``a`` and ``b`` with any of that
    function's negative-sampling settings. An initialization with no balance
    scale gets the ``'isotropic'`` target span instead.
    """
    if method not in INIT_RESCALE_METHODS:
        raise ValueError(
            "init_rescale must be 'balance', 'isotropic', 'per_axis', or 'graph_edge'"
        )
    if not np.isfinite(scale_factor) or scale_factor <= 0.0:
        raise ValueError("init_scale_factor must be finite and greater than zero")

    result = np.asarray(embedding, dtype=np.float32).copy(order="C")
    result -= np.mean(result, axis=0)
    if method == "graph_edge":
        if graph is None:
            raise ValueError("graph is required when init_rescale='graph_edge'")
        rows = np.repeat(np.arange(graph.shape[0]), np.diff(graph.indptr))
        edge_distances = np.linalg.norm(result[rows] - result[graph.indices], axis=1)
        if edge_distances.size == 0 or np.sum(graph.data, dtype=np.float64) <= 0.0:
            return result
        order = np.argsort(edge_distances)
        cumulative_weight = np.cumsum(graph.data[order], dtype=np.float64)
        median_index = np.searchsorted(cumulative_weight, cumulative_weight[-1] / 2.0)
        characteristic_spread = edge_distances[order[median_index]]
        if characteristic_spread == 0.0:
            characteristic_spread = 1.0
        result *= np.float32(scale_factor / characteristic_spread)
        return result

    if method == "balance":
        if graph is None or balance_kwds is None:
            raise ValueError(
                "graph and balance_kwds are required when init_rescale='balance'"
            )
        found = balance_scale(result, graph, gamma=gamma, prune=False, **balance_kwds)
        if found["multiplier"] is not None:
            result *= np.float32(found["multiplier"] * scale_factor)
            if verbose:
                print(
                    ts() + " Initialization rescaled to a span of "
                    f"{found['span'] * scale_factor:.2f} "
                    f"({scale_factor:g} x its balance span)"
                )
            return result
        # No balance scale exists (no edges, no repulsion, or an initialization
        # with no extent): use the target span.
        if verbose:
            print(
                ts() + " Initialization has no balance scale; "
                "using the 'isotropic' target span"
            )
        method = "isotropic"

    target_spread = np.log10(n_vertices) * 3.0 * np.log2(gamma + 1.0) * scale_factor
    robust_spread = np.quantile(result, 0.95, axis=0) - np.quantile(
        result, 0.05, axis=0
    )
    robust_spread[robust_spread == 0.0] = 1.0
    if method == "per_axis":
        multiplier = target_spread / robust_spread
    else:
        characteristic_spread = np.exp(np.mean(np.log(robust_spread)))
        multiplier = target_spread / characteristic_spread
    result *= np.asarray(multiplier, dtype=np.float32)
    return result


@numba.njit(
    fastmath=FASTMATH_FLAGS,
    locals={
        "mu_sum": numba.types.float32[:],
        "ro": numba.types.float32[:],
        "i": numba.types.int64,
        "j": numba.types.int64,
        "k": numba.types.int64,
        "D": numba.types.float32,
        "mu": numba.types.float32,
    },
)
def compute_densities(
    row,
    col,
    val,
    dist_indptr,
    dist_indices,
    dist_vals,
    n_vertices,
):
    mu_sum = np.zeros(n_vertices, dtype=np.float32)
    ro = np.zeros(n_vertices, dtype=np.float32)
    for i in range(len(row)):
        j = row[i]
        k = col[i]

        idx = np.searchsorted(dist_indices[dist_indptr[j] : dist_indptr[j + 1]], k)
        idx += dist_indptr[j]
        # A zero distance (between duplicate rows) is not stored in the sparse
        # distance graph, so searchsorted can land on another neighbour.
        D = (
            dist_vals[idx]
            if idx < dist_indptr[j + 1] and dist_indices[idx] == k
            else 0.0
        )
        D = D * D  # match sq-Euclidean used for embedding
        mu = val[i]

        ro[j] += mu * D
        ro[k] += mu * D
        mu_sum[j] += mu
        mu_sum[k] += mu

    epsilon = 1e-8
    normalizer = np.where(mu_sum > 0, mu_sum, np.float32(np.nan))
    ro = np.log(epsilon + (ro / normalizer)).astype(np.float32)

    return mu_sum, ro


@numba.njit()
def _densmap_original_densities(
    head, tail, graph_data, dists_indptr, dists_indices, dists_data, ro, mu_sum
):
    for i in range(len(head)):
        j = head[i]
        k = tail[i]
        d_val = 0.0
        for idx in range(dists_indptr[j], dists_indptr[j + 1]):
            if dists_indices[idx] == k:
                d_val = dists_data[idx]
                break
        D = d_val * d_val
        mu = graph_data[i]
        ro[j] += mu * D
        ro[k] += mu * D
        mu_sum[j] += mu
        mu_sum[k] += mu


@numba.njit()
def _densmap_embedding_densities(
    head, tail, graph_data, dists_indptr, dists_indices, dists_data, re, mu_sum
):
    for i in range(len(head)):
        j = head[i]
        k = tail[i]
        d_val = 0.0
        for idx in range(dists_indptr[j], dists_indptr[j + 1]):
            if dists_indices[idx] == k:
                d_val = dists_data[idx]
                break
        mu = graph_data[i]
        weighted = mu * d_val
        re[j] += weighted
        re[k] += weighted
        mu_sum[j] += mu
        mu_sum[k] += mu


def _validate_recursive_init_kwds(recursive_init_kwds):
    """Return a validated copy of ``recursive_init_kwds`` (``{}`` for None)."""
    if recursive_init_kwds is None:
        return {}
    if not isinstance(recursive_init_kwds, dict):
        raise ValueError("recursive_init_kwds must be a dict or None")
    unknown = set(recursive_init_kwds) - RECURSIVE_INIT_KWDS
    if unknown:
        raise ValueError(
            f"Unknown recursive_init_kwds {sorted(unknown)}; accepted keys are "
            f"{sorted(RECURSIVE_INIT_KWDS)}"
        )
    return dict(recursive_init_kwds)


@contextmanager
def _numba_threads(n_jobs):
    """Restore the caller's thread mask even if the graph or layout fails."""
    original = numba.get_num_threads()
    try:
        if n_jobs is not None and n_jobs > 0:
            numba.set_num_threads(n_jobs)
        yield
    finally:
        numba.set_num_threads(original)


def _resolve_layout_options(compatibility_layout, optimizer, repulsion_method="sampled"):
    """Resolve the effective ``(compatibility_layout, optimizer)`` pair.

    ``None`` values are resolved so that requesting a modern optimizer opts in
    to the modern pipeline, and otherwise the legacy (0.5.x) pipeline is used.
    """
    if optimizer is None and repulsion_method == "weighted_fft":
        optimizer = "adam"
    if optimizer is not None:
        validate_optimizer(optimizer)
    if compatibility_layout is None:
        compatibility_layout = optimizer not in MODERN_OPTIMIZERS
    elif not isinstance(compatibility_layout, (bool, np.bool_)):
        raise ValueError("compatibility_layout must be True, False, or None")
    compatibility_layout = bool(compatibility_layout)

    if compatibility_layout:
        if optimizer in MODERN_OPTIMIZERS:
            raise ValueError(
                f"optimizer={optimizer!r} requires compatibility_layout=False; "
                "compatibility_layout=True always uses the legacy optimizer."
            )
        optimizer = "compatibility"
    elif optimizer is None:
        optimizer = DEFAULT_MODERN_OPTIMIZER
    return compatibility_layout, optimizer


def simplicial_set_embedding(
    data,
    graph,
    n_components,
    initial_alpha,
    a,
    b,
    gamma,
    negative_sample_rate,
    n_epochs,
    init,
    random_state,
    metric,
    metric_kwds,
    densmap,
    densmap_kwds,
    output_dens,
    output_metric=dist.named_distances_with_gradients["euclidean"],
    output_metric_kwds={},
    euclidean_output=True,
    parallel=False,
    verbose=False,
    compatibility_layout=None,
    optimizer=None,
    tqdm_kwds=None,
    negative_selection_range="auto",
    negative_sample_scale=None,
    exclude_graph_neighbors=False,
    negative_sample_scale_adaptation_samples=128,
    good_initialization=None,
    recursive_coarsening_ratio=4,
    coarse_layout_weights="transition",
    coarsen_on_layout_weights=True,
    init_rescale="balance",
    init_scale_factor=1.0,
    recursive_init_kwds=None,
    repulsion_method="sampled",
    fft_interpolation="auto",
    fft_grid_spacing=None,
):
    """Perform a fuzzy simplicial set embedding, using a specified
    initialisation method and then minimizing the fuzzy set cross entropy
    between the 1-skeletons of the high and low dimensional fuzzy simplicial
    sets.

    Parameters
    ----------
    data: array of shape (n_samples, n_features)
        The source data to be embedded by UMAP.

    graph: sparse matrix
        The 1-skeleton of the high dimensional fuzzy simplicial set as
        represented by a graph for which we require a sparse matrix for the
        (weighted) adjacency matrix.

    n_components: int
        The dimensionality of the euclidean space into which to embed the data.

    initial_alpha: float
        Initial learning rate for the SGD.

    a: float
        Parameter of differentiable approximation of right adjoint functor

    b: float
        Parameter of differentiable approximation of right adjoint functor

    gamma: float
        Weight to apply to negative samples.

    negative_sample_rate: int
        The number of negative samples to select per positive sample
        in the optimization process. Increasing this value will result
        in greater repulsive force being applied, greater optimization
        cost, but slightly more accuracy.

    n_epochs: int, or list of int
        The number of training epochs to be used in optimizing the
        low dimensional embedding. Larger values result in more accurate
        embeddings. If 0 is specified a value will be selected based on
        the size of the input dataset (200 for large datasets, 500 for small).
        If a list of int is specified, then the intermediate embeddings at the
        different epochs specified in that list are returned in
        ``aux_data["embedding_list"]``.

    init: string
        How to initialize the low dimensional embedding. Options are:

            * 'auto': 'spectral' with the compatibility layout, otherwise
                'recursive'.
            * 'spectral': use a spectral embedding of the fuzzy 1-skeleton
            * 'tswspectral': spectral embedding with a truncated-SVD warm start.
            * 'random': assign initial embedding positions at random.
            * 'pca': use the first n_components from PCA applied to the input data.
            * 'recursive': use label propagation for hierarchical initialization.
            * A numpy array of initial embedding positions.

    random_state: numpy RandomState or equivalent
        A state capable being used as a numpy random state.

    metric: string or callable
        The metric used to measure distance in high dimensional space; used if
        multiple connected components need to be layed out.

    metric_kwds: dict
        Key word arguments to be passed to the metric function; used if
        multiple connected components need to be layed out.

    densmap: bool
        Whether to use the density-augmented objective function to optimize
        the embedding according to the densMAP algorithm.

    densmap_kwds: dict
        Key word arguments to be used by the densMAP optimization.

    output_dens: bool
        Whether to output local radii in the original data and the embedding.

    output_metric: function
        Function returning the distance between two points in embedding space and
        the gradient of the distance wrt the first argument.

    output_metric_kwds: dict
        Key word arguments to be passed to the output_metric function.

    euclidean_output: bool
        Whether to use the faster code specialised for euclidean output metrics

    parallel: bool (optional, default False)
        Whether to run the computation using numba parallel.
        Running in parallel is non-deterministic, and is not used
        if a random seed has been set, to ensure reproducibility.

    good_initialization: bool or None (optional, default None)
        Internal override for optimizer schedule selection. If None, infer
        initialization quality from the public ``init`` option as before.

    recursive_coarsening_ratio: int (optional, default 4)
        Target reduction ratio at each recursive initialization level. Supported
        values are 2, 3, and 4. Smaller values use more coarsening levels and
        trade initialization runtime for potentially stronger initialization.

    coarse_layout_weights: str (optional, default 'transition')
        Edge weights used to optimize recursive coarse layouts. ``'transition'``
        normalizes outgoing inter-part weight before symmetrization;
        ``'fuzzy_union'`` aggregates fine-graph fuzzy memberships directly.

    coarsen_on_layout_weights: bool (optional, default True)
        Whether deeper recursive levels are coarsened from the selected layout
        weights instead of the fuzzy-union coarsening graph.

    init_rescale: str (optional, default 'balance')
        Rescaling applied to the centered initialization (new pipeline only).
        ``'balance'`` applies one multiplier, preserving the initialization's
        aspect ratio, that puts it at the scale where the layout's attractive
        and repulsive forces do equal work on it (see
        :mod:`umap.init_balance`). ``'isotropic'`` applies one multiplier so
        that the 5th-to-95th percentile span reaches a target that depends on
        the number of points and ``gamma``; ``'per_axis'`` gives every
        coordinate that span; ``'graph_edge'`` scales so that the
        weighted-median graph-edge length equals ``init_scale_factor``.
        ``'balance'`` models the Euclidean Adam and momentum layouts: with
        another output metric, the compatibility optimizer or DensMAP, and
        when no balance scale exists, ``'isotropic'`` is used instead.

    init_scale_factor: float (optional, default 1.0)
        Multiplier on the scale chosen by ``init_rescale``: on the balance
        scale for ``'balance'``, on the target span for ``'isotropic'`` and
        ``'per_axis'``. For ``'graph_edge'`` it is the target edge length.

    recursive_init_kwds: dict or None (optional, default None)
        Advanced keyword arguments forwarded to
        :func:`umap.label_prop.recursive_init` when ``init='recursive'``. The
        accepted keys are listed in ``umap.umap_.RECURSIVE_INIT_KWDS``.

    verbose: bool (optional, default False)
        Whether to report information on the current progress of the algorithm.

    compatibility_layout: bool or None (optional, default None)
        Whether to reproduce the umap-learn 0.5.x initialization and layout
        exactly. ``None`` resolves to ``True`` unless ``optimizer`` is 'adam' or
        'momentum'.

    optimizer: str or None (optional, default None)
        The layout optimizer: 'adam', 'momentum' or 'compatibility'. ``None``
        selects 'compatibility' with the compatibility layout and 'adam'
        otherwise. A modern optimizer cannot be combined with
        ``compatibility_layout=True``.

    tqdm_kwds: dict
        Key word arguments to be used by the tqdm progress bar.

    repulsion_method: {"sampled", "weighted_fft"} (optional, default "sampled")
        Select the source of repulsion for the final layout. "weighted_fft"
        opts into Adam for a 2D or 3D Euclidean embedding and approximates the
        hard-negative window mean on a grid. It follows the same selection
        range and scale settings. Small inputs (at most 1,024 vertices),
        grid overflow and unsupported force parameters use sampled Adam.
        Transform and recursive initialization retain their usual sampling.
        Requires densmap=False and exclude_graph_neighbors=False.

    fft_interpolation: {"auto", "linear", "quadratic"} (optional, default "auto")
        For weighted FFT, use two or three interpolation nodes per axis
        for both density deposition and force evaluation. The automatic
        choice is quadratic in 2D and linear in 3D.

    fft_grid_spacing: float or None (optional, default None)
        Weighted FFT grid spacing in embedding units. None uses 0.1 for
        two dimensions and 0.2 for three.

    negative_selection_range: "auto", int or float (optional, default "auto")
        Modern optimizers only: size of the local window, in a random
        projection ordering of the embedding, from which hard negative samples
        are drawn. "auto" sizes it from the number of vertices, an int is an
        absolute count and a float in (0, 1] a fraction of the vertices. See
        ``umap.layouts.resolve_negative_selection_range``.

    negative_sample_scale: float or None (optional, default None)
        Modern Euclidean optimizers only: repulsion multiplier for hard
        negatives. None derives it from the selection range.

    exclude_graph_neighbors: bool (optional, default False)
        Modern Euclidean optimizers only: skip negative samples that are graph
        neighbors of the source point.

    negative_sample_scale_adaptation_samples: int (optional, default 128)
        Adam with hard negatives only: number of points used to adapt the
        negative sample scale; 0 disables adaptation.

    Returns
    -------
    embedding: array of shape (n_samples, n_components)
        The optimized of ``graph`` into an ``n_components`` dimensional
        euclidean space.

    aux_data: dict
        Auxiliary output returned with the embedding. When densMAP extension
        is turned on, this dictionary includes local radii in the original
        data (``rad_orig``) and in the embedding (``rad_emb``).
        Weighted FFT adds ``fft_stats`` with the resolved grid settings,
        epoch counts, fallback reasons and peak grid usage.
    """
    compatibility_layout, optimizer = _resolve_layout_options(
        compatibility_layout, optimizer, repulsion_method
    )
    _validate_repulsion_method(
        repulsion_method,
        optimizer,
        n_components,
        euclidean_output,
        densmap,
        exclude_graph_neighbors,
        fft_interpolation,
        fft_grid_spacing,
    )
    legacy_optimizer = optimizer == "compatibility"
    if isinstance(init, str) and init == "auto":
        init = "spectral" if compatibility_layout else "recursive"

    if compatibility_layout:
        graph = graph.tocoo()
        graph.sum_duplicates()
    else:
        # Modern kernels traverse the graph in CSR order. Copy so that pruning
        # below never modifies the caller's graph.
        graph = graph.tocsr(copy=True)
        graph.sum_duplicates()
        graph.sort_indices()
    n_vertices = graph.shape[1]

    # For smaller datasets we can use more epochs
    if graph.shape[0] <= 10000:
        default_epochs = 500
    else:
        default_epochs = 200

    # Use more epochs for densMAP
    if densmap:
        default_epochs += 200

    if n_epochs is None:
        n_epochs = default_epochs

    # If n_epoch is a list, get the maximum epoch to reach
    n_epochs_max = max(n_epochs) if isinstance(n_epochs, list) else n_epochs

    aux_data = {}
    if repulsion_method == "weighted_fft":
        aux_data["fft_stats"] = _new_fft_stats(
            n_components, fft_interpolation, fft_grid_spacing
        )

    if graph.nnz == 0:
        # Every vertex is isolated, so there is no layout to optimize.
        embedding = np.full((n_vertices, n_components), np.nan, dtype=np.float32)
        if isinstance(n_epochs, list):
            aux_data["embedding_list"] = [embedding.copy() for _ in n_epochs]
        if output_dens:
            aux_data["rad_orig"] = np.full(n_vertices, np.nan, dtype=np.float32)
            aux_data["rad_emb"] = np.full(n_vertices, np.nan, dtype=np.float32)
        return embedding, aux_data

    if n_epochs_max > 10:
        graph.data[graph.data < (graph.data.max() / float(n_epochs_max))] = 0.0
    else:
        graph.data[graph.data < (graph.data.max() / float(default_epochs))] = 0.0

    graph.eliminate_zeros()

    vertex_hierarchy = None
    if isinstance(init, str) and init == "random":
        embedding = random_state.uniform(
            low=-10.0, high=10.0, size=(graph.shape[0], n_components)
        ).astype(np.float32)
    elif isinstance(init, str) and init == "pca":
        # Deferred: sklearn.decomposition is costly to import and rarely needed.
        from sklearn.decomposition import PCA, TruncatedSVD

        if scipy.sparse.issparse(data):
            pca = TruncatedSVD(n_components=n_components, random_state=random_state)
        else:
            pca = PCA(n_components=n_components, random_state=random_state)
        embedding = pca.fit_transform(data).astype(np.float32)
        embedding = noisy_scale_coords(
            embedding,
            random_state,
            max_coord=10 if compatibility_layout else 20,
            noise=0.0001,
        )
    elif isinstance(init, str) and init == "spectral":
        embedding = spectral_layout(
            data,
            graph,
            n_components,
            random_state,
            metric=metric,
            metric_kwds=metric_kwds,
            compatibility_layout=compatibility_layout,
            verbose=verbose,
        )
        # We add a little noise to avoid local minima for optimization to come
        if compatibility_layout:
            embedding = noisy_scale_coords(
                embedding, random_state, max_coord=10, noise=0.0001
            )
        else:
            embedding = noisy_scale_coords(
                embedding, random_state, max_coord=40, noise=0.01
            )
    elif isinstance(init, str) and init == "tswspectral":
        embedding = tswspectral_layout(
            data,
            graph,
            n_components,
            random_state,
            metric=metric,
            metric_kwds=metric_kwds,
            compatibility_layout=compatibility_layout,
            verbose=verbose,
        )
        embedding = noisy_scale_coords(
            embedding,
            random_state,
            max_coord=10 if compatibility_layout else 20,
            noise=0.0001,
        )
    elif isinstance(init, str) and init == "recursive":
        # Use label propagation initialization
        if not compatibility_layout and not densmap:
            vertex_hierarchy = []
        embedding = recursive_init(
            graph.tocsr() if compatibility_layout else graph,
            data,
            a,
            b,
            n_components=n_components,
            random_state=random_state,
            verbose=verbose,
            coarsening_ratio=recursive_coarsening_ratio,
            coarse_layout_weights=coarse_layout_weights,
            coarsen_on_layout_weights=coarsen_on_layout_weights,
            _hierarchy=vertex_hierarchy,
            **_validate_recursive_init_kwds(recursive_init_kwds),
        )
    else:
        init_data = np.array(init)
        if len(init_data.shape) == 2:
            if np.unique(init_data, axis=0).shape[0] < init_data.shape[0]:
                from sklearn.neighbors import KDTree  # deferred: costly at import

                tree = KDTree(init_data)
                dist, ind = tree.query(init_data, k=2)
                nndist = np.mean(dist[:, 1])
                embedding = init_data + random_state.normal(
                    scale=0.001 * nndist, size=init_data.shape
                ).astype(np.float32)
            else:
                embedding = init_data

    epochs_per_sample = make_epochs_per_sample(graph.data, n_epochs_max)
    rng_state = random_state.randint(INT32_MIN, INT32_MAX, 3).astype(np.int64)

    if densmap or output_dens:
        if verbose:
            print(ts() + " Computing original densities")

        if compatibility_layout:
            head = graph.row
            tail = graph.col
            mu_sum = np.zeros(n_vertices, dtype=np.float32)
            ro = np.zeros(n_vertices, dtype=np.float32)
            dists_csr = densmap_kwds["graph_dists"].tocsr()
            _densmap_original_densities(
                head,
                tail,
                graph.data,
                dists_csr.indptr,
                dists_csr.indices,
                dists_csr.data,
                ro,
                mu_sum,
            )
            epsilon = 1e-8
            normalizer = np.where(mu_sum > 0, mu_sum, np.float32(np.nan))
            ro = np.log(epsilon + (ro / normalizer))
        else:
            coo_graph = graph.tocoo()
            dists = densmap_kwds["graph_dists"].tocsr()
            dists.sort_indices()
            mu_sum, ro = compute_densities(
                coo_graph.row,
                coo_graph.col,
                coo_graph.data,
                dists.indptr,
                dists.indices,
                dists.data,
                n_vertices,
            )

        if densmap:
            # Isolated vertices have no radius. Exclude them from the
            # normalization used to optimize the connected vertices.
            finite = np.isfinite(ro)
            radii = ro[finite]
            R = np.zeros_like(ro)
            if radii.size:
                scale = np.std(radii)
                if scale > 0:
                    R[finite] = (radii - np.mean(radii)) / scale
            # For modern kernels ``graph`` is CSR, so these weights use the
            # same entry order as kernel traversal.
            densmap_kwds["mu"] = graph.data
            densmap_kwds["mu_sum"] = mu_sum
            densmap_kwds["R"] = R

        if output_dens:
            aux_data["rad_orig"] = ro

    if compatibility_layout:
        lower = np.min(embedding, 0)
        span = np.max(embedding, 0) - lower
        span[span == 0] = 1.0
        embedding = (10.0 * (embedding - lower) / span).astype(np.float32, order="C")
    else:
        rescale_method = init_rescale
        if init_rescale == "balance" and (
            legacy_optimizer or densmap or not euclidean_output
        ):
            # The balance calculation models the Euclidean Adam and momentum
            # kernels; other layouts keep the target span.
            rescale_method = "isotropic"
        embedding = _rescale_embedding(
            embedding,
            embedding.shape[0],
            gamma,
            method=rescale_method,
            scale_factor=init_scale_factor,
            graph=graph,
            balance_kwds=dict(
                a=a,
                b=b,
                negative_sample_rate=negative_sample_rate,
                negative_selection_range=negative_selection_range,
                negative_sample_scale=negative_sample_scale,
                negative_sample_scale_adaptation_samples=(
                    negative_sample_scale_adaptation_samples
                ),
            ),
            verbose=verbose,
        )

    if euclidean_output:
        if legacy_optimizer:
            coo_graph = graph.tocoo()
            head = coo_graph.row
            tail = coo_graph.col
            embedding = optimize_layout_euclidean(
                embedding,
                embedding,
                head,
                tail,
                n_epochs,
                n_vertices,
                epochs_per_sample,
                a,
                b,
                rng_state,
                gamma,
                initial_alpha,
                negative_sample_rate,
                parallel=parallel,
                verbose=verbose,
                densmap_kwds=densmap_kwds,
                tqdm_kwds=tqdm_kwds,
                move_other=True,
                optimizer="compatibility",
                densmap=densmap,
            )
        else:
            if verbose:
                print(ts() + f" Using {optimizer} layout optimizer")
            # Renumber vertices so the attractive gathers stay local (see
            # umap.layouts.VERTEX_ORDER_MIN_SIZE): from the recursive init's
            # coarsening hierarchy when there is one, else by reverse
            # Cuthill-McKee on the layout graph.
            vertex_order = None
            if not densmap and graph.shape[0] >= VERTEX_ORDER_MIN_SIZE:
                if vertex_hierarchy:
                    vertex_order = hierarchy_vertex_order(vertex_hierarchy)
                else:
                    vertex_order = rcm_vertex_order(graph.indptr, graph.indices)
            vertex_hierarchy = None
            embedding = optimize_layout_euclidean(
                embedding,
                embedding,
                None,
                None,
                n_epochs,
                n_vertices,
                epochs_per_sample,
                a,
                b,
                rng_state,
                gamma,
                initial_alpha,
                negative_sample_rate,
                parallel=parallel,
                verbose=verbose,
                densmap_kwds=densmap_kwds,
                tqdm_kwds=tqdm_kwds,
                move_other=False,
                csr_indptr=graph.indptr,
                csr_indices=graph.indices,
                csr_data=graph.data,
                random_state=random_state,
                good_initialization=(
                    isinstance(init, str) and init in ["recursive"]
                    if good_initialization is None
                    else good_initialization
                ),
                optimizer=optimizer,
                negative_selection_range=negative_selection_range,
                negative_sample_scale=negative_sample_scale,
                exclude_graph_neighbors=exclude_graph_neighbors,
                negative_sample_scale_adaptation_samples=negative_sample_scale_adaptation_samples,
                densmap=densmap,
                _enable_radial_tables=True,
                _vertex_order=vertex_order,
                repulsion_method=repulsion_method,
                fft_interpolation=fft_interpolation,
                fft_grid_spacing=fft_grid_spacing,
                _fft_stats=aux_data.get("fft_stats"),
            )

    else:
        if legacy_optimizer:
            coo_graph = graph.tocoo()
            head = coo_graph.row
            tail = coo_graph.col
            embedding = optimize_layout_generic(
                embedding,
                embedding,
                head,
                tail,
                n_epochs,
                n_vertices,
                epochs_per_sample,
                a,
                b,
                rng_state,
                gamma,
                initial_alpha,
                negative_sample_rate,
                output_metric,
                tuple(output_metric_kwds.values()),
                verbose=verbose,
                tqdm_kwds=tqdm_kwds,
                move_other=True,
                optimizer="compatibility",
            )
        else:
            if verbose:
                print(ts() + f" Using {optimizer} layout optimizer")
            embedding = optimize_layout_generic(
                embedding,
                embedding,
                None,
                None,
                n_epochs,
                n_vertices,
                epochs_per_sample,
                a,
                b,
                rng_state,
                gamma,
                initial_alpha,
                negative_sample_rate,
                output_metric,
                tuple(output_metric_kwds.values()),
                verbose=verbose,
                tqdm_kwds=tqdm_kwds,
                move_other=False,
                csr_indptr=graph.indptr,
                csr_indices=graph.indices,
                random_state=random_state,
                optimizer=optimizer,
                good_initialization=(
                    isinstance(init, str)
                    and init in ["recursive"]
                    and n_epochs_max >= 400
                    if good_initialization is None
                    else good_initialization
                ),
                negative_selection_range=negative_selection_range,
            )

    if isinstance(embedding, list):
        aux_data["embedding_list"] = embedding
        embedding = embedding[-1].copy()

    if output_dens:
        if verbose:
            print(ts() + " Computing embedding densities")

        # Compute graph in embedding
        knn_indices, knn_dists, _ = nearest_neighbors(
            embedding,
            densmap_kwds["n_neighbors"],
            "euclidean",
            {},
            False,
            random_state,
            n_jobs=1 if repulsion_method == "weighted_fft" and not parallel else -1,
            verbose=verbose,
            compatibility_layout=compatibility_layout,
            graph_only=True,
        )

        emb_graph, emb_sigmas, emb_rhos, emb_dists = fuzzy_simplicial_set(
            embedding,
            densmap_kwds["n_neighbors"],
            random_state,
            "euclidean",
            {},
            knn_indices,
            knn_dists,
            verbose=verbose,
            return_dists=True,
            compatibility_layout=compatibility_layout,
        )

        emb_graph = emb_graph.tocoo()
        emb_graph.sum_duplicates()
        emb_graph.eliminate_zeros()

        n_vertices = emb_graph.shape[1]

        if compatibility_layout:
            mu_sum = np.zeros(n_vertices, dtype=np.float32)
            re = np.zeros(n_vertices, dtype=np.float32)
            emb_dists_csr = emb_dists.tocsr()
            _densmap_embedding_densities(
                emb_graph.row,
                emb_graph.col,
                emb_graph.data,
                emb_dists_csr.indptr,
                emb_dists_csr.indices,
                emb_dists_csr.data,
                re,
                mu_sum,
            )
            epsilon = 1e-8
            re = np.log(epsilon + (re / mu_sum))
        else:
            emb_dists = emb_dists.tocsr()
            emb_dists.sort_indices()
            mu_sum, re = compute_densities(
                emb_graph.row,
                emb_graph.col,
                emb_graph.data,
                emb_dists.indptr,
                emb_dists.indices,
                emb_dists.data,
                n_vertices,
            )

        aux_data["rad_emb"] = re

    return embedding, aux_data


@numba.njit()
def init_transform(indices, weights, embedding):
    """Given indices and weights and an original embeddings
    initialize the positions of new points relative to the
    indices and weights (of their neighbors in the source data).

    Parameters
    ----------
    indices: array of shape (n_new_samples, n_neighbors)
        The indices of the neighbors of each new sample

    weights: array of shape (n_new_samples, n_neighbors)
        The membership strengths of associated 1-simplices
        for each of the new samples.

    embedding: array of shape (n_samples, dim)
        The original embedding of the source data.

    Returns
    -------
    new_embedding: array of shape (n_new_samples, dim)
        An initial embedding of the new sample points.
    """
    if indices.shape != weights.shape:
        raise ValueError("indices and weights must have the same shape")
    result = np.zeros((indices.shape[0], embedding.shape[1]), dtype=np.float32)

    for i in range(indices.shape[0]):
        for j in range(indices.shape[1]):
            if indices[i, j] == -1:
                continue
            if indices[i, j] < 0 or indices[i, j] >= embedding.shape[0]:
                raise ValueError("Neighbor index out of range")
            for d in range(embedding.shape[1]):
                result[i, d] += weights[i, j] * embedding[indices[i, j], d]

    return result


def init_graph_transform(graph, embedding):
    """Given a bipartite graph representing the 1-simplices and strengths between the
    new points and the original data set along with an embedding of the original points
    initialize the positions of new points relative to the strengths (of their neighbors in the source data).

    If a point is in our original data set it embeds at the original points coordinates.
    If a point has no neighbours in our original dataset it embeds as the np.nan vector.
    Otherwise a point is the weighted average of it's neighbours embedding locations.

    Parameters
    ----------
    graph: csr_matrix (n_new_samples, n_samples)
        A matrix indicating the 1-simplices and their associated strengths.  These strengths should
        be values between zero and one and not normalized.  One indicating that the new point was identical
        to one of our original points.

    embedding: array of shape (n_samples, dim)
        The original embedding of the source data.

    Returns
    -------
    new_embedding: array of shape (n_new_samples, dim)
        An initial embedding of the new sample points.
    """
    n_new = graph.shape[0]
    result = np.zeros((n_new, embedding.shape[1]), dtype=np.float32)

    row_nnz = np.diff(graph.indptr)
    empty_mask = row_nnz == 0
    result[empty_mask] = np.nan

    has_exact = np.zeros(n_new, dtype=bool)
    exact_data_mask = graph.data == 1.0
    if exact_data_mask.any():
        exact_positions = np.where(exact_data_mask)[0]
        exact_rows = np.searchsorted(graph.indptr, exact_positions, side="right") - 1
        _, first_idx = np.unique(exact_rows, return_index=True)
        unique_rows = exact_rows[first_idx]
        exact_cols = graph.indices[exact_positions[first_idx]]
        has_exact[unique_rows] = True
        result[unique_rows] = embedding[exact_cols]

    avg_mask = ~empty_mask & ~has_exact
    if np.any(avg_mask):
        avg_graph = graph[avg_mask]
        row_sums = np.array(avg_graph.sum(axis=1)).flatten()
        inv_sums = scipy.sparse.diags(1.0 / row_sums)
        normalized = inv_sums @ avg_graph
        result[avg_mask] = (normalized @ embedding).astype(np.float32)

    return result


@numba.njit()
def init_update(current_init, n_original_samples, indices):
    if (
        not 0 < n_original_samples <= current_init.shape[0]
        or indices.shape[0] != current_init.shape[0]
    ):
        raise ValueError("Update indices must match the enlarged embedding")
    # Points without any original neighbours start at the centre of the
    # original embedding
    centre = np.zeros(current_init.shape[1], dtype=np.float64)
    for k in range(n_original_samples):
        for d in range(current_init.shape[1]):
            centre[d] += current_init[k, d]
    centre /= n_original_samples

    for i in range(n_original_samples, indices.shape[0]):
        n = 0
        for j in range(indices.shape[1]):
            # -1 marks a missing neighbour (e.g. at infinite distance)
            if 0 <= indices[i, j] < n_original_samples:
                n += 1
                for d in range(current_init.shape[1]):
                    current_init[i, d] += current_init[indices[i, j], d]
        for d in range(current_init.shape[1]):
            if n > 0:
                current_init[i, d] /= n
            else:
                current_init[i, d] = centre[d]

    return


def find_ab_params(spread, min_dist):
    """Fit a, b params for the differentiable curve used in lower
    dimensional fuzzy simplicial complex construction. We want the
    smooth curve (from a pre-defined family with simple gradient) that
    best matches an offset exponential decay.
    """

    def curve(x, a, b):
        return 1.0 / (1.0 + a * x ** (2 * b))

    xv = np.linspace(0, spread * 3, 300)
    yv = np.zeros(xv.shape)
    yv[xv < min_dist] = 1.0
    yv[xv >= min_dist] = np.exp(-(xv[xv >= min_dist] - min_dist) / spread)
    params, covar = curve_fit(curve, xv, yv)
    return params[0], params[1]


class UMAP(BaseEstimator, ClassNamePrefixFeaturesOutMixin):
    """Uniform Manifold Approximation and Projection

    Finds a low dimensional embedding of the data that approximates
    an underlying manifold.

    Parameters
    ----------
    n_neighbors: float (optional, default 15)
        The size of local neighborhood (in terms of number of neighboring
        sample points) used for manifold approximation. Larger values
        result in more global views of the manifold, while smaller
        values result in more local data being preserved. In general
        values should be in the range 2 to 100.

    n_components: int (optional, default 2)
        The dimension of the space to embed into. This defaults to 2 to
        provide easy visualization, but can reasonably be set to any
        integer value in the range 2 to 100.

    metric: string or function (optional, default 'euclidean')
        The metric to use to compute distances in high dimensional space.
        If a string is passed it must match a valid predefined metric. If
        a general metric is required a function that takes two 1d arrays and
        returns a float can be provided. For performance purposes it is
        required that this be a numba jit'd function. Valid string metrics
        include:

        * euclidean (or l2)
        * manhattan (or l1, taxicab)
        * chebyshev (or linfinity, linfty, linf)
        * minkowski
        * poincare
        * canberra
        * braycurtis
        * mahalanobis
        * wminkowski (or weighted_minkowski)
        * seuclidean (or standardised_euclidean)
        * cosine
        * correlation
        * haversine
        * hamming
        * jaccard
        * dice
        * matching
        * russellrao
        * kulsinski
        * ll_dirichlet
        * hellinger
        * softmax_hellinger
        * symmetric_kl
        * rogerstanimoto
        * sokalmichener
        * sokalsneath
        * yule
        * precomputed

        Additional metrics defined in ``pynndescent.distances.named_distances``
        (including ``sqeuclidean``, ``jensen_shannon``, ``spearmanr``,
        ``direct_cosine``, ``dot``, ``inner_product``, ``true_angular``, ``tsss``,
        ``bit_hamming``, ``bit_jaccard``, ``wasserstein``, ``wasserstein_1d``,
        ``kantorovich``, ``kantorovich_1d``, ``circular_wasserstein``,
        ``circular_kantorovich``, and ``sinkhorn``) are also accepted.

        Built-in metrics that accept arguments via ``metric_kwds`` are:

        * ``minkowski``: ``p`` (float, default 2)
        * ``wminkowski`` / ``weighted_minkowski``: ``w`` (1D weight array of
          shape ``(n_features,)``, default ones), ``p`` (float, default 2)
        * ``seuclidean`` / ``standardised_euclidean``: ``sigma`` (1D per-feature
          variance array of shape ``(n_features,)``, default ones)
        * ``mahalanobis``: ``vinv`` (2D inverse covariance array of shape
          ``(n_features, n_features)``, default identity)
        * ``symmetric_kl``: ``z`` (float smoothing constant, default ``1e-11``;
          supported only on the exact pairwise path when ``n_samples < 4096``
          and ``force_approximation_algorithm=False``)

        PyNNDescent optimal-transport metrics also accept ``metric_kwds``:
        ``wasserstein`` / ``kantorovich`` (``cost``, ``max_iter=100000``),
        ``sinkhorn`` (``cost``, ``regularization=1.0``), and
        ``wasserstein_1d`` / ``kantorovich_1d`` / ``circular_wasserstein`` /
        ``circular_kantorovich`` (``p=1``). Dictionary keys in ``metric_kwds``
        must follow the parameter order in the metric signature because
        approximate nearest-neighbor search, special-metric fallbacks, and
        ``inverse_transform`` pass ``metric_kwds`` values positionally.

    n_epochs: int (optional, default None)
        The number of training epochs to be used in optimizing the
        low dimensional embedding. Larger values result in more accurate
        embeddings. If None is specified a value will be selected based on
        the size of the input dataset (200 for large datasets, 500 for small).

    learning_rate: float (optional, default 1.0)
        The initial learning rate for the embedding optimization.

    init: string or array (optional, default 'auto')
        How to initialize the low dimensional embedding. Options are:

            * 'auto': 'spectral' when the compatibility layout is in use and
                'recursive' otherwise.
            * 'spectral': use a spectral embedding of the fuzzy 1-skeleton
            * 'random': assign initial embedding positions at random.
            * 'pca': use the first n_components from PCA applied to the
                input data.
            * 'tswspectral': use a spectral embedding of the fuzzy
                1-skeleton, using a truncated singular value decomposition to
                "warm" up the eigensolver. This is intended as an alternative
                to the 'spectral' method, if that takes an  excessively long
                time to complete initialization (or fails to complete).
            * 'recursive': recursively coarsen the fuzzy graph with label
                propagation, lay out the coarse graph, and expand the result.
            * A numpy array of initial embedding positions.

    min_dist: float (optional, default 0.1)
        The effective minimum distance between embedded points. Smaller values
        will result in a more clustered/clumped embedding where nearby points
        on the manifold are drawn closer together, while larger values will
        result on a more even dispersal of points. The value should be set
        relative to the ``spread`` value, which determines the scale at which
        embedded points will be spread out.

    spread: float (optional, default 1.0)
        The effective scale of embedded points. In combination with ``min_dist``
        this determines how clustered/clumped the embedded points are.

    low_memory: bool (optional, default True)
        For some datasets the nearest neighbor computation can consume a lot of
        memory. If you find that UMAP is failing due to memory constraints
        consider setting this option to True. This approach is more
        computationally expensive, but avoids excessive memory use. The new
        (``compatibility_layout=False``) pipeline always uses the low-memory
        nearest-neighbor descent, so this option only affects the
        compatibility layout.

    n_jobs: int (optional, default -1)
        The number of parallel jobs to run when performing nearest-neighbor
        search. A value of -1 uses all available cores. Seeded weighted FFT
        fits use one worker for approximate neighbor search to keep the
        graph reproducible. The layout still honors n_jobs.

    nearest_neighbor_backend: string (optional, default "auto")
        Backend used for approximate nearest-neighbor construction. Valid values
        are "auto", "pynndescent", and "rinnd". The "auto" setting uses RINND
        when installed and compatible with the input parameters, and otherwise
        falls back to PyNNDescent. RINND requires float32 input, a supported
        named metric, and empty metric_kwds. Sparse input requires a RINND
        build with sparse support. RINND honors n_jobs.

    set_op_mix_ratio: float (optional, default 1.0)
        Interpolate between (fuzzy) union and intersection as the set operation
        used to combine local fuzzy simplicial sets to obtain a global fuzzy
        simplicial sets. Both fuzzy set operations use the product t-norm.
        The value of this parameter should be between 0.0 and 1.0; a value of
        1.0 will use a pure fuzzy union, while 0.0 will use a pure fuzzy
        intersection.

    local_connectivity: int (optional, default 1)
        The local connectivity required -- i.e. the number of nearest
        neighbors that should be assumed to be connected at a local level.
        The higher this value the more connected the manifold becomes
        locally. In practice this should be not more than the local intrinsic
        dimension of the manifold.

    repulsion_strength: float (optional, default 1.0)
        Weighting applied to negative samples in low dimensional embedding
        optimization. Values higher than one will result in greater weight
        being given to negative samples.

    negative_sample_rate: int (optional, default 5)
        The number of negative samples to select per positive sample
        in the optimization process. Increasing this value will result
        in greater repulsive force being applied, greater optimization
        cost, but slightly more accuracy.

    transform_queue_size: float (optional, default 4.0)
        For transform operations (embedding new points using a trained model
        this will control how aggressively to search for nearest neighbors.
        Larger values will result in slower performance but more accurate
        nearest neighbor evaluation.

    a: float (optional, default None)
        More specific parameters controlling the embedding. If None these
        values are set automatically as determined by ``min_dist`` and
        ``spread``.
    b: float (optional, default None)
        More specific parameters controlling the embedding. If None these
        values are set automatically as determined by ``min_dist`` and
        ``spread``.

    random_state: int, RandomState instance or None, optional (default: None)
        If int, random_state is the seed used by the random number generator;
        If RandomState instance, random_state is the random number generator;
        If None, the random number generator is the RandomState instance used
        by `np.random`.

    metric_kwds: dict (optional, default None)
        Arguments to pass on to the metric, such as ``{"p": 3}`` for
        ``minkowski`` or ``{"vinv": inv_cov}`` for ``mahalanobis``. See
        ``metric`` above for the built-in metrics that accept keyword
        arguments, their parameter names, and their ordering requirements. If
        None then no arguments are passed on.

    output_metric: string or function (optional, default 'euclidean')
        The metric of the embedding space. Non-Euclidean output metrics must
        support gradients: either a named metric with a gradient (such as
        'haversine' or 'hyperboloid') or a numba jit'd function returning
        ``(distance, gradient)``.

    output_metric_kwds: dict (optional, default None)
        Arguments to pass on to the output metric.

    angular_rp_forest: bool (optional, default False)
        Whether to use an angular random projection forest to initialise
        the approximate nearest neighbor search. This can be faster, but is
        mostly only useful for a metric that uses an angular style distance such
        as cosine, correlation etc. In the case of those metrics angular forests
        will be chosen automatically.

    target_n_neighbors: int (optional, default -1)
        The number of nearest neighbors to use to construct the target simplicial
        set. If set to -1 use the ``n_neighbors`` value.

    target_metric: string or callable (optional, default 'categorical')
        The metric used to measure distance for a target array is using supervised
        dimension reduction. By default this is 'categorical' which will measure
        distance in terms of whether categories match or are different. Furthermore,
        if semi-supervised is required target values of -1 will be trated as
        unlabelled under the 'categorical' metric. If the target array takes
        continuous values (e.g. for a regression problem) then metric of 'l1'
        or 'l2' is probably more appropriate.

    target_metric_kwds: dict (optional, default None)
        Keyword argument to pass to the target metric when performing
        supervised dimension reduction. If None then no arguments are passed on.

    target_weight: float (optional, default 0.5)
        weighting factor between data topology and target topology. A value of
        0.0 weights predominantly on data, a value of 1.0 places a strong emphasis on
        target. The default of 0.5 balances the weighting equally between data and
        target.

    transform_seed: int (optional, default 42)
        Random seed used for the stochastic aspects of the transform operation.
        This ensures consistency in transform operations.

    transform_mode: string (optional, default 'embedding')
        Whether ``transform`` returns an embedding ('embedding') or only
        computes the fuzzy graph of the new points ('graph').

    force_approximation_algorithm: bool (optional, default False)
        Use approximate nearest-neighbor search even for small datasets (fewer
        than 4096 samples), which would otherwise use exact distances.

    verbose: bool (optional, default False)
        Controls verbosity of logging.

    tqdm_kwds: dict (optional, defaul None)
        Key word arguments to be used by the tqdm progress bar.

    unique: bool (optional, default False)
        Controls if the rows of your data should be uniqued before being
        embedded.  If you have more duplicates than you have ``n_neighbors``
        you can have the identical data points lying in different regions of
        your space.  It also violates the definition of a metric.
        For to map from internal structures back to your data use the variable
        _unique_inverse_.

    densmap: bool (optional, default False)
        Specifies whether the density-augmented objective of densMAP
        should be used for optimization. Turning on this option generates
        an embedding where the local densities are encouraged to be correlated
        with those in the original space. Parameters below with the prefix 'dens'
        further control the behavior of this extension.

    dens_lambda: float (optional, default 2.0)
        Controls the regularization weight of the density correlation term
        in densMAP. Higher values prioritize density preservation over the
        UMAP objective, and vice versa for values closer to zero. Setting this
        parameter to zero is equivalent to running the original UMAP algorithm.

    dens_frac: float (optional, default 0.3)
        Controls the fraction of epochs (between 0 and 1) where the
        density-augmented objective is used in densMAP. The first
        (1 - dens_frac) fraction of epochs optimize the original UMAP objective
        before introducing the density correlation term.

    dens_var_shift: float (optional, default 0.1)
        A small constant added to the variance of local radii in the
        embedding when calculating the density correlation objective to
        prevent numerical instability from dividing by a small number

    output_dens: float (optional, default False)
        Determines whether the local radii of the final embedding (an inverse
        measure of local density) are computed and returned in addition to
        the embedding. If set to True, local radii of the original data
        are also included in the output for comparison; the output is a tuple
        (embedding, original local radii, embedding local radii). This option
        can also be used when densmap=False to calculate the densities for
        UMAP embeddings.

    disconnection_distance: float (optional, default np.inf or maximal value for bounded distances)
        Disconnect any vertices of distance greater than or equal to disconnection_distance when approximating the
        manifold via our k-nn graph. This is particularly useful in the case that you have a bounded metric.  The
        UMAP assumption that we have a connected manifold can be problematic when you have points that are maximally
        different from all the rest of your data.  The connected manifold assumption will make such points have perfect
        similarity to a random set of other points.  Too many such points will artificially connect your space.

    precomputed_knn: tuple (optional, default (None,None,None))
        If the k-nearest neighbors of each point has already been calculated you
        can pass them in here to save computation time. The number of nearest
        neighbors in the precomputed_knn must be greater or equal to the
        n_neighbors parameter. This should be a tuple containing the output
        of the nearest_neighbors() function or attributes from a previously fit
        UMAP object; (knn_indices, knn_dists, knn_search_index). If you wish to use
        k-nearest neighbors data calculated by another package then provide a tuple of
        the form (knn_indices, knn_dists). The contents of the tuple should be two numpy
        arrays of shape (N, n_neighbors) where N is the number of items in the
        input data. The first array should be the integer indices of the nearest
        neighbors, and the second array should be the corresponding distances. The
        nearest neighbor of each item should be itself, e.g. the nearest neighbor of
        item 0 should be 0, the nearest neighbor of item 1 is 1 and so on. Please note
        that you will *not* be able to transform new data in this case.

    compatibility_layout: bool or None (optional, default None)
        Whether to use the umap-learn 0.5.x nearest-neighbor, initialization
        and layout pipeline. With a fixed ``random_state`` this reproduces
        0.5.x results exactly. ``None`` currently means ``True`` and emits a
        ``FutureWarning``, unless ``optimizer`` is 'adam' or 'momentum' (which
        opts in to the new pipeline). The default will change to ``False`` in
        a future release; set it explicitly to silence the warning.

    optimizer: str or None (optional, default None)
        The layout optimizer. Options are:
            * 'adam': Adam (the default when ``compatibility_layout=False``).
            * 'momentum': SGD with momentum.
            * 'compatibility': the original immediate-update optimizer.

        Adam and momentum are reproducible with a fixed ``random_state``
        while still optimizing in parallel. With
        ``compatibility_layout=True`` only 'compatibility' (or None) is valid.

    repulsion_method: {"sampled", "weighted_fft"} (optional, default "sampled")
        Select the source of repulsion for the final layout. "weighted_fft"
        opts into Adam for a 2D or 3D Euclidean embedding and approximates the
        hard-negative window mean on a grid. It follows the same selection
        range and scale settings. Small inputs (at most 1,024 vertices),
        grid overflow and unsupported force parameters use sampled Adam.
        Transform and recursive initialization retain their usual sampling.
        Requires densmap=False, umato=False and exclude_graph_neighbors=False.

    fft_interpolation: {"auto", "linear", "quadratic"} (optional, default "auto")
        For weighted FFT, use two or three interpolation nodes per axis
        for both density deposition and force evaluation. The automatic
        choice is quadratic in 2D and linear in 3D.

    fft_grid_spacing: float or None (optional, default None)
        Weighted FFT grid spacing in embedding units. None uses 0.1 for
        two dimensions and 0.2 for three.

    negative_selection_range: "auto", int or float (optional, default "auto")
        Modern optimizers only. When this window is smaller than the dataset,
        negative samples are drawn from a window of this many points in a
        random projection ordering of the current embedding (harder
        negatives) rather than from all points. "auto" sizes the window from
        the dataset size; an int gives an absolute number of points and a
        float in (0, 1] a fraction of the dataset (1.0 switches hard negatives
        off).

    negative_sample_scale: float or None (optional, default None)
        Modern Euclidean optimizers only. Multiplier for the repulsive force
        of hard negatives. If None it is derived from the selection range.

    exclude_graph_neighbors: bool (optional, default False)
        Modern Euclidean optimizers only. Skip negative samples that are graph
        neighbors of (or identical to) the source point.

    negative_sample_scale_adaptation_samples: int (optional, default 128)
        Adam with hard-negative selection only. Number of points used to adapt
        the negative sample scale during the first half of optimization; 0
        disables adaptation.

    recursive_coarsening_ratio: int (optional, default 4)
        Target graph reduction ratio at each level when ``init='recursive'``.
        Supported values are 2, 3, and 4. Ratio 4 is fastest; ratio 3 generally
        provides stronger initialization and cross-seed consistency for a modest
        runtime cost; ratio 2 favors initialization quality at a larger cost.

    coarse_layout_weights: str (optional, default 'transition')
        Edge weights used for recursive coarse layouts. ``'transition'`` uses
        normalized inter-part transition strengths; ``'fuzzy_union'`` directly
        aggregates fuzzy memberships between parts.

    coarsen_on_layout_weights: bool (optional, default True)
        Whether subsequent recursive levels are built from the selected coarse
        layout weights instead of the fuzzy-union coarsening graph.

    init_rescale: str (optional, default 'balance')
        New pipeline only. Rescaling applied after initialization and before
        layout optimization. ``'balance'`` applies one multiplier, preserving
        the aspect ratio, that puts the initialization at the scale where the
        layout's attractive and repulsive forces do equal work on it; it is
        computed from the initialization, the graph and the layout's settings
        (see :mod:`umap.init_balance`). ``'isotropic'`` applies one multiplier
        so that the robust (5th-95th percentile) span reaches a target that
        depends only on the number of points and ``repulsion_strength``;
        ``'per_axis'`` gives each coordinate that span; ``'graph_edge'``
        preserves the aspect ratio and scales by the weighted-median
        graph-edge length. ``'balance'`` models the Euclidean Adam and
        momentum layouts: with another output metric, the compatibility
        optimizer or DensMAP, and when no balance scale exists (for example
        with ``repulsion_strength=0``), ``'isotropic'`` is used instead.

    init_scale_factor: float (optional, default 1.0)
        Multiplier on the scale chosen by ``init_rescale``: on the balance
        scale for ``'balance'`` and on the target span for ``'isotropic'`` and
        ``'per_axis'``. For ``'graph_edge'``, the target weighted-median edge
        length.

    recursive_init_kwds: dict or None (optional, default None)
        Advanced options forwarded to :func:`umap.label_prop.recursive_init`
        when ``init='recursive'``; see ``umap.umap_.RECURSIVE_INIT_KWDS`` for
        the accepted keys.

    umato: bool (optional, default False)
        Whether to lay out the embedding with UMATO (Uniform Manifold
        Approximation with Two-phase Optimization). UMATO first lays out a
        set of representative points (hubs) using the input distances between
        all pairs of hubs, then refines local neighborhoods while the hubs move
        more slowly than the other points. This helps when the relative
        arrangement of groups matters. The nearest neighbors and the fuzzy
        graph are the same as in UMAP. With UMATO, ``n_epochs`` sets the epochs
        of the local phase (default 50), ``init`` sets the initial hub layout
        ('auto' means 'pca'; 'pca', 'random', 'spectral' or an array), and
        ``learning_rate`` and ``repulsion_strength`` scale the reference
        values of the local phase (0.01 and 0.1). The local phase uses the
        optimizer that ``optimizer`` and ``compatibility_layout`` select, as
        for UMAP: 'compatibility' is the local update of the reference
        implementation, while 'adam' or 'momentum' is that UMAP optimizer
        with damped hub steps and the negative sampling options of the
        model (``negative_selection_range`` and those listed after it).
        UMATO cannot be combined with densMAP, supervised dimension
        reduction or ``transform``.

    umato_n_hubs: int or None (optional, default None)
        Target number of hubs for UMATO. None uses a third of the samples, up
        to 300. Otherwise it must be at least 2 and smaller than the number
        of samples (of unique samples with ``unique=True``).

    umato_global_epochs: int or None (optional, default None)
        Number of epochs of the UMATO global phase that lays out the hubs.
        None uses 100.

    Attributes
    ----------
    embedding_: array of shape (n_samples, n_components)
        The low dimensional embedding of the input data.

    embedding_list_: list of arrays
        If `n_epochs` is a list, this contains the intermediate embeddings
        at the different epochs specified in that list. Each array in the list
        has shape (n_samples, n_components).

    fft_stats_: dict
        Available when weighted FFT is requested. Contains ``interpolation``,
        ``grid_spacing``, ``fft_epochs``, ``fallback_epochs``, counts by reason
        in ``fallback_reasons``, ``peak_cells`` including FFT padding, and
        estimated peak FFT working memory in ``peak_bytes``. Counts exclude
        the idle first epoch and refer to the most recent layout.

    graph_: csr_matrix
        The fuzzy simplicial set graph constructed from the input data.

    umato_hubs_: array of int
        Only set when ``umato=True``. Indices of the hubs that UMATO laid out
        first. With ``unique=True`` they index the unique rows of the input.

    umato_hub_info_: array of int8
        Only set when ``umato=True``. The role of every input row (every
        unique row with ``unique=True``) in UMATO: 2 for a hub, 1 for a point
        placed around the hubs and refined in the local phase, and 0 for an
        outlier placed after the local phase.

    """

    def __init__(
        self,
        n_neighbors=15,
        n_components=2,
        metric="euclidean",
        metric_kwds=None,
        output_metric="euclidean",
        output_metric_kwds=None,
        n_epochs=None,
        learning_rate=1.0,
        init="auto",
        min_dist=0.1,
        spread=1.0,
        low_memory=True,
        n_jobs=-1,
        set_op_mix_ratio=1.0,
        local_connectivity=1.0,
        repulsion_strength=1.0,
        negative_sample_rate=5,
        transform_queue_size=4.0,
        a=None,
        b=None,
        random_state=None,
        angular_rp_forest=False,
        target_n_neighbors=-1,
        target_metric="categorical",
        target_metric_kwds=None,
        target_weight=0.5,
        transform_seed=42,
        transform_mode="embedding",
        force_approximation_algorithm=False,
        verbose=False,
        tqdm_kwds=None,
        unique=False,
        densmap=False,
        dens_lambda=2.0,
        dens_frac=0.3,
        dens_var_shift=0.1,
        output_dens=False,
        disconnection_distance=None,
        precomputed_knn=(None, None, None),
        compatibility_layout=None,
        optimizer=None,
        negative_selection_range="auto",
        negative_sample_scale=None,
        exclude_graph_neighbors=False,
        negative_sample_scale_adaptation_samples=128,
        recursive_coarsening_ratio=4,
        nearest_neighbor_backend="auto",
        coarse_layout_weights="transition",
        coarsen_on_layout_weights=True,
        init_rescale="balance",
        init_scale_factor=1.0,
        recursive_init_kwds=None,
        umato=False,
        umato_n_hubs=None,
        umato_global_epochs=None,
        repulsion_method="sampled",
        fft_interpolation="auto",
        fft_grid_spacing=None,
    ):
        self.n_neighbors = n_neighbors
        self.metric = metric
        self.output_metric = output_metric
        self.target_metric = target_metric
        self.metric_kwds = metric_kwds
        self.output_metric_kwds = output_metric_kwds
        self.n_epochs = n_epochs
        self.init = init
        self.n_components = n_components
        self.repulsion_strength = repulsion_strength
        self.learning_rate = learning_rate

        self.spread = spread
        self.min_dist = min_dist
        self.low_memory = low_memory
        self.set_op_mix_ratio = set_op_mix_ratio
        self.local_connectivity = local_connectivity
        self.negative_sample_rate = negative_sample_rate
        self.random_state = random_state
        self.angular_rp_forest = angular_rp_forest
        self.transform_queue_size = transform_queue_size
        self.target_n_neighbors = target_n_neighbors
        self.target_metric = target_metric
        self.target_metric_kwds = target_metric_kwds
        self.target_weight = target_weight
        self.transform_seed = transform_seed
        self.transform_mode = transform_mode
        self.force_approximation_algorithm = force_approximation_algorithm
        self.verbose = verbose
        self.tqdm_kwds = tqdm_kwds
        self.unique = unique

        self.densmap = densmap
        self.dens_lambda = dens_lambda
        self.dens_frac = dens_frac
        self.dens_var_shift = dens_var_shift
        self.output_dens = output_dens
        self.disconnection_distance = disconnection_distance
        self.precomputed_knn = precomputed_knn
        self.compatibility_layout = compatibility_layout

        self.repulsion_method = repulsion_method
        self.fft_interpolation = fft_interpolation
        self.fft_grid_spacing = fft_grid_spacing
        self.negative_selection_range = negative_selection_range
        self.negative_sample_scale = negative_sample_scale
        self.exclude_graph_neighbors = exclude_graph_neighbors
        self.negative_sample_scale_adaptation_samples = (
            negative_sample_scale_adaptation_samples
        )
        self.recursive_coarsening_ratio = recursive_coarsening_ratio
        self.nearest_neighbor_backend = nearest_neighbor_backend
        self.coarse_layout_weights = coarse_layout_weights
        self.coarsen_on_layout_weights = coarsen_on_layout_weights
        self.init_rescale = init_rescale
        self.init_scale_factor = init_scale_factor
        self.recursive_init_kwds = recursive_init_kwds
        self.optimizer = optimizer

        self.n_jobs = n_jobs

        self.a = a
        self.b = b

        self.umato = umato
        self.umato_n_hubs = umato_n_hubs
        self.umato_global_epochs = umato_global_epochs

    def _resolve_layout_parameters(self):
        """Resolve ``compatibility_layout``, ``optimizer`` and ``init="auto"``.

        The resolved values are stored as ``_compatibility_layout``,
        ``_optimizer`` and ``_init`` so that the public parameters are never
        modified (as required by scikit-learn's estimator API).
        """
        if (
            self.compatibility_layout is None
            and self.optimizer not in MODERN_OPTIMIZERS
            and self.repulsion_method == "sampled"
        ):
            message = (
                UMATO_COMPATIBILITY_LAYOUT_DEFAULT_WARNING
                if self.umato
                else COMPATIBILITY_LAYOUT_DEFAULT_WARNING
            )
            warn(message, FutureWarning, stacklevel=4)
        compatibility_layout, optimizer = _resolve_layout_options(
            self.compatibility_layout, self.optimizer, self.repulsion_method
        )

        if isinstance(self.init, str) and self.init == "auto":
            init = "spectral" if compatibility_layout else "recursive"
        else:
            init = self.init

        self._compatibility_layout = compatibility_layout
        self._optimizer = optimizer
        self._init = init

    def _validate_parameters(self):
        self._resolve_layout_parameters()
        _validate_recursive_init_kwds(self.recursive_init_kwds)
        if self.coarse_layout_weights not in ("transition", "fuzzy_union"):
            raise ValueError(
                "coarse_layout_weights must be 'transition' or 'fuzzy_union'"
            )
        if not isinstance(self.coarsen_on_layout_weights, (bool, np.bool_)):
            raise ValueError("coarsen_on_layout_weights must be a boolean")
        if self.init_rescale not in INIT_RESCALE_METHODS:
            raise ValueError(
                "init_rescale must be 'balance', 'isotropic', 'per_axis', or "
                "'graph_edge'"
            )
        if (
            isinstance(self.init_scale_factor, (bool, np.bool_))
            or not isinstance(
                self.init_scale_factor, (int, float, np.integer, np.floating)
            )
            or not np.isfinite(self.init_scale_factor)
            or self.init_scale_factor <= 0.0
        ):
            raise ValueError("init_scale_factor must be finite and greater than zero")
        if (
            isinstance(self.recursive_coarsening_ratio, (bool, np.bool_))
            or not isinstance(self.recursive_coarsening_ratio, (int, np.integer))
            or self.recursive_coarsening_ratio not in (2, 3, 4)
        ):
            raise ValueError("recursive_coarsening_ratio must be one of 2, 3, or 4")
        if self.set_op_mix_ratio < 0.0 or self.set_op_mix_ratio > 1.0:
            raise ValueError("set_op_mix_ratio must be between 0.0 and 1.0")
        if self.repulsion_strength < 0.0:
            raise ValueError("repulsion_strength cannot be negative")
        _validate_repulsion_method(
            self.repulsion_method,
            self._optimizer,
            self.n_components,
            self.output_metric in ("euclidean", "l2"),
            self.densmap,
            self.exclude_graph_neighbors,
            self.fft_interpolation,
            self.fft_grid_spacing,
        )
        if self.umato and self.repulsion_method == "weighted_fft":
            raise ValueError("repulsion_method='weighted_fft' requires umato=False")
        resolve_negative_selection_range(1, self.negative_selection_range)
        if self.negative_sample_scale is not None and self.negative_sample_scale < 0.0:
            raise ValueError("negative_sample_scale cannot be negative")
        if self.negative_sample_scale_adaptation_samples < 0:
            raise ValueError(
                "negative_sample_scale_adaptation_samples cannot be negative"
            )
        if self.min_dist > self.spread:
            raise ValueError("min_dist must be less than or equal to spread")
        if self.min_dist < 0.0:
            raise ValueError("min_dist cannot be negative")
        if not isinstance(self.init, str) and not isinstance(self.init, np.ndarray):
            raise ValueError("init must be a string or ndarray")
        if isinstance(self.init, str) and self.init not in (
            "auto",
            "pca",
            "spectral",
            "random",
            "tswspectral",
            "recursive",
        ):
            raise ValueError(
                'string init values must be one of: "auto", "pca", "tswspectral",'
                ' "spectral", "recursive", or "random"'
            )
        if (
            isinstance(self.init, np.ndarray)
            and self.init.shape[1] != self.n_components
        ):
            raise ValueError("init ndarray must match n_components value")
        if not isinstance(self.metric, str) and not callable(self.metric):
            raise ValueError("metric must be string or callable")
        if self.negative_sample_rate < 0:
            raise ValueError("negative sample rate must be positive")
        if self._initial_alpha < 0.0:
            raise ValueError("learning_rate must be positive")
        if self.n_neighbors < 2:
            raise ValueError("n_neighbors must be greater than 1")
        if self.target_n_neighbors < 2 and self.target_n_neighbors != -1:
            raise ValueError("target_n_neighbors must be greater than 1")
        if not isinstance(self.n_components, int):
            if isinstance(self.n_components, str):
                raise ValueError("n_components must be an int")
            if self.n_components % 1 != 0:
                raise ValueError("n_components must be a whole number")
            try:
                # this will convert other types of int (eg. numpy int64)
                # to Python int
                self.n_components = int(self.n_components)
            except ValueError:
                raise ValueError("n_components must be an int")
        if self.n_components < 1:
            raise ValueError("n_components must be greater than 0")
        self.n_epochs_list = None
        if (
            isinstance(self.n_epochs, list)
            or isinstance(self.n_epochs, tuple)
            or isinstance(self.n_epochs, np.ndarray)
        ):
            if not issubclass(
                np.array(self.n_epochs).dtype.type, np.integer
            ) or not np.all(np.array(self.n_epochs) >= 0):
                raise ValueError(
                    "n_epochs must be a nonnegative integer "
                    "or a list of nonnegative integers"
                )
            self.n_epochs_list = list(self.n_epochs)
        elif self.n_epochs is not None and (
            self.n_epochs < 0 or not isinstance(self.n_epochs, int)
        ):
            raise ValueError(
                "n_epochs must be a nonnegative integer "
                "or a list of nonnegative integers"
            )
        if self.metric_kwds is None:
            self._metric_kwds = {}
        else:
            self._metric_kwds = self.metric_kwds
        if self.output_metric_kwds is None:
            self._output_metric_kwds = {}
        else:
            self._output_metric_kwds = self.output_metric_kwds
        if self.target_metric_kwds is None:
            self._target_metric_kwds = {}
        else:
            self._target_metric_kwds = self.target_metric_kwds
        # check sparsity of data upfront to set proper _input_distance_func &
        # save repeated checks later on
        if scipy.sparse.isspmatrix_csr(self._raw_data):
            self._sparse_data = True
        else:
            self._sparse_data = False
        # set input distance metric & inverse_transform distance metric
        if callable(self.metric):
            in_returns_grad = self._check_custom_metric(
                self.metric, self._metric_kwds, self._raw_data
            )
            if in_returns_grad:
                _m = self.metric

                @numba.njit(fastmath=FASTMATH_FLAGS)
                def _dist_only(x, y, *kwds):
                    return _m(x, y, *kwds)[0]

                self._input_distance_func = _dist_only
                self._inverse_distance_func = self.metric
            else:
                self._input_distance_func = self.metric
                self._inverse_distance_func = None
                warn(
                    "custom distance metric does not return gradient; inverse_transform will be unavailable. "
                    "To enable using inverse_transform method, define a distance function that returns a tuple "
                    "of (distance [float], gradient [np.array])"
                )
        elif self.metric == "precomputed":
            if self._raw_data.shape[0] != self._raw_data.shape[1]:
                raise ValueError("Precomputed distance matrix must be square")
            if self.unique:
                raise ValueError("unique is poorly defined on a precomputed metric")
            warn("using precomputed metric; inverse_transform will be unavailable")
            self._input_distance_func = self.metric
            self._inverse_distance_func = None
        elif self.metric == "hellinger" and self._raw_data.min() < 0:
            raise ValueError("Metric 'hellinger' does not support negative values")
        elif self.metric in dist.named_distances:
            if self._sparse_data:
                if self.metric in sparse.sparse_named_distances:
                    self._input_distance_func = sparse.sparse_named_distances[
                        self.metric
                    ]
                else:
                    raise ValueError(
                        "Metric {} is not supported for sparse data".format(self.metric)
                    )
            else:
                self._input_distance_func = dist.named_distances[self.metric]
            try:
                self._inverse_distance_func = dist.named_distances_with_gradients[
                    self.metric
                ]
            except KeyError:
                warn(
                    "gradient function is not yet implemented for {} distance metric; "
                    "inverse_transform will be unavailable".format(self.metric)
                )
                self._inverse_distance_func = None
        elif self.metric in pynn_named_distances:
            if self._sparse_data:
                if self.metric in pynn_sparse_named_distances:
                    self._input_distance_func = pynn_sparse_named_distances[self.metric]
                else:
                    raise ValueError(
                        "Metric {} is not supported for sparse data".format(self.metric)
                    )
            else:
                self._input_distance_func = pynn_named_distances[self.metric]

            warn(
                "gradient function is not yet implemented for {} distance metric; "
                "inverse_transform will be unavailable".format(self.metric)
            )
            self._inverse_distance_func = None
        else:
            raise ValueError("metric is neither callable nor a recognised string")
        _check_metric_kwds_shape(
            self.metric, self._metric_kwds, self._raw_data.shape[1], "metric_kwds"
        )
        # set output distance metric
        if (
            isinstance(self.output_metric, str)
            and self.output_metric in OUTPUT_METRIC_DIMENSIONS
        ):
            required = OUTPUT_METRIC_DIMENSIONS[self.output_metric]
            if self.n_components != required:
                raise ValueError(
                    f"output_metric '{self.output_metric}' requires n_components={required}"
                )
        if callable(self.output_metric):
            out_returns_grad = self._check_custom_metric(
                self.output_metric, self._output_metric_kwds
            )
            if out_returns_grad:
                self._output_distance_func = self.output_metric
            else:
                raise ValueError(
                    "custom output_metric must return a tuple of (distance [float], gradient [np.array])"
                )
        elif self.output_metric == "precomputed":
            raise ValueError("output_metric cannnot be 'precomputed'")
        elif self.output_metric in dist.named_distances_with_gradients:
            self._output_distance_func = dist.named_distances_with_gradients[
                self.output_metric
            ]
        elif self.output_metric in dist.named_distances:
            raise ValueError(
                "gradient function is not yet implemented for {}.".format(
                    self.output_metric
                )
            )
        else:
            raise ValueError(
                "output_metric is neither callable nor a recognised string"
            )
        _check_metric_kwds_shape(
            self.output_metric,
            self._output_metric_kwds,
            self.n_components,
            "output_metric_kwds",
        )
        # set angularity for NN search based on metric
        if self.metric in (
            "cosine",
            "correlation",
            "dice",
            "jaccard",
            "ll_dirichlet",
            "hellinger",
        ):
            self.angular_rp_forest = True

        if self.n_jobs < -1 or self.n_jobs == 0:
            raise ValueError("n_jobs must be a postive integer, or -1 (for all cores)")
        if self.nearest_neighbor_backend not in ("auto", "pynndescent", "rinnd"):
            raise ValueError(
                "nearest_neighbor_backend must be one of "
                "{'auto', 'pynndescent', 'rinnd'}"
            )
        if (
            self.n_jobs != 1
            and self.random_state is not None
            and self._compatibility_layout
        ):
            # The legacy layout pipeline is only reproducible single-threaded;
            # the modern pipeline is reproducible in parallel.
            warn(
                f"n_jobs value {self.n_jobs} overridden to 1 by setting random_state. Use no seed for parallelism."
            )
            self.n_jobs = 1
        self.n_jobs = min(self.n_jobs, numba.config.NUMBA_NUM_THREADS)

        if self.dens_lambda < 0.0:
            raise ValueError("dens_lambda cannot be negative")
        if self.dens_frac < 0.0 or self.dens_frac > 1.0:
            raise ValueError("dens_frac must be between 0.0 and 1.0")
        if self.dens_var_shift < 0.0:
            raise ValueError("dens_var_shift cannot be negative")

        self._densmap_kwds = {
            "lambda": self.dens_lambda if self.densmap else 0.0,
            "frac": self.dens_frac if self.densmap else 0.0,
            "var_shift": self.dens_var_shift,
            "n_neighbors": self.n_neighbors,
        }

        if self.densmap:
            if self.output_metric not in ("euclidean", "l2"):
                raise ValueError(
                    "Non-Euclidean output metric not supported for densMAP."
                )

        # This will be used to prune all edges of greater than a fixed value from our knn graph.
        # We have preset defaults described in DISCONNECTION_DISTANCES for our bounded measures.
        # Otherwise a user can pass in their own value.
        if self.disconnection_distance is None:
            self._disconnection_distance = DISCONNECTION_DISTANCES.get(
                self.metric, np.inf
            )
        elif isinstance(self.disconnection_distance, int) or isinstance(
            self.disconnection_distance, float
        ):
            self._disconnection_distance = self.disconnection_distance
        else:
            raise ValueError("disconnection_distance must either be None or a numeric.")

        if self.tqdm_kwds is None:
            self.tqdm_kwds = {}
        else:
            if isinstance(self.tqdm_kwds, dict) is False:
                raise ValueError(
                    "tqdm_kwds must be a dictionary. Please provide valid tqdm "
                    "parameters as key value pairs. Valid tqdm parameters can be "
                    "found here: https://github.com/tqdm/tqdm#parameters"
                )
        if "desc" not in self.tqdm_kwds:
            self.tqdm_kwds["desc"] = "Epochs completed"
        if "bar_format" not in self.tqdm_kwds:
            bar_f = "{desc}: {percentage:3.0f}%| {bar} {n_fmt}/{total_fmt} [{elapsed}]"
            self.tqdm_kwds["bar_format"] = bar_f

        if (
            getattr(self, "knn_dists", None) is not None
            or getattr(self, "knn_indices", None) is not None
        ):
            if self.unique:
                raise ValueError(
                    "unique is not currently available for " "precomputed_knn."
                )
            _check_knn_arrays(self.knn_indices, self.knn_dists)
            # #848: warn but proceed if no search index is present
            if not isinstance(self.knn_search_index, (NNDescent, _RINNDIndex)):
                warn(
                    "precomputed_knn[2] (knn_search_index) "
                    "is not an NNDescent object: transforming new data with transform "
                    "will be unavailable."
                )
            if self.knn_dists.shape[1] < self.n_neighbors:
                warn(
                    "precomputed_knn has a lower number of neighbors than "
                    "n_neighbors parameter. precomputed_knn will be ignored"
                    " and the k-nn will be computed normally."
                )
                self.knn_indices = None
                self.knn_dists = None
                self.knn_search_index = None
            elif self.knn_dists.shape[0] != self._raw_data.shape[0]:
                warn(
                    "precomputed_knn has a different number of samples than the"
                    " data you are fitting. precomputed_knn will be ignored and"
                    "the k-nn will be computed normally."
                )
                self.knn_indices = None
                self.knn_dists = None
                self.knn_search_index = None
            else:
                _validate_knn_indices(self.knn_indices, self._raw_data.shape[0])
                # Pruning needs a signed sentinel and an infinite distance.
                if self.knn_indices.dtype.kind == "u":
                    self.knn_indices = self.knn_indices.astype(np.int64)
                if self.knn_dists.dtype.kind != "f":
                    self.knn_dists = self.knn_dists.astype(np.float32)
                if (
                    self.knn_dists.shape[0] < 4096
                    and not self.force_approximation_algorithm
                ):
                    # Use the supplied neighbors even for small datasets.
                    self.force_approximation_algorithm = True
                if self.knn_dists.shape[1] > self.n_neighbors:
                    self.knn_indices = self.knn_indices[:, : self.n_neighbors]
                    self.knn_dists = self.knn_dists[:, : self.n_neighbors]

        if self.umato:
            from umap.umato import validate_umato_parameters

            validate_umato_parameters(self)

    def _seeded_fft(self):
        # Approximate neighbors can depend on the worker split before
        # optimization even starts. Keep seeded FFT graph inputs stable.
        return (
            self.repulsion_method == "weighted_fft"
            and self.random_state is not None
            and self.transform_mode == "embedding"
        )

    def _nn_metric(self):
        named = (
            pynn_sparse_named_distances if self._sparse_data else pynn_named_distances
        )
        return self.metric if self.metric in named else self._input_distance_func

    def _check_custom_metric(self, metric, kwds, data=None):
        # quickly check to determine whether user-defined
        # self.metric/self.output_metric returns both distance and gradient
        if data is not None:
            # if checking the high-dimensional distance metric, test directly on
            # input data so we don't risk violating any assumptions potentially
            # hard-coded in the metric (e.g., bounded; non-negative)
            x, y = data[np.random.randint(0, data.shape[0], 2)]
        else:
            # if checking the manifold distance metric, simulate some data on a
            # reasonable interval with output dimensionality
            x, y = np.random.uniform(low=-10, high=10, size=(2, self.n_components))

        if scipy.sparse.issparse(data):
            metric_out = metric(x.indices, x.data, y.indices, y.data, **kwds)
        else:
            metric_out = metric(x, y, **kwds)
        # True if metric returns iterable of length 2, False otherwise
        return hasattr(metric_out, "__iter__") and len(metric_out) == 2

    def _populate_combined_params(self, *models):
        self.n_neighbors = flattened([m.n_neighbors for m in models])
        self.metric = flattened([m.metric for m in models])
        self.metric_kwds = flattened([m.metric_kwds for m in models])
        self.output_metric = flattened([m.output_metric for m in models])

        self.n_epochs = flattened(
            [m.n_epochs if m.n_epochs is not None else -1 for m in models]
        )
        if all([x == -1 for x in self.n_epochs]):
            self.n_epochs = None

        self.init = flattened([m.init for m in models])
        self.n_components = flattened([m.n_components for m in models])
        self.repulsion_strength = flattened([m.repulsion_strength for m in models])
        self.learning_rate = flattened([m.learning_rate for m in models])

        self.spread = flattened([m.spread for m in models])
        self.min_dist = flattened([m.min_dist for m in models])
        self.low_memory = flattened([m.low_memory for m in models])
        self.set_op_mix_ratio = flattened([m.set_op_mix_ratio for m in models])
        self.local_connectivity = flattened([m.local_connectivity for m in models])
        self.negative_sample_rate = flattened([m.negative_sample_rate for m in models])
        self.random_state = flattened([m.random_state for m in models])
        self.angular_rp_forest = flattened([m.angular_rp_forest for m in models])
        self.transform_queue_size = flattened([m.transform_queue_size for m in models])
        self.target_n_neighbors = flattened([m.target_n_neighbors for m in models])
        self.target_metric = flattened([m.target_metric for m in models])
        self.target_metric_kwds = flattened([m.target_metric_kwds for m in models])
        self.target_weight = flattened([m.target_weight for m in models])
        self.transform_seed = flattened([m.transform_seed for m in models])
        self.force_approximation_algorithm = flattened(
            [m.force_approximation_algorithm for m in models]
        )
        self.verbose = flattened([m.verbose for m in models])
        self.unique = flattened([m.unique for m in models])

        self.densmap = flattened([m.densmap for m in models])
        self.dens_lambda = flattened([m.dens_lambda for m in models])
        self.dens_frac = flattened([m.dens_frac for m in models])
        self.dens_var_shift = flattened([m.dens_var_shift for m in models])
        self.output_dens = flattened([m.output_dens for m in models])
        self._compatibility_layout = any(
            [getattr(m, "_compatibility_layout", True) for m in models]
        )
        self.compatibility_layout = self._compatibility_layout
        self._optimizer = (
            "compatibility"
            if self._compatibility_layout
            else getattr(models[0], "_optimizer", DEFAULT_MODERN_OPTIMIZER)
        )
        self.optimizer = self._optimizer

        self.a = flattened([m.a for m in models])
        self.b = flattened([m.b for m in models])

        self._a = flattened([m._a for m in models])
        self._b = flattened([m._b for m in models])

    def __mul__(self, other):

        check_is_fitted(
            self, attributes=["graph_"], msg="Only fitted UMAP models can be combined"
        )
        check_is_fitted(
            other, attributes=["graph_"], msg="Only fitted UMAP models can be combined"
        )

        if self.graph_.shape[0] != other.graph_.shape[0]:
            raise ValueError("Only models with the equivalent samples can be combined")

        result = UMAP()
        result._populate_combined_params(self, other)

        result.graph_ = general_simplicial_set_intersection(
            self.graph_, other.graph_, 0.5
        )
        result.graph_ = reset_local_connectivity(result.graph_, True)

        if scipy.sparse.csgraph.connected_components(result.graph_)[0] > 1:
            warn(
                "Combined graph is not connected but multi-component layout is unsupported. "
                "Falling back to random initialization."
            )
            init = "random"
        else:
            init = "spectral"

        _disable_densmap_for_combined_model(result)

        result._densmap_kwds = {
            "lambda": np.max(result.dens_lambda),
            "frac": np.max(result.dens_frac),
            "var_shift": np.max(result.dens_var_shift),
            "n_neighbors": np.max(result.n_neighbors),
        }

        if result.n_epochs is None:
            n_epochs = None
        else:
            n_epochs = np.max(result.n_epochs)

        result.embedding_, aux_data = simplicial_set_embedding(
            None,
            result.graph_,
            np.min(result.n_components),
            np.min(result.learning_rate),
            np.mean(result._a),
            np.mean(result._b),
            np.mean(result.repulsion_strength),
            np.mean(result.negative_sample_rate),
            n_epochs,
            init,
            check_random_state(42),
            "euclidean",
            {},
            result.densmap,
            result._densmap_kwds,
            result.output_dens,
            parallel=False,
            verbose=bool(np.max(result.verbose)),
            compatibility_layout=result._compatibility_layout,
            optimizer=result._optimizer,
            tqdm_kwds=self.tqdm_kwds,
        )

        if result.output_dens:
            result.rad_orig_ = aux_data["rad_orig"]
            result.rad_emb_ = aux_data["rad_emb"]

        return result

    def __add__(self, other):

        check_is_fitted(
            self, attributes=["graph_"], msg="Only fitted UMAP models can be combined"
        )
        check_is_fitted(
            other, attributes=["graph_"], msg="Only fitted UMAP models can be combined"
        )

        if self.graph_.shape[0] != other.graph_.shape[0]:
            raise ValueError("Only models with the equivalent samples can be combined")

        result = UMAP()
        result._populate_combined_params(self, other)

        result.graph_ = general_simplicial_set_union(self.graph_, other.graph_)
        result.graph_ = reset_local_connectivity(result.graph_, True)

        if scipy.sparse.csgraph.connected_components(result.graph_)[0] > 1:
            warn(
                "Combined graph is not connected but mult-component layout is unsupported. "
                "Falling back to random initialization."
            )
            init = "random"
        else:
            init = "spectral"

        _disable_densmap_for_combined_model(result)

        result._densmap_kwds = {
            "lambda": np.max(result.dens_lambda),
            "frac": np.max(result.dens_frac),
            "var_shift": np.max(result.dens_var_shift),
            "n_neighbors": np.max(result.n_neighbors),
        }

        if result.n_epochs is None:
            n_epochs = None
        else:
            n_epochs = np.max(result.n_epochs)

        result.embedding_, aux_data = simplicial_set_embedding(
            None,
            result.graph_,
            np.min(result.n_components),
            np.min(result.learning_rate),
            np.mean(result._a),
            np.mean(result._b),
            np.mean(result.repulsion_strength),
            np.mean(result.negative_sample_rate),
            n_epochs,
            init,
            check_random_state(42),
            "euclidean",
            {},
            result.densmap,
            result._densmap_kwds,
            result.output_dens,
            parallel=False,
            verbose=bool(np.max(result.verbose)),
            compatibility_layout=result._compatibility_layout,
            optimizer=result._optimizer,
            tqdm_kwds=self.tqdm_kwds,
        )

        if result.output_dens:
            result.rad_orig_ = aux_data["rad_orig"]
            result.rad_emb_ = aux_data["rad_emb"]

        return result

    def __sub__(self, other):

        check_is_fitted(
            self, attributes=["graph_"], msg="Only fitted UMAP models can be combined"
        )
        check_is_fitted(
            other, attributes=["graph_"], msg="Only fitted UMAP models can be combined"
        )

        if self.graph_.shape[0] != other.graph_.shape[0]:
            raise ValueError("Only models with the equivalent samples can be combined")

        result = UMAP()
        result._populate_combined_params(self, other)

        result.graph_ = general_simplicial_set_intersection(
            self.graph_, other.graph_, weight=0.5, right_complement=True
        )
        result.graph_ = reset_local_connectivity(result.graph_, False)

        if scipy.sparse.csgraph.connected_components(result.graph_)[0] > 1:
            warn(
                "Combined graph is not connected but mult-component layout is unsupported. "
                "Falling back to random initialization."
            )
            init = "random"
        else:
            init = "spectral"

        _disable_densmap_for_combined_model(result)

        result._densmap_kwds = {
            "lambda": np.max(result.dens_lambda),
            "frac": np.max(result.dens_frac),
            "var_shift": np.max(result.dens_var_shift),
            "n_neighbors": np.max(result.n_neighbors),
        }

        if result.n_epochs is None:
            n_epochs = None
        else:
            n_epochs = np.max(result.n_epochs)

        result.embedding_, aux_data = simplicial_set_embedding(
            None,
            result.graph_,
            np.min(result.n_components),
            np.min(result.learning_rate),
            np.mean(result._a),
            np.mean(result._b),
            np.mean(result.repulsion_strength),
            np.mean(result.negative_sample_rate),
            n_epochs,
            init,
            check_random_state(42),
            "euclidean",
            {},
            result.densmap,
            result._densmap_kwds,
            result.output_dens,
            parallel=False,
            verbose=bool(np.max(result.verbose)),
            compatibility_layout=result._compatibility_layout,
            optimizer=result._optimizer,
            tqdm_kwds=self.tqdm_kwds,
        )

        if result.output_dens:
            result.rad_orig_ = aux_data["rad_orig"]
            result.rad_emb_ = aux_data["rad_emb"]

        return result

    def fit(self, X, y=None, ensure_all_finite=True, **kwargs):
        """Fit X into an embedded space.

        Optionally use y for supervised dimension reduction.

        Parameters
        ----------
        X : array, shape (n_samples, n_features) or (n_samples, n_samples)
            If the metric is 'precomputed' X must be a square distance
            matrix. Otherwise it contains a sample per row. If the method
            is 'exact', X may be a sparse matrix of type 'csr', 'csc'
            or 'coo'.

        y : array, shape (n_samples)
            A target array for supervised dimension reduction. How this is
            handled is determined by parameters UMAP was instantiated with.
            The relevant attributes are ``target_metric`` and
            ``target_metric_kwds``.

        ensure_all_finite : Whether to raise an error on np.inf, np.nan, pd.NA in array.
            The possibilities are: - True: Force all values of array to be finite.
                                   - False: accepts np.inf, np.nan, pd.NA in array.
                                   - 'allow-nan': accepts only np.nan and pd.NA values in array.
                                     Values cannot be infinite.

        **kwargs : optional
            Any additional keyword arguments are passed to _fit_embed_data.
        """
        if self.metric in ("bit_hamming", "bit_jaccard"):
            X = check_array(
                X, dtype=np.uint8, order="C", ensure_all_finite=ensure_all_finite
            )
        else:
            X = _check_float32_input(X, ensure_all_finite)
            if scipy.sparse.issparse(X):
                # The sparse code expects a csr_matrix, not a csr_array
                X = scipy.sparse.csr_matrix(X)
        self._raw_data = X

        # Handle all the optional arguments, setting default
        if self.a is None or self.b is None:
            self._a, self._b = find_ab_params(self.spread, self.min_dist)
        else:
            self._a = self.a
            self._b = self.b

        if isinstance(self.init, np.ndarray):
            init = check_array(
                self.init,
                dtype=np.float32,
                accept_sparse=False,
                ensure_all_finite=ensure_all_finite,
            )
            if init.shape[0] != X.shape[0]:
                raise ValueError(
                    "init ndarray must have the same number of rows as the "
                    f"number of samples in X, got {init.shape[0]} rows for "
                    f"{X.shape[0]} samples"
                )
        else:
            init = None

        self._initial_alpha = self.learning_rate

        if not isinstance(self.precomputed_knn, (tuple, list)) or len(
            self.precomputed_knn
        ) not in (2, 3):
            raise ValueError(
                "precomputed_knn must contain indices, distances and an optional search index"
            )
        self.knn_indices = self.precomputed_knn[0]
        self.knn_dists = self.precomputed_knn[1]
        # #848: allow precomputed knn to not have a search index
        if len(self.precomputed_knn) == 2:
            self.knn_search_index = None
        else:
            self.knn_search_index = self.precomputed_knn[2]

        self._validate_parameters()
        if init is None:
            init = self._init

        if self.verbose:
            print(str(self))

        with _numba_threads(self.n_jobs):
            self._fit_data(X, y, init, ensure_all_finite, **kwargs)

        self._input_hash = _input_data_hash(self._raw_data, self.n_jobs)
        self._input_hash_algorithm = _INPUT_HASH_ALGORITHM

        if self.transform_mode == "embedding":
            # Set number of features out for sklearn API
            self._n_features_out = self.embedding_.shape[1]
        else:
            self._n_features_out = self.graph_.shape[1]

        return self

    def _fit_data(self, X, y, init, ensure_all_finite, **kwargs):
        """Build the graph and requested layout with the configured thread count."""
        # A refit may switch from approximate search to exact distances.
        for name in ("_knn_search_index", "_knn_indices", "_knn_dists"):
            self.__dict__.pop(name, None)

        self.__dict__.pop("fft_stats_", None)
        if self.repulsion_method == "weighted_fft":
            # A graph-only fit or single unique row never enters the layout.
            self.fft_stats_ = _new_fft_stats(
                self.n_components, self.fft_interpolation, self.fft_grid_spacing
            )

        # Check if we should unique the data
        # We've already ensured that we aren't in the precomputed case
        self._data_was_uniqued = False
        if self.unique:
            # check if the matrix is dense
            if self._sparse_data:
                # Call a sparse unique function
                index, inverse, counts = csr_unique(X)
            else:
                index, inverse, counts = np.unique(
                    X,
                    return_index=True,
                    return_inverse=True,
                    return_counts=True,
                    axis=0,
                )[1:4]
            if self.verbose:
                print(
                    "Unique=True -> Number of data points reduced from ",
                    X.shape[0],
                    " to ",
                    X[index].shape[0],
                )
                most_common = np.argmax(counts)
                print(
                    "Most common duplicate is",
                    index[most_common],
                    " with a count of ",
                    counts[most_common],
                )
            # We'll expose an inverse map when unique=True for users to map from our internal structures to their data
            inverse = np.ravel(inverse)
            self._unique_index_ = index
            self._unique_inverse_ = inverse
            self._data_was_uniqued = True
            # Use the unique subset for processing
            X_indexed = X[index]
            # Align a user-supplied init with the deduplicated rows so it stays
            # matched to X_indexed (the init is validated against the full X above).
            if isinstance(self.init, np.ndarray):
                init = init[index]
        else:
            # No uniquing needed - use original data directly
            index = None
            inverse = None
            X_indexed = X
            self._data_was_uniqued = False

        # Error check n_neighbors based on data size
        if X_indexed.shape[0] <= self.n_neighbors:
            if X_indexed.shape[0] == 1:
                # There is one graph vertex even when it represents repeated
                # rows. Never retain a graph from an earlier fit.
                self.graph_ = scipy.sparse.csr_matrix((1, 1), dtype=np.float32)
                self.graph_dists_ = None
                self._supervised = y is not None
                self._small_data = True
                self._n_neighbors = 0
                self._sigmas = np.zeros(1, dtype=np.float32)
                self._rhos = np.zeros(1, dtype=np.float32)
                self.embedding_ = np.zeros(
                    (X.shape[0], self.n_components), dtype=np.float32
                )
                if self.n_epochs_list is not None:
                    self.embedding_list_ = [
                        self.embedding_.copy() for _ in self.n_epochs_list
                    ]
                if self.output_dens:
                    self.rad_orig_ = np.full(X.shape[0], np.nan, dtype=np.float32)
                    self.rad_emb_ = self.rad_orig_.copy()
                return

            warn(
                "n_neighbors is larger than the dataset size; truncating to "
                "X.shape[0] - 1"
            )
            self._n_neighbors = X_indexed.shape[0] - 1
            if self.densmap or self.output_dens:
                self._densmap_kwds["n_neighbors"] = self._n_neighbors
        else:
            self._n_neighbors = self.n_neighbors

        # Note: unless it causes issues for setting 'index', could move this to
        # initial sparsity check above
        if self._sparse_data and not X.has_sorted_indices:
            X.sort_indices()

        random_state = check_random_state(self.random_state)

        if self.verbose:
            print(ts(), "Construct fuzzy simplicial set")

        if self.metric == "precomputed" and self._sparse_data:
            # For sparse precomputed distance matrices, we just argsort the rows to find
            # nearest neighbors. To make this easier, we expect matrices that are
            # symmetrical (so we can find neighbors by looking at rows in isolation,
            # rather than also having to consider that sample's column too).
            # print("Computing KNNs for sparse precomputed distances...")
            if sparse_tril(X_indexed).getnnz() != sparse_triu(X_indexed).getnnz():
                raise ValueError(
                    "Sparse precomputed distance matrices should be symmetrical!"
                )
            if not np.all(X_indexed.diagonal() == 0):
                raise ValueError("Non-zero distances from samples to themselves!")
            if self.knn_dists is None:
                self._knn_indices = np.zeros(
                    (X_indexed.shape[0], self._n_neighbors), dtype=int
                )
                self._knn_dists = np.zeros(self._knn_indices.shape, dtype=float)
                X_indptr = X_indexed.indptr
                X_indices = X_indexed.indices
                X_data = X_indexed.data
                for row_id in range(X_indexed.shape[0]):
                    # Find KNNs row-by-row
                    row_start, row_end = X_indptr[row_id], X_indptr[row_id + 1]
                    row_data = X_data[row_start:row_end]
                    row_indices = X_indices[row_start:row_end]
                    if len(row_data) < self._n_neighbors:
                        raise ValueError(
                            "Some rows contain fewer than n_neighbors distances!"
                        )
                    # argpartition selects the k smallest in O(d) vs O(d·log d) for argsort.
                    # Partition at k - 1 so a row with exactly k distances is valid.
                    row_nn_data_indices = np.argpartition(
                        row_data, self._n_neighbors - 1
                    )[: self._n_neighbors]
                    row_nn_data_indices = row_nn_data_indices[
                        np.argsort(row_data[row_nn_data_indices])
                    ]
                    self._knn_indices[row_id] = row_indices[row_nn_data_indices]
                    self._knn_dists[row_id] = row_data[row_nn_data_indices]
            else:
                self._knn_indices = self.knn_indices
                self._knn_dists = self.knn_dists
            # Disconnect any vertices farther apart than _disconnection_distance
            disconnected_index = self._knn_dists >= self._disconnection_distance
            edges_removed = disconnected_index.sum()
            if edges_removed:
                if self.knn_dists is not None:
                    # Pruning must not change caller-owned precomputed neighbors.
                    self._knn_indices = self._knn_indices.copy()
                    self._knn_dists = self._knn_dists.copy()
                self._knn_indices[disconnected_index] = -1
                self._knn_dists[disconnected_index] = np.inf

            (
                self.graph_,
                self._sigmas,
                self._rhos,
                self.graph_dists_,
            ) = fuzzy_simplicial_set(
                X_indexed,
                self._n_neighbors,
                random_state,
                "precomputed",
                self._metric_kwds,
                self._knn_indices,
                self._knn_dists,
                self.angular_rp_forest,
                self.set_op_mix_ratio,
                self.local_connectivity,
                True,
                self.verbose,
                self.densmap or self.output_dens,
                compatibility_layout=self._compatibility_layout,
            )
            # Report the number of vertices with degree 0 in our our umap.graph_
            # This ensures that they were properly disconnected.
            vertices_disconnected = np.sum(
                np.array(self.graph_.sum(axis=1)).flatten() == 0
            )
            raise_disconnected_warning(
                edges_removed,
                vertices_disconnected,
                self._disconnection_distance,
                self._raw_data.shape[0],
                verbose=self.verbose,
            )
        # Handle small cases efficiently by computing all distances
        elif X_indexed.shape[0] < 4096 and not self.force_approximation_algorithm:
            self._small_data = True
            try:
                # sklearn pairwise_distances fails for callable metric on sparse data
                _m = self.metric if self._sparse_data else self._input_distance_func
                dmat = dist.numba_aware_pairwise_distances(
                    X_indexed, metric=_m, **self._metric_kwds
                )
            except (ValueError, TypeError) as e:
                # metric is numba.jit'd or not supported by sklearn,
                # fallback to pairwise special

                if self._sparse_data:
                    # Get a fresh metric since we are casting to dense
                    if not callable(self.metric):
                        _m = dist.named_distances[self.metric]
                        dmat = dist.pairwise_special_metric(
                            X_indexed.toarray(),
                            metric=_m,
                            kwds=self._metric_kwds,
                            ensure_all_finite=ensure_all_finite,
                        )
                    else:
                        dmat = dist.pairwise_special_metric(
                            X_indexed,
                            metric=self._input_distance_func,
                            kwds=self._metric_kwds,
                            ensure_all_finite=ensure_all_finite,
                        )
                else:
                    dmat = dist.pairwise_special_metric(
                        X_indexed,
                        metric=self._input_distance_func,
                        kwds=self._metric_kwds,
                        ensure_all_finite=ensure_all_finite,
                    )
            # set any values greater than disconnection_distance to be np.inf.
            # This will have no effect when _disconnection_distance is not set since it defaults to np.inf.
            # The default (inf) makes the comparison an all-False no-op, so skip
            # the two N x N boolean temporaries entirely; otherwise compute the
            # mask once and reuse it for both the count and the in-place fill.
            if np.isfinite(self._disconnection_distance):
                disconnected_mask = dmat >= self._disconnection_distance
                edges_removed = disconnected_mask.sum()
                if edges_removed:
                    # A precomputed distance matrix may be caller-owned or read-only.
                    if self.metric == "precomputed":
                        dmat = dmat.copy()
                    dmat[disconnected_mask] = np.inf
            else:
                edges_removed = 0
            (
                self.graph_,
                self._sigmas,
                self._rhos,
                self.graph_dists_,
            ) = fuzzy_simplicial_set(
                dmat,
                self._n_neighbors,
                random_state,
                "precomputed",
                self._metric_kwds,
                None,
                None,
                self.angular_rp_forest,
                self.set_op_mix_ratio,
                self.local_connectivity,
                True,
                self.verbose,
                self.densmap or self.output_dens,
                compatibility_layout=self._compatibility_layout,
            )
            # Report the number of vertices with degree 0 in our umap.graph_
            # This ensures that they were properly disconnected.
            vertices_disconnected = np.sum(
                np.array(self.graph_.sum(axis=1)).flatten() == 0
            )
            raise_disconnected_warning(
                edges_removed,
                vertices_disconnected,
                self._disconnection_distance,
                self._raw_data.shape[0],
                verbose=self.verbose,
            )
        else:
            # Standard case
            self._small_data = False
            nn_metric = self._nn_metric()
            if self.knn_dists is None:
                (
                    self._knn_indices,
                    self._knn_dists,
                    self._knn_search_index,
                ) = nearest_neighbors(
                    X_indexed,
                    self._n_neighbors,
                    nn_metric,
                    self._metric_kwds,
                    self.angular_rp_forest,
                    random_state,
                    self.low_memory,
                    use_pynndescent=True,
                    n_jobs=1 if self._seeded_fft() else self.n_jobs,
                    verbose=self.verbose,
                    compatibility_layout=self._compatibility_layout,
                    nearest_neighbor_backend=self.nearest_neighbor_backend,
                )
            else:
                self._knn_indices = self.knn_indices
                self._knn_dists = self.knn_dists
                self._knn_search_index = self.knn_search_index
            # Disconnect any vertices farther apart than _disconnection_distance
            disconnected_index = self._knn_dists >= self._disconnection_distance
            edges_removed = disconnected_index.sum()
            if edges_removed:
                if self.knn_dists is not None:
                    # Pruning must not change caller-owned precomputed neighbors.
                    self._knn_indices = self._knn_indices.copy()
                    self._knn_dists = self._knn_dists.copy()
                self._knn_indices[disconnected_index] = -1
                self._knn_dists[disconnected_index] = np.inf

            (
                self.graph_,
                self._sigmas,
                self._rhos,
                self.graph_dists_,
            ) = fuzzy_simplicial_set(
                X_indexed,
                self._n_neighbors,
                random_state,
                nn_metric,
                self._metric_kwds,
                self._knn_indices,
                self._knn_dists,
                self.angular_rp_forest,
                self.set_op_mix_ratio,
                self.local_connectivity,
                True,
                self.verbose,
                self.densmap or self.output_dens,
                compatibility_layout=self._compatibility_layout,
            )
            # Report the number of vertices with degree 0 in our umap.graph_
            # This ensures that they were properly disconnected.
            vertices_disconnected = np.sum(
                np.array(self.graph_.sum(axis=1)).flatten() == 0
            )
            raise_disconnected_warning(
                edges_removed,
                vertices_disconnected,
                self._disconnection_distance,
                self._raw_data.shape[0],
                verbose=self.verbose,
            )

        # Currently not checking if any duplicate points have differing labels
        # Might be worth throwing a warning...
        if y is not None:
            len_X = len(X) if not self._sparse_data else X.shape[0]
            if len_X != len(y):
                raise ValueError(
                    "Length of x = {len_x}, length of y = {len_y}, while it must be equal.".format(
                        len_x=len_X, len_y=len(y)
                    )
                )
            if self.target_metric == "string":
                y_ = y[index] if self._data_was_uniqued else y
            else:
                y_full = check_array(
                    y, ensure_2d=False, ensure_all_finite=ensure_all_finite
                )
                if y_full.dtype == object:
                    # check_array converts an object array of strings to float and
                    # fails, but lets a pandas categorical of strings through as an
                    # object array that numba cannot type.
                    raise ValueError(
                        "The labels in y must be numbers, but they have the dtype "
                        "object, as a pandas categorical of strings does. Convert "
                        "them to numbers first, for example with "
                        "pandas.Categorical.codes."
                    )
                y_ = y_full[index] if self._data_was_uniqued else y_full
            if self.target_metric == "categorical":
                if self.target_weight < 1.0:
                    far_dist = 2.5 * (1.0 / (1.0 - self.target_weight))
                else:
                    far_dist = 1.0e12
                self.graph_ = discrete_metric_simplicial_set_intersection(
                    self.graph_, y_, far_dist=far_dist
                )
            elif self.target_metric in dist.DISCRETE_METRICS:
                if self.target_weight < 1.0:
                    scale = 2.5 * (1.0 / (1.0 - self.target_weight))
                else:
                    scale = 1.0e12
                # self.graph_ = discrete_metric_simplicial_set_intersection(
                #     self.graph_,
                #     y_,
                #     metric=self.target_metric,
                #     metric_kws=self.target_metric_kwds,
                #     metric_scale=scale
                # )

                metric_kws = dist.get_discrete_params(y_, self.target_metric)

                self.graph_ = discrete_metric_simplicial_set_intersection(
                    self.graph_,
                    y_,
                    metric=self.target_metric,
                    metric_kws=metric_kws,
                    metric_scale=scale,
                )
            else:
                if len(y_.shape) == 1:
                    y_ = y_.reshape(-1, 1)
                if self.target_n_neighbors == -1:
                    target_n_neighbors = self._n_neighbors
                else:
                    target_n_neighbors = self.target_n_neighbors

                # Handle the small case as precomputed as before
                _check_metric_kwds_shape(
                    self.target_metric,
                    self._target_metric_kwds,
                    y_.shape[1],
                    "target_metric_kwds",
                )
                if y_.shape[0] < 4096:
                    try:
                        # Deferred: sklearn.metrics is costly to import.
                        from sklearn.metrics import pairwise_distances

                        ydmat = pairwise_distances(
                            y_, metric=self.target_metric, **self._target_metric_kwds
                        )
                    except (TypeError, ValueError):
                        ydmat = dist.pairwise_special_metric(
                            y_,
                            metric=self.target_metric,
                            kwds=self._target_metric_kwds,
                            ensure_all_finite=ensure_all_finite,
                        )

                    (
                        target_graph,
                        target_sigmas,
                        target_rhos,
                    ) = fuzzy_simplicial_set(
                        ydmat,
                        target_n_neighbors,
                        random_state,
                        "precomputed",
                        self._target_metric_kwds,
                        None,
                        None,
                        False,
                        1.0,
                        1.0,
                        False,
                        compatibility_layout=self._compatibility_layout,
                    )
                else:
                    # Standard case
                    (
                        target_graph,
                        target_sigmas,
                        target_rhos,
                    ) = fuzzy_simplicial_set(
                        y_,
                        target_n_neighbors,
                        random_state,
                        self.target_metric,
                        self._target_metric_kwds,
                        None,
                        None,
                        False,
                        1.0,
                        1.0,
                        False,
                        compatibility_layout=self._compatibility_layout,
                        n_jobs=1 if self._seeded_fft() else -1,
                    )
                # product = self.graph_.multiply(target_graph)
                # # self.graph_ = 0.99 * product + 0.01 * (self.graph_ +
                # #                                        target_graph -
                # #                                        product)
                # self.graph_ = product
                self.graph_ = general_simplicial_set_intersection(
                    self.graph_, target_graph, self.target_weight
                )
                self.graph_ = reset_local_connectivity(self.graph_)
            self._supervised = True
        else:
            self._supervised = False

        if self.densmap or self.output_dens:
            self._densmap_kwds["graph_dists"] = self.graph_dists_

        if self.verbose:
            print(ts(), "Construct embedding")

        if self.transform_mode == "embedding":
            epochs = (
                self.n_epochs_list if self.n_epochs_list is not None else self.n_epochs
            )
            embedding_unique, aux_data = self._fit_embed_data(
                X_indexed,  # Use processed data directly
                epochs,
                init,
                random_state,
                **kwargs,
            )

            if self.n_epochs_list is not None:
                if "embedding_list" not in aux_data:
                    raise KeyError(
                        "No list of embedding were found in 'aux_data'. "
                        "It is likely the layout optimization function "
                        "doesn't support the list of int for 'n_epochs'."
                    )
                else:
                    # Only apply inverse mapping if data was actually uniqued
                    if self._data_was_uniqued:
                        self.embedding_list_ = [
                            e[inverse] for e in aux_data["embedding_list"]
                        ]
                    else:
                        self.embedding_list_ = aux_data["embedding_list"]

            # Assign any points that are fully disconnected from our manifold(s) to have embedding
            # coordinates of np.nan.  These will be filtered by our plotting functions automatically.
            # They also prevent users from being deceived a distance query to one of these points.
            # Might be worth moving this into simplicial_set_embedding or _fit_embed_data
            disconnected_vertices = np.array(self.graph_.sum(axis=1)).flatten() == 0
            if len(disconnected_vertices) > 0:
                embedding_unique[disconnected_vertices] = np.full(
                    self.n_components, np.nan
                )

            # Only apply inverse mapping if data was actually uniqued
            if self._data_was_uniqued:
                self.embedding_ = embedding_unique[inverse]
                if self.output_dens:
                    self.rad_orig_ = aux_data["rad_orig"][inverse]
                    self.rad_emb_ = aux_data["rad_emb"][inverse]
            else:
                self.embedding_ = embedding_unique
                if self.output_dens:
                    self.rad_orig_ = aux_data["rad_orig"]
                    self.rad_emb_ = aux_data["rad_emb"]

        if self.verbose:
            print(ts() + " Finished embedding")

    def _fit_embed_data(self, X, n_epochs, init, random_state, **kwargs):
        """A method wrapper for simplicial_set_embedding that can be
        replaced by subclasses. Arbitrary keyword arguments can be passed
        through .fit() and .fit_transform().
        """
        if self.umato:
            from umap.umato import umato_fit_embed_data

            return umato_fit_embed_data(
                self, X, n_epochs, init, random_state, **self._layout_kwds(), **kwargs
            )
        embedding, aux_data = simplicial_set_embedding(
            X,
            self.graph_,
            self.n_components,
            self._initial_alpha,
            self._a,
            self._b,
            self.repulsion_strength,
            self.negative_sample_rate,
            n_epochs,
            init,
            random_state,
            self._input_distance_func,
            self._metric_kwds,
            self.densmap,
            self._densmap_kwds,
            self.output_dens,
            self._output_distance_func,
            self._output_metric_kwds,
            self.output_metric in ("euclidean", "l2"),
            self.random_state is None,
            self.verbose,
            tqdm_kwds=self.tqdm_kwds,
            **self._layout_kwds(),
        )
        if "fft_stats" in aux_data:
            self.fft_stats_ = aux_data["fft_stats"]
        return embedding, aux_data

    def _layout_kwds(self):
        """Layout options forwarded to ``simplicial_set_embedding``."""
        return dict(
            compatibility_layout=self._compatibility_layout,
            optimizer=self._optimizer,
            repulsion_method=self.repulsion_method,
            fft_interpolation=self.fft_interpolation,
            fft_grid_spacing=self.fft_grid_spacing,
            negative_selection_range=self.negative_selection_range,
            negative_sample_scale=self.negative_sample_scale,
            exclude_graph_neighbors=self.exclude_graph_neighbors,
            negative_sample_scale_adaptation_samples=(
                self.negative_sample_scale_adaptation_samples
            ),
            recursive_coarsening_ratio=self.recursive_coarsening_ratio,
            coarse_layout_weights=self.coarse_layout_weights,
            coarsen_on_layout_weights=self.coarsen_on_layout_weights,
            init_rescale=self.init_rescale,
            init_scale_factor=self.init_scale_factor,
            recursive_init_kwds=self.recursive_init_kwds,
        )

    def fit_transform(self, X, y=None, ensure_all_finite=True, **kwargs):
        """Fit X into an embedded space and return that transformed
        output.

        Parameters
        ----------
        X : array, shape (n_samples, n_features) or (n_samples, n_samples)
            If the metric is 'precomputed' X must be a square distance
            matrix. Otherwise it contains a sample per row.

        y : array, shape (n_samples)
            A target array for supervised dimension reduction. How this is
            handled is determined by parameters UMAP was instantiated with.
            The relevant attributes are ``target_metric`` and
            ``target_metric_kwds``.

        ensure_all_finite : Whether to raise an error on np.inf, np.nan, pd.NA in array.
            The possibilities are: - True: Force all values of array to be finite.
                                   - False: accepts np.inf, np.nan, pd.NA in array.
                                   - 'allow-nan': accepts only np.nan and pd.NA values in array.
                                     Values cannot be infinite.

        **kwargs : Any additional keyword arguments are passed to _fit_embed_data.

        Returns
        -------
        X_new : array, shape (n_samples, n_components)
            Embedding of the training data in low-dimensional space.

        or a tuple (X_new, r_orig, r_emb) if ``output_dens`` flag is set,
        which additionally includes:

        r_orig: array, shape (n_samples)
            Local radii of data points in the original data space (log-transformed).

        r_emb: array, shape (n_samples)
            Local radii of data points in the embedding (log-transformed).
        """
        _input_dtype = getattr(X, "dtype", None)
        self.fit(X, y, ensure_all_finite, **kwargs)
        return self._fit_transform_output(_input_dtype)

    def _fit_transform_output(self, _input_dtype):
        """Return the requested fitted output in the input floating-point dtype."""
        if self.transform_mode == "embedding":
            embedding = self.embedding_
            if _input_dtype is not None and np.issubdtype(_input_dtype, np.floating):
                embedding = embedding.astype(_input_dtype, copy=False)
            if self.output_dens:
                return embedding, self.rad_orig_, self.rad_emb_
            else:
                return embedding
        elif self.transform_mode == "graph":
            return self.graph_
        else:
            raise ValueError(
                "Unrecognized transform mode {}; should be one of 'embedding' or 'graph'".format(
                    self.transform_mode
                )
            )

    def _graph_row_indices(self):
        """Select one input row per vertex in graph and search-index order."""
        if not getattr(self, "_data_was_uniqued", False):
            return slice(None)
        if not hasattr(self, "_unique_index_"):  # Older fitted models
            return np.unique(np.ravel(self._unique_inverse_), return_index=True)[1]
        return self._unique_index_

    def transform(self, X, ensure_all_finite=True):
        """Transform X into the existing embedded space and return that
        transformed output.

        Parameters
        ----------
        X : array, shape (n_samples, n_features)
            New data to be transformed.

        ensure_all_finite : Whether to raise an error on np.inf, np.nan, pd.NA in array.
            The possibilities are: - True: Force all values of array to be finite.
                                   - False: accepts np.inf, np.nan, pd.NA in array.
                                   - 'allow-nan': accepts only np.nan and pd.NA values in array.
                                     Values cannot be infinite.

        Returns
        -------
        X_new : array, shape (n_samples, n_components)
            Embedding of the new data in low-dimensional space.
        """
        _input_dtype = getattr(X, "dtype", None)
        # If we fit just a single instance then error
        if self._raw_data.shape[0] == 1 or self.graph_.shape[0] == 1:
            raise ValueError(
                "Transform unavailable when model was fit with only a single data sample."
            )
        # If we just have the original input then short circuit things
        if self.metric in ("bit_hamming", "bit_jaccard"):
            X = check_array(
                X, dtype=np.uint8, order="C", ensure_all_finite=ensure_all_finite
            )
        else:
            X = _check_float32_input(X, ensure_all_finite)
            if scipy.sparse.issparse(X):
                # The sparse code expects a csr_matrix, not a csr_array
                X = scipy.sparse.csr_matrix(X)
        # Match the sparsity of the data the model was fit on; the distance
        # computations below assume both have the same format
        if self.metric != "precomputed":
            if self._sparse_data and not scipy.sparse.issparse(X):
                X = scipy.sparse.csr_matrix(X)
            elif not self._sparse_data and scipy.sparse.issparse(X):
                X = X.toarray()
            if X.shape[1] != self._raw_data.shape[1]:
                raise ValueError(
                    f"X has {X.shape[1]} features, but this UMAP model was fit on "
                    f"data with {self._raw_data.shape[1]} features."
                )
                
        if getattr(self, "_input_hash_algorithm", None) == _INPUT_HASH_ALGORITHM:
            x_hash = _input_data_hash(X, self.n_jobs)
        else:
            x_hash = joblib.hash(X)
            
        if x_hash == self._input_hash:
            if self.transform_mode == "embedding":
                embedding = self.embedding_
                if _input_dtype is not None and np.issubdtype(
                    _input_dtype, np.floating
                ):
                    embedding = embedding.astype(_input_dtype, copy=False)
                return embedding
            elif self.transform_mode == "graph":
                return self.graph_
            else:
                raise ValueError(
                    "Unrecognized transform mode {}; should be one of 'embedding' or 'graph'".format(
                        self.transform_mode
                    )
                )
        if self.densmap:
            raise NotImplementedError(
                "Transforming data into an existing embedding not supported for densMAP."
            )
        if self.umato:
            raise NotImplementedError(
                "Transforming data into an existing embedding not supported for UMATO."
            )

        # #848: knn_search_index is allowed to be None if not transforming new data,
        # so now we must validate that if it exists it is not None.
        # #1194: a precomputed metric never has a search index (nearest_neighbors
        # returns None for it), and the precomputed branch below does not need
        # one, so only enforce this for the metrics that query the index.
        if (
            self.metric != "precomputed"
            and hasattr(self, "_knn_search_index")
            and self._knn_search_index is None
        ):
            raise NotImplementedError(
                "No search index available: transforming data"
                " into an existing embedding is not supported"
            )

        # Neighbor IDs address graph vertices. Only the public embedding and
        # training data are expanded back into the original sample order.
        reference_rows = self._graph_row_indices()
        n_reference = self.graph_.shape[0]
        random_state = check_random_state(self.transform_seed)
        rng_state = random_state.randint(INT32_MIN, INT32_MAX, 3).astype(np.int64)

        if self.metric == "precomputed":
            warn(
                "Transforming new data with precomputed metric. "
                "We are assuming the input data is a matrix of distances from the new points "
                "to the points in the training set. If the input matrix is sparse, it should "
                "contain distances from the new points to their nearest neighbours "
                "or approximate nearest neighbours in the training set."
            )
            if X.shape[1] != n_reference:
                raise ValueError("Expected one distance per training sample")
            if scipy.sparse.issparse(X):
                indices = np.full(
                    (X.shape[0], self._n_neighbors), dtype=np.int32, fill_value=-1
                )
                dists = np.full_like(indices, dtype=np.float32, fill_value=-1)
                # X is CSR (check_array(accept_sparse="csr")), so slice its backing
                # arrays directly instead of materializing a temporary matrix per row.
                X_indptr, X_indices, X_data = X.indptr, X.indices, X.data
                for i in range(X.shape[0]):
                    row_start, row_end = X_indptr[i], X_indptr[i + 1]
                    row_data = X_data[row_start:row_end]
                    row_indices = X_indices[row_start:row_end]
                    if len(row_data) < self._n_neighbors:
                        raise ValueError(
                            f"Need at least n_neighbors ({self.n_neighbors}) distances for each row!"
                        )
                    row_nn_data_indices = np.argpartition(
                        row_data, self._n_neighbors - 1
                    )[: self._n_neighbors]
                    row_nn_data_indices = row_nn_data_indices[
                        np.argsort(row_data[row_nn_data_indices])
                    ]
                    indices[i] = row_indices[row_nn_data_indices]
                    dists[i] = row_data[row_nn_data_indices]
            else:
                indices = np.argpartition(X, self._n_neighbors, axis=1)[
                    :, : self._n_neighbors
                ]
                dists = np.take_along_axis(X, indices, axis=1)
                sorted_idx = np.argsort(dists, axis=1)
                indices = np.take_along_axis(indices, sorted_idx, axis=1).astype(
                    np.int32
                )
                dists = np.take_along_axis(dists, sorted_idx, axis=1)
            if np.min(indices) < 0 or np.min(dists) < 0:
                raise ValueError(
                    "Precomputed distances and indices must be nonnegative"
                )
        elif self._small_data:
            fit_data = self._raw_data[reference_rows]
            try:
                # sklearn pairwise_distances fails for callable metric on sparse data
                _m = self.metric if self._sparse_data else self._input_distance_func
                dmat = dist.numba_aware_pairwise_distances(
                    X, metric=_m, Y=fit_data, **self._metric_kwds
                )
            except (TypeError, ValueError):
                # metric is numba.jit'd or not supported by sklearn,
                # fallback to pairwise special
                if self._sparse_data:
                    # Get a fresh metric since we are casting to dense
                    if not callable(self.metric):
                        _m = dist.named_distances[self.metric]
                        dmat = dist.pairwise_special_metric(
                            X.toarray(),
                            fit_data.toarray(),
                            metric=_m,
                            kwds=self._metric_kwds,
                            ensure_all_finite=ensure_all_finite,
                        )
                    else:
                        dmat = dist.pairwise_special_metric(
                            X,
                            fit_data,
                            metric=self._input_distance_func,
                            kwds=self._metric_kwds,
                            ensure_all_finite=ensure_all_finite,
                        )
                else:
                    dmat = dist.pairwise_special_metric(
                        X,
                        fit_data,
                        metric=self._input_distance_func,
                        kwds=self._metric_kwds,
                        ensure_all_finite=ensure_all_finite,
                    )
            # Select the k nearest in row-blocks so the argpartition index
            # temporary is (block x N) rather than a full (M x N) int64 array
            # kept alive by the [:, :k] view. Per-row results are identical to
            # the full-matrix argpartition/argsort (rows are independent).
            k = self._n_neighbors
            n_t = dmat.shape[0]
            indices = np.empty((n_t, k), dtype=np.int64)
            dists = np.empty((n_t, k), dtype=dmat.dtype)
            block = 1024
            for s in range(0, n_t, block):
                e = min(s + block, n_t)
                d_block = dmat[s:e]
                part = np.argpartition(d_block, k, axis=1)[:, :k]
                r = np.arange(e - s)[:, None]
                bd = d_block[r, part]
                order = np.argsort(bd, axis=1)
                indices[s:e] = part[r, order]
                dists[s:e] = bd[r, order]
        else:
            epsilon = 0.24 if self._knn_search_index._angular_trees else 0.12
            indices, dists = self._knn_search_index.query(
                X, self._n_neighbors, epsilon=epsilon
            )

        _check_knn_arrays(indices, dists)
        _validate_knn_indices(indices, n_reference, n_rows=X.shape[0])
        if indices.dtype.kind == "u":
            indices = indices.astype(np.int64)
        dists = dists.astype(np.float32, order="C")
        # Exclude disconnected neighbors from the graph and bandwidth calculation.
        disconnected = dists >= self._disconnection_distance
        indices[disconnected] = -1
        dists[disconnected] = np.inf
        adjusted_local_connectivity = max(0.0, self.local_connectivity - 1.0)
        sigmas, rhos = smooth_knn_dist(
            dists,
            float(self._n_neighbors),
            local_connectivity=float(adjusted_local_connectivity),
            compatibility_layout=self._compatibility_layout,
        )

        rows, cols, vals, dists = compute_membership_strengths(
            indices, dists, sigmas, rhos, bipartite=True
        )

        graph = scipy.sparse.coo_matrix(
            (vals, (rows, cols)), shape=(X.shape[0], n_reference)
        )

        if self.transform_mode == "graph":
            return graph

        fit_embedding = self.embedding_[reference_rows]
        csr_graph = graph.tocsr()
        csr_graph.eliminate_zeros()
        embedding = init_graph_transform(csr_graph, fit_embedding)

        if self.n_epochs is None:
            # For smaller datasets we can use more epochs
            if graph.shape[0] <= 10000:
                n_epochs = 100
            else:
                n_epochs = 30
        else:
            # n_epochs may be a list of epochs at which to save intermediate
            # embeddings; only the largest value matters here.
            n_epochs = int(np.max(self.n_epochs) // 3.0)

        if n_epochs == 0:
            # Small explicit budgets can leave no transform optimization steps.
            if _input_dtype is not None and np.issubdtype(_input_dtype, np.floating):
                embedding = embedding.astype(_input_dtype, copy=False)
            return embedding

        if graph.nnz:
            graph.data[graph.data < (graph.data.max() / float(n_epochs))] = 0.0
        graph.eliminate_zeros()

        # Modern optimizers traverse CSR entries and require one schedule value
        # per entry. Rebuild after pruning so the CSR graph cannot retain edges
        # that no longer exist in ``graph.data``.
        csr_graph = graph.tocsr()
        csr_graph.eliminate_zeros()
        csr_graph.sort_indices()
        if self._optimizer == "compatibility":
            epochs_per_sample = make_epochs_per_sample(graph.data, n_epochs)
        else:
            epochs_per_sample = make_epochs_per_sample(csr_graph.data, n_epochs)

        head = graph.row
        tail = graph.col
        weight = graph.data

        # optimize_layout = make_optimize_layout(
        #     self._output_distance_func,
        #     tuple(self.output_metric_kwds.values()),
        # )

        if self.output_metric == "euclidean":
            if self._optimizer == "compatibility":
                embedding = optimize_layout_euclidean(
                    embedding,
                    fit_embedding.astype(np.float32, copy=True),  # Fixes #179 & #217,
                    head,
                    tail,
                    n_epochs,
                    graph.shape[1],
                    epochs_per_sample,
                    self._a,
                    self._b,
                    rng_state,
                    self.repulsion_strength,
                    self._initial_alpha / 4.0,
                    self.negative_sample_rate,
                    self.random_state is None,
                    verbose=self.verbose,
                    tqdm_kwds=self.tqdm_kwds,
                    optimizer="compatibility",
                )
            else:
                if self.verbose:
                    print(ts(), "Using layout optimizer", self._optimizer)
                embedding = optimize_layout_euclidean(
                    embedding,
                    fit_embedding.astype(np.float32, copy=True),  # Fixes #179 & #217,
                    None,
                    None,
                    n_epochs,
                    graph.shape[1],
                    epochs_per_sample,
                    self._a,
                    self._b,
                    rng_state,
                    self.repulsion_strength,
                    self._initial_alpha / 4.0,
                    self.negative_sample_rate,
                    parallel=self.random_state is None,
                    verbose=self.verbose,
                    tqdm_kwds=self.tqdm_kwds,
                    optimizer=self._optimizer,
                    random_state=random_state,
                    csr_indptr=csr_graph.indptr,
                    csr_indices=csr_graph.indices,
                    csr_data=csr_graph.data,
                    good_initialization=False,
                    move_other=False,
                    densmap_kwds=self._densmap_kwds if self.densmap else None,
                    densmap=self.densmap,
                    negative_selection_range=self.negative_selection_range,
                    negative_sample_scale=self.negative_sample_scale,
                    exclude_graph_neighbors=self.exclude_graph_neighbors,
                    negative_sample_scale_adaptation_samples=(
                        self.negative_sample_scale_adaptation_samples
                    ),
                )
        else:
            if self._optimizer == "compatibility":
                embedding = optimize_layout_generic(
                    embedding,
                    fit_embedding.astype(np.float32, copy=True),  # Fixes #179 & #217
                    head,
                    tail,
                    n_epochs,
                    graph.shape[1],
                    epochs_per_sample,
                    self._a,
                    self._b,
                    rng_state,
                    self.repulsion_strength,
                    self._initial_alpha / 4.0,
                    self.negative_sample_rate,
                    self._output_distance_func,
                    tuple(self._output_metric_kwds.values()),
                    verbose=self.verbose,
                    tqdm_kwds=self.tqdm_kwds,
                    optimizer="compatibility",
                )
            else:
                if self.verbose:
                    print(ts(), "Using layout optimizer", self._optimizer)
                embedding = optimize_layout_generic(
                    embedding,
                    fit_embedding.astype(np.float32, copy=True),  # Fixes #179 & #217
                    None,
                    None,
                    n_epochs,
                    graph.shape[1],
                    epochs_per_sample,
                    self._a,
                    self._b,
                    rng_state,
                    self.repulsion_strength,
                    self._initial_alpha / 4.0,
                    self.negative_sample_rate,
                    self._output_distance_func,
                    tuple(self._output_metric_kwds.values()),
                    verbose=self.verbose,
                    tqdm_kwds=self.tqdm_kwds,
                    optimizer=self._optimizer,
                    random_state=random_state,
                    csr_indptr=csr_graph.indptr,
                    csr_indices=csr_graph.indices,
                    good_initialization=False,
                    move_other=False,
                    negative_selection_range=self.negative_selection_range,
                )

        if _input_dtype is not None and np.issubdtype(_input_dtype, np.floating):
            embedding = embedding.astype(_input_dtype, copy=False)
        return embedding

    def inverse_transform(self, X):
        """Transform X in the existing embedded space back into the input
        data space and return that transformed output.

        Parameters
        ----------
        X : array, shape (n_samples, n_components)
            New points to be inverse transformed.
        Returns
        -------
        X_new : array, shape (n_samples, n_features)
            Generated data points new data in data space.
        """

        if self._sparse_data:
            raise ValueError("Inverse transform not available for sparse input.")
        elif self._inverse_distance_func is None:
            raise ValueError("Inverse transform not available for given metric.")
        elif self.densmap:
            raise ValueError("Inverse transform not available for densMAP.")
        elif self.umato:
            raise ValueError("Inverse transform not available for UMATO.")
        elif self.n_components >= 8:
            warn(
                "Inverse transform works best with low dimensional embeddings."
                " Results may be poor, or this approach to inverse transform"
                " may fail altogether! If you need a high dimensional latent"
                " space and inverse transform operations consider using an"
                " autoencoder."
            )
        elif self.transform_mode == "graph":
            raise ValueError(
                "Inverse transform not available for transform_mode = 'graph'"
            )

        X = check_array(X, dtype=np.float32, order="C")
        if X.shape[1] != self.embedding_.shape[1]:
            raise ValueError(
                "Inverse transform input must have the same number of dimensions "
                "as the fitted embedding."
            )
        random_state = check_random_state(self.transform_seed)
        rng_state = random_state.randint(INT32_MIN, INT32_MAX, 3).astype(np.int64)

        reference_rows = self._graph_row_indices()
        fit_embedding = self.embedding_[reference_rows]
        fit_data = self._raw_data[reference_rows]

        # build Delaunay complex (Does this not assume a roughly euclidean output metric)?
        deltri = scipy.spatial.Delaunay(
            fit_embedding, incremental=True, qhull_options="QJ"
        )
        simplex_indices = deltri.find_simplex(X)
        outside_hull = simplex_indices < 0
        start_vertices = np.empty(X.shape[0], dtype=np.int32)
        start_vertices[~outside_hull] = deltri.simplices[
            simplex_indices[~outside_hull], 0
        ]
        if np.any(outside_hull):
            # ``find_simplex`` returns -1 outside the convex hull. Indexing the
            # simplices array with that value silently selected an unrelated
            # final simplex. Use the nearest embedded vertex as a deterministic
            # extrapolation seed instead.
            embedding = fit_embedding.astype(np.float32, copy=False)
            for query_index in np.flatnonzero(outside_hull):
                displacement = embedding - X[query_index]
                start_vertices[query_index] = np.argmin(
                    np.sum(displacement * displacement, axis=1)
                )
            warn(
                f"{np.sum(outside_hull)} inverse-transform point(s) lie outside "
                "the embedding convex hull; using nearest-vertex extrapolation."
            )
        n_embed = fit_embedding.shape[0]
        simplices = deltri.simplices
        k = simplices.shape[1]
        n_s = simplices.shape[0]
        # All (vertex_a, vertex_b) pairs within each simplex — k² pairs × n_simplices
        rows = np.empty(n_s * k * k, dtype=np.int32)
        cols = np.empty(n_s * k * k, dtype=np.int32)
        for a in range(k):
            for b in range(k):
                off = (a * k + b) * n_s
                rows[off : off + n_s] = simplices[:, a]
                cols[off : off + n_s] = simplices[:, b]
        adjmat = scipy.sparse.csr_matrix(
            (np.ones(n_s * k * k, dtype=np.int8), (rows, cols)),
            shape=(n_embed, n_embed),
        )

        min_vertices = min(fit_data.shape[-1], fit_data.shape[0])

        neighborhood = [
            breadth_first_search(adjmat, vertex, min_vertices=min_vertices)
            for vertex in start_vertices
        ]
        if callable(self.output_metric):
            # need to create another numba.jit-able wrapper for callable
            # output_metrics that return a tuple (already checked that it does
            # during param validation in `fit` method)
            _out_m = self.output_metric

            @numba.njit(fastmath=FASTMATH_FLAGS)
            def _output_dist_only(x, y, *kwds):
                return _out_m(x, y, *kwds)[0]

            dist_only_func = _output_dist_only
        elif self.output_metric in dist.named_distances.keys():
            dist_only_func = dist.named_distances[self.output_metric]
        else:
            # shouldn't really ever get here because of checks already performed,
            # but works as a failsafe in case attr was altered manually after fitting
            raise ValueError(
                "Unrecognized output metric: {}".format(self.output_metric)
            )

        dist_args = tuple(self._output_metric_kwds.values())
        distances = [
            np.array(
                [
                    dist_only_func(X[i], fit_embedding[nb], *dist_args)
                    for nb in neighborhood[i]
                ]
            )
            for i in range(X.shape[0])
        ]
        idx = np.array([np.argsort(e)[:min_vertices] for e in distances])

        dists_output_space = np.array(
            [distances[i][idx[i]] for i in range(len(distances))]
        )
        indices = np.array([neighborhood[i][idx[i]] for i in range(len(neighborhood))])

        rows, cols, distances = np.array(
            [
                [i, indices[i, j], dists_output_space[i, j]]
                for i in range(indices.shape[0])
                for j in range(min_vertices)
            ]
        ).T

        # calculate membership strength of each edge
        weights = 1 / (1 + self._a * distances ** (2 * self._b))

        # compute 1-skeleton
        # convert 1-skeleton into coo_matrix adjacency matrix
        graph = scipy.sparse.coo_matrix(
            (weights, (rows, cols)), shape=(X.shape[0], fit_data.shape[0])
        )

        # That lets us do fancy unpacking by reshaping the csr matrix indices
        # and data. Doing so relies on the constant degree assumption!
        # csr_graph = graph.tocsr()
        csr_graph = normalize(graph.tocsr(), norm="l1")
        inds = csr_graph.indices.reshape(X.shape[0], min_vertices)
        weights = csr_graph.data.reshape(X.shape[0], min_vertices)
        inv_transformed_points = init_transform(inds, weights, fit_data)

        if self.n_epochs is None:
            # For smaller datasets we can use more epochs
            if graph.shape[0] <= 10000:
                n_epochs = 100
            else:
                n_epochs = 30
        else:
            # n_epochs may be a list of epochs at which to save intermediate
            # embeddings; only the largest value matters here.
            n_epochs = int(np.max(self.n_epochs) // 3.0)

        # graph.data[graph.data < (graph.data.max() / float(n_epochs))] = 0.0
        # graph.eliminate_zeros()

        epochs_per_sample = make_epochs_per_sample(graph.data, n_epochs)

        head = graph.row
        tail = graph.col
        weight = graph.data

        inv_transformed_points = optimize_layout_inverse(
            inv_transformed_points,
            fit_data,
            head,
            tail,
            weight,
            self._sigmas,
            self._rhos,
            n_epochs,
            graph.shape[1],
            epochs_per_sample,
            self._a,
            self._b,
            rng_state,
            self.repulsion_strength,
            self._initial_alpha / 4.0,
            self.negative_sample_rate,
            self._inverse_distance_func,
            tuple(self._metric_kwds.values()),
            verbose=self.verbose,
            tqdm_kwds=self.tqdm_kwds,
        )

        return inv_transformed_points

    def _disconnect_update_neighbors(self, indices, distances):
        if np.isfinite(self._disconnection_distance):
            disconnected = distances >= self._disconnection_distance
            if disconnected.any():
                # Approximate search indexes can own these arrays.
                return np.where(disconnected, -1, indices), np.where(
                    disconnected, np.inf, distances
                )
        return indices, distances

    def update(self, X, ensure_all_finite=True):
        if self.metric in ("bit_hamming", "bit_jaccard"):
            X = check_array(
                X, dtype=np.uint8, order="C", ensure_all_finite=ensure_all_finite
            )
        else:
            X = _check_float32_input(X, ensure_all_finite)
            if scipy.sparse.issparse(X):
                # The sparse code expects a csr_matrix, not a csr_array
                X = scipy.sparse.csr_matrix(X)
        random_state = check_random_state(self.transform_seed)
        rng_state = random_state.randint(INT32_MIN, INT32_MAX, 3).astype(np.int64)

        if self.metric == "precomputed":
            raise ValueError("Update does not currently support precomputed metrics")
        if self._supervised:
            raise ValueError("Updating supervised models is not currently " "supported")
        if self.umato:
            raise ValueError("Updating UMATO models is not currently supported")

        if self._sparse_data:
            raw_data = scipy.sparse.vstack(
                [self._raw_data, scipy.sparse.csr_matrix(X)], format="csr"
            )
        else:
            if scipy.sparse.issparse(X):
                X = X.toarray()
            raw_data = np.vstack([self._raw_data, X])

        original_size = self.graph_.shape[0]
        if original_size == 1:
            # No neighbors or usable coordinates yet. Fit the combined data.
            self.fit(raw_data, ensure_all_finite=ensure_all_finite)
            return
        old_rows = self._graph_row_indices()
        if getattr(self, "_data_was_uniqued", False):
            # Preserve existing vertex IDs when adding new distinct samples.
            # The sorted order from unique() can change on every update.
            if self._sparse_data:
                index, inverse, _ = csr_unique(raw_data)
            else:
                _, index, inverse = np.unique(
                    raw_data, return_index=True, return_inverse=True, axis=0
                )
            inverse = np.ravel(inverse)
            added = np.flatnonzero(index >= self._raw_data.shape[0])
            order = np.concatenate((inverse[old_rows], added))
            index = index[order]
            inverse = np.argsort(order)[inverse]
            fit_data = raw_data[index]
            X = fit_data[original_size:]
        else:
            fit_data = raw_data
            inverse = slice(None)

        new_vertices = fit_data.shape[0] > original_size
        if new_vertices:
            # NNDescent.update uses the active Numba mask, even if its
            # constructor received n_jobs=1.
            with _numba_threads(1 if self._seeded_fft() else -1):
                knn_indices = self._update_graph(
                    fit_data, X, random_state, ensure_all_finite
                )
            if self.densmap or self.output_dens:
                self._densmap_kwds["graph_dists"] = self.graph_dists_

        if self.transform_mode == "embedding":
            embedding = self.embedding_[old_rows]
            if new_vertices:
                init = np.zeros(
                    (fit_data.shape[0], self.n_components), dtype=np.float32
                )
                # Isolates have NaN coordinates in the public embedding. Use
                # finite positions while centering and optimizing the layout.
                finite = np.isfinite(embedding).all(axis=1)
                if finite.any():
                    original = init[:original_size]
                    original[:] = embedding
                    if not finite.all():
                        original[~finite] = embedding[finite].mean(axis=0)
                    init_update(init, original_size, knn_indices)
                else:
                    init = "random"

                epochs = (
                    self.n_epochs_list
                    if self.n_epochs_list is not None
                    else self.n_epochs
                )
                # fit() already scopes Numba threads. An update re-enters
                # the final layout directly, including its SciPy FFT workers.
                jobs = self.n_jobs if self.repulsion_method == "weighted_fft" else -1
                with _numba_threads(jobs):
                    embedding, aux_data = self._fit_embed_data(
                        fit_data, 0 if epochs is None else epochs, init, random_state
                    )
                embedding[np.asarray(self.graph_.sum(axis=1)).ravel() == 0] = np.nan
                if self.n_epochs_list is not None:
                    self.embedding_list_ = [
                        e[inverse] for e in aux_data["embedding_list"]
                    ]
                if self.output_dens:
                    self.rad_orig_ = aux_data["rad_orig"][inverse]
                    self.rad_emb_ = aux_data["rad_emb"][inverse]
            else:
                # A batch of duplicates only expands the public arrays.
                if self.n_epochs_list is not None:
                    self.embedding_list_ = [
                        e[old_rows][inverse] for e in self.embedding_list_
                    ]
                if self.output_dens:
                    self.rad_orig_ = self.rad_orig_[old_rows][inverse]
                    self.rad_emb_ = self.rad_emb_[old_rows][inverse]
            self.embedding_ = embedding[inverse]
        else:
            self._n_features_out = self.graph_.shape[1]

        if getattr(self, "_data_was_uniqued", False):
            self._unique_index_ = index
            self._unique_inverse_ = inverse
        self._raw_data = raw_data
        self._input_hash = _input_data_hash(self._raw_data, self.n_jobs)
        self._input_hash_algorithm = _INPUT_HASH_ALGORITHM

    def _update_graph(self, fit_data, X, random_state, ensure_all_finite):
        """Extend the graph in vertex order and return neighbors for initialization."""
        if self._small_data and fit_data.shape[0] < 4096:
            try:
                # sklearn pairwise_distances fails for callable metric on sparse data
                _m = self.metric if self._sparse_data else self._input_distance_func
                dmat = dist.numba_aware_pairwise_distances(
                    fit_data, metric=_m, **self._metric_kwds
                )
            except (ValueError, TypeError):
                # metric is numba.jit'd or not supported by sklearn,
                # fallback to pairwise special

                if self._sparse_data:
                    # Get a fresh metric since we are casting to dense
                    if not callable(self.metric):
                        _m = dist.named_distances[self.metric]
                        dmat = dist.pairwise_special_metric(
                            fit_data.toarray(),
                            metric=_m,
                            kwds=self._metric_kwds,
                            ensure_all_finite=ensure_all_finite,
                        )
                    else:
                        dmat = dist.pairwise_special_metric(
                            fit_data,
                            metric=self._input_distance_func,
                            kwds=self._metric_kwds,
                            ensure_all_finite=ensure_all_finite,
                        )
                else:
                    dmat = dist.pairwise_special_metric(
                        fit_data,
                        metric=self._input_distance_func,
                        kwds=self._metric_kwds,
                        ensure_all_finite=ensure_all_finite,
                    )
            # Initialise the new points from the same neighbours the graph uses
            knn_indices, knn_dists, _ = nearest_neighbors(
                dmat,
                self._n_neighbors,
                "precomputed",
                self._metric_kwds,
                self.angular_rp_forest,
                random_state,
                verbose=self.verbose,
            )
            graph_data = dmat
            nn_metric = "precomputed"
        else:
            graph_data = fit_data
            nn_metric = self._nn_metric()
            # PyNNDescent does not support incremental updates on sparse data.
            if self._small_data or self._sparse_data:
                self._small_data = False
                (
                    self._knn_indices,
                    self._knn_dists,
                    self._knn_search_index,
                ) = nearest_neighbors(
                    fit_data,
                    self._n_neighbors,
                    nn_metric,
                    self._metric_kwds,
                    self.angular_rp_forest,
                    random_state,
                    self.low_memory,
                    use_pynndescent=True,
                    n_jobs=1 if self._seeded_fft() else self.n_jobs,
                    verbose=self.verbose,
                    compatibility_layout=self._compatibility_layout,
                    nearest_neighbor_backend=self.nearest_neighbor_backend,
                )
            else:
                if self._knn_search_index is None:
                    raise ValueError(
                        "Update requires a search index for precomputed neighbors"
                    )
                if isinstance(self._knn_search_index, NNDescent):
                    # PyNNDescent's update relies on state that prepare() builds.
                    self._knn_search_index.prepare()
                self._knn_search_index.update(X)
                (
                    self._knn_indices,
                    self._knn_dists,
                ) = self._knn_search_index.neighbor_graph
            knn_indices = self._knn_indices
            knn_dists = self._knn_dists

        knn_indices, knn_dists = self._disconnect_update_neighbors(
            knn_indices, knn_dists
        )
        if not self._small_data:
            self._knn_indices, self._knn_dists = knn_indices, knn_dists
        (
            self.graph_,
            self._sigmas,
            self._rhos,
            self.graph_dists_,
        ) = fuzzy_simplicial_set(
            graph_data,
            self._n_neighbors,
            random_state,
            nn_metric,
            self._metric_kwds,
            knn_indices,
            knn_dists,
            self.angular_rp_forest,
            self.set_op_mix_ratio,
            self.local_connectivity,
            True,
            self.verbose,
            self.densmap or self.output_dens,
            compatibility_layout=self._compatibility_layout,
        )
        return knn_indices

    def __setstate__(self, state):
        super().__setstate__(state)
        # Models pickled by umap-learn < 0.6 lack the 0.6 parameters and the
        # resolved layout options. Fill parameters with their defaults and
        # mark fitted models as legacy so transform/update keep 0.5 behavior.
        for name, parameter in inspect.signature(UMAP.__init__).parameters.items():
            if name != "self" and name not in self.__dict__:
                setattr(self, name, parameter.default)
        if "_data_was_uniqued" not in state:
            self._data_was_uniqued = self.unique and "_unique_inverse_" in state
        if "_compatibility_layout" not in self.__dict__ and (
            "embedding_" in self.__dict__ or "graph_" in self.__dict__
        ):
            self._compatibility_layout = True
            self._optimizer = "compatibility"
            self._init = self.init

    def __repr__(self):
        from sklearn.utils._pprint import _EstimatorPrettyPrinter
        import re

        pp = _EstimatorPrettyPrinter(
            compact=True,
            indent=1,
            indent_at_name=True,
            n_max_elements_to_show=50,
        )
        pp._changed_only = True
        repr_ = pp.pformat(self)
        repr_ = re.sub("tqdm_kwds={.*},", "", repr_, flags=re.S)
        # remove empty lines
        repr_ = re.sub("\n *\n", "\n", repr_, flags=re.S)
        # remove extra whitespaces after a comma
        repr_ = re.sub(", +", ", ", repr_)
        return repr_
