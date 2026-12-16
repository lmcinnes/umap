"""Recursive label-propagation initialization for UMAP (``init="recursive"``).

The fuzzy graph is coarsened by label propagation from high-degree hubs into
roughly ``1 / coarsening_ratio`` as many parts, recursively, until it is small
enough (``base_init_threshold`` nodes) to place directly from a PCA anchor of
the data. Each coarse layout is then refined with a short Adam optimization,
expanded back to the finer level, and Procrustes-aligned with the anchor for
stability. With ``coarse_layout_rescale="balance"`` each coarse layout is first
put at its force-balance scale. :func:`recursive_init` is the entry point used
by :func:`umap.umap_.simplicial_set_embedding`.
"""

import numpy as np
import numba
from scipy.linalg import qr as scipy_qr, svd as scipy_svd
from scipy.sparse import csr_matrix, issparse
from sklearn.preprocessing import normalize
from sklearn.utils.extmath import randomized_svd, svd_flip

from umap.init_balance import balance_scale
from umap.layouts import (
    _blas_threads_spin,
    _single_threaded_blas,
    optimize_layout_euclidean_coarse,
)
from umap.utils import (
    FASTMATH_FLAGS,
    make_epochs_per_sample,
    tau_rand,
    tau_rand_int,
    ts,
)

INT32_MIN = np.iinfo(np.int32).min + 1
INT32_MAX = np.iinfo(np.int32).max - 1

# Accepted values of ``coarse_layout_rescale``.
COARSE_LAYOUT_RESCALES = (None, "balance")


def _reduction_map(labels):
    """Sparse 0/1 map from each node to its part."""
    return csr_matrix(
        (np.ones(labels.shape[0]), labels, np.arange(labels.shape[0] + 1)),
        shape=(labels.shape[0], labels.max() + 1),
    )


def _coarsen_graph(graph, labels, remove_diagonal=False):
    """Construct the partition map and fuzzy-union coarse graph."""
    reduction_map = _reduction_map(labels)
    if not graph.has_canonical_format:
        complement_graph = graph.astype(np.float64)
        complement_graph.data = np.log1p(
            -np.clip(complement_graph.data, 0.0, 1.0 - 1e-16)
        )
        reduced_graph = reduction_map.T * complement_graph * reduction_map
        reduced_graph.data = 1.0 - np.exp(reduced_graph.data)
        reduced_graph.eliminate_zeros()
        if remove_diagonal:
            reduced_graph.setdiag(0.0)
            reduced_graph.eliminate_zeros()
        reduced_graph = reduced_graph.astype(np.float32)
    else:
        reduced_graph = _coarse_graph_from_labels(
            graph, labels, remove_diagonal=remove_diagonal
        )
    return reduction_map, reduced_graph


@numba.njit(cache=True)
def _group_rows_by_label(labels, n_labels):
    label_indptr = np.zeros(n_labels + 1, dtype=np.int64)
    for row in range(labels.shape[0]):
        label_indptr[labels[row] + 1] += 1
    for label in range(n_labels):
        label_indptr[label + 1] += label_indptr[label]

    next_position = label_indptr[:-1].copy()
    rows = np.empty(labels.shape[0], dtype=np.int64)
    for row in range(labels.shape[0]):
        label = labels[row]
        rows[next_position[label]] = row
        next_position[label] += 1
    return label_indptr, rows


@numba.njit(parallel=True, cache=True)
def _coarse_graph_row_counts(indptr, indices, labels, label_indptr, rows):
    n_labels = label_indptr.shape[0] - 1
    counts = np.zeros(n_labels, dtype=np.int64)
    for label in numba.prange(n_labels):
        targets = {}
        for member_index in range(label_indptr[label], label_indptr[label + 1]):
            row = rows[member_index]
            for edge in range(indptr[row], indptr[row + 1]):
                targets[labels[indices[edge]]] = True
        counts[label] = len(targets)
    return counts


@numba.njit(parallel=True, cache=True)
def _coarse_graph_fill(
    indptr, indices, weights, labels, label_indptr, rows, coarse_indptr
):
    coarse_indices = np.empty(coarse_indptr[-1], dtype=np.int32)
    coarse_data = np.empty(coarse_indptr[-1], dtype=np.float64)

    for label in numba.prange(label_indptr.shape[0] - 1):
        target_sums = {}
        for member_index in range(label_indptr[label], label_indptr[label + 1]):
            row = rows[member_index]
            for edge in range(indptr[row], indptr[row + 1]):
                target = labels[indices[edge]]
                weight = np.float64(weights[edge])
                weight = min(max(weight, 0.0), 1.0 - 1e-16)
                complement = np.log1p(-weight)
                if target in target_sums:
                    target_sums[target] += complement
                else:
                    target_sums[target] = complement

        targets = np.empty(len(target_sums), dtype=np.int32)
        target_index = 0
        for target in target_sums:
            targets[target_index] = target
            target_index += 1
        targets.sort()

        output_index = coarse_indptr[label]
        for target in targets:
            coarse_indices[output_index] = target
            coarse_data[output_index] = 1.0 - np.exp(target_sums[target])
            output_index += 1

    return coarse_indices, coarse_data


def _coarse_graph_from_labels(graph, labels, remove_diagonal=False):
    n_labels = labels.max() + 1
    label_indptr, rows = _group_rows_by_label(labels, n_labels)
    row_counts = _coarse_graph_row_counts(
        graph.indptr, graph.indices, labels, label_indptr, rows
    )
    coarse_indptr = np.empty(n_labels + 1, dtype=np.int64)
    coarse_indptr[0] = 0
    np.cumsum(row_counts, out=coarse_indptr[1:])
    coarse_indices, coarse_data = _coarse_graph_fill(
        graph.indptr,
        graph.indices,
        graph.data,
        labels,
        label_indptr,
        rows,
        coarse_indptr,
    )
    reduced_graph = csr_matrix(
        (coarse_data, coarse_indices, coarse_indptr),
        shape=(n_labels, n_labels),
    )
    reduced_graph.eliminate_zeros()
    if remove_diagonal:
        reduced_graph.setdiag(0.0)
        reduced_graph.eliminate_zeros()
    return reduced_graph.astype(np.float32)


def _initial_curve_parameters(a, b, curve_schedule):
    """Select the curve parameters used by the first coarse layout."""
    spec = _curve_schedule_spec(curve_schedule)
    return (
        np.power(a, spec["initial_a_exponent"]),
        np.power(b, spec["initial_b_exponent"]),
    )


def _next_curve_parameters(a, b, curve_schedule):
    """Select curve parameters for the next recursive coarse layout."""
    spec = _curve_schedule_spec(curve_schedule)
    return (
        np.power(a, spec["recursive_a_exponent"]),
        np.power(b, spec["recursive_b_exponent"]),
    )


def _curve_schedule_spec(curve_schedule):
    """Normalize legacy and experiment curve schedules into exponent specs."""
    if isinstance(curve_schedule, dict):
        return {
            "initial_a_exponent": float(curve_schedule.get("initial_a_exponent", 1.0)),
            "initial_b_exponent": float(curve_schedule.get("initial_b_exponent", 1.0)),
            "recursive_a_exponent": float(
                curve_schedule.get("recursive_a_exponent", 1.0)
            ),
            "recursive_b_exponent": float(
                curve_schedule.get("recursive_b_exponent", 1.0)
            ),
        }

    if curve_schedule == "original":
        return {
            "initial_a_exponent": 1.0,
            "initial_b_exponent": 1.0,
            "recursive_a_exponent": 1.0,
            "recursive_b_exponent": 1.0,
        }
    if curve_schedule == "strong_to_one":
        return {
            "initial_a_exponent": 1.0 / 4.0,
            "initial_b_exponent": 1.0 / 4.0,
            "recursive_a_exponent": 1.0 / 4.0,
            "recursive_b_exponent": 1.0 / 4.0,
        }
    raise ValueError(
        "curve_schedule must be 'strong_to_one', 'original', or an exponent spec dict"
    )


def _good_initialization(
    reduced_init, approx_n_parts, threshold, policy, coarsening_ratio=4
):
    """Resolve whether the conservative optimizer schedule should be used.

    Policies
    --------
    heuristic : activate when the coarse graph has enough parts to recurse further.
    available : activate whenever the recursive coordinates are finite with nonzero spread.
    always    : unconditionally activate; ignores coordinate quality entirely.
    """
    if policy == "heuristic":
        return approx_n_parts // coarsening_ratio > threshold
    if policy == "available":
        if reduced_init is None or not np.all(np.isfinite(reduced_init)):
            return False
        spread = np.quantile(reduced_init, 0.95, axis=0) - np.quantile(
            reduced_init, 0.05, axis=0
        )
        return bool(np.all(spread > 0.0))
    if policy == "always":
        return True
    if policy == "never":
        return False
    raise ValueError(
        "good_initialization_policy must be 'heuristic', 'available', 'always', or 'never'"
    )


def _scale_anchor(anchor):
    """Scale an anchor independently by axis into the historical [0, 10] range."""
    anchor = np.asarray(anchor, dtype=np.float32, order="C").copy()
    anchor -= anchor.min(axis=0)
    span = anchor.max(axis=0) - anchor.min(axis=0)
    span[span == 0.0] = 1.0
    anchor /= span
    anchor *= 10.0
    return anchor


def _pad_anchor(anchor, n_components, random_state):
    """Pad an anchor with uniform random axes up to ``n_components`` columns.

    PCA yields at most ``min(n_samples, n_features)`` axes, so an anchor computed for
    small or low-dimensional data can be narrower than the requested embedding. The
    missing axes are filled with random coordinates in the same [0, 10] range that
    :func:`_scale_anchor` produces, mirroring the random fallback of spectral init.
    """
    n_missing = n_components - anchor.shape[1]
    if n_missing <= 0:
        return anchor
    padding = random_state.uniform(
        low=0.0, high=10.0, size=(anchor.shape[0], n_missing)
    ).astype(np.float32)
    return np.ascontiguousarray(np.hstack([anchor, padding]))


def _resolve_negative_selection_range(n_vertices, mode, scale=1.0):
    """Resolve the recursive negative-selection range for coarse optimizations."""
    if mode == "coarse_n":
        return int(n_vertices)
    if mode == "fixed_200k":
        return int(200_000)
    if mode == "scaled_coarse":
        value = int(np.round(scale * n_vertices))
        value = max(1, value)
        return int(min(value, n_vertices))
    raise ValueError(
        "recursive_negative_selection_range_mode must be 'coarse_n', 'fixed_200k', or 'scaled_coarse'"
    )


def _resolve_depth_schedule(value, depth):
    """Resolve a scalar or per-depth mapping for recursive experiment controls."""
    if isinstance(value, dict):
        if depth in value:
            return value[depth]
        depth_key = str(depth)
        if depth_key in value:
            return value[depth_key]
        if "default" in value:
            return value["default"]
        raise ValueError(
            "depth schedule dict must contain the requested depth or 'default'"
        )
    return value


# The dense PCA anchor works on the sampled rows of the data in place, centring
# implicitly, so no gathered or float64 copy of the sample is materialised.
_ANCHOR_CHUNKS = 64
# Bound on per-chunk float64 accumulator entries across all chunks.
_ANCHOR_SCRATCH = 1 << 22


def _anchor_chunks(n_rows, width):
    return max(1, min(_ANCHOR_CHUNKS, n_rows, _ANCHOR_SCRATCH // max(width, 1)))


@numba.njit(parallel=True, cache=True)
def _sampled_mean_if_finite(data, rows, n_chunks):
    """Column means of ``data[rows]`` in float64, and whether all are finite."""
    n_rows = rows.shape[0]
    n_features = data.shape[1]
    chunk_size = (n_rows + n_chunks - 1) // n_chunks
    sums = np.zeros((n_chunks, n_features), dtype=np.float64)
    finite = np.ones(n_chunks, dtype=np.bool_)
    for chunk in numba.prange(n_chunks):
        for r in range(chunk * chunk_size, min((chunk + 1) * chunk_size, n_rows)):
            row = rows[r]
            for j in range(n_features):
                value = np.float64(data[row, j])
                if not np.isfinite(value):
                    finite[chunk] = False
                sums[chunk, j] += value
    mean = np.zeros(n_features, dtype=np.float64)
    for chunk in range(n_chunks):
        mean += sums[chunk]
    return mean / max(n_rows, 1), np.all(finite)


@numba.njit(parallel=True, cache=True)
def _centered_product(data, rows, mean, right):
    """``(data[rows] - mean) @ right`` in float64."""
    n_rows = rows.shape[0]
    n_features, width = right.shape
    shift = np.zeros(width, dtype=np.float64)
    for j in range(n_features):
        for t in range(width):
            shift[t] += mean[j] * right[j, t]
    result = np.empty((n_rows, width), dtype=np.float64)
    for r in numba.prange(n_rows):
        row = rows[r]
        acc = np.zeros(width, dtype=np.float64)
        for j in range(n_features):
            value = np.float64(data[row, j])
            if not np.isfinite(value):
                value = mean[j]
            for t in range(width):
                acc[t] += value * right[j, t]
        for t in range(width):
            result[r, t] = acc[t] - shift[t]
    return result


@numba.njit(parallel=True, cache=True)
def _centered_transpose_product(data, rows, mean, left, n_chunks):
    """``(data[rows] - mean).T @ left`` in float64."""
    n_rows = rows.shape[0]
    n_features = data.shape[1]
    width = left.shape[1]
    chunk_size = (n_rows + n_chunks - 1) // n_chunks
    partial = np.zeros((n_chunks, n_features, width), dtype=np.float64)
    left_sums = np.zeros((n_chunks, width), dtype=np.float64)
    for chunk in numba.prange(n_chunks):
        for r in range(chunk * chunk_size, min((chunk + 1) * chunk_size, n_rows)):
            row = rows[r]
            for t in range(width):
                left_sums[chunk, t] += left[r, t]
            for j in range(n_features):
                value = np.float64(data[row, j])
                for t in range(width):
                    partial[chunk, j, t] += value * left[r, t]
    result = np.zeros((n_features, width), dtype=np.float64)
    total = np.zeros(width, dtype=np.float64)
    for chunk in range(n_chunks):
        result += partial[chunk]
        total += left_sums[chunk]
    for j in range(n_features):
        for t in range(width):
            result[j, t] -= mean[j] * total[t]
    return result


def _dense_anchor_pca(data, rows, n_components, random_state):
    """Randomized PCA of ``data[rows]`` for dense, finite, float data.

    Follows sklearn's ``randomized_svd(n_iter=1, n_oversamples=8)`` (one
    unnormalised power iteration, QR, small SVD, sign flip) with the same
    random draws. Returns ``(u, s, components, mean, data)``, or None when the
    data is not dense finite floating point, or has fewer sampled rows than
    features (sklearn transposes those), so the caller falls back.
    """
    data = np.asarray(data)
    if data.ndim != 2 or data.dtype.kind != "f" or rows.shape[0] < data.shape[1]:
        return None
    n_features = data.shape[1]
    n_random = n_components + 8
    mean, finite = _sampled_mean_if_finite(
        data, rows, _anchor_chunks(rows.shape[0], n_features)
    )
    if not finite:
        return None

    n_chunks = _anchor_chunks(rows.shape[0], n_features * n_random)
    q = random_state.normal(size=(n_features, n_random))
    q = _centered_product(data, rows, mean, q)
    q = _centered_transpose_product(data, rows, mean, q, n_chunks)
    with _single_threaded_blas():
        q, _ = scipy_qr(
            _centered_product(data, rows, mean, q), mode="economic", check_finite=False
        )
        q = np.ascontiguousarray(q)
        b = _centered_transpose_product(data, rows, mean, q, n_chunks).T
        u_hat, s, vt = scipy_svd(
            b, full_matrices=False, lapack_driver="gesdd", check_finite=False
        )
        u = q @ u_hat
    u, vt = svd_flip(u, vt)
    return u[:, :n_components], s[:n_components], vt[:n_components], mean, data


def _anchor_reference(
    graph,
    data,
    n_components,
    method,
    sample_size,
    random_state,
    verbose=False,
):
    """Build coordinates and a mask used to orient recursive layouts."""
    n_samples = data.shape[0]
    if method not in ("sampled_pca", "projected_pca", "full_pca"):
        raise ValueError(
            "anchor_method must be 'sampled_pca', 'projected_pca', or 'full_pca'"
        )

    sample_size = min(sample_size, n_samples)
    if sample_size < n_samples:
        sample = np.sort(
            random_state.choice(n_samples, size=sample_size, replace=False)
        )
        sample_mask = np.zeros(n_samples, dtype=np.bool_)
        sample_mask[sample] = True
    else:
        sample = np.arange(n_samples)
        sample_mask = np.ones(n_samples, dtype=np.bool_)

    # The numba PCA keeps threaded BLAS calls, whose spinning workers stall
    # the numba layouts that follow, out of the anchor. Where BLAS does not
    # spin (Apple Accelerate, single-threaded BLAS) randomized_svd below is
    # faster; both paths draw the same random numbers.
    dense_pca = (
        None
        if issparse(data) or not _blas_threads_spin()
        else _dense_anchor_pca(data, sample, n_components, random_state)
    )
    if dense_pca is not None:
        u, singular_values, components, feature_mean, data = dense_pca
        if method == "sampled_pca":
            anchor = _scale_anchor(u * singular_values)
            return _pad_anchor(anchor, n_components, random_state), sample_mask
        anchor = _centered_product(
            data,
            np.arange(n_samples),
            feature_mean,
            np.ascontiguousarray(components.T),
        )
        anchor = _pad_anchor(_scale_anchor(anchor), n_components, random_state)
        return anchor, np.ones(n_samples, dtype=np.bool_)

    data_sample = data[sample] if sample_size < n_samples else data
    if issparse(data_sample):
        feature_mean = np.asarray(data_sample.mean(axis=0)).ravel()
        centered_sample = data_sample.toarray() - feature_mean
    else:
        data_sample = np.asarray(data_sample)
        finite = np.isfinite(data_sample)
        all_finite = bool(finite.all())
        if all_finite:
            # Same values as the masked forms below, without two full passes.
            finite_counts = np.full(
                data_sample.shape[1], data_sample.shape[0], dtype=np.int64
            )
            finite_sums = data_sample.sum(axis=0)
        else:
            finite_counts = finite.sum(axis=0)
            finite_sums = np.where(finite, data_sample, 0.0).sum(axis=0)
        feature_mean = np.divide(
            finite_sums,
            finite_counts,
            out=np.zeros_like(finite_sums, dtype=np.float64),
            where=finite_counts > 0,
        )
        if all_finite:
            centered_sample = data_sample - feature_mean
        else:
            centered_sample = np.where(finite, data_sample, feature_mean) - feature_mean

    # Idle OpenBLAS threads keep spinning after threaded BLAS calls and stall
    # the numba parallel regions of the layout that follows.
    with _single_threaded_blas():
        u, singular_values, components = randomized_svd(
            centered_sample,
            n_components=n_components,
            n_iter=1,
            n_oversamples=8,
            random_state=random_state,
        )
        if method == "sampled_pca":
            anchor = _scale_anchor(u * singular_values)
            return _pad_anchor(anchor, n_components, random_state), sample_mask

        if issparse(data):
            anchor = np.asarray(data @ components.T)
        else:
            projection_data = np.asarray(data)
            if not np.all(np.isfinite(projection_data)):
                projection_data = np.where(
                    np.isfinite(projection_data), projection_data, feature_mean
                )
            anchor = projection_data @ components.T
        anchor -= feature_mean @ components.T
    anchor = _pad_anchor(_scale_anchor(anchor), n_components, random_state)
    return anchor, np.ones(n_samples, dtype=np.bool_)


@numba.njit(parallel=True, cache=True)
def _expand_layout(indptr, indices, weights, labels, coarse_layout):
    n_rows = indptr.shape[0] - 1
    n_components = coarse_layout.shape[1]
    result = np.zeros((n_rows, n_components), dtype=np.float64)

    for row in numba.prange(n_rows):
        total_weight = 0.0
        for edge in range(indptr[row], indptr[row + 1]):
            weight = weights[edge]
            total_weight += weight
            neighbor_label = labels[indices[edge]]
            for component in range(n_components):
                result[row, component] += (
                    weight * coarse_layout[neighbor_label, component]
                )

        own_label = labels[row]
        for component in range(n_components):
            if total_weight > 0.0:
                result[row, component] /= total_weight
            result[row, component] = 0.5 * (
                result[row, component] + coarse_layout[own_label, component]
            )

    return result


@numba.njit(
    [
        "f4[:, ::1](f4[:, ::1], f4[:, ::1])",
        "f8[:, ::1](f8[:, ::1], f8[:, ::1])",
    ],
    cache=True,
)
def procrustes_align(e1: np.ndarray, e2: np.ndarray) -> np.ndarray:
    e1_shift = e1 - np.sum(e1, axis=0) / e1.shape[0]
    e2_shift = e2 - np.sum(e2, axis=0) / e2.shape[0]
    e1_scale_factor = np.sqrt(np.mean(e1_shift**2))
    e2_scale_factor = np.sqrt(np.mean(e2_shift**2))
    if e1_scale_factor == 0.0 or e2_scale_factor == 0.0:
        # A collapsed configuration has no orientation to align.
        return np.eye(e1.shape[1], dtype=e1.dtype)
    e1_scaled = e1_shift / e1_scale_factor
    e2_scaled = e2_shift / e2_scale_factor
    covariance = e2_scaled.T @ e1_scaled
    u, s, vh = np.linalg.svd(covariance)
    if np.linalg.det(u @ vh) < 0:
        u[:, -1] *= -1
    rotation = u @ vh
    return rotation.astype(e1.dtype)


# Label propagation gathers each node's per-label vote totals. A dense slot
# table indexed by label replaces a typed dict per node: it is much faster and
# keeps the dict's insertion order and float32 sums, so results are unchanged.
_LABEL_PROP_CHUNKS = 64


@numba.njit(inline="always")
def _gather_votes(
    indptr, indices, data, labels, row, label_min, slot_of_label, vote_labels, vote_sums
):
    """Collect (label, total weight) for ``row`` in first-appearance order."""
    n_votes = 0
    for k in range(indptr[row], indptr[row + 1]):
        label = labels[indices[k]]
        slot = slot_of_label[label - label_min]
        if slot < 0:
            slot_of_label[label - label_min] = n_votes
            vote_labels[n_votes] = label
            vote_sums[n_votes] = data[k]
            n_votes += 1
        else:
            vote_sums[slot] += data[k]
    for v in range(n_votes):
        slot_of_label[vote_labels[v] - label_min] = -1
    return n_votes


@numba.njit(inline="always")
def _vote_scratch(indptr, labels):
    max_degree = 0
    for row in range(indptr.shape[0] - 1):
        max_degree = max(max_degree, indptr[row + 1] - indptr[row])
    label_min = min(labels.min(), -1)
    n_slots = labels.max() - label_min + 1
    return max_degree, label_min, n_slots


@numba.njit(fastmath=FASTMATH_FLAGS, parallel=True, cache=True)
def label_prop_iteration_share(indptr, indices, data, labels, rng_state, share):
    """label_prop_iteration with a scale-free join rule, for coarse levels.

    A node joins the label whose neighbours hold the largest weight, provided
    that is more than ``share`` of the node's total edge weight. The fixed
    threshold of 1 in label_prop_iteration suits UMAP's fuzzy graph (and the
    saturated fuzzy-union coarse graphs, where any one link meets it);
    transition weights are normalised per part, so it would never be met.
    """
    n_rows = indptr.shape[0] - 1
    result = labels.copy()
    if n_rows == 0:
        return result
    max_degree, label_min, n_slots = _vote_scratch(indptr, labels)
    n_chunks = min(n_rows, _LABEL_PROP_CHUNKS)
    chunk_size = (n_rows + n_chunks - 1) // n_chunks
    for chunk in numba.prange(n_chunks):
        slot_of_label = np.full(n_slots, -1, dtype=np.int64)
        vote_labels = np.empty(max(max_degree, 1), dtype=labels.dtype)
        vote_sums = np.empty(max(max_degree, 1), dtype=data.dtype)
        local_rng_state = np.empty_like(rng_state)
        for i in range(chunk * chunk_size, min((chunk + 1) * chunk_size, n_rows)):
            current_l = labels[i]
            if current_l >= 0:
                continue
            n_votes = _gather_votes(
                indptr, indices, data, labels, i, label_min,
                slot_of_label, vote_labels, vote_sums,
            )
            total = 0.0
            for k in range(indptr[i], indptr[i + 1]):
                total += data[k]
            have_state = False
            max_vote = share * total
            tie_count = 1
            for v in range(n_votes):
                l = vote_labels[v]
                if l == -1:
                    continue
                elif vote_sums[v] > max_vote:
                    max_vote = vote_sums[v]
                    result[i] = l
                    tie_count = 1
                elif vote_sums[v] == max_vote:
                    tie_count += 1
                    if current_l == -1:
                        result[i] = l
                    else:
                        if not have_state:
                            for s in range(rng_state.shape[0]):
                                local_rng_state[s] = rng_state[s] + i
                            have_state = True
                        if tau_rand(local_rng_state) < 1.0 / tie_count:
                            result[i] = l
    return result


@numba.njit(fastmath=FASTMATH_FLAGS, parallel=True, cache=True)
def label_prop_iteration(
    indptr,
    indices,
    data,
    labels,
    rng_state,
):
    n_rows = indptr.shape[0] - 1
    result = labels.copy()
    if n_rows == 0:
        return result
    max_degree, label_min, n_slots = _vote_scratch(indptr, labels)
    n_chunks = min(n_rows, _LABEL_PROP_CHUNKS)
    chunk_size = (n_rows + n_chunks - 1) // n_chunks
    for chunk in numba.prange(n_chunks):
        slot_of_label = np.full(n_slots, -1, dtype=np.int64)
        vote_labels = np.empty(max(max_degree, 1), dtype=labels.dtype)
        vote_sums = np.empty(max(max_degree, 1), dtype=data.dtype)
        local_rng_state = np.empty_like(rng_state)
        for i in range(chunk * chunk_size, min((chunk + 1) * chunk_size, n_rows)):
            current_l = labels[i]
            if current_l >= 0:
                continue
            n_votes = _gather_votes(
                indptr, indices, data, labels, i, label_min,
                slot_of_label, vote_labels, vote_sums,
            )
            have_state = False
            max_vote = 1.0
            tie_count = 1
            for v in range(n_votes):
                l = vote_labels[v]
                if l == -1:
                    continue
                elif vote_sums[v] > max_vote:
                    max_vote = vote_sums[v]
                    result[i] = l
                    tie_count = 1
                elif vote_sums[v] == max_vote:
                    tie_count += 1
                    if current_l == -1:
                        result[i] = l
                    else:
                        if not have_state:
                            for s in range(rng_state.shape[0]):
                                local_rng_state[s] = rng_state[s] + i
                            have_state = True
                        if tau_rand(local_rng_state) < 1.0 / tie_count:
                            result[i] = l

    return result


@numba.njit(cache=True)
def label_outliers(indptr, indices, labels, rng_state):
    n_rows = indptr.shape[0] - 1
    max_label = labels.max()
    num_labels = max(max_label + 1, 1)

    for i in range(n_rows):
        # Create a local rng state for this iteration
        local_rng_state = rng_state + i
        if labels[i] < 0:

            node_queue = [i]
            unlabelled = True
            n_iter = 0

            while unlabelled and n_iter < 100 and len(node_queue) > 0:

                n_iter += 1
                current_node = node_queue.pop()
                for k in range(indptr[current_node], indptr[current_node + 1]):
                    j = indices[k]
                    if labels[j] >= 0:
                        labels[i] = labels[j]
                        unlabelled = False
                        break
                    else:
                        node_queue.append(j)

            if unlabelled:
                labels[i] = tau_rand_int(local_rng_state) % num_labels

    return labels


@numba.njit(cache=True)
def remap_labels(labels):
    """Relabel to 0..k-1 in sorted label order; unlabelled (-1) nodes each get
    a fresh label after those."""
    n_slots = max(labels.max() + 1, 1)
    mapping = np.full(n_slots, -1, dtype=np.int64)
    for i in range(labels.shape[0]):
        if labels[i] >= 0:
            mapping[labels[i]] = 0
    next_label = 0
    for label in range(n_slots):
        if mapping[label] >= 0:
            mapping[label] = next_label
            next_label += 1
    for i in range(labels.shape[0]):
        if labels[i] < 0:
            labels[i] = next_label
            next_label += 1
        else:
            labels[i] = mapping[labels[i]]

    return labels


@numba.njit(cache=True)
def initialize_labels(labels, n_parts, rng_state):
    for i in range(n_parts):
        labels[tau_rand_int(rng_state) % labels.shape[0]] = i
    return labels


def initialize_labels_from_hubs(labels, n_parts, degrees):
    """Seed labels 0..n_parts-1 on the ``n_parts`` highest-degree nodes."""
    n_parts = min(n_parts, degrees.shape[0])
    if n_parts <= 0:
        return labels
    # A partial sort finds the hubs far faster than a full argsort.
    hubs = np.argpartition(degrees, degrees.shape[0] - n_parts)[-n_parts:]
    labels[hubs] = np.arange(n_parts, dtype=labels.dtype)
    return labels


@numba.njit(cache=True)
def _rotate(result, rotation):
    """``result @ rotation`` without BLAS, whose idle spinning threads would
    slow the numba parallel regions that follow."""
    out = np.empty((result.shape[0], rotation.shape[1]), dtype=np.float32)
    for i in range(result.shape[0]):
        for j in range(rotation.shape[1]):
            value = 0.0
            for k in range(rotation.shape[0]):
                value += result[i, k] * rotation[k, j]
            out[i, j] = value
    return out


@numba.njit(cache=True)
def initialize_labels_from_diverse_hubs(labels, n_parts, degrees, indptr, indices):
    """Choose high-degree hubs while avoiding adjacent hubs when possible."""
    candidates = np.argsort(degrees)
    blocked = np.zeros(labels.shape[0], dtype=np.bool_)
    selected = np.zeros(labels.shape[0], dtype=np.bool_)
    next_label = 0

    for candidate_index in range(candidates.shape[0] - 1, -1, -1):
        candidate = candidates[candidate_index]
        if not blocked[candidate]:
            labels[candidate] = next_label
            selected[candidate] = True
            blocked[candidate] = True
            for edge in range(indptr[candidate], indptr[candidate + 1]):
                blocked[indices[edge]] = True
            next_label += 1
            if next_label == n_parts:
                return labels

    for candidate_index in range(candidates.shape[0] - 1, -1, -1):
        candidate = candidates[candidate_index]
        if not selected[candidate]:
            labels[candidate] = next_label
            next_label += 1
            if next_label == n_parts:
                break
    return labels


def _fill_unsampled(graph, data, subset_mask):
    """Base-case coordinates when some nodes have no anchor data.

    Each unsampled node takes the edge-weighted mean of its sampled
    neighbours, falling back to the mean of all sampled nodes.
    """
    result = np.empty((graph.shape[0], data.shape[1]), dtype=np.float32)
    result[subset_mask] = data
    fallback = data.mean(axis=0)
    for i in np.flatnonzero(~subset_mask):
        row = slice(graph.indptr[i], graph.indptr[i + 1])
        neighbors, weights = graph.indices[row], graph.data[row]
        keep = subset_mask[neighbors]
        total_weight = weights[keep].sum()
        if total_weight > 0.0:
            result[i] = (weights[keep] @ result[neighbors[keep]]) / total_weight
        else:
            result[i] = fallback
    return result


_COARSE_LAYOUT_WEIGHTS = ("transition", "fuzzy_union")


_COARSE_SUM_CHUNKS = 48


@numba.njit(parallel=True, cache=True)
def _sum_by_label_pairs(indptr, indices, weights, labels, label_indptr, rows):
    """Sorted CSR of W_PQ = sum of w_ij over i in part P, j in part Q."""
    n_labels = label_indptr.shape[0] - 1
    n_chunks = max(1, min(n_labels, _COARSE_SUM_CHUNKS))
    chunk_size = (n_labels + n_chunks - 1) // n_chunks

    counts = np.zeros(n_labels, dtype=np.int64)
    for chunk in numba.prange(n_chunks):
        seen = np.full(n_labels, -1, dtype=np.int64)
        for label in range(chunk * chunk_size, min((chunk + 1) * chunk_size, n_labels)):
            count = 0
            for member in range(label_indptr[label], label_indptr[label + 1]):
                row = rows[member]
                for edge in range(indptr[row], indptr[row + 1]):
                    target = labels[indices[edge]]
                    if seen[target] != label:
                        seen[target] = label
                        count += 1
            counts[label] = count

    coarse_indptr = np.zeros(n_labels + 1, dtype=np.int64)
    max_count = 0
    for label in range(n_labels):
        coarse_indptr[label + 1] = coarse_indptr[label] + counts[label]
        max_count = max(max_count, counts[label])
    coarse_indices = np.empty(coarse_indptr[-1], dtype=np.int32)
    coarse_data = np.empty(coarse_indptr[-1], dtype=np.float64)

    for chunk in numba.prange(n_chunks):
        seen = np.full(n_labels, -1, dtype=np.int64)
        sums = np.zeros(n_labels, dtype=np.float64)
        touched = np.empty(max(max_count, 1), dtype=np.int64)
        for label in range(chunk * chunk_size, min((chunk + 1) * chunk_size, n_labels)):
            n_touched = 0
            for member in range(label_indptr[label], label_indptr[label + 1]):
                row = rows[member]
                for edge in range(indptr[row], indptr[row + 1]):
                    target = labels[indices[edge]]
                    if seen[target] != label:
                        seen[target] = label
                        touched[n_touched] = target
                        n_touched += 1
                        sums[target] = np.float64(weights[edge])
                    else:
                        sums[target] += np.float64(weights[edge])
            targets = np.sort(touched[:n_touched])
            output = coarse_indptr[label]
            for k in range(n_touched):
                coarse_indices[output + k] = targets[k]
                coarse_data[output + k] = sums[targets[k]]
    return coarse_indptr, coarse_indices, coarse_data


def _coarse_layout_graph(layout_graph, reduction_map, weights):
    """Total edge weight between parts, W = R^T W_fine R (internal weight on
    the diagonal), or None for ``"fuzzy_union"``.

    Summed level by level from the finest graph, so it stays exact down the
    recursion; each level's layout weights are derived from it by
    _normalised_layout_edges. Computed by grouping fine edges by their parts'
    labels (equal to the sparse product up to floating-point summation order).
    """
    if weights not in _COARSE_LAYOUT_WEIGHTS:
        raise ValueError(
            f"coarse_layout_weights must be one of {_COARSE_LAYOUT_WEIGHTS}"
        )
    reduction_map = reduction_map.tocsr()
    if not np.array_equal(np.diff(reduction_map.indptr), np.ones(reduction_map.shape[0])):
        # Not a partition (one part per node): use the general product.
        return (reduction_map.T @ layout_graph @ reduction_map).tocsr().astype(np.float64)
    layout_graph = layout_graph.tocsr()
    labels = reduction_map.indices.astype(np.int64)
    n_parts = reduction_map.shape[1]
    label_indptr, rows = _group_rows_by_label(labels, n_parts)
    coarse_indptr, coarse_indices, coarse_data = _sum_by_label_pairs(
        layout_graph.indptr, layout_graph.indices, layout_graph.data,
        labels, label_indptr, rows,
    )
    return csr_matrix(
        (coarse_data, coarse_indices, coarse_indptr), shape=(n_parts, n_parts)
    )


@numba.njit(parallel=True, cache=True)
def _transition_edges(indptr, indices, data):
    """Fuzzy union of the row-normalised off-diagonal weights of a sorted CSR
    matrix with a symmetric sparsity pattern; ok is False if it isn't."""
    n_rows = indptr.shape[0] - 1
    inverse_out = np.empty(n_rows, dtype=np.float64)
    counts = np.zeros(n_rows, dtype=np.int64)
    for row in numba.prange(n_rows):
        total = 0.0
        count = 0
        for edge in range(indptr[row], indptr[row + 1]):
            if indices[edge] != row:
                total += data[edge]
                count += 1
        inverse_out[row] = 1.0 / (total if total > 0 else 1.0)
        counts[row] = count

    edge_indptr = np.zeros(n_rows + 1, dtype=np.int64)
    for row in range(n_rows):
        edge_indptr[row + 1] = edge_indptr[row] + counts[row]
    edge_indices = np.empty(edge_indptr[-1], dtype=np.int32)
    edge_data = np.empty(edge_indptr[-1], dtype=np.float32)
    misses = np.zeros(n_rows, dtype=np.int64)
    for row in numba.prange(n_rows):
        output = edge_indptr[row]
        for edge in range(indptr[row], indptr[row + 1]):
            col = indices[edge]
            if col == row:
                continue
            forward = inverse_out[row] * data[edge]
            # Weight of the reverse edge, by binary search in the sorted row.
            lo = indptr[col]
            hi = indptr[col + 1]
            while lo < hi:
                mid = (lo + hi) // 2
                if indices[mid] < row:
                    lo = mid + 1
                else:
                    hi = mid
            backward = 0.0
            if lo < indptr[col + 1] and indices[lo] == row:
                backward = inverse_out[col] * data[lo]
            else:
                misses[row] += 1
            value = (forward + backward) - forward * backward
            edge_indices[output] = col
            edge_data[output] = min(max(value, 0.0), 1.0)
            output += 1
    return edge_indptr, edge_indices, edge_data, misses.sum() == 0


def _normalised_layout_edges(reduced_graph, summed, weights="transition"):
    """The graph to lay out at this level, with weights in (0, 1].

    ``"transition"`` (default): built the way UMAP builds its own graph. Each
        part's directed membership to another is the share of its external
        connection weight that goes there, f_PQ = W_PQ / sum_Q' W_PQ' (the
        fine graph's random-walk transition probability between parts), and
        the two directions are combined by the fuzzy union
        f_PQ + f_QP - f_PQ f_QP. Each part is normalised by its own
        connections, so part sizes cancel, no single large part sets the
        scale, and a weight nears 1 only when most of a part's connections
        go to one other part.
    ``"fuzzy_union"``: the coarsening graph, 1 - prod(1 - w_ij). It saturates
        near 1 once parts hold more than a few points (on MNIST, 40% of
        coarsest-level edges exceed 0.99, each part linking to a third of all
        parts), so it no longer says how strongly parts are connected.

    Only relative weights matter to the layout (make_epochs_per_sample divides
    by the maximum).
    """
    if summed is None or weights == "fuzzy_union":
        return reduced_graph
    summed = summed.tocsr()
    if not summed.has_sorted_indices:
        summed = summed.copy()
        summed.sort_indices()
    edge_indptr, edge_indices, edge_data, symmetric = _transition_edges(
        summed.indptr, summed.indices, summed.data.astype(np.float64, copy=False)
    )
    if symmetric:
        return csr_matrix((edge_data, edge_indices, edge_indptr), shape=summed.shape)
    return _normalised_layout_edges_sparse(summed)


def _normalised_layout_edges_sparse(summed):
    """Sparse-algebra form of the transition weights, for any pattern."""
    from scipy.sparse import diags

    external = summed - diags(summed.diagonal())
    external.eliminate_zeros()
    external = external.tocsr()
    external.sort_indices()
    out_weight = np.asarray(external.sum(axis=1)).ravel()
    directed = diags(1.0 / np.where(out_weight > 0, out_weight, 1.0)) @ external
    edges = (directed + directed.T - directed.multiply(directed.T)).tocsr()
    edges.sort_indices()
    edges.data = np.clip(edges.data, 0.0, 1.0).astype(np.float32)
    return edges


def _base_case_layout(graph, data, subset_mask, depth):
    """Coordinates for a graph small enough to lay out from its anchor data.

    Unsampled nodes are filled from their sampled neighbours, then the result
    is centred and given a robust (5th-95th percentile) span that grows with
    the graph size and recursion depth.
    """
    if np.all(subset_mask):
        result = np.array(data)
    else:
        result = _fill_unsampled(graph, data, subset_mask)
    scale = np.log10(result.shape[0]) * 3 * (np.log2(depth + 1))
    result -= np.mean(result, 0)
    spread = np.quantile(result, 0.95, 0) - np.quantile(result, 0.05, 0)
    spread[spread == 0.0] = 1.0
    result *= scale / spread
    return result.astype(np.float32)


def _balance_coarse_layout(
    layout,
    edges,
    a,
    b,
    gamma,
    negative_sample_rate,
    negative_selection_range,
    n_epochs,
    verbose=False,
):
    """``layout`` multiplied to the force-balance scale of its coarse layout.

    The scale is the one at which the attraction along ``edges`` and the
    repulsion between sampled nodes do equal work on the layout as a whole
    (:func:`umap.init_balance.balance_scale`), for the kernel settings and the
    number of epochs the coarse layout is about to run with. The layout is
    returned as it is when no such scale exists.
    """
    found = balance_scale(
        layout,
        edges,
        a,
        b,
        gamma=gamma,
        negative_sample_rate=negative_sample_rate,
        negative_selection_range=int(negative_selection_range),
        n_epochs=int(n_epochs),
    )
    if found["multiplier"] is None:
        if verbose:
            print(
                ts() + f" Recursive initialization: no balance scale for the"
                f" {layout.shape[0]}-node layout; left at a span of"
                f" {found['init_span'] or 0.0:.2f}",
                flush=True,
            )
        return layout
    if verbose:
        print(
            ts() + f" Recursive initialization: {layout.shape[0]}-node layout"
            f" rescaled from a span of {found['init_span']:.2f} to its balance"
            f" span of {found['span']:.2f}",
            flush=True,
        )
    return (layout * np.float32(found["multiplier"])).astype(np.float32, copy=False)


def label_propagation_init(
    graph,
    data,
    subset_mask,
    a,
    b,
    n_iter=100,
    n_embedding_epochs=64,
    approx_n_parts=None,
    n_components=2,
    scaling=1.0,
    random_state=None,
    recursive_init=True,
    base_init_threshold=1024,
    depth=1,
    verbose=False,
    root_membership=None,
    recursive_parallel=True,
    curve_schedule="strong_to_one",
    good_initialization_policy="heuristic",
    coarsening_ratio=4,
    hub_selection="degree",
    remove_coarse_diagonal=False,
    recursive_repulsion_strength=4.0,
    recursive_negative_sample_rate=1,
    recursive_negative_selection_range_mode="scaled_coarse",
    recursive_negative_selection_range_scale=0.5,
    coarse_layout_weights="transition",
    coarsen_on_layout_weights=True,
    label_propagation_share=0.1,
    coarse_layout_rescale=None,
    layout_graph=None,
    _hierarchy=None,
):
    """Recursively coarsen ``graph`` and lay it out, returning coordinates.

    This is the recursive worker behind :func:`recursive_init`; most
    parameters are documented there. Graphs with at most
    ``base_init_threshold`` nodes are placed directly from ``data`` (the anchor
    coordinates, available for the nodes in ``subset_mask``). Larger graphs are
    partitioned into about ``approx_n_parts`` parts by label propagation,
    the coarse graph is laid out (recursively initialized when
    ``recursive_init`` is True, otherwise from the anchor), and the coarse
    layout is expanded back onto ``graph``.

    Parameters
    ----------
    graph: scipy.sparse.csr_matrix
        Symmetric fuzzy graph of this level.
    data: array of shape (n_subset, n_components)
        Anchor coordinates of the sampled nodes.
    subset_mask: array of bool, shape (n_nodes,)
        Which nodes have anchor coordinates.
    a, b: float
        Curve parameters for this level's layout.
    depth: int
        Recursion depth (1 at the finest level); scales the base-case spread.
    scaling: float
        Multiplier applied to the expanded layout.
    root_membership: array of int or None
        Part membership of the original points, tracked down the recursion.
    layout_graph: scipy.sparse matrix or None
        Summed layout weights from the finer level (None at the top level).

    Returns
    -------
    array of shape (n_nodes, n_components), float32
    """
    if root_membership is None:
        root_membership = np.arange(graph.shape[0], dtype=np.int64)

    if graph.shape[0] <= base_init_threshold:
        return _base_case_layout(graph, data, subset_mask, depth)

    if approx_n_parts is None:
        approx_n_parts = max(
            base_init_threshold, int(graph.shape[0] // coarsening_ratio)
        )

    # Ensure we have fewer parts than samples
    approx_n_parts = min(approx_n_parts, graph.shape[0] // 2)
    if approx_n_parts < 2:
        approx_n_parts = 2

    if verbose:
        print(
            ts() + f" Recursive initialization: coarsening {graph.shape[0]} nodes"
            f" into about {approx_n_parts} parts",
            flush=True,
        )

    # Initialize the label propagation process
    rng_state = random_state.randint(INT32_MIN, INT32_MAX, 3).astype(np.int64)
    labels = np.full(graph.shape[0], -1, dtype=np.int32)
    degrees = np.squeeze(np.asarray(graph.sum(axis=1)))
    if hub_selection == "degree":
        labels = initialize_labels_from_hubs(labels, approx_n_parts, degrees)
    elif hub_selection == "diverse":
        labels = initialize_labels_from_diverse_hubs(
            labels, approx_n_parts, degrees, graph.indptr, graph.indices
        )
    elif hub_selection == "random":
        # Uniformly random seeds; collisions can yield slightly fewer parts.
        labels = initialize_labels(labels, approx_n_parts, rng_state)
    else:
        raise ValueError("hub_selection must be 'degree', 'diverse', or 'random'")

    prev_unlabeled = np.sum(labels < 0)
    for i in range(n_iter):
        if (
            coarsen_on_layout_weights
            and layout_graph is not None
            and coarse_layout_weights != "fuzzy_union"
        ):
            # Below the top level the graph carries transition weights.
            labels = label_prop_iteration_share(
                graph.indptr,
                graph.indices,
                graph.data,
                labels,
                rng_state,
                label_propagation_share,
            )
        else:
            labels = label_prop_iteration(
                graph.indptr,
                graph.indices,
                graph.data,
                labels,
                rng_state,
            )
        if i % 5 == 0:
            unlabeled = np.sum(labels < 0)
            if unlabeled == 0 or unlabeled == prev_unlabeled:
                break

        prev_unlabeled = unlabeled
    # Handle outliers
    labels = label_outliers(
        graph.indptr,
        graph.indices,
        labels,
        rng_state,
    )
    # Remap labels to a contiguous range
    labels = remap_labels(labels)

    # The fuzzy-union coarse graph is only read when it is laid out or
    # coarsened further; the default transition weights use neither.
    if coarse_layout_weights == "fuzzy_union" or not coarsen_on_layout_weights:
        base_reduction_map, reduced_graph = _coarsen_graph(
            graph, labels, remove_diagonal=remove_coarse_diagonal
        )
    else:
        base_reduction_map, reduced_graph = _reduction_map(labels), None
    n_parts = base_reduction_map.shape[1]
    reduced_layout_graph = _coarse_layout_graph(
        graph if layout_graph is None else layout_graph,
        base_reduction_map,
        coarse_layout_weights,
    )
    layout_edges = _normalised_layout_edges(
        reduced_graph, reduced_layout_graph, coarse_layout_weights
    )
    # Optionally coarsen, label-propagate and expand the next level on the
    # layout weights instead of the fuzzy-union graph.
    next_graph = layout_edges if coarsen_on_layout_weights else reduced_graph
    reduced_root_membership = labels[root_membership]
    if _hierarchy is not None:
        # Part of every original vertex at this level (finest level first);
        # the layout uses it to renumber vertices (hierarchy_vertex_order).
        _hierarchy.append(reduced_root_membership)

    if not np.all(subset_mask):
        sampled_map = base_reduction_map[subset_mask]
        # Parts with no sampled member have no anchor position. Carry them
        # forward as unsampled instead of letting them default to the origin,
        # which would drag every coarser average toward (0, 0).
        reduced_subset_mask = np.asarray(sampled_map.sum(axis=0)).ravel() > 0
        subset_reduction_map = normalize(sampled_map, axis=0, norm="l1")
        reduced_data = (subset_reduction_map.T * data).astype(np.float32)
        reduced_data = reduced_data[reduced_subset_mask]
    else:
        l1_normalized_reduction_map = normalize(base_reduction_map, axis=0, norm="l1")
        reduced_data = (l1_normalized_reduction_map.T * data).astype(np.float32)
        reduced_subset_mask = np.ones(n_parts, dtype=np.bool_)

    if recursive_init:
        next_a, next_b = _next_curve_parameters(a, b, curve_schedule)
        reduced_init = label_propagation_init(
            next_graph,
            reduced_data,
            reduced_subset_mask,
            next_a,
            next_b,
            n_iter=n_iter,
            approx_n_parts=approx_n_parts // coarsening_ratio,
            n_embedding_epochs=int(n_embedding_epochs * np.sqrt(2.0)),
            n_components=n_components,
            scaling=scaling,
            random_state=random_state,
            recursive_init=True,
            base_init_threshold=base_init_threshold,
            depth=depth + 1,
            verbose=verbose,
            root_membership=reduced_root_membership,
            recursive_parallel=recursive_parallel,
            curve_schedule=curve_schedule,
            good_initialization_policy=good_initialization_policy,
            coarsening_ratio=coarsening_ratio,
            hub_selection=hub_selection,
            remove_coarse_diagonal=remove_coarse_diagonal,
            recursive_repulsion_strength=recursive_repulsion_strength,
            recursive_negative_sample_rate=recursive_negative_sample_rate,
            recursive_negative_selection_range_mode=recursive_negative_selection_range_mode,
            recursive_negative_selection_range_scale=recursive_negative_selection_range_scale,
            coarse_layout_weights=coarse_layout_weights,
            coarsen_on_layout_weights=coarsen_on_layout_weights,
            label_propagation_share=label_propagation_share,
            coarse_layout_rescale=coarse_layout_rescale,
            layout_graph=reduced_layout_graph,
            _hierarchy=_hierarchy,
        ).astype(np.float32)
        good_initialization = _good_initialization(
            reduced_init,
            approx_n_parts,
            base_init_threshold,
            good_initialization_policy,
            coarsening_ratio,
        )
    else:
        reduced_init = _base_case_layout(
            next_graph, reduced_data, reduced_subset_mask, depth + 1
        )
        good_initialization = False

    epochs_per_sample = make_epochs_per_sample(layout_edges.data, n_embedding_epochs)
    resolved_repulsion_strength = float(
        _resolve_depth_schedule(recursive_repulsion_strength, depth)
    )
    resolved_negative_sample_rate = int(
        _resolve_depth_schedule(recursive_negative_sample_rate, depth)
    )
    resolved_negative_selection_range_mode = _resolve_depth_schedule(
        recursive_negative_selection_range_mode, depth
    )
    resolved_negative_selection_range_scale = float(
        _resolve_depth_schedule(recursive_negative_selection_range_scale, depth)
    )
    negative_selection_range = _resolve_negative_selection_range(
        reduced_init.shape[0],
        resolved_negative_selection_range_mode,
        resolved_negative_selection_range_scale,
    )
    if coarse_layout_rescale == "balance":
        # Start this level's layout at its own force-balance scale rather than
        # at the size the base case or the level above left it at.
        reduced_init = _balance_coarse_layout(
            reduced_init,
            layout_edges,
            a,
            b,
            resolved_repulsion_strength,
            resolved_negative_sample_rate,
            negative_selection_range,
            n_embedding_epochs,
            verbose,
        )
    # The coarse layouts run many short epochs, so their epoch loop is fused
    # into one numba call; changing numba's thread count between levels would
    # leave parked OpenMP threads spinning and stall the following regions.
    reduced_layout = optimize_layout_euclidean_coarse(
        reduced_init,
        layout_edges.indptr,
        layout_edges.indices,
        layout_edges.data,
        n_embedding_epochs,
        n_parts,
        epochs_per_sample,
        a,
        b,
        resolved_repulsion_strength,
        0.5,
        resolved_negative_sample_rate,
        random_state,
        good_initialization,
        negative_selection_range,
    )

    result = _expand_layout(
        graph.indptr,
        graph.indices,
        graph.data,
        labels,
        reduced_layout,
    )

    result = (scaling * (result - result.mean(axis=0))).astype(np.float32)

    # Procustes alignment to PCA of the original data for better stability
    rotation = procrustes_align(data, result[subset_mask])
    return _rotate(result, rotation)


def recursive_init(
    graph,
    data,
    a,
    b,
    n_components=2,
    base_init_threshold=1024,
    n_embedding_epochs=50,
    approx_n_parts=None,
    random_state=None,
    verbose=False,
    recursive_parallel=True,
    pca_random_state=None,
    curve_schedule="strong_to_one",
    good_initialization_policy="heuristic",
    coarsening_ratio=4,
    hub_selection="degree",
    remove_coarse_diagonal=False,
    anchor_method="sampled_pca",
    anchor_sample_size=16384,
    recursive_repulsion_strength=4.0,
    recursive_negative_sample_rate=1,
    recursive_negative_selection_range_mode="scaled_coarse",
    recursive_negative_selection_range_scale=0.5,
    coarse_layout_weights="transition",
    coarsen_on_layout_weights=True,
    label_propagation_share=0.1,
    coarse_layout_rescale=None,
    _hierarchy=None,
):
    """Initial UMAP coordinates from recursive label-propagation coarsening.

    Parameters
    ----------
    graph: scipy.sparse.csr_matrix of shape (n_samples, n_samples)
        The symmetric UMAP fuzzy graph.
    data: array or sparse matrix of shape (n_samples, n_features)
        The input data, used to build a PCA anchor that orients the layout.
    a, b: float
        UMAP curve parameters.
    n_components: int (optional, default 2)
        Dimension of the embedding.
    base_init_threshold: int (optional, default 1024)
        Graphs with at most this many nodes are placed from the anchor
        directly rather than coarsened further.
    n_embedding_epochs: int (optional, default 50)
        Epochs for the finest coarse layout; coarser levels use more.
    approx_n_parts: int or None (optional, default None)
        Number of parts at the first level; None uses
        ``max(base_init_threshold, n_samples // coarsening_ratio)``.
    random_state: numpy RandomState or None (optional, default None)
        Random state for label propagation, layouts and the anchor.
    verbose: bool (optional, default False)
        Whether to report progress.
    recursive_parallel: bool (optional, default True)
        Retained for compatibility; it has no effect, as the Adam coarse
        layouts always run in parallel.
    pca_random_state: numpy RandomState or None (optional, default None)
        Random state for the anchor PCA; defaults to ``random_state``.
    curve_schedule: str or dict (optional, default "strong_to_one")
        How the curve parameters ``a`` and ``b`` change with depth:
        ``"strong_to_one"``, ``"original"``, or a dict of exponents.
    good_initialization_policy: str (optional, default "heuristic")
        When coarse layouts use the schedule for a good initialization:
        ``"heuristic"``, ``"available"``, ``"always"`` or ``"never"``.
    coarsening_ratio: int (optional, default 4)
        Approximate reduction in size per level (2, 3 or 4).
    hub_selection: str (optional, default "degree")
        How label-propagation seeds are chosen: ``"degree"`` (highest degree),
        ``"diverse"`` (high degree, avoiding adjacent hubs) or ``"random"``.
    remove_coarse_diagonal: bool (optional, default False)
        Whether to drop self-loops from coarse graphs.
    anchor_method: str (optional, default "sampled_pca")
        How the PCA anchor is built: ``"sampled_pca"`` (PCA of a sample),
        ``"projected_pca"`` (all points projected onto a sampled PCA basis) or
        ``"full_pca"``.
    anchor_sample_size: int (optional, default 16384)
        Sample size used for the anchor PCA.
    recursive_repulsion_strength: float or dict (optional, default 4.0)
        Repulsion strength of the coarse layouts; a dict maps depth to value.
    recursive_negative_sample_rate: int or dict (optional, default 1)
        Negative sample rate of the coarse layouts; a dict maps depth to value.
    recursive_negative_selection_range_mode: str or dict (optional, default "scaled_coarse")
        Negative selection range for coarse layouts: ``"scaled_coarse"``,
        ``"coarse_n"`` or ``"fixed_200k"``.
    recursive_negative_selection_range_scale: float or dict (optional, default 0.5)
        Fraction of the coarse graph used as the range in ``"scaled_coarse"``.
    coarse_layout_weights: str (optional, default "transition")
        ``"transition"`` or ``"fuzzy_union"`` edge weights for coarse layouts.
    coarsen_on_layout_weights: bool (optional, default True)
        Whether deeper levels are coarsened from the layout weights.
    label_propagation_share: float (optional, default 0.1)
        Minimum share of a node's edge weight a label needs in order to be
        adopted, on levels that use transition weights.
    coarse_layout_rescale: str or None (optional, default None)
        How each coarse layout is rescaled before it is optimized. ``None``
        leaves it at the size it is handed: the base-case span at the coarsest
        level, and the expansion of the level above after that. ``"balance"``
        multiplies it to its force-balance scale, computed by
        :func:`umap.init_balance.balance_scale` from that level's graph and
        its curve parameters, repulsion strength, negative sample rate,
        negative selection range and number of epochs. A level for which no
        balance scale exists is left as it is.

    Returns
    -------
    init: array of shape (n_samples, n_components), float32
    """
    if coarse_layout_rescale not in COARSE_LAYOUT_RESCALES:
        raise ValueError(
            "coarse_layout_rescale must be None or 'balance'; got "
            f"{coarse_layout_rescale!r}"
        )
    if random_state is None:
        random_state = np.random.RandomState()
    if pca_random_state is None:
        pca_random_state = random_state

    anchor, anchor_mask = _anchor_reference(
        graph,
        data,
        n_components,
        anchor_method,
        anchor_sample_size,
        pca_random_state,
        verbose,
    )
    initial_a, initial_b = _initial_curve_parameters(a, b, curve_schedule)
    init = label_propagation_init(
        graph,
        anchor,
        anchor_mask,
        a=initial_a,
        b=initial_b,
        n_components=n_components,
        base_init_threshold=base_init_threshold,
        n_embedding_epochs=n_embedding_epochs,
        approx_n_parts=approx_n_parts,
        random_state=random_state,
        verbose=verbose,
        root_membership=np.arange(graph.shape[0], dtype=np.int64),
        _hierarchy=_hierarchy,
        recursive_parallel=recursive_parallel,
        curve_schedule=curve_schedule,
        good_initialization_policy=good_initialization_policy,
        coarsening_ratio=coarsening_ratio,
        hub_selection=hub_selection,
        remove_coarse_diagonal=remove_coarse_diagonal,
        recursive_repulsion_strength=recursive_repulsion_strength,
        recursive_negative_sample_rate=recursive_negative_sample_rate,
        recursive_negative_selection_range_mode=recursive_negative_selection_range_mode,
        recursive_negative_selection_range_scale=recursive_negative_selection_range_scale,
        coarse_layout_weights=coarse_layout_weights,
        coarsen_on_layout_weights=coarsen_on_layout_weights,
        label_propagation_share=label_propagation_share,
        coarse_layout_rescale=coarse_layout_rescale,
    )
    return init.astype(np.float32)
