import numbers
from warnings import warn

import numba
import numpy as np
from numba import types
from numba.core import cgutils
from numba.extending import intrinsic, register_jitable
from threadpoolctl import ThreadpoolController
from tqdm.auto import tqdm

import umap.distances as dist
from umap.utils import (
    COMPATIBILITY_FASTMATH_FLAGS,
    FASTMATH_FLAGS,
    adaptive_bucket_sort,
    tau_rand_int,
)

PUBLIC_OPTIMIZERS = ("adam", "momentum", "compatibility")
GENERIC_NEGATIVE_SEARCH_MAX_CANDIDATES = 4

# Rule behind negative_selection_range="auto". The hard-negative window holds
#     R = clip(c * n ** (1 - beta), floor, ceiling)
# points, and hard negatives are switched off (R = n) once R exceeds
# max_fraction * n. beta = 0 keeps the window a fixed fraction of n, beta = 1
# keeps it a fixed size. ceiling=None means no upper bound.
#
# Default: 15% of n, at least 1,000 and at most 100,000 points, off below about
# 2,000 points. Measured on MNIST, Fashion-MNIST, C. elegans, 20 Newsgroups and
# Wikipedia (Qwen3 embeddings) from 5k to 7M points: the best window is 10-20%
# of n up to about 1M points, then stays near 35k-350k. Windows much below
# that (a few thousand points at millions of points) lose long-range
# repulsion and fragment the layout. That study used negatives clustered in
# about 2% of the window (the per-edge stream before Weyl sampling). Sampling
# the window evenly acts more strongly at millions of points, so the ceiling
# is 100k (was 200k): recall@15 up and within-class tearing down against the
# old sampler on fmnistX 2M and wiki 2M. Below the ceiling the fraction stays
# 15%: on 18k-117k real data (Fashion-MNIST, 20 Newsgroups, arXiv) 10% cut
# tearing but cost 0.5-1 point of recall and 10-NN accuracy, while 15% keeps
# both at or above the old sampler's.
NEGATIVE_SELECTION_PARAMS = {
    "c": 0.15,
    "beta": 0.0,
    "floor": 1_000,
    "ceiling": 100_000,
    "max_fraction": 0.5,
}
# Below this size, waking numba threads costs more than a serial np.argsort.
PARALLEL_ARGSORT_MIN_SIZE = 32_768

# Small kernels accumulate all active incident-edge forces for a source before
# applying one optimizer update. Empirical Iris/Digits force-balance sweeps show
# that half-strength positive forces avoid contraction under this accumulation
# policy while retaining neighborhood quality.
SMALL_LAYOUT_ATTRACTION_SCALE = 0.5

# Adam denominator stabiliser. Larger than the textbook 1e-8 because gradients
# are float32 and many rows receive only a few, sparse updates per epoch.
ADAM_EPSILON = 1e-4

# Modern-kernel contract:
# * Attractive gradients point toward the reference; repulsive gradients point
#   away from it. Both are accumulated as additions to the source embedding.
# * Momentum kernels multiply by alpha while accumulating and retain a decayed
#   update buffer. Adam kernels accumulate raw gradients, apply alpha after
#   moment normalization, and use n + 1 because epochs are zero-indexed.
#   Adam is "lazy": a row's moments only advance in epochs where it received
#   a gradient, while bias correction uses the global epoch (as in TensorFlow's
#   LazyAdam). The learning-rate schedules are tuned for this behaviour.
# * CSR schedule arrays share the CSR data/indices ordering. Graph-neighbor
#   exclusion additionally requires each CSR row's indices to be sorted.


@intrinsic
def _atomic_fetch_add(typingctx, counter, value):
    """Atomically add ``value`` to ``counter[0]`` and return its old value."""
    if not (
        isinstance(counter, types.Array)
        and counter.ndim == 1
        and counter.dtype == types.int64
    ):
        return None
    signature = types.int64(counter, types.int64)

    def codegen(context, builder, sig, args):
        array = context.make_array(sig.args[0])(context, builder, args[0])
        pointer = cgutils.get_item_pointer(
            context, builder, sig.args[0], array, [context.get_constant(types.intp, 0)]
        )
        return builder.atomic_rmw("add", pointer, args[1], "monotonic")

    return signature, codegen


@intrinsic
def _atomic_fetch_add_at(typingctx, counters, index, value):
    """Atomically add ``value`` to ``counters[index]`` and return its old value."""
    if not (
        isinstance(counters, types.Array)
        and counters.ndim == 1
        and counters.dtype == types.int64
        and isinstance(index, types.Integer)
    ):
        return None
    signature = types.int64(counters, index, types.int64)

    def codegen(context, builder, sig, args):
        array = context.make_array(sig.args[0])(context, builder, args[0])
        position = context.cast(builder, args[1], sig.args[1], types.intp)
        pointer = cgutils.get_item_pointer(context, builder, sig.args[0], array, [position])
        return builder.atomic_rmw("add", pointer, args[2], "monotonic")

    return signature, codegen


@intrinsic
def _prefetch_row(typingctx, data, row):
    """Hint the CPU to fetch the cache line holding ``data[row, 0]``.

    A 2-D C-contiguous array is expected; float32 rows of up to 4 columns sit
    on one 64-byte line when aligned (the layout's are 8 or 12 bytes).
    Follows pynndescent.utils.prefetch_element.
    """
    if not (isinstance(data, types.Array) and data.ndim == 2):
        return None

    def codegen(context, builder, sig, args):
        from llvmlite import ir

        array_type = sig.args[0]
        array = context.make_array(array_type)(context, builder, args[0])
        r = context.cast(builder, args[1], sig.args[1], types.intp)
        zero = context.get_constant(types.intp, 0)
        pointer = cgutils.get_item_pointer(
            context, builder, array_type, array, [r, zero], wraparound=False
        )
        byte_pointer = ir.IntType(8).as_pointer()
        int32 = ir.IntType(32)
        prefetch = cgutils.get_or_insert_function(
            builder.module,
            ir.FunctionType(ir.VoidType(), [byte_pointer, int32, int32, int32]),
            "llvm.prefetch.p0",
        )
        # read access, high temporal locality, data cache
        builder.call(
            prefetch,
            [builder.bitcast(pointer, byte_pointer), int32(0), int32(3), int32(1)],
        )
        return context.get_dummy_value()

    return types.void(data, row), codegen


def _random_state_from_rng_state(rng_state):
    """Deterministically derive a RandomState from a tau-rand ``rng_state``."""
    seed = np.asarray(rng_state, dtype=np.int64).view(np.uint64) % np.uint64(2**32)
    return np.random.RandomState(seed.astype(np.uint32))


def _csr_rows_sorted(indptr, indices):
    """Whether every CSR row has strictly increasing column indices."""
    if indices.shape[0] < 2:
        return True
    increasing = np.diff(indices) > 0
    # Differences that cross a row boundary are irrelevant.
    row_ends = np.asarray(indptr[1:-1], dtype=np.int64) - 1
    row_ends = row_ends[(row_ends >= 0) & (row_ends < increasing.shape[0])]
    increasing[row_ends] = True
    return bool(np.all(increasing))


def validate_optimizer(optimizer):
    """Validate an optimizer name and return it unchanged."""
    if optimizer not in PUBLIC_OPTIMIZERS:
        choices = ", ".join(repr(value) for value in PUBLIC_OPTIMIZERS)
        raise ValueError(f"Unknown optimizer {optimizer!r}. Must be one of {choices}.")
    return optimizer


@numba.njit(inline="always")
def clip(val):
    """Standard clamping of a value into a fixed range (in this case -4.0 to
    4.0)

    Parameters
    ----------
    val: float
        The value to be clamped.

    Returns
    -------
    The clamped value, now fixed to be in the range -4.0 to 4.0.
    """
    if val > 4.0:
        return 4.0
    elif val < -4.0:
        return -4.0
    else:
        return val


@register_jitable(inline="always")
def _effective_negative_selection_range(n_vertices, resolved):
    """Width actually used by the large Euclidean kernels after resolution."""
    return min(n_vertices, max(200, resolved))


@numba.njit(
    "f4(f4[::1],f4[::1])",
    fastmath=FASTMATH_FLAGS,
    cache=True,
    locals={
        "result": numba.types.float32,
        "diff": numba.types.float32,
        "dim": numba.types.intp,
        "i": numba.types.intp,
    },
)
def rdist(x, y):
    """Reduced Euclidean distance.

    Parameters
    ----------
    x: array of shape (embedding_dim,)
    y: array of shape (embedding_dim,)

    Returns
    -------
    The squared euclidean distance between x and y
    """
    result = 0.0
    dim = x.shape[0]
    for i in range(dim):
        diff = x[i] - y[i]
        result += diff * diff

    return result


def _optimize_layout_euclidean_single_epoch(
    head_embedding,
    tail_embedding,
    head,
    tail,
    n_vertices,
    epochs_per_sample,
    a,
    b,
    rng_state_per_sample,
    gamma,
    dim,
    move_other,
    alpha,
    epochs_per_negative_sample,
    epoch_of_next_negative_sample,
    epoch_of_next_sample,
    n,
    densmap_flag,
    dens_phi_sum,
    dens_re_sum,
    dens_re_cov,
    dens_re_std,
    dens_re_mean,
    dens_lambda,
    dens_R,
    dens_mu,
    dens_mu_tot,
):
    for i in numba.prange(epochs_per_sample.shape[0]):
        if epoch_of_next_sample[i] <= n:
            j = head[i]
            k = tail[i]

            current = head_embedding[j]
            other = tail_embedding[k]

            dist_squared = rdist(current, other)

            if densmap_flag:
                phi = 1.0 / (1.0 + a * pow(dist_squared, b))
                dphi_term = (
                    a * b * pow(dist_squared, b - 1) / (1.0 + a * pow(dist_squared, b))
                )

                q_jk = phi / dens_phi_sum[k]
                q_kj = phi / dens_phi_sum[j]

                drk = q_jk * (
                    (1.0 - b * (1 - phi)) / np.exp(dens_re_sum[k]) + dphi_term
                )
                drj = q_kj * (
                    (1.0 - b * (1 - phi)) / np.exp(dens_re_sum[j]) + dphi_term
                )

                re_std_sq = dens_re_std * dens_re_std
                weight_k = (
                    dens_R[k]
                    - dens_re_cov * (dens_re_sum[k] - dens_re_mean) / re_std_sq
                )
                weight_j = (
                    dens_R[j]
                    - dens_re_cov * (dens_re_sum[j] - dens_re_mean) / re_std_sq
                )

                grad_cor_coeff = (
                    dens_lambda
                    * dens_mu_tot
                    * (weight_k * drk + weight_j * drj)
                    / (dens_mu[i] * dens_re_std)
                    / n_vertices
                )

            if dist_squared > 0.0:
                grad_coeff = -2.0 * a * b * pow(dist_squared, b - 1.0)
                grad_coeff /= a * pow(dist_squared, b) + 1.0
            else:
                grad_coeff = 0.0

            for d in range(dim):
                grad_d = clip(grad_coeff * (current[d] - other[d]))

                if densmap_flag:
                    # FIXME: grad_cor_coeff might be referenced before assignment

                    grad_d += clip(2 * grad_cor_coeff * (current[d] - other[d]))

                current[d] += grad_d * alpha
                if move_other:
                    other[d] += -grad_d * alpha

            epoch_of_next_sample[i] += epochs_per_sample[i]

            n_neg_samples = int(
                (n - epoch_of_next_negative_sample[i]) / epochs_per_negative_sample[i]
            )

            for p in range(n_neg_samples):
                k = tau_rand_int(rng_state_per_sample[j]) % n_vertices

                other = tail_embedding[k]

                dist_squared = rdist(current, other)

                if dist_squared > 0.0:
                    grad_coeff = 2.0 * gamma * b
                    grad_coeff /= (0.001 + dist_squared) * (
                        a * pow(dist_squared, b) + 1
                    )
                elif j == k:
                    continue
                else:
                    grad_coeff = 0.0

                for d in range(dim):
                    if grad_coeff > 0.0:
                        grad_d = clip(grad_coeff * (current[d] - other[d]))
                    else:
                        grad_d = 0
                    current[d] += grad_d * alpha

            epoch_of_next_negative_sample[i] += (
                n_neg_samples * epochs_per_negative_sample[i]
            )


@numba.njit(parallel=True, cache=True)
def _make_repulsion_table(a, b, gamma, scale, bits=7):
    bins = 1 << bits
    table = np.empty(60 * (bins + 1), np.float64)
    # Rows are independent; rebuilt whenever the negative scale adapts.
    for exponent in numba.prange(87, 147):
        power = 2.0 ** (exponent - 127)
        for k in range(bins + 1):
            t = power * (1.0 + k / bins)
            r = np.sqrt(t)
            if gamma <= 0 or scale <= 0 or b <= 0:
                table[(exponent - 87) * (bins + 1) + k] = 0.0
            else:
                c = scale * 2.0 * gamma * b / ((0.001 + t) * (1 + a * t**b))
                table[(exponent - 87) * (bins + 1) + k] = (
                    min(gamma, 16.0) * np.tanh(c * r / gamma) / r
                )
    return table


@numba.njit(inline="always")
def _repulsion_table_lookup(t, table, bits=7):
    rawbits = np.float32(t).view(np.uint32)
    exponent = (rawbits >> np.uint32(23)) & np.uint32(255)
    if exponent < 87 or exponent >= 147:
        return -1.0
    mantissa = rawbits & np.uint32(0x7FFFFF)
    shift = 23 - bits
    k = mantissa >> np.uint32(shift)
    frac = (mantissa & np.uint32((1 << shift) - 1)) * (1.0 / (1 << shift))
    offset = (int(exponent) - 87) * ((1 << bits) + 1) + int(k)
    return table[offset] + frac * (table[offset + 1] - table[offset])


# Empty radial table: tells a kernel to compute repulsion directly.
_NO_REPULSION_TABLE = np.zeros(0, dtype=np.float64)

# Attractive radial table: the coefficient -2ab t^(b-1) / (1 + a t^b) of a
# positive edge at squared distance t, replacing a pow per edge. Graph
# neighbours sit close: on fmnistX 2M, 99.99% of active edges have
# 2^-24 <= t < 2^7. The table covers 2^-30 <= t < 2^10 with 2^7 float32 bins
# per octave (21 KB, L1-resident); outside it the coefficient is computed.
_ATTRACTION_TABLE_BITS = 7
_ATTRACTION_TABLE_EXPONENT_LOW = 97
_ATTRACTION_TABLE_EXPONENT_HIGH = 137


@numba.njit(cache=True)
def _make_attraction_table(a, b):
    bins = 1 << _ATTRACTION_TABLE_BITS
    n_octaves = _ATTRACTION_TABLE_EXPONENT_HIGH - _ATTRACTION_TABLE_EXPONENT_LOW
    table = np.empty(n_octaves * (bins + 1), np.float32)
    for octave in range(n_octaves):
        power = 2.0 ** (octave + _ATTRACTION_TABLE_EXPONENT_LOW - 127)
        for k in range(bins + 1):
            t = power * (1.0 + k / bins)
            table[octave * (bins + 1) + k] = (
                -2.0 * a * b * t ** (b - 1.0) / (1.0 + a * t**b)
            )
    return table


@numba.njit(inline="always")
def _attraction_table_lookup(t, table):
    """Interpolated attractive coefficient, or 1.0 (never a valid value, all
    are negative) when ``t`` is outside the table."""
    rawbits = np.float32(t).view(np.uint32)
    exponent = (rawbits >> np.uint32(23)) & np.uint32(255)
    if exponent < _ATTRACTION_TABLE_EXPONENT_LOW or exponent >= _ATTRACTION_TABLE_EXPONENT_HIGH:
        return np.float32(1.0)
    mantissa = rawbits & np.uint32(0x7FFFFF)
    shift = 23 - _ATTRACTION_TABLE_BITS
    k = mantissa >> np.uint32(shift)
    frac = np.float32((mantissa & np.uint32((1 << shift) - 1)) * (1.0 / (1 << shift)))
    offset = (int(exponent) - _ATTRACTION_TABLE_EXPONENT_LOW) * (
        (1 << _ATTRACTION_TABLE_BITS) + 1
    ) + int(k)
    return table[offset] + frac * (table[offset + 1] - table[offset])


@numba.njit(
    "void(f4[:, ::1], f4[:, ::1], i4[::1], i4[::1], i8, f8[::1], f8, f8, f8, i8, f8, f8[::1], f8[::1], f8[::1], i8, f4[:, ::1], i4[::1], i4[::1], i4[::1], i8, i8, f8, b1, f8[::1])",
    fastmath=FASTMATH_FLAGS,
    parallel=True,
    cache=True,
    locals={
        "updates": numba.types.float32[:, ::1],
        "from_node": numba.types.intp,
        "to_node": numba.types.intp,
        "raw_index": numba.types.intp,
        "dist_squared": numba.types.float32,
        "grad_coeff": numba.types.float32,
        "grad_d": numba.types.float32,
    },
)
def optimize_layout_euclidean_single_epoch_momentum(
    head_embedding,
    tail_embedding,
    csr_indptr,
    csr_indices,
    n_vertices,
    epochs_per_sample,
    a,
    b,
    gamma,
    dim,
    alpha,
    epochs_per_negative_sample,
    epoch_of_next_negative_sample,
    epoch_of_next_sample,
    n,
    updates,
    from_node_order,
    to_node_order,
    source_ranks,
    block_size=4096,
    negative_selection_range=200_000,
    negative_sample_scale=-1.0,
    exclude_graph_neighbors=False,
    radial_table=_NO_REPULSION_TABLE,
):
    use_radial_table = radial_table.shape[0] > 0
    n_from_vertices = csr_indptr.shape[0] - 1
    transform_mode = n_from_vertices != n_vertices
    # At least 200 candidates, but never more than the reference embedding
    # holds; otherwise the window start would be negative (out-of-bounds).
    negative_selection_range = _effective_negative_selection_range(
        n_vertices, negative_selection_range
    )
    if negative_sample_scale < 0.0:
        negative_sample_scaling = negative_selection_range / n_vertices
    else:
        negative_sample_scaling = negative_sample_scale
    for block_start in range(0, n_from_vertices, block_size):
        block_end = min(block_start + block_size, n_from_vertices)
        for node_idx in numba.prange(block_start, block_end):
            from_node = from_node_order[node_idx]
            current = head_embedding[from_node]

            for raw_index in range(csr_indptr[from_node], csr_indptr[from_node + 1]):
                if epoch_of_next_sample[raw_index] <= n:
                    to_node = csr_indices[raw_index]
                    other = tail_embedding[to_node]

                    dist_squared = rdist(current, other)

                    if dist_squared > 0.0:
                        grad_coeff = -2.0 * a * b * pow(dist_squared, b - 1.0)
                        grad_coeff /= a * pow(dist_squared, b) + 1.0
                        for d in range(dim):
                            grad_d = grad_coeff * (current[d] - other[d])
                            updates[from_node, d] += grad_d * alpha

                    epoch_of_next_sample[raw_index] += epochs_per_sample[raw_index]

                    n_neg_samples = int(
                        (n - epoch_of_next_negative_sample[raw_index])
                        / epochs_per_negative_sample[raw_index]
                    )

                    for p in range(n_neg_samples):
                        to_node_raw_selection = (
                            raw_index * (n + p + 1)
                        ) % negative_selection_range
                        range_start = (
                            source_ranks[from_node] - negative_selection_range // 2
                        )
                        if range_start < 0:
                            range_start = 0
                        elif range_start + negative_selection_range > n_vertices:
                            range_start = n_vertices - negative_selection_range
                        to_node = to_node_order[range_start + to_node_raw_selection]
                        if exclude_graph_neighbors:
                            if not transform_mode and to_node == from_node:
                                continue
                            edge_start = csr_indptr[from_node]
                            edge_end = csr_indptr[from_node + 1]
                            edge_position = np.searchsorted(
                                csr_indices[edge_start:edge_end], to_node
                            )
                            if (
                                edge_position < edge_end - edge_start
                                and csr_indices[edge_start + edge_position] == to_node
                            ):
                                continue
                        other = tail_embedding[to_node]

                        dist_squared = rdist(current, other)

                        if dist_squared > 0.0 and use_radial_table:
                            coeff = _repulsion_table_lookup(dist_squared, radial_table, 9)
                            if coeff >= 0.0:
                                for d in range(dim):
                                    updates[from_node, d] += (
                                        alpha * coeff * (current[d] - other[d])
                                    )
                                continue
                        if dist_squared > 0.0:
                            grad_coeff = negative_sample_scaling * 2.0 * gamma * b
                            grad_coeff /= (0.001 + dist_squared) * (
                                a * pow(dist_squared, b) + 1
                            )

                            if grad_coeff > 0.0:
                                grad_norm = np.sqrt(
                                    grad_coeff * grad_coeff * dist_squared
                                )
                                scale = (
                                    min(gamma, 16.0)
                                    * np.tanh(grad_norm / gamma)
                                    / grad_norm
                                )
                                for d in range(dim):
                                    updates[from_node, d] += (
                                        alpha
                                        * grad_coeff
                                        * (current[d] - other[d])
                                        * scale
                                    )

                    epoch_of_next_negative_sample[raw_index] += (
                        n_neg_samples * epochs_per_negative_sample[raw_index]
                    )

        for node_idx in numba.prange(block_start, block_end):
            from_node = from_node_order[node_idx]
            for d in range(dim):
                head_embedding[from_node, d] += updates[from_node, d]


@numba.njit(
    "void(f4[:, ::1], f4[:, ::1], i4[::1], i4[::1], f4[::1], i8, f8[::1], f8, f8, f8, i8, f8, f8[::1], f8[::1], f8[::1], i8, f4[:, ::1], i4[::1], i4[::1], b1)",
    fastmath=FASTMATH_FLAGS,
    parallel=True,
    cache=True,
    locals={
        "updates": numba.types.float32[:, ::1],
        "from_node": numba.types.intp,
        "to_node": numba.types.intp,
        "raw_index": numba.types.intp,
        "dist_squared": numba.types.float32,
        "grad_coeff": numba.types.float32,
        "grad_d": numba.types.float32,
    },
)
def optimize_small_layout_euclidean_single_epoch_momentum(
    head_embedding,
    tail_embedding,
    csr_indptr,
    csr_indices,
    csr_data,
    n_vertices,
    epochs_per_sample,
    a,
    b,
    gamma,
    dim,
    alpha,
    epochs_per_negative_sample,
    epoch_of_next_negative_sample,
    epoch_of_next_sample,
    n,
    updates,
    from_node_order,
    to_node_order,
    exclude_graph_neighbors=False,
):
    n_from_vertices = csr_indptr.shape[0] - 1
    transform_mode = n_from_vertices != n_vertices
    for node_idx in numba.prange(n_from_vertices):
        from_node = from_node_order[node_idx]
        current = head_embedding[from_node]
        for raw_index in range(csr_indptr[from_node], csr_indptr[from_node + 1]):
            if epoch_of_next_sample[raw_index] <= n:
                to_node = csr_indices[raw_index]
                other = tail_embedding[to_node]

                dist_squared = rdist(current, other)
                if dist_squared > 0.0:
                    grad_coeff = -2.0 * a * b * pow(dist_squared, b - 1.0)
                    grad_coeff /= a * pow(dist_squared, b) + 1.0
                    for d in range(dim):
                        updates[from_node, d] += (
                            SMALL_LAYOUT_ATTRACTION_SCALE
                            * alpha
                            * grad_coeff
                            * (current[d] - other[d])
                        )

                epoch_of_next_sample[raw_index] += epochs_per_sample[raw_index]

                n_neg_samples = int(
                    (n - epoch_of_next_negative_sample[raw_index])
                    / epochs_per_negative_sample[raw_index]
                )

                accepted_negatives = 0
                candidate_attempts = 0
                max_candidate_attempts = max(1, n_neg_samples) * n_vertices
                while (
                    accepted_negatives < n_neg_samples
                    and candidate_attempts < max_candidate_attempts
                ):
                    if exclude_graph_neighbors:
                        candidate_rank = (
                            raw_index * (n + 1) + candidate_attempts
                        ) % n_vertices
                    else:
                        candidate_rank = (
                            raw_index * (n + accepted_negatives + 1)
                        ) % n_vertices
                    candidate_attempts += 1
                    to_node = to_node_order[candidate_rank]
                    if exclude_graph_neighbors:
                        if not transform_mode and to_node == from_node:
                            continue
                        edge_start = csr_indptr[from_node]
                        edge_end = csr_indptr[from_node + 1]
                        edge_position = np.searchsorted(
                            csr_indices[edge_start:edge_end], to_node
                        )
                        if (
                            edge_position < edge_end - edge_start
                            and csr_indices[edge_start + edge_position] == to_node
                        ):
                            continue
                    accepted_negatives += 1
                    other = tail_embedding[to_node]

                    dist_squared = rdist(current, other)

                    if dist_squared > 0.0:
                        grad_coeff = 2.0 * gamma * b
                        grad_coeff /= (0.001 + dist_squared) * (
                            a * pow(dist_squared, b) + 1
                        )

                        if grad_coeff > 0.0:
                            grad_norm = np.sqrt(grad_coeff * grad_coeff * dist_squared)
                            scale = (
                                min(gamma, 16.0)
                                * np.tanh(grad_norm / gamma)
                                / grad_norm
                            )
                            for d in range(dim):
                                updates[from_node, d] += (
                                    alpha * grad_coeff * (current[d] - other[d]) * scale
                                )

                epoch_of_next_negative_sample[raw_index] += (
                    n_neg_samples * epochs_per_negative_sample[raw_index]
                )

    for node_idx in numba.prange(n_from_vertices):
        from_node = from_node_order[node_idx]
        for d in range(dim):
            head_embedding[from_node, d] += updates[from_node, d]


@numba.njit(inline="always")
def get_range_limits(center, range_size, array_length):
    half_size = range_size // 2
    start = center - half_size

    # Handle boundary conditions
    if start < 0:
        start = 0
    elif start + range_size > array_length:
        start = max(0, array_length - range_size)

    return start


def _sample_negative_force_ratio(
    embedding,
    to_node_order,
    csr_indptr,
    csr_indices,
    selection_range,
    a,
    b,
    gamma,
    random_state,
    n_sources,
    negatives_per_source,
    exclude_graph_neighbors,
):
    """Robustly estimate global/local unscaled resultant-force ratio."""
    n_vertices = embedding.shape[0]
    n_sources = min(n_sources, n_vertices)
    source_ranks = random_state.randint(0, n_vertices, size=n_sources)
    sources = to_node_order[source_ranks]
    starts = np.clip(
        source_ranks - selection_range // 2, 0, n_vertices - selection_range
    )
    local_ranks = starts[:, None] + random_state.randint(
        0, selection_range, size=(n_sources, negatives_per_source)
    )
    global_ranks = random_state.randint(
        0, n_vertices, size=(n_sources, negatives_per_source)
    )

    def resultants(candidate_ranks):
        candidates = to_node_order[candidate_ranks]
        delta = embedding[sources, None, :] - embedding[candidates]
        distance_squared = np.sum(delta * delta, axis=2)
        coefficient = 2.0 * gamma * b
        coefficient /= (0.001 + distance_squared) * (
            a * np.power(distance_squared, b) + 1.0
        )
        gradient_norm = coefficient * np.sqrt(distance_squared)
        clipping = np.ones_like(gradient_norm)
        nonzero = gradient_norm > 0.0
        clipping[nonzero] = (
            gamma * np.tanh(gradient_norm[nonzero] / gamma) / gradient_norm[nonzero]
        )
        vectors = coefficient[:, :, None] * delta * clipping[:, :, None]
        if exclude_graph_neighbors:
            for source_index, source in enumerate(sources):
                neighbors = csr_indices[csr_indptr[source] : csr_indptr[source + 1]]
                invalid = np.isin(candidates[source_index], neighbors)
                invalid |= candidates[source_index] == source
                vectors[source_index, invalid] = 0.0
        return np.linalg.norm(np.sum(vectors, axis=1), axis=1)

    global_resultants = resultants(global_ranks)
    local_resultants = resultants(local_ranks)
    valid = (global_resultants > 0.0) & (local_resultants > 0.0)
    if not np.any(valid):
        return 1.0
    log_ratios = np.log(global_resultants[valid]) - np.log(local_resultants[valid])
    lower, upper = np.quantile(log_ratios, [0.1, 0.9])
    return float(np.exp(np.mean(np.clip(log_ratios, lower, upper))))


@numba.njit(
    "void(f4[:, ::1], f4[:, ::1], i4[::1], i4[::1], i8, f8[::1], f8, f8, f8, i8, f8, f8[::1], f8[::1], f8[::1], i8, f4[:, ::1], f4[:, ::1], f4[:, ::1], f8, f8, i4[::1], i4[::1], i4[::1], i8, i8, f8, b1)",
    fastmath=FASTMATH_FLAGS,
    parallel=True,
    cache=True,
    locals={
        "updates": numba.types.float32[:, ::1],
        "from_node": numba.types.intp,
        "to_node": numba.types.intp,
        "raw_index": numba.types.intp,
        "dist_squared": numba.types.float32,
        "grad_coeff": numba.types.float32,
        "grad_d": numba.types.float32,
    },
)
def optimize_layout_euclidean_single_epoch_adam(
    head_embedding,
    tail_embedding,
    csr_indptr,
    csr_indices,
    n_vertices,
    epochs_per_sample,
    a,
    b,
    gamma,
    dim,
    alpha,
    epochs_per_negative_sample,
    epoch_of_next_negative_sample,
    epoch_of_next_sample,
    n,
    updates,
    adam_m,
    adam_v,
    beta1,
    beta2,
    from_node_order,
    to_node_order,
    source_ranks,
    block_size=256,
    negative_selection_range=200_000,
    negative_sample_scale=-1.0,
    exclude_graph_neighbors=False,
):
    n_from_vertices = csr_indptr.shape[0] - 1
    # At least 200 candidates, but never more than the reference embedding
    # holds; otherwise the window start would be negative (out-of-bounds).
    negative_selection_range = _effective_negative_selection_range(
        n_vertices, negative_selection_range
    )
    if negative_sample_scale < 0.0:
        negative_sample_scaling = negative_selection_range / n_vertices
    else:
        negative_sample_scaling = negative_sample_scale
    transform_mode = from_node_order.shape[0] != to_node_order.shape[0]
    for block_start in range(0, n_from_vertices, block_size):
        block_end = min(block_start + block_size, n_from_vertices)
        for raw_idx in numba.prange(block_start, block_end):
            node_idx = from_node_order[raw_idx]
            if transform_mode:
                from_node = node_idx
            else:
                from_node = to_node_order[node_idx]
            current = head_embedding[from_node]

            for raw_index in range(csr_indptr[from_node], csr_indptr[from_node + 1]):
                if epoch_of_next_sample[raw_index] <= n:
                    to_node = csr_indices[raw_index]
                    other = tail_embedding[to_node]

                    dist_squared = rdist(current, other)

                    if dist_squared > 0.0:
                        grad_coeff = -2.0 * a * b * pow(dist_squared, b - 1.0)
                        grad_coeff /= a * pow(dist_squared, b) + 1.0
                        for d in range(dim):
                            grad_d = grad_coeff * (current[d] - other[d])
                            updates[from_node, d] += grad_d

                    epoch_of_next_sample[raw_index] += epochs_per_sample[raw_index]

                    n_neg_samples = int(
                        (n - epoch_of_next_negative_sample[raw_index])
                        / epochs_per_negative_sample[raw_index]
                    )

                    for p in range(n_neg_samples):
                        to_node_raw_selection = (
                            raw_index * (n + p + 1)
                        ) % negative_selection_range
                        range_start = get_range_limits(
                            source_ranks[from_node],
                            negative_selection_range,
                            n_vertices,
                        )
                        to_node = to_node_order[
                            (range_start + to_node_raw_selection) % n_vertices
                        ]
                        if exclude_graph_neighbors:
                            if not transform_mode and to_node == from_node:
                                continue
                            edge_start = csr_indptr[from_node]
                            edge_end = csr_indptr[from_node + 1]
                            edge_position = np.searchsorted(
                                csr_indices[edge_start:edge_end], to_node
                            )
                            if (
                                edge_position < edge_end - edge_start
                                and csr_indices[edge_start + edge_position] == to_node
                            ):
                                continue
                        other = tail_embedding[to_node]

                        dist_squared = rdist(current, other)

                        if dist_squared > 0.0:
                            grad_coeff = negative_sample_scaling * 2.0 * gamma * b
                            grad_coeff /= (0.001 + dist_squared) * (
                                a * pow(dist_squared, b) + 1
                            )

                            if grad_coeff > 0.0:
                                grad_norm = np.sqrt(
                                    grad_coeff * grad_coeff * dist_squared
                                )
                                scale = (
                                    min(gamma, 16.0)
                                    * np.tanh(grad_norm / gamma)
                                    / grad_norm
                                )
                                for d in range(dim):
                                    updates[from_node, d] += (
                                        grad_coeff * (current[d] - other[d]) * scale
                                    )

                    epoch_of_next_negative_sample[raw_index] += (
                        n_neg_samples * epochs_per_negative_sample[raw_index]
                    )

        for raw_idx in numba.prange(block_start, block_end):
            node_idx = from_node_order[raw_idx]
            if transform_mode:
                from_node = node_idx
            else:
                from_node = to_node_order[node_idx]
            for d in range(dim):
                if updates[from_node, d] != 0.0:
                    adam_m[from_node, d] = (
                        beta1 * adam_m[from_node, d]
                        + (1.0 - beta1) * updates[from_node, d]
                    )
                    adam_v[from_node, d] = (
                        beta2 * adam_v[from_node, d]
                        + (1.0 - beta2) * updates[from_node, d] ** 2
                    )
                    m_est = adam_m[from_node, d] / (1.0 - pow(beta1, n + 1))
                    v_est = adam_v[from_node, d] / (1.0 - pow(beta2, n + 1))
                    head_embedding[from_node, d] += (
                        alpha * m_est / (np.sqrt(v_est) + ADAM_EPSILON)
                    )


@numba.njit(
    "void(f4[:, ::1], f4[:, ::1], i4[::1], i4[::1], f4[::1], i8, f8[::1], f8, f8, f8, i8, f8, f8[::1], f8[::1], f8[::1], i8, f4[:, ::1], f4[:, ::1], f4[:, ::1], f8, f8, i4[::1], i4[::1], b1)",
    fastmath=FASTMATH_FLAGS,
    parallel=True,
    cache=True,
    locals={
        "updates": numba.types.float32[:, ::1],
        "from_node": numba.types.intp,
        "to_node": numba.types.intp,
        "raw_index": numba.types.intp,
        "dist_squared": numba.types.float32,
        "grad_coeff": numba.types.float32,
        "grad_d": numba.types.float32,
    },
)
def optimize_small_layout_euclidean_single_epoch_adam(
    head_embedding,
    tail_embedding,
    csr_indptr,
    csr_indices,
    csr_data,
    n_vertices,
    epochs_per_sample,
    a,
    b,
    gamma,
    dim,
    alpha,
    epochs_per_negative_sample,
    epoch_of_next_negative_sample,
    epoch_of_next_sample,
    n,
    updates,
    adam_m,
    adam_v,
    beta1,
    beta2,
    from_node_order,
    to_node_order,
    exclude_graph_neighbors=False,
):
    n_from_vertices = csr_indptr.shape[0] - 1
    transform_mode = from_node_order.shape[0] != to_node_order.shape[0]
    for raw_idx in numba.prange(n_from_vertices):
        node_idx = from_node_order[raw_idx]
        if transform_mode:
            from_node = node_idx
        else:
            from_node = to_node_order[node_idx]
        current = head_embedding[from_node]

        for raw_index in range(csr_indptr[from_node], csr_indptr[from_node + 1]):
            if epoch_of_next_sample[raw_index] <= n:
                to_node = csr_indices[raw_index]
                other = tail_embedding[to_node]
                dist_squared = rdist(current, other)

                if dist_squared > 0.0:
                    grad_coeff = -2.0 * a * b * pow(dist_squared, b - 1.0)
                    grad_coeff /= a * pow(dist_squared, b) + 1.0
                    for d in range(dim):
                        updates[from_node, d] += (
                            SMALL_LAYOUT_ATTRACTION_SCALE
                            * grad_coeff
                            * (current[d] - other[d])
                        )

                epoch_of_next_sample[raw_index] += epochs_per_sample[raw_index]
                n_neg_samples = int(
                    (n - epoch_of_next_negative_sample[raw_index])
                    / epochs_per_negative_sample[raw_index]
                )

                accepted_negatives = 0
                candidate_attempts = 0
                max_candidate_attempts = max(1, n_neg_samples) * n_vertices
                while (
                    accepted_negatives < n_neg_samples
                    and candidate_attempts < max_candidate_attempts
                ):
                    if exclude_graph_neighbors:
                        candidate_rank = (
                            raw_index * (n + 1) + candidate_attempts
                        ) % n_vertices
                    else:
                        candidate_rank = (
                            raw_index * (n + accepted_negatives + 1)
                        ) % n_vertices
                    candidate_attempts += 1
                    to_node = to_node_order[candidate_rank]
                    if exclude_graph_neighbors:
                        if not transform_mode and to_node == from_node:
                            continue
                        edge_start = csr_indptr[from_node]
                        edge_end = csr_indptr[from_node + 1]
                        edge_position = np.searchsorted(
                            csr_indices[edge_start:edge_end], to_node
                        )
                        if (
                            edge_position < edge_end - edge_start
                            and csr_indices[edge_start + edge_position] == to_node
                        ):
                            continue
                    accepted_negatives += 1
                    other = tail_embedding[to_node]
                    dist_squared = rdist(current, other)

                    if dist_squared > 0.0:
                        grad_coeff = 2.0 * gamma * b
                        grad_coeff /= (0.001 + dist_squared) * (
                            a * pow(dist_squared, b) + 1
                        )
                        if grad_coeff > 0.0:
                            grad_norm = np.sqrt(grad_coeff * grad_coeff * dist_squared)
                            scale = (
                                min(gamma, 16.0)
                                * np.tanh(grad_norm / gamma)
                                / grad_norm
                            )
                            for d in range(dim):
                                updates[from_node, d] += (
                                    grad_coeff * (current[d] - other[d]) * scale
                                )

                epoch_of_next_negative_sample[raw_index] += (
                    n_neg_samples * epochs_per_negative_sample[raw_index]
                )

    for raw_idx in numba.prange(n_from_vertices):
        node_idx = from_node_order[raw_idx]
        if transform_mode:
            from_node = node_idx
        else:
            from_node = to_node_order[node_idx]
        for d in range(dim):
            if updates[from_node, d] != 0.0:
                adam_m[from_node, d] = (
                    beta1 * adam_m[from_node, d] + (1.0 - beta1) * updates[from_node, d]
                )
                adam_v[from_node, d] = (
                    beta2 * adam_v[from_node, d]
                    + (1.0 - beta2) * updates[from_node, d] ** 2
                )
                m_est = adam_m[from_node, d] / (1.0 - pow(beta1, n + 1))
                v_est = adam_v[from_node, d] / (1.0 - pow(beta2, n + 1))
                head_embedding[from_node, d] += (
                    alpha * m_est / (np.sqrt(v_est) + ADAM_EPSILON)
                )


@numba.njit(
    fastmath=FASTMATH_FLAGS,
    parallel=True,
    cache=True,
    locals={
        "updates": numba.types.float32[:, ::1],
        "from_node": numba.types.intp,
        "to_node": numba.types.intp,
        "raw_index": numba.types.intp,
        "dist_squared": numba.types.float32,
        "grad_coeff": numba.types.float32,
        "grad_cor_coeff": numba.types.float32,
        "grad_d": numba.types.float32,
        "dphi_term": numba.types.float32,
        "phi": numba.types.float32,
        "q_jk": numba.types.float32,
        "q_kj": numba.types.float32,
        "drk": numba.types.float32,
        "drj": numba.types.float32,
    },
)
def optimize_layout_euclidean_single_epoch_momentum_densmap(
    head_embedding,
    tail_embedding,
    csr_indptr,
    csr_indices,
    n_vertices,
    epochs_per_sample,
    a,
    b,
    gamma,
    dim,
    alpha,
    epochs_per_negative_sample,
    epoch_of_next_negative_sample,
    epoch_of_next_sample,
    n,
    dens_phi_sum,
    dens_re_sum,
    dens_re_cov,
    dens_re_std,
    dens_re_mean,
    dens_lambda,
    dens_R,
    dens_mu,
    dens_mu_tot,
    updates,
    node_order,
    block_size=256,
    densmap_flag=True,
):
    for block_start in range(0, head_embedding.shape[0], block_size):
        block_end = min(block_start + block_size, head_embedding.shape[0])
        for node_idx in numba.prange(block_start, block_end):
            from_node = node_order[node_idx]
            current = head_embedding[from_node]

            for raw_index in range(csr_indptr[from_node], csr_indptr[from_node + 1]):
                if epoch_of_next_sample[raw_index] <= n:
                    to_node = csr_indices[raw_index]
                    other = tail_embedding[to_node]

                    dist_squared = rdist(current, other)

                    if densmap_flag:
                        phi = 1.0 / (1.0 + a * pow(dist_squared, b))
                        dphi_term = (
                            a
                            * b
                            * pow(dist_squared, b - 1)
                            / (1.0 + a * pow(dist_squared, b))
                        )

                        q_jk = phi / dens_phi_sum[to_node]
                        q_kj = phi / dens_phi_sum[from_node]

                        drk = q_jk * (
                            (1.0 - b * (1 - phi)) / np.exp(dens_re_sum[to_node])
                            + dphi_term
                        )
                        drj = q_kj * (
                            (1.0 - b * (1 - phi)) / np.exp(dens_re_sum[from_node])
                            + dphi_term
                        )

                        re_std_sq = dens_re_std * dens_re_std
                        weight_k = (
                            dens_R[to_node]
                            - dens_re_cov
                            * (dens_re_sum[to_node] - dens_re_mean)
                            / re_std_sq
                        )
                        weight_j = (
                            dens_R[from_node]
                            - dens_re_cov
                            * (dens_re_sum[from_node] - dens_re_mean)
                            / re_std_sq
                        )

                        grad_cor_coeff = (
                            dens_lambda
                            * dens_mu_tot
                            * (weight_k * drk + weight_j * drj)
                            / (dens_mu[raw_index] * dens_re_std)
                            / n_vertices
                        )
                    else:
                        grad_cor_coeff = 0.0

                    if dist_squared > 0.0:
                        grad_coeff = -2.0 * a * b * pow(dist_squared, b - 1.0)
                        grad_coeff /= a * pow(dist_squared, b) + 1.0
                        for d in range(dim):
                            grad_d = clip(grad_coeff * (current[d] - other[d]))
                            grad_d += clip(2 * grad_cor_coeff * (current[d] - other[d]))

                            updates[from_node, d] += grad_d * alpha

                    epoch_of_next_sample[raw_index] += epochs_per_sample[raw_index]

                    n_neg_samples = int(
                        (n - epoch_of_next_negative_sample[raw_index])
                        / epochs_per_negative_sample[raw_index]
                    )

                    for p in range(n_neg_samples):
                        to_node = node_order[(raw_index * (n + p + 1)) % n_vertices]

                        other = tail_embedding[to_node]

                        dist_squared = rdist(current, other)

                        if dist_squared > 0.0:
                            grad_coeff = 2.0 * gamma * b
                            grad_coeff /= (0.001 + dist_squared) * (
                                a * pow(dist_squared, b) + 1
                            )

                            for d in range(dim):
                                if grad_coeff > 0.0:
                                    grad_d = clip(grad_coeff * (current[d] - other[d]))
                                    updates[from_node, d] += grad_d * alpha

                    epoch_of_next_negative_sample[raw_index] += (
                        n_neg_samples * epochs_per_negative_sample[raw_index]
                    )

        for node_idx in numba.prange(block_start, block_end):
            from_node = node_order[node_idx]
            for d in range(dim):
                head_embedding[from_node, d] += updates[from_node, d]


@numba.njit(
    fastmath=FASTMATH_FLAGS,
    parallel=True,
    cache=True,
    locals={
        "updates": numba.types.float32[:, ::1],
        "from_node": numba.types.intp,
        "to_node": numba.types.intp,
        "raw_index": numba.types.intp,
        "dist_squared": numba.types.float32,
        "grad_coeff": numba.types.float32,
        "grad_d": numba.types.float32,
    },
)
def optimize_layout_euclidean_single_epoch_adam_densmap(
    head_embedding,
    tail_embedding,
    csr_indptr,
    csr_indices,
    n_vertices,
    epochs_per_sample,
    a,
    b,
    gamma,
    dim,
    alpha,
    epochs_per_negative_sample,
    epoch_of_next_negative_sample,
    epoch_of_next_sample,
    n,
    dens_phi_sum,
    dens_re_sum,
    dens_re_cov,
    dens_re_std,
    dens_re_mean,
    dens_lambda,
    dens_R,
    dens_mu,
    dens_mu_tot,
    updates,
    adam_m,
    adam_v,
    beta1,
    beta2,
    node_order,
    block_size=256,
    densmap_flag=True,
):
    for block_start in range(0, n_vertices, block_size):
        block_end = min(block_start + block_size, n_vertices)
        for node_idx in numba.prange(block_start, block_end):
            from_node = node_order[node_idx]
            current = head_embedding[from_node]

            for raw_index in range(csr_indptr[from_node], csr_indptr[from_node + 1]):
                if epoch_of_next_sample[raw_index] <= n:
                    to_node = csr_indices[raw_index]
                    other = tail_embedding[to_node]

                    # DensMAP's phi and force equations are defined on squared
                    # Euclidean distance; keep this objective independent of
                    # whether Adam or momentum applies the accumulated update.
                    dist_squared = rdist(current, other)

                    if densmap_flag:
                        phi = 1.0 / (1.0 + a * pow(dist_squared, b))
                        dphi_term = (
                            a
                            * b
                            * pow(dist_squared, b - 1)
                            / (1.0 + a * pow(dist_squared, b))
                        )

                        q_jk = phi / dens_phi_sum[to_node]
                        q_kj = phi / dens_phi_sum[from_node]

                        drk = q_jk * (
                            (1.0 - b * (1 - phi)) / np.exp(dens_re_sum[to_node])
                            + dphi_term
                        )
                        drj = q_kj * (
                            (1.0 - b * (1 - phi)) / np.exp(dens_re_sum[from_node])
                            + dphi_term
                        )

                        re_std_sq = dens_re_std * dens_re_std
                        weight_k = (
                            dens_R[to_node]
                            - dens_re_cov
                            * (dens_re_sum[to_node] - dens_re_mean)
                            / re_std_sq
                        )
                        weight_j = (
                            dens_R[from_node]
                            - dens_re_cov
                            * (dens_re_sum[from_node] - dens_re_mean)
                            / re_std_sq
                        )

                        grad_cor_coeff = (
                            dens_lambda
                            * dens_mu_tot
                            * (weight_k * drk + weight_j * drj)
                            / (dens_mu[raw_index] * dens_re_std)
                            / n_vertices
                        )
                    else:
                        grad_cor_coeff = 0.0

                    if dist_squared > 0.0:
                        grad_coeff = -2.0 * a * b * pow(dist_squared, b - 1.0)
                        grad_coeff /= a * pow(dist_squared, b) + 1.0
                        for d in range(dim):
                            grad_d = clip(grad_coeff * (current[d] - other[d]))
                            grad_d += clip(2 * grad_cor_coeff * (current[d] - other[d]))
                            updates[from_node, d] += grad_d

                    epoch_of_next_sample[raw_index] += epochs_per_sample[raw_index]

                    n_neg_samples = int(
                        (n - epoch_of_next_negative_sample[raw_index])
                        / epochs_per_negative_sample[raw_index]
                    )

                    for p in range(n_neg_samples):
                        to_node = node_order[(raw_index * (n + p + 1)) % n_vertices]

                        other = tail_embedding[to_node]

                        dist_squared = rdist(current, other)

                        if dist_squared > 0.0:
                            grad_coeff = 2.0 * gamma * b
                            grad_coeff /= (0.001 + dist_squared) * (
                                a * pow(dist_squared, b) + 1
                            )

                            if grad_coeff > 0.0:
                                for d in range(dim):
                                    grad_d = clip(grad_coeff * (current[d] - other[d]))
                                    updates[from_node, d] += grad_d

                    epoch_of_next_negative_sample[raw_index] += (
                        n_neg_samples * epochs_per_negative_sample[raw_index]
                    )

        for node_idx in numba.prange(block_start, block_end):
            from_node = node_order[node_idx]
            for d in range(dim):
                if updates[from_node, d] != 0.0:
                    adam_m[from_node, d] = (
                        beta1 * adam_m[from_node, d]
                        + (1.0 - beta1) * updates[from_node, d]
                    )
                    adam_v[from_node, d] = (
                        beta2 * adam_v[from_node, d]
                        + (1.0 - beta2) * updates[from_node, d] ** 2
                    )
                    m_est = adam_m[from_node, d] / (1.0 - pow(beta1, n + 1))
                    v_est = adam_v[from_node, d] / (1.0 - pow(beta2, n + 1))
                    head_embedding[from_node, d] += (
                        alpha * m_est / (np.sqrt(v_est) + ADAM_EPSILON)
                    )


@numba.njit(
    "void(f4[:, ::1], f4[:, ::1], i4[::1], i4[::1], f8, f8, f4[::1], f4[::1])",
    fastmath=FASTMATH_FLAGS,
    parallel=True,
    cache=True,
    locals={
        "j": numba.types.intp,
        "k": numba.types.intp,
        "raw_index": numba.types.intp,
        "current": numba.types.float32[::1],
        "other": numba.types.float32[::1],
        "dist_squared": numba.types.float32,
        "phi": numba.types.float32,
    },
)
def _optimize_layout_euclidean_densmap_epoch_init_csr(
    head_embedding,
    tail_embedding,
    indptr,
    indices,
    a,
    b,
    re_sum,
    phi_sum,
):
    re_sum.fill(0)
    phi_sum.fill(0)

    # Each edge contributes to both endpoints, so accumulating inside the
    # parallel loop would race on ``k``. Compute the per-edge terms in parallel
    # and accumulate serially to keep seeded runs reproducible.
    edge_phi = np.empty(indices.shape[0], dtype=np.float32)
    edge_dist_squared = np.empty(indices.shape[0], dtype=np.float32)
    for j in numba.prange(indptr.shape[0] - 1):
        for raw_index in range(indptr[j], indptr[j + 1]):
            k = indices[raw_index]

            current = head_embedding[j]
            other = tail_embedding[k]
            dist_squared = rdist(current, other)

            phi = 1.0 / (1.0 + a * pow(dist_squared, b))
            edge_phi[raw_index] = phi
            edge_dist_squared[raw_index] = dist_squared

    for j in range(indptr.shape[0] - 1):
        for raw_index in range(indptr[j], indptr[j + 1]):
            k = indices[raw_index]
            phi = edge_phi[raw_index]
            dist_squared = edge_dist_squared[raw_index]
            re_sum[j] += phi * dist_squared
            re_sum[k] += phi * dist_squared
            phi_sum[j] += phi
            phi_sum[k] += phi

    epsilon = 1e-8
    for i in range(re_sum.shape[0]):
        if phi_sum[i] > 0:
            re_sum[i] = np.log(epsilon + (re_sum[i] / phi_sum[i]))


_nb_optimize_layout_euclidean_single_epoch = numba.njit(
    _optimize_layout_euclidean_single_epoch,
    fastmath=COMPATIBILITY_FASTMATH_FLAGS,
    parallel=False,
)

_nb_optimize_layout_euclidean_single_epoch_parallel = numba.njit(
    _optimize_layout_euclidean_single_epoch,
    fastmath=COMPATIBILITY_FASTMATH_FLAGS,
    parallel=True,
)


def _optimize_layout_euclidean_densmap_epoch_init(
    head_embedding,
    tail_embedding,
    head,
    tail,
    a,
    b,
    re_sum,
    phi_sum,
):
    re_sum.fill(0)
    phi_sum.fill(0)

    for i in numba.prange(head.size):
        j = head[i]
        k = tail[i]

        current = head_embedding[j]
        other = tail_embedding[k]
        dist_squared = rdist(current, other)

        phi = 1.0 / (1.0 + a * pow(dist_squared, b))

        re_sum[j] += phi * dist_squared
        re_sum[k] += phi * dist_squared
        phi_sum[j] += phi
        phi_sum[k] += phi

    epsilon = 1e-8
    for i in range(re_sum.size):
        if phi_sum[i] > 0:
            re_sum[i] = np.log(epsilon + (re_sum[i] / phi_sum[i]))


_nb_densmap_epoch_init_compatibility = numba.njit(
    _optimize_layout_euclidean_densmap_epoch_init,
    fastmath=COMPATIBILITY_FASTMATH_FLAGS,
    parallel=False,
)
# Parallel densMAP statistics race on shared accumulators, exactly as in 0.5.x;
# this variant is only used for unseeded (non-reproducible) compatibility runs.
_nb_densmap_epoch_init_compatibility_parallel = numba.njit(
    _optimize_layout_euclidean_densmap_epoch_init,
    fastmath=COMPATIBILITY_FASTMATH_FLAGS,
    parallel=True,
)

_nb_optimize_layout_generic_single_epoch = None


def _get_optimize_layout_euclidean_single_epoch_fn(parallel: bool = False):
    if parallel:
        return _nb_optimize_layout_euclidean_single_epoch_parallel
    else:
        return _nb_optimize_layout_euclidean_single_epoch


def _create_alpha_schedule(optimizer, n_epochs, initial_alpha, good_initialization):
    """Create alpha (learning rate) schedule based on optimizer and initialization quality."""
    if optimizer == "compatibility":
        # Matches the 0.5.x recurrence: the first two epochs both use the
        # initial learning rate, then alpha decays linearly.
        schedule = np.empty(n_epochs, dtype=np.float64)
        alpha = initial_alpha
        for n in range(n_epochs):
            schedule[n] = alpha
            alpha = initial_alpha * (1.0 - (float(n) / float(n_epochs)))
        return schedule

    elif optimizer == "momentum":
        if good_initialization:
            n_warm_up_epochs = min(n_epochs, int(max(200, n_epochs / 8)))
            raw_alpha_schedule = np.asarray(
                [
                    (1.0 - (float(n) / float(n_warm_up_epochs))) ** 2
                    for n in range(n_warm_up_epochs)
                ]
                + [0.0] * (n_epochs - n_warm_up_epochs)
            )
            return 0.25 * raw_alpha_schedule * initial_alpha + 0.005
        else:
            raw_alpha_schedule = np.asarray(
                [
                    0.25 * (1.0 - (float(n) / float(n_epochs))) ** 2
                    for n in range(n_epochs)
                ]
            )
            return raw_alpha_schedule * initial_alpha

    elif optimizer == "adam":
        if good_initialization:
            n_warm_up_epochs = int(min(100, n_epochs / 8))
        else:
            n_warm_up_epochs = int(min(n_epochs / 2, 100))

        if good_initialization:
            return np.concatenate(
                [
                    [
                        (0.5 * initial_alpha - 0.1)
                        * (1.0 - (float(n) / float(n_warm_up_epochs))) ** 2
                        + 0.1
                        for n in range(n_warm_up_epochs)
                    ],
                    [
                        0.15
                        * (
                            1.0
                            - (
                                float(n - n_warm_up_epochs)
                                / float(n_epochs - n_warm_up_epochs)
                            )
                        )
                        + 0.05
                        for n in range(n_warm_up_epochs, n_epochs)
                    ],
                ]
            )
        else:
            return np.concatenate(
                [
                    [
                        (2.0 * initial_alpha - 0.1)
                        * (1.0 - (float(n) / float(n_warm_up_epochs))) ** 2
                        + 0.1
                        for n in range(n_warm_up_epochs)
                    ],
                    [
                        0.15
                        * (
                            1.0
                            - (
                                float(n - n_warm_up_epochs)
                                / float(n_epochs - n_warm_up_epochs)
                            )
                        )
                        + 0.05
                        for n in range(n_warm_up_epochs, n_epochs)
                    ],
                ]
            )


def _create_momentum_schedule(optimizer, n_epochs, good_initialization):
    """Create momentum schedule based on optimizer and initialization quality."""
    if optimizer == "adam":
        return np.zeros(n_epochs, dtype=np.float32)

    elif optimizer == "momentum":
        if good_initialization:
            n_warm_up_epochs = min(n_epochs, int(max(200, n_epochs / 8)))
            raw_alpha_schedule = np.asarray(
                [
                    (1.0 - (float(n) / float(n_warm_up_epochs))) ** 2
                    for n in range(n_warm_up_epochs)
                ]
                + [0.0] * (n_epochs - n_warm_up_epochs)
            )
            return np.asarray(
                [0.5 * (1.0 - raw_alpha_schedule[n]) for n in range(n_warm_up_epochs)]
                + [0.5] * (n_epochs - n_warm_up_epochs)
            )
        else:
            raw_alpha_schedule = np.asarray(
                [
                    0.25 * (1.0 - (float(n) / float(n_epochs))) ** 2
                    for n in range(n_epochs)
                ]
            )
            return np.asarray(
                [0.5 * (1.0 - raw_alpha_schedule[n]) for n in range(n_epochs)]
            )

    return np.zeros(n_epochs, dtype=np.float32)


def _finalize_update_buffer(updates, optimizer, momentum=0.0):
    """Apply the optimizer-specific update-buffer lifetime policy.

    Momentum retains a decayed fraction of the accumulated, alpha-scaled
    update for the next epoch. Adam stores history in its moment arrays, so its
    raw gradient buffer is cleared after each epoch.
    """
    if optimizer == "momentum":
        updates *= momentum
    else:
        updates[:] = 0.0


@numba.njit(parallel=True, cache=True)
def _parallel_argsort_if_distinct(values, n_chunks):
    """Argsort ``values`` with a parallel sample sort.

    Regularly sampled splitters partition the values into ordered buckets,
    which are scattered and then sorted independently in parallel. Also
    returns whether the sorted values are strictly increasing. Only then is
    the ascending order unique, so the result is exactly ``np.argsort(values)``.
    Otherwise np.argsort's order among equal values is its own and the caller
    must use np.argsort.
    """
    n_values = values.shape[0]
    n_buckets = max(2, 8 * n_chunks)
    sample_size = min(n_values, 16 * n_buckets)
    sample = np.empty(sample_size, dtype=values.dtype)
    for i in range(sample_size):
        sample[i] = values[(i * n_values) // sample_size]
    sample.sort()
    splitters = np.empty(n_buckets - 1, dtype=values.dtype)
    for j in range(n_buckets - 1):
        splitters[j] = sample[((j + 1) * sample_size) // n_buckets]

    chunk_size = (n_values + n_chunks - 1) // n_chunks
    bucket_of = np.empty(n_values, dtype=np.int32)
    counts = np.zeros((n_chunks, n_buckets), dtype=np.int64)
    for chunk in numba.prange(n_chunks):
        start = chunk * chunk_size
        end = min(start + chunk_size, n_values)
        for i in range(start, end):
            bucket = np.searchsorted(splitters, values[i], side="right")
            bucket_of[i] = bucket
            counts[chunk, bucket] += 1

    # Bucket-major offsets keep buckets contiguous and in value order.
    offsets = np.empty((n_chunks, n_buckets), dtype=np.int64)
    bucket_bounds = np.empty(n_buckets + 1, dtype=np.int64)
    total = 0
    for bucket in range(n_buckets):
        bucket_bounds[bucket] = total
        for chunk in range(n_chunks):
            offsets[chunk, bucket] = total
            total += counts[chunk, bucket]
    bucket_bounds[n_buckets] = total

    scattered = np.empty(n_values, dtype=np.int32)
    for chunk in numba.prange(n_chunks):
        start = chunk * chunk_size
        end = min(start + chunk_size, n_values)
        position = offsets[chunk].copy()
        for i in range(start, end):
            bucket = bucket_of[i]
            scattered[position[bucket]] = i
            position[bucket] += 1

    order = np.empty(n_values, dtype=np.int32)
    keys = np.empty(n_values, dtype=values.dtype)
    for bucket in numba.prange(n_buckets):
        lo = bucket_bounds[bucket]
        hi = bucket_bounds[bucket + 1]
        if hi > lo:
            members = scattered[lo:hi]
            member_values = values[members]
            local_order = np.argsort(member_values)
            for k in range(hi - lo):
                order[lo + k] = members[local_order[k]]
                keys[lo + k] = member_values[local_order[k]]

    n_not_increasing = 0
    for i in numba.prange(n_values - 1):
        if not keys[i] < keys[i + 1]:
            n_not_increasing += 1
    return order, n_not_increasing == 0


@numba.njit(inline="always")
def _splitmix64(x):
    z = x + np.uint64(0x9E3779B97F4A7C15)
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return z ^ (z >> np.uint64(31))


@numba.njit(inline="always")
def _bounded_random(state, bound):
    # Multiply-shift map of the top 32 bits onto [0, bound); the bias is at
    # most bound / 2**32, far below sampling noise for these sizes.
    return ((state >> np.uint64(32)) * np.uint64(bound)) >> np.uint64(32)


@numba.njit(parallel=True, cache=True)
def _parallel_random_permutation(seed, n_values, n_chunks):
    """A uniformly random permutation of ``range(n_values)`` as int32.

    Every value draws a uniformly random bucket, buckets are filled by a
    parallel scatter, and each bucket is then Fisher-Yates shuffled on its
    own. This is equivalent to sorting by i.i.d. random keys, so the result is
    uniform. Randomness comes from a counter-based hash, so the output is
    fully determined by ``seed`` and independent of the thread count used.
    """
    # The bucket count depends only on n_values, and scattering preserves
    # index order within a bucket, so n_chunks only changes the work split.
    n_buckets = max(1, min(4096, n_values // 512))
    key = _splitmix64(np.uint64(seed))
    chunk_size = (n_values + n_chunks - 1) // n_chunks
    bucket_of = np.empty(n_values, dtype=np.int32)
    counts = np.zeros((n_chunks, n_buckets), dtype=np.int64)
    for chunk in numba.prange(n_chunks):
        start = chunk * chunk_size
        end = min(start + chunk_size, n_values)
        for i in range(start, end):
            state = _splitmix64(key ^ (np.uint64(i) * np.uint64(0xD1B54A32D192ED03)))
            bucket = _bounded_random(state, n_buckets)
            bucket_of[i] = bucket
            counts[chunk, bucket] += 1

    offsets = np.empty((n_chunks, n_buckets), dtype=np.int64)
    bucket_bounds = np.empty(n_buckets + 1, dtype=np.int64)
    total = 0
    for bucket in range(n_buckets):
        bucket_bounds[bucket] = total
        for chunk in range(n_chunks):
            offsets[chunk, bucket] = total
            total += counts[chunk, bucket]
    bucket_bounds[n_buckets] = total

    permutation = np.empty(n_values, dtype=np.int32)
    for chunk in numba.prange(n_chunks):
        start = chunk * chunk_size
        end = min(start + chunk_size, n_values)
        position = offsets[chunk].copy()
        for i in range(start, end):
            bucket = bucket_of[i]
            permutation[position[bucket]] = i
            position[bucket] += 1

    for bucket in numba.prange(n_buckets):
        lo = bucket_bounds[bucket]
        hi = bucket_bounds[bucket + 1]
        state = _splitmix64(key + np.uint64(bucket + 1) * np.uint64(0xA0761D6478BD642F))
        for k in range(hi - lo - 1, 0, -1):
            state = _splitmix64(state)
            j = lo + np.int64(_bounded_random(state, k + 1))
            swap = permutation[lo + k]
            permutation[lo + k] = permutation[j]
            permutation[j] = swap
    return permutation


_BLAS_CONTROLLER = None
# threadpoolctl names of threaded BLAS libraries whose idle workers keep
# spinning after a call (OpenBLAS; MKL and BLIS under OpenMP), stalling the
# numba parallel regions that follow. Apple Accelerate is not visible to
# threadpoolctl and does not leave spinning workers.
_SPINNING_BLAS_APIS = ("openblas", "mkl", "blis")


def _blas_controller():
    """The threadpoolctl controller, built once because discovering the
    loaded libraries costs far more than the BLAS calls it guards."""
    global _BLAS_CONTROLLER
    if _BLAS_CONTROLLER is None:
        _BLAS_CONTROLLER = ThreadpoolController()
    return _BLAS_CONTROLLER


def _single_threaded_blas():
    """Limit BLAS to one thread."""
    return _blas_controller().limit(limits=1, user_api="blas")


def _blas_threads_spin():
    """Whether a multi-threaded BLAS that spins between calls is loaded.

    Code that would otherwise interleave BLAS calls with numba parallel
    regions uses this to choose numba kernels; where BLAS does not spin
    (Apple Accelerate, or BLAS limited to one thread) BLAS is both faster and
    harmless to the numba code around it.
    """
    return any(
        lib.user_api == "blas"
        and lib.internal_api in _SPINNING_BLAS_APIS
        and lib.num_threads > 1
        for lib in _blas_controller().lib_controllers
    )


# Projection buckets: about this many points per uniform-width bucket. The
# hard-negative window only needs each point's rank to well under the window
# size; on MNIST embeddings ranks land within ~25 of exact.
PROJECTION_POINTS_PER_BUCKET = 4
# Beyond this many points in one bucket (outliers squeezing the rest into a few
# buckets) the bucket order is too coarse and the exact sort is used instead.
PROJECTION_MAX_BUCKET = 256


@numba.njit(cache=True)
def _bucket_projection_order(tail_projection, head_projection, symmetric):
    """Approximate argsort of ``tail_projection`` by a stable counting sort.

    Values go into uniform-width buckets (``PROJECTION_POINTS_PER_BUCKET`` on
    average), so the order is exact between buckets and in index order within
    one. Returns the order, each source's rank (insertion rank of
    ``head_projection`` unless ``symmetric``), and the largest bucket size so
    callers can reject a degenerate split. Serial: below
    ``PARALLEL_PROJECTION_SORT_MIN_SIZE`` points thread
    wake-ups cost more than the work.
    """
    n_values = tail_projection.shape[0]
    low = np.inf
    high = -np.inf
    for i in range(n_values):
        low = min(low, tail_projection[i])
        high = max(high, tail_projection[i])
    n_buckets = max(1, n_values // PROJECTION_POINTS_PER_BUCKET)
    scale = 0.0
    if high > low:
        scale = n_buckets / (high - low)
        if not np.isfinite(scale):
            scale = 0.0

    bucket_of = np.empty(n_values, dtype=np.int32)
    starts = np.zeros(n_buckets + 1, dtype=np.int64)
    for i in range(n_values):
        offset = (tail_projection[i] - low) * scale
        bucket = n_buckets - 1  # the maximum, or NaN
        if offset >= 0.0 and offset < n_buckets:
            bucket = np.int32(offset)
        bucket_of[i] = bucket
        starts[bucket + 1] += 1
    largest = 0
    for bucket in range(n_buckets):
        largest = max(largest, starts[bucket + 1])
        starts[bucket + 1] += starts[bucket]

    order = np.empty(n_values, dtype=np.int32)
    next_position = starts.copy()
    if symmetric:
        ranks = np.empty(n_values, dtype=np.int32)
    else:
        ranks = np.empty(head_projection.shape[0], dtype=np.int32)
    for i in range(n_values):
        position = next_position[bucket_of[i]]
        order[position] = i
        if symmetric:
            ranks[i] = position
        next_position[bucket_of[i]] = position + 1

    if not symmetric:
        for i in range(head_projection.shape[0]):
            offset = (head_projection[i] - low) * scale
            if offset < 0.0:
                rank = 0
            elif offset < n_buckets:
                rank = starts[np.int32(offset)]
            else:
                rank = n_values - 1
            ranks[i] = min(rank, n_values - 1)
    return order, ranks, largest


# Fine buckets per coarse bucket in the parallel projection sort, as a power
# of two (64). Timings barely change between 2**4 and 2**12.
_PROJECTION_FINE_PER_COARSE_SHIFT = 6
# From this many points the projection is bucket-sorted in parallel. Each
# parallel region costs about 0.17 ms however small the input, so the serial
# sort wins below roughly 400k points (M2 Max, 12 threads: 2.0 vs 1.8 ms at
# 500k, 4.3 vs 2.7 ms at 1M, 42 vs 17 ms at 7M).
PARALLEL_PROJECTION_SORT_MIN_SIZE = 500_000


@numba.njit(parallel=True, cache=True)
def _parallel_bucket_projection_order(
    tail_projection, head_projection, symmetric, n_chunks, shift
):
    """Parallel ``_bucket_projection_order`` with identical output.

    Same buckets and the same stable order: points are first scattered into
    coarse buckets (runs of ``2**_PROJECTION_FINE_PER_COARSE_SHIFT`` fine
    buckets), chunk by chunk in index order, then each coarse bucket is
    counting-sorted by fine bucket on its own.
    """
    n_values = tail_projection.shape[0]
    n_chunks = max(1, min(n_chunks, n_values))
    chunk_size = (n_values + n_chunks - 1) // n_chunks
    lows = np.full(n_chunks, np.inf)
    highs = np.full(n_chunks, -np.inf)
    for chunk in numba.prange(n_chunks):
        low = np.inf
        high = -np.inf
        for i in range(chunk * chunk_size, min(n_values, (chunk + 1) * chunk_size)):
            low = min(low, tail_projection[i])
            high = max(high, tail_projection[i])
        lows[chunk] = low
        highs[chunk] = high
    low = np.inf
    high = -np.inf
    for chunk in range(n_chunks):
        low = min(low, lows[chunk])
        high = max(high, highs[chunk])
    n_buckets = max(1, n_values // PROJECTION_POINTS_PER_BUCKET)
    scale = 0.0
    if high > low:
        scale = n_buckets / (high - low)
        if not np.isfinite(scale):
            scale = 0.0

    n_coarse = ((n_buckets - 1) >> shift) + 1
    bucket_of = np.empty(n_values, dtype=np.int32)
    counts = np.zeros((n_chunks, n_coarse + 1), dtype=np.int64)
    for chunk in numba.prange(n_chunks):
        for i in range(chunk * chunk_size, min(n_values, (chunk + 1) * chunk_size)):
            offset = (tail_projection[i] - low) * scale
            bucket = n_buckets - 1  # the maximum, or NaN
            if offset >= 0.0 and offset < n_buckets:
                bucket = np.int32(offset)
            bucket_of[i] = bucket
            counts[chunk, bucket >> shift] += 1

    # coarse_start[b]: first position of coarse bucket b; counts becomes each
    # chunk's write cursor within it.
    coarse_start = np.zeros(n_coarse + 1, dtype=np.int64)
    position = 0
    for b in range(n_coarse):
        coarse_start[b] = position
        for chunk in range(n_chunks):
            c = counts[chunk, b]
            counts[chunk, b] = position
            position += c
    coarse_start[n_coarse] = position

    # Stage each point with its bucket so the fine pass reads both in order
    # instead of gathering bucket_of at random.
    staged = np.empty(n_values, dtype=np.int32)
    staged_bucket = np.empty(n_values, dtype=np.int32)
    for chunk in numba.prange(n_chunks):
        for i in range(chunk * chunk_size, min(n_values, (chunk + 1) * chunk_size)):
            bucket = bucket_of[i]
            b = bucket >> shift
            position = counts[chunk, b]
            staged[position] = i
            staged_bucket[position] = bucket
            counts[chunk, b] = position + 1

    order = np.empty(n_values, dtype=np.int32)
    starts = np.zeros(n_buckets + 1, dtype=np.int64)
    if symmetric:
        ranks = np.empty(n_values, dtype=np.int32)
    else:
        ranks = np.empty(head_projection.shape[0], dtype=np.int32)
    largest_in = np.zeros(n_coarse, dtype=np.int64)
    fine_per_coarse = 1 << shift
    for b in numba.prange(n_coarse):
        first_bucket = b << shift
        fine_count = np.zeros(fine_per_coarse, dtype=np.int64)
        for k in range(coarse_start[b], coarse_start[b + 1]):
            fine_count[staged_bucket[k] - first_bucket] += 1
        cursor = np.empty(fine_per_coarse, dtype=np.int64)
        position = coarse_start[b]
        largest = 0
        for f in range(fine_per_coarse):
            cursor[f] = position
            if first_bucket + f < n_buckets:
                starts[first_bucket + f] = position
            largest = max(largest, fine_count[f])
            position += fine_count[f]
        largest_in[b] = largest
        for k in range(coarse_start[b], coarse_start[b + 1]):
            i = staged[k]
            f = staged_bucket[k] - first_bucket
            order[cursor[f]] = i
            if symmetric:
                ranks[i] = cursor[f]
            cursor[f] += 1
    starts[n_buckets] = n_values
    largest = 0
    for b in range(n_coarse):
        largest = max(largest, largest_in[b])

    if not symmetric:
        for i in numba.prange(head_projection.shape[0]):
            offset = (head_projection[i] - low) * scale
            if offset < 0.0:
                rank = 0
            elif offset < n_buckets:
                rank = starts[np.int32(offset)]
            else:
                rank = n_values - 1
            ranks[i] = min(rank, n_values - 1)
    return order, ranks, largest


@numba.njit(cache=True)
def _project(embedding, direction):
    """Float64 projection of each row onto ``direction``."""
    result = np.empty(embedding.shape[0], dtype=np.float64)
    for i in range(embedding.shape[0]):
        value = 0.0
        for d in range(embedding.shape[1]):
            value += np.float64(embedding[i, d]) * direction[d]
        result[i] = value
    return result


@numba.njit(parallel=True, cache=True)
def _project_parallel(embedding, direction):
    """``_project`` in parallel (identical values), for large embeddings."""
    result = np.empty(embedding.shape[0], dtype=np.float64)
    for i in numba.prange(embedding.shape[0]):
        value = 0.0
        for d in range(embedding.shape[1]):
            value += np.float64(embedding[i, d]) * direction[d]
        result[i] = value
    return result


def _projection_order_and_source_ranks(head_embedding, tail_embedding, random_state):
    """Order references by a random projection and locate every source rank.

    Symmetric fits share source and reference indices. Asymmetric transforms
    instead insert each source projection into the sorted reference projection,
    so hard-negative windows are always indexed in the reference embedding.

    The order comes from a bucket counting sort, exact to within a few ranks,
    which is all the hard-negative window needs: serial below
    ``PARALLEL_PROJECTION_SORT_MIN_SIZE`` points, parallel (same result) from
    there. If outliers make the buckets too coarse, an exact argsort is used
    instead.
    """
    return _projection_order_for_direction(
        head_embedding, tail_embedding, random_state.randn(head_embedding.shape[1])
    )


def _projection_order_for_direction(head_embedding, tail_embedding, projection_direction):
    """Materialize a projection only when sampling or adapting the scale."""
    projection_direction /= np.linalg.norm(projection_direction)
    symmetric = head_embedding.shape[0] == tail_embedding.shape[0]
    # A numba projection rather than np.dot: a threaded BLAS dot leaves idle
    # OpenBLAS threads spinning, and limiting BLAS threads every epoch costs
    # more than the projection itself.
    n_threads = numba.get_num_threads()
    parallel = tail_embedding.shape[0] >= PARALLEL_PROJECTION_SORT_MIN_SIZE and n_threads > 1
    project = _project_parallel if parallel else _project
    tail_projection = project(tail_embedding, projection_direction)
    if symmetric:
        head_projection = tail_projection[:0]
    else:
        head_projection = project(head_embedding, projection_direction)
    if parallel:
        to_node_order, source_ranks, largest_bucket = _parallel_bucket_projection_order(
            tail_projection, head_projection, symmetric, n_threads,
            _PROJECTION_FINE_PER_COARSE_SHIFT,
        )
    else:
        to_node_order, source_ranks, largest_bucket = _bucket_projection_order(
            tail_projection, head_projection, symmetric
        )
    if largest_bucket <= PROJECTION_MAX_BUCKET:
        return to_node_order, source_ranks

    all_distinct = False
    if tail_projection.shape[0] >= PARALLEL_ARGSORT_MIN_SIZE and n_threads > 1:
        to_node_order, all_distinct = _parallel_argsort_if_distinct(
            tail_projection, n_threads
        )
    if not all_distinct:
        to_node_order = np.argsort(tail_projection).astype(np.int32)

    if head_embedding.shape[0] == tail_embedding.shape[0]:
        source_ranks = np.empty(head_embedding.shape[0], dtype=np.int32)
        source_ranks[to_node_order] = np.arange(tail_embedding.shape[0], dtype=np.int32)
    else:
        sorted_projection = tail_projection[to_node_order]
        source_ranks = np.searchsorted(sorted_projection, head_projection).astype(
            np.int32
        )
        source_ranks = np.minimum(source_ranks, tail_embedding.shape[0] - 1)

    return to_node_order, source_ranks


def resolve_negative_selection_range(
    n_vertices, negative_selection_range="auto", params=None
):
    """Resolve a ``negative_selection_range`` setting to a window size.

    Parameters
    ----------
    n_vertices: int
        Number of vertices negative samples are drawn from (the reference
        embedding when transforming).
    negative_selection_range: "auto", int or float
        "auto" applies the size rule in ``NEGATIVE_SELECTION_PARAMS``. An int
        is an absolute number of vertices. A float in (0, 1] is a fraction of
        ``n_vertices``; 1.0 switches hard negatives off.
    params: dict or None
        Overrides of ``NEGATIVE_SELECTION_PARAMS`` for the "auto" rule.

    Returns
    -------
    int
        The window size, at most ``n_vertices``. Hard negatives are active
        when it is smaller than ``n_vertices``.
    """
    n_vertices = max(int(n_vertices), 1)
    value = negative_selection_range
    if isinstance(value, str):
        if value != "auto":
            raise ValueError(
                "negative_selection_range must be 'auto', a positive int, "
                f"or a float in (0, 1]; got {value!r}"
            )
        p = (
            NEGATIVE_SELECTION_PARAMS
            if params is None
            else {**NEGATIVE_SELECTION_PARAMS, **params}
        )
        window = float(p["c"]) * float(n_vertices) ** (1.0 - float(p["beta"]))
        window = max(window, float(p["floor"]))
        if p["ceiling"] is not None:
            window = min(window, float(p["ceiling"]))
        if window > float(p["max_fraction"]) * n_vertices:
            return n_vertices
        return int(min(n_vertices, max(1, round(window))))
    if isinstance(value, (bool, np.bool_)):
        raise ValueError("negative_selection_range must not be a bool")
    if isinstance(value, numbers.Integral):
        if value <= 0:
            raise ValueError("negative_selection_range must be positive")
        return int(min(n_vertices, value))
    if isinstance(value, numbers.Real):
        if not 0.0 < value <= 1.0:
            raise ValueError(
                "a float negative_selection_range is a fraction of the data "
                f"and must be in (0, 1]; got {value!r}"
            )
        return int(min(n_vertices, max(1, round(float(value) * n_vertices))))
    raise ValueError(
        "negative_selection_range must be 'auto', a positive int, "
        f"or a float in (0, 1]; got {value!r}"
    )


def _generic_negative_search_candidates(
    n_vertices,
    negative_selection_range,
    max_candidates=GENERIC_NEGATIVE_SEARCH_MAX_CANDIDATES,
):
    """Map an effective search range to a bounded force-tournament size."""
    effective_range = max(1, min(n_vertices, int(negative_selection_range)))
    return min(max_candidates, max(1, n_vertices // effective_range))


def _create_adam_schedules(
    optimizer,
    n_epochs,
    gamma,
    negative_selection_range,
):
    """Create the constant modern optimizer and negative-range schedules."""
    if optimizer not in ["adam", "momentum"]:
        return None, None, None, None

    beta1_schedule = np.full(n_epochs, 0.9, dtype=np.float32)
    beta2_schedule = np.full(n_epochs, 0.99, dtype=np.float32)
    gamma_schedule = np.full(n_epochs, gamma, dtype=np.float32)
    negative_selection_range_schedule = np.full(
        n_epochs, negative_selection_range, dtype=np.int32
    )

    return (
        beta1_schedule,
        beta2_schedule,
        gamma_schedule,
        negative_selection_range_schedule,
    )


def _initialize_euclidean_compatibility(
    head_embedding, rng_state, densmap, densmap_kwds, n_vertices, parallel=False
):
    rng_state_per_sample = np.full(
        (head_embedding.shape[0], len(rng_state)), rng_state, dtype=np.int64
    ) + head_embedding[:, 0].astype(np.float64).view(np.int64).reshape(-1, 1)

    if densmap:
        dens_init_fn = (
            _nb_densmap_epoch_init_compatibility_parallel
            if parallel
            else _nb_densmap_epoch_init_compatibility
        )
        dens_mu_tot = np.sum(densmap_kwds["mu_sum"]) / 2
        dens_lambda = densmap_kwds["lambda"]
        dens_R = densmap_kwds["R"]
        dens_mu = densmap_kwds["mu"]
        dens_phi_sum = np.zeros(n_vertices, dtype=np.float32)
        dens_re_sum = np.zeros(n_vertices, dtype=np.float32)
        dens_var_shift = densmap_kwds["var_shift"]
    else:
        dens_init_fn = None
        dens_mu_tot = 0
        dens_lambda = 0
        dens_R = np.zeros(1, dtype=np.float32)
        dens_mu = np.zeros(1, dtype=np.float32)
        dens_phi_sum = np.zeros(1, dtype=np.float32)
        dens_re_sum = np.zeros(1, dtype=np.float32)
        dens_var_shift = 0.0

    return {
        "optimize_fn": _get_optimize_layout_euclidean_single_epoch_fn(parallel),
        "rng_state_per_sample": rng_state_per_sample,
        "dens_init_fn": dens_init_fn,
        "dens_mu_tot": dens_mu_tot,
        "dens_lambda": dens_lambda,
        "dens_R": dens_R,
        "dens_mu": dens_mu,
        "dens_phi_sum": dens_phi_sum,
        "dens_re_sum": dens_re_sum,
        "dens_var_shift": dens_var_shift,
    }


def _run_euclidean_compatibility_epoch(
    state,
    head_embedding,
    tail_embedding,
    head,
    tail,
    n_vertices,
    epochs_per_sample,
    a,
    b,
    gamma,
    dim,
    move_other,
    alpha,
    epochs_per_negative_sample,
    epoch_of_next_negative_sample,
    epoch_of_next_sample,
    n,
    densmap_flag,
    dens_re_cov,
    dens_re_std,
    dens_re_mean,
):
    state["optimize_fn"](
        head_embedding,
        tail_embedding,
        head,
        tail,
        n_vertices,
        epochs_per_sample,
        a,
        b,
        state["rng_state_per_sample"],
        gamma,
        dim,
        move_other,
        alpha,
        epochs_per_negative_sample,
        epoch_of_next_negative_sample,
        epoch_of_next_sample,
        n,
        densmap_flag,
        state["dens_phi_sum"],
        state["dens_re_sum"],
        dens_re_cov,
        dens_re_std,
        dens_re_mean,
        state["dens_lambda"],
        state["dens_R"],
        state["dens_mu"],
        state["dens_mu_tot"],
    )


@numba.njit(parallel=True, cache=True)
def _gather_rows(source, order, out):
    """``out[i] = source[order[i]]`` for every row, in parallel."""
    for i in numba.prange(order.shape[0]):
        for d in range(source.shape[1]):
            out[i, d] = source[order[i], d]


# Vertex renumbering. The attractive pass gathers each active edge's target
# row from the embedding; with the data's own (often arbitrary) vertex order
# those gathers land anywhere in it, which dominates the layout at millions
# of points. Which edges fire is known from the graph alone (an edge fires at
# rate 1 / epochs_per_sample), so the vertices are renumbered from the graph
# to make the CSR roughly block diagonal: a chunk of consecutive sources then
# mostly reads rows of its own block. Negatives read the projection-ordered
# window copy, so they do not depend on vertex numbering at all.
VERTEX_ORDER_MIN_SIZE = 4096

# Rows up to this degree are insertion-sorted while they are permuted; longer
# rows (hubs of a symmetrized kNN graph can reach O(n)) are argsorted once,
# avoiding the O(degree^2) insertion sort.
_PERMUTE_INSERTION_SORT_MAX_DEGREE = 128


@numba.njit(inline="always")
def _reorder_segment(values, start, order):
    """``values[start:start + len(order)] = values[start + order]``."""
    segment = values[start : start + order.shape[0]].copy()
    for k in range(order.shape[0]):
        values[start + k] = segment[order[k]]


@numba.njit(parallel=True, cache=True)
def _permute_csr_rows(indptr, indices, epochs_per_sample, data, perm, inverse, new_indptr):
    """Relabel a CSR graph so new vertex ``i`` is old vertex ``perm[i]``.

    Rows move with their vertex, column indices are mapped through
    ``inverse`` and each row is re-sorted by its new column index, carrying
    ``epochs_per_sample`` and ``data`` along.
    """
    n = perm.shape[0]
    new_indices = np.empty_like(indices)
    new_eps = np.empty_like(epochs_per_sample)
    new_data = np.empty_like(data)
    for row in numba.prange(n):
        old = perm[row]
        start = new_indptr[row]
        old_start = indptr[old]
        degree = indptr[old + 1] - old_start
        if degree > _PERMUTE_INSERTION_SORT_MAX_DEGREE:
            for k in range(degree):
                new_indices[start + k] = inverse[indices[old_start + k]]
                new_eps[start + k] = epochs_per_sample[old_start + k]
                new_data[start + k] = data[old_start + k]
            order = np.argsort(new_indices[start : start + degree], kind="mergesort")
            _reorder_segment(new_indices, start, order)
            _reorder_segment(new_eps, start, order)
            _reorder_segment(new_data, start, order)
            continue
        for k in range(degree):
            column = inverse[indices[old_start + k]]
            eps = epochs_per_sample[old_start + k]
            weight = data[old_start + k]
            j = start + k
            # Insertion sort by new column index (the row is short).
            while j > start and new_indices[j - 1] > column:
                new_indices[j] = new_indices[j - 1]
                new_eps[j] = new_eps[j - 1]
                new_data[j] = new_data[j - 1]
                j -= 1
            new_indices[j] = column
            new_eps[j] = eps
            new_data[j] = weight
    return new_indices, new_eps, new_data


@numba.njit(parallel=True, cache=True)
def _permute_csr_rows_to_rates(indptr, indices, epochs_per_sample, perm, inverse, new_indptr):
    """``_permute_csr_rows`` that converts each edge's epochs_per_sample to its
    fixed-point firing rate on the way (``_firing_rate_of``) and drops the
    edge weights: what the radial-table kernel reads, without float64 copies.
    """
    n = perm.shape[0]
    new_indices = np.empty_like(indices)
    new_rates = np.empty(indices.shape[0], dtype=np.uint32)
    for row in numba.prange(n):
        old = perm[row]
        start = new_indptr[row]
        old_start = indptr[old]
        degree = indptr[old + 1] - old_start
        if degree > _PERMUTE_INSERTION_SORT_MAX_DEGREE:
            for k in range(degree):
                new_indices[start + k] = inverse[indices[old_start + k]]
                new_rates[start + k] = _firing_rate_of(epochs_per_sample[old_start + k])
            order = np.argsort(new_indices[start : start + degree], kind="mergesort")
            _reorder_segment(new_indices, start, order)
            _reorder_segment(new_rates, start, order)
            continue
        for k in range(degree):
            column = inverse[indices[old_start + k]]
            rate = _firing_rate_of(epochs_per_sample[old_start + k])
            j = start + k
            while j > start and new_indices[j - 1] > column:
                new_indices[j] = new_indices[j - 1]
                new_rates[j] = new_rates[j - 1]
                j -= 1
            new_indices[j] = column
            new_rates[j] = rate
    return new_indices, new_rates


@numba.njit(parallel=True, cache=True)
def _scatter_rows(source, perm, out):
    """``out[perm[i]] = source[i]``: undo ``source = out[perm]``.

    Scattering (sequential reads, random writes) is about twice as fast as
    the equivalent gather through the inverse permutation.
    """
    dim = source.shape[1]
    for i in numba.prange(source.shape[0]):
        target = perm[i]
        for d in range(dim):
            out[target, d] = source[i, d]


@numba.njit(parallel=True, cache=True)
def _unpermute_rows_inplace(array, perm, scratch):
    """In place ``array[perm] = array.copy()``, staging through ``scratch``
    (same shape as ``array``) so one buffer serves any number of arrays."""
    dim = array.shape[1]
    for i in numba.prange(array.shape[0]):
        for d in range(dim):
            scratch[i, d] = array[i, d]
    for i in numba.prange(array.shape[0]):
        target = perm[i]
        for d in range(dim):
            array[target, d] = scratch[i, d]


def _permute_layout_graph_to_rates(perm, csr_indptr, csr_indices, epochs_per_sample):
    """Renumbered graph as the radial-table kernel reads it: (indptr, indices,
    fixed-point firing rates) and the inverse permutation."""
    n = perm.shape[0]
    perm = np.asarray(perm, dtype=np.int64)
    inverse = np.empty(n, dtype=np.int64)
    inverse[perm] = np.arange(n, dtype=np.int64)
    degrees = np.diff(np.asarray(csr_indptr, dtype=np.int64))[perm]
    new_indptr = np.zeros(n + 1, dtype=csr_indptr.dtype)
    np.cumsum(degrees, out=new_indptr[1:])
    new_indices, new_rates = _permute_csr_rows_to_rates(
        np.asarray(csr_indptr),
        np.ascontiguousarray(csr_indices),
        np.ascontiguousarray(epochs_per_sample),
        perm,
        inverse,
        new_indptr,
    )
    return new_indptr, new_indices, new_rates, inverse


def _permute_layout_graph(perm, csr_indptr, csr_indices, epochs_per_sample, csr_data):
    """The layout graph and per-edge schedule under vertex order ``perm``.

    Returns new (indptr, indices, epochs_per_sample, data) and the inverse
    permutation (old vertex -> new position).
    """
    n = perm.shape[0]
    perm = np.asarray(perm, dtype=np.int64)
    inverse = np.empty(n, dtype=np.int64)
    inverse[perm] = np.arange(n, dtype=np.int64)
    degrees = np.diff(np.asarray(csr_indptr, dtype=np.int64))[perm]
    new_indptr = np.zeros(n + 1, dtype=csr_indptr.dtype)
    np.cumsum(degrees, out=new_indptr[1:])
    nnz = csr_indices.shape[0]
    if csr_data is not None and csr_data.shape[0] == nnz:
        data = np.ascontiguousarray(csr_data)
    else:
        data = np.zeros(nnz, dtype=np.float32)
    new_indices, new_eps, new_data = _permute_csr_rows(
        np.asarray(csr_indptr),
        np.ascontiguousarray(csr_indices),
        np.ascontiguousarray(epochs_per_sample),
        data,
        perm,
        inverse,
        new_indptr,
    )
    return (
        new_indptr,
        new_indices,
        new_eps,
        None if csr_data is None else new_data,
        inverse,
    )


def hierarchy_vertex_order(memberships):
    """Vertex order that keeps every part of a nested partition contiguous.

    ``memberships`` lists, finest level first, the part each vertex belongs to
    at each level (as recorded by ``recursive_init``); every part must lie
    inside one part of the next coarser level. Parts are ordered top-down:
    the coarsest parts by id, then each level's parts by (parent's rank, id),
    and finally vertices by (finest part's rank, vertex id). One sort per
    level, each over that level's parts.
    """
    if len(memberships) == 0:
        return None
    coarsest = np.asarray(memberships[-1], dtype=np.int64)
    rank = np.arange(int(coarsest.max()) + 1, dtype=np.int64)
    for level in range(len(memberships) - 2, -1, -1):
        member = np.asarray(memberships[level], dtype=np.int64)
        parent_member = np.asarray(memberships[level + 1], dtype=np.int64)
        n_parts = int(member.max()) + 1
        # A part's parent is the coarser part of any of its vertices.
        parent_of_part = np.zeros(n_parts, dtype=np.int64)
        parent_of_part[member] = parent_member
        order = _stable_counting_order(rank[parent_of_part], rank.shape[0])
        rank = np.empty(n_parts, dtype=np.int64)
        rank[order] = np.arange(n_parts, dtype=np.int64)
    finest = np.asarray(memberships[0], dtype=np.int64)
    return _stable_counting_order(rank[finest], rank.shape[0])


@numba.njit(cache=True)
def _stable_counting_order(keys, n_keys):
    """Indices that sort ``keys`` (values in [0, n_keys)), ties by index.

    The same permutation as ``np.argsort(keys, kind="stable")``, in O(n + n_keys).
    """
    starts = np.zeros(n_keys + 1, dtype=np.int64)
    for i in range(keys.shape[0]):
        starts[keys[i] + 1] += 1
    for k in range(n_keys):
        starts[k + 1] += starts[k]
    order = np.empty(keys.shape[0], dtype=np.int64)
    for i in range(keys.shape[0]):
        k = keys[i]
        order[starts[k]] = i
        starts[k] += 1
    return order


def rcm_vertex_order(csr_indptr, csr_indices):
    """Reverse Cuthill-McKee order of the (symmetric) layout graph."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import reverse_cuthill_mckee

    n = csr_indptr.shape[0] - 1
    graph = csr_matrix(
        (np.ones(csr_indices.shape[0], dtype=np.float32), csr_indices, csr_indptr),
        shape=(n, n),
    )
    return np.asarray(
        reverse_cuthill_mckee(graph, symmetric_mode=True), dtype=np.int64
    )


def _repulsion_table_key(
    a, b, gamma, negative_sample_scale, negative_selection_range, n_vertices
):
    """Return the radial-table key for an epoch, or None when ineligible.

    The table depends only on the squared distance, so it is valid for any
    embedding dimension, for transform, and with graph-neighbor exclusion. The
    scale must match the ``negative_sample_scaling`` the kernels compute.
    """
    if negative_sample_scale < 0.0:
        clipped_range = _effective_negative_selection_range(
            n_vertices, negative_selection_range
        )
        negative_sample_scale = clipped_range / n_vertices
    if not (
        np.isfinite(a)
        and 1e-8 <= a <= 1e8
        and np.isfinite(b)
        and 0.5 <= b <= 1.5
        and np.isfinite(gamma)
        and 1e-8 <= gamma <= 1e8
        and np.isfinite(negative_sample_scale)
        and 1e-8 <= negative_sample_scale <= 1e8
    ):
        return None
    return (a, b, gamma, negative_sample_scale)


# Sources claimed per atomic grab. Small enough that slower (efficiency)
# cores take fewer chunks, large enough that claims are rare.
_ADAM_SOURCE_CHUNK = 64

# Firing rates of the radial-table kernel's edges, in CSR order next to
# csr_indices (which gives each edge's target). An edge's rate is
# r = 1 / epochs_per_sample in (0, 1], the expected firings per epoch, stored
# as uint32 fixed point with _FIRING_RATE_ONE (2^31) meaning one firing every
# epoch: ceil(r 2^31), so r = 1 is representable, and rounding up keeps edges
# whose firings fall exactly on an epoch (epochs_per_sample = 2.5, say) on
# time. The schedule is a function of the epoch alone (see _edge_fires and
# _negatives_for_firing), so the rates are read-only; the firing pass
# reads 4 bytes per edge.
_FIRING_RATE_BITS = 31
_FIRING_RATE_ONE = np.uint64(1 << _FIRING_RATE_BITS)
_FIRING_RATE_MASK = np.uint64((1 << _FIRING_RATE_BITS) - 1)


@numba.njit(inline="always")
def _firing_rate_of(epochs_per_sample):
    """Fixed-point firing rate of an edge (see _FIRING_RATE_ONE)."""
    # epochs_per_sample >= 1 (at most one firing per epoch); edges that never
    # fire are marked by a non-positive value.
    if epochs_per_sample <= 0.0:
        return np.uint32(0)
    return np.uint32(np.ceil(min(1.0, 1.0 / epochs_per_sample) * 2147483648.0))


@numba.njit(parallel=True, cache=True)
def _fill_firing_rates(epochs_per_sample, firing_rates):
    for k in numba.prange(epochs_per_sample.shape[0]):
        firing_rates[k] = _firing_rate_of(epochs_per_sample[k])


def _edge_firing_rates(epochs_per_sample):
    """Fixed-point firing rates (see _FIRING_RATE_ONE) of the radial-table kernel."""
    firing_rates = np.empty(epochs_per_sample.shape[0], dtype=np.uint32)
    _fill_firing_rates(np.ascontiguousarray(epochs_per_sample), firing_rates)
    return firing_rates


def _epochs_per_sample_from_rates(firing_rates):
    """epochs_per_sample for fixed-point firing rates (-1 where they never fire)."""
    rates = firing_rates.astype(np.float64)
    return np.where(rates > 0.0, float(_FIRING_RATE_ONE) / np.maximum(rates, 1.0), -1.0)


@numba.njit(inline="always")
def _edge_fires(firing_rate, n):
    """Whether an edge of fixed-point ``firing_rate`` fires in epoch ``n`` >= 1.

    An edge of rate r has fired floor(n r) times by the end of epoch n, so it
    fires in epoch n exactly when that count steps up, i.e. when the
    fractional part of n r is below r: with r = firing_rate / 2^31, when
    (n firing_rate mod 2^31) < firing_rate. One integer multiply, no floating
    point. This matches the epoch_of_next_sample <= n schedule (next sample
    at k * epochs_per_sample) up to rounding at exact boundaries.
    """
    return ((np.uint64(n) * np.uint64(firing_rate)) & _FIRING_RATE_MASK) < np.uint64(
        firing_rate
    )


@numba.njit(inline="always")
def _edge_fired_count(firing_rate, n):
    """floor(n r): the firing count of an edge that fires in epoch ``n``."""
    return np.int64(
        (np.uint64(n) * np.uint64(firing_rate)) >> np.uint64(_FIRING_RATE_BITS)
    )


@numba.njit(inline="always")
def _edge_firing(firing_rate, n):
    """Firing count if the edge fires in epoch ``n``, else 0."""
    if n < 1 or not _edge_fires(firing_rate, n):
        return 0
    return _edge_fired_count(firing_rate, n)


@numba.njit(inline="always")
def _negatives_for_firing(fired, negatives_per_firing):
    """Negative samples drawn at an edge's ``fired``-th firing.

    The stateful schedule draws, at each firing, every negative sample due
    since the last one (one per epochs_per_sample / negatives_per_firing
    epochs, the first due one interval in). Counting them at the ideal
    firing times k * epochs_per_sample makes the k-th firing draw
    floor(k c) - floor((k - 1) c) with c = negatives_per_firing, one fewer at
    the first. Over a run this is within a few samples per edge of the
    stateful count (0.13% fewer in total on MNIST and fmnistX 2M).
    """
    count = np.int64(np.floor(fired * negatives_per_firing)) - np.int64(
        np.floor((fired - 1) * negatives_per_firing)
    )
    if fired == 1:
        count -= 1
    return max(count, 0)


@numba.njit(inline="always")
def _csr_row_contains(csr_indices, start, end, value):
    """Whether the sorted csr_indices[start:end] contain value."""
    low = start
    high = end
    while low < high:
        middle = (low + high) >> 1
        if csr_indices[middle] < value:
            low = middle + 1
        else:
            high = middle
    return low < end and csr_indices[low] == value


def _stateful_schedule_at(epochs_per_sample, negative_sample_rate, n):
    """The stateful per-edge schedule arrays equivalent to the radial-table kernel's
    stateless schedule at the start of epoch ``n`` (for the non-table
    fallback kernel)."""
    firing_rates = _edge_firing_rates(epochs_per_sample).astype(np.uint64)
    fired = (
        (np.uint64(max(n - 1, 0)) * firing_rates) >> np.uint64(_FIRING_RATE_BITS)
    ).astype(np.float64)
    epochs_per_negative_sample = epochs_per_sample / negative_sample_rate * 1.5
    negatives_per_firing = negative_sample_rate / 1.5
    drawn = np.maximum(0.0, np.floor(fired * negatives_per_firing) - 1.0)
    epoch_of_next_sample = epochs_per_sample * (fired + 1.0)
    epoch_of_next_negative_sample = epochs_per_negative_sample * (drawn + 1.0)
    return (
        epochs_per_negative_sample,
        epoch_of_next_negative_sample,
        epoch_of_next_sample,
    )


@numba.njit(fastmath=FASTMATH_FLAGS, inline="always")
def _attraction_coefficient(dist_squared, a, b, attraction, attraction_table):
    """Attractive coefficient -2ab d^(2(b-1)) / (1 + a d^(2b)) (0 at d = 0),
    from ``attraction_table`` where it covers ``dist_squared``."""
    if attraction_table.shape[0] > 0:
        coeff = _attraction_table_lookup(dist_squared, attraction_table)
        if coeff <= 0.0:
            return coeff
    if dist_squared > 0.0:
        # One pow: d^(2(b-1)) / (1 + a d^(2b)) = d^(2b) / (d^2 (1 + a d^(2b))).
        power = pow(dist_squared, b)
        return attraction * power / (dist_squared * (a * power + 1.0))
    return 0.0


@numba.njit(fastmath=FASTMATH_FLAGS, inline="always")
def _repulsion_coefficient(dist_squared, radial_table, scaling, gamma, a, b):
    """Repulsive coefficient from the radial table, computed directly outside
    its range (0 at d = 0)."""
    coeff = _repulsion_table_lookup(dist_squared, radial_table, 9)
    if coeff >= 0.0:
        return coeff
    if dist_squared > 0.0:
        grad_coeff = scaling * 2.0 * gamma * b
        grad_coeff /= (0.001 + dist_squared) * (a * pow(dist_squared, b) + 1)
        if grad_coeff > 0.0:
            grad_norm = np.sqrt(grad_coeff * grad_coeff * dist_squared)
            return grad_coeff * min(gamma, 16.0) * np.tanh(grad_norm / gamma) / grad_norm
    return 0.0


# Weyl step for negative-sample rows: 2^32 / golden ratio. Successive
# multiples are as evenly spread over [0, 2^32) as any sequence can be, so a
# source's negatives cover its window evenly without a random draw each.
_WEYL_STEP = np.uint64(0x9E3779B9)
_LOW_32_BITS = np.uint64(0xFFFFFFFF)


@numba.njit(
    inline="always",
    locals={
        "from_node": numba.types.intp,
        "raw_index": numba.types.intp,
        "row": numba.types.intp,
        "node": numba.types.intp,
        "range_start": numba.types.intp,
        "n_fired": numba.types.intp,
        "n_neg": numba.types.intp,
        "total": numba.types.int64,
        "x": numba.types.uint64,
    },
)
def _resolve_source_samples(
    from_node,
    tail_embedding,
    csr_indptr,
    csr_indices,
    firing_rates,
    negatives_per_firing,
    n,
    to_node_order,
    source_ranks,
    negative_selection_range,
    transform_mode,
    exclude_graph_neighbors,
    hash_negatives,
    hash_key,
    negative_positions,
    use_window,
    fired_edges,
    positive_rows,
    negative_rows,
):
    """Resolve a source's samples for epoch ``n`` to rows, prefetching each.

    1. Compact the firing edges (``_edge_fires``): every edge index is stored
       and the count advances only if it fires. Whether an edge fires is
       close to random (about a third do); branching on it cost about 20 ns
       per firing edge in mispredictions.
    2. Each firing edge's target goes to ``positive_rows``. The source then
       draws sum over its firings of ``_negatives_for_firing`` negative
       samples from one Weyl sequence: x advances by ``_WEYL_STEP``
       (mod 2^32) per sample from a start hashed from (``hash_key``, source,
       epoch), and the sample is the (x / 2^32) quantile of its window. When
       ``hash_negatives`` the window is the whole reference embedding;
       otherwise it is the source's hard-negative window in projection order,
       read from ``negative_positions`` directly when ``use_window`` (a
       projection-ordered copy) or through ``to_node_order``. Excluded graph
       neighbours are dropped.

    Rows depend only on the schedule and the projection order, never on
    positions, so the caller resolves the next source while computing this
    one's forces (``_source_forces``), giving the prefetches lead time.
    Returns (number of positive rows, number of negative rows).
    """
    n_vertices = tail_embedding.shape[0]
    edge_start = csr_indptr[from_node]
    edge_end = csr_indptr[from_node + 1]
    n_fired = 0
    if n >= 1:
        for raw_index in range(edge_start, edge_end):
            fired_edges[n_fired] = raw_index
            n_fired += _edge_fires(firing_rates[raw_index], n)

    total = 0
    for j in range(n_fired):
        raw_index = fired_edges[j]
        row = csr_indices[raw_index]
        positive_rows[j] = row
        _prefetch_row(tail_embedding, row)
        total += _negatives_for_firing(
            _edge_fired_count(firing_rates[raw_index], n), negatives_per_firing
        )

    if hash_negatives:
        range_start = 0
        span = np.uint64(n_vertices)
    else:
        range_start = get_range_limits(
            source_ranks[from_node], negative_selection_range, n_vertices
        )
        span = np.uint64(negative_selection_range)
    x = _splitmix64(
        hash_key
        ^ (np.uint64(from_node) * np.uint64(0x9E3779B97F4A7C15))
        ^ (np.uint64(n) * np.uint64(0xD1B54A32D192ED03))
    )
    n_neg = 0
    for p in range(total):
        x = (x + _WEYL_STEP) & _LOW_32_BITS
        row = range_start + np.intp((x * span) >> np.uint64(32))
        if not hash_negatives and not use_window:
            row = to_node_order[row]
        negative_rows[n_neg] = row
        _prefetch_row(negative_positions, row)
        keep = True
        if exclude_graph_neighbors:
            node = row
            if use_window and not hash_negatives:
                node = to_node_order[row]
            if not transform_mode and node == from_node:
                keep = False
            elif _csr_row_contains(csr_indices, edge_start, edge_end, node):
                keep = False
        n_neg += keep
    return n_fired, n_neg


@numba.njit(
    fastmath=FASTMATH_FLAGS,
    inline="always",
    locals={
        "row": numba.types.intp,
        "c0": numba.types.float32,
        "c1": numba.types.float32,
        "d0": numba.types.float32,
        "d1": numba.types.float32,
        "u0": numba.types.float32,
        "u1": numba.types.float32,
        "grad_coeff": numba.types.float32,
    },
)
def _source_forces(
    from_node,
    head_embedding,
    tail_embedding,
    a,
    b,
    gamma,
    updates,
    negative_sample_scaling,
    radial_table,
    attraction_table,
    negative_positions,
    n_pos,
    n_neg,
    positive_rows,
    negative_rows,
):
    """Add a resolved source's attractive and repulsive gradients to its
    update row (attraction first, then repulsion)."""
    dim = head_embedding.shape[1]
    attraction = -2.0 * a * b
    if dim == 2:
        c0 = head_embedding[from_node, 0]
        c1 = head_embedding[from_node, 1]
        u0 = updates[from_node, 0]
        u1 = updates[from_node, 1]
        for j in range(n_pos):
            row = positive_rows[j]
            d0 = c0 - tail_embedding[row, 0]
            d1 = c1 - tail_embedding[row, 1]
            grad_coeff = _attraction_coefficient(
                d0 * d0 + d1 * d1, a, b, attraction, attraction_table
            )
            u0 += grad_coeff * d0
            u1 += grad_coeff * d1
        for j in range(n_neg):
            row = negative_rows[j]
            d0 = c0 - negative_positions[row, 0]
            d1 = c1 - negative_positions[row, 1]
            grad_coeff = _repulsion_coefficient(
                d0 * d0 + d1 * d1, radial_table, negative_sample_scaling, gamma, a, b
            )
            u0 += grad_coeff * d0
            u1 += grad_coeff * d1
        updates[from_node, 0] = u0
        updates[from_node, 1] = u1
        return
    current = head_embedding[from_node]
    for j in range(n_pos):
        other = tail_embedding[positive_rows[j]]
        grad_coeff = _attraction_coefficient(
            rdist(current, other), a, b, attraction, attraction_table
        )
        for d in range(dim):
            updates[from_node, d] += grad_coeff * (current[d] - other[d])
    for j in range(n_neg):
        other = negative_positions[negative_rows[j]]
        grad_coeff = _repulsion_coefficient(
            rdist(current, other), radial_table, negative_sample_scaling, gamma, a, b
        )
        for d in range(dim):
            updates[from_node, d] += grad_coeff * (current[d] - other[d])


_F4_2D = numba.types.float32[:, ::1]
_I4_1D = numba.types.int32[::1]


@numba.njit(
    numba.void(
        _F4_2D,  # head_embedding
        _F4_2D,  # tail_embedding
        _I4_1D,  # csr_indptr
        _I4_1D,  # csr_indices
        numba.types.uint32[::1],  # firing_rates
        numba.types.int64,  # n_vertices
        numba.types.float64,  # a
        numba.types.float64,  # b
        numba.types.float64,  # gamma
        numba.types.int64,  # dim
        numba.types.float64,  # alpha
        numba.types.float64,  # negatives_per_firing
        numba.types.int64,  # n
        _F4_2D,  # updates
        _F4_2D,  # adam_m
        _F4_2D,  # adam_v
        numba.types.float64,  # beta1
        numba.types.float64,  # beta2
        _I4_1D,  # to_node_order
        _I4_1D,  # source_ranks
        numba.types.int64,  # negative_selection_range
        numba.types.float64,  # negative_sample_scale
        numba.types.boolean,  # exclude_graph_neighbors
        numba.types.float64[::1],  # radial_table
        numba.types.float32[::1],  # attraction_table
        numba.types.int64,  # n_workers
        numba.types.int64,  # negative_hash_key
        _F4_2D,  # window_positions
    ),
    fastmath=FASTMATH_FLAGS,
    parallel=True,
    cache=True,
)
def _radial_table_adam_epoch(
    head_embedding,
    tail_embedding,
    csr_indptr,
    csr_indices,
    firing_rates,
    n_vertices,
    a,
    b,
    gamma,
    dim,
    alpha,
    negatives_per_firing,
    n,
    updates,
    adam_m,
    adam_v,
    beta1,
    beta2,
    to_node_order,
    source_ranks,
    negative_selection_range,
    negative_sample_scale,
    exclude_graph_neighbors,
    radial_table,
    attraction_table,
    n_workers,
    negative_hash_key,
    window_positions,
):
    """One Adam epoch of the radial-table kernel.

    ``firing_rates`` holds the edges' fixed-point rates from
    ``_edge_firing_rates``, in the order of ``csr_indices`` (rows sorted); the
    sampling schedule depends only on them and the epoch ``n``, so nothing
    per edge is written. ``negatives_per_firing`` is the mean number of
    negative samples per positive one (negative_sample_rate / 1.5).

    ``attraction_table`` comes from ``_make_attraction_table(a, b)``; an
    empty array computes every attractive coefficient directly.

    ``window_positions`` holds ``tail_embedding[to_node_order]`` (filled by
    ``_gather_rows`` for the current order) when the hard-negative window is
    active; pass an empty ``(0, dim)`` array to read negatives through
    ``to_node_order`` instead. Both read the same values.
    """
    n_from_vertices = csr_indptr.shape[0] - 1
    # At least 200 candidates, but never more than the reference embedding
    # holds; otherwise the window start would be negative (out-of-bounds).
    negative_selection_range = _effective_negative_selection_range(
        n_vertices, negative_selection_range
    )
    if negative_sample_scale < 0.0:
        negative_sample_scaling = negative_selection_range / n_vertices
    else:
        negative_sample_scaling = negative_sample_scale
    transform_mode = head_embedding.shape[0] != tail_embedding.shape[0]
    hash_negatives = negative_hash_key >= 0 and negative_selection_range >= n_vertices
    hash_key = _splitmix64(np.uint64(max(0, negative_hash_key)))
    use_window = (
        not hash_negatives
        and window_positions.shape[0] == tail_embedding.shape[0]
        and window_positions.shape[0] > 0
    )
    negative_positions = window_positions if use_window else tail_embedding
    # The gradient pass only reads the embeddings and each source writes only
    # its own update row, so the visiting order cannot change the result.
    # Sources are visited in memory order (sequential CSR reads), and workers
    # claim chunks of them from a shared counter, so cores of different
    # speeds stay busy until the epoch ends instead of waiting on a static
    # equal split.
    next_chunk = np.zeros(1, dtype=np.int64)
    # A firing draws at most floor(negatives_per_firing) + 1 negatives.
    slots = np.int64(np.floor(negatives_per_firing)) + 1
    for worker in numba.prange(max(1, n_workers)):
        # Two sets of scratch: source i + 1 is resolved (and its rows
        # prefetched) before source i's forces are computed, so every row has
        # a source's worth of work to arrive. Pipelining measured -16% kernel
        # time at 2M-7M points and neutral below.
        capacity = 64
        fired_edges = np.empty((2, capacity), dtype=np.intp)
        positive_rows = np.empty((2, capacity), dtype=np.intp)
        negative_rows = np.empty((2, capacity * slots), dtype=np.intp)
        counts = np.zeros((2, 2), dtype=np.intp)
        while True:
            chunk_start = _atomic_fetch_add(next_chunk, _ADAM_SOURCE_CHUNK)
            if chunk_start >= n_from_vertices:
                break
            chunk_end = min(chunk_start + _ADAM_SOURCE_CHUNK, n_from_vertices)
            largest = 0
            for from_node in range(chunk_start, chunk_end):
                largest = max(largest, csr_indptr[from_node + 1] - csr_indptr[from_node])
            if largest > capacity:
                capacity = 2 * largest
                fired_edges = np.empty((2, capacity), dtype=np.intp)
                positive_rows = np.empty((2, capacity), dtype=np.intp)
                negative_rows = np.empty((2, capacity * slots), dtype=np.intp)
            for from_node in range(chunk_start, chunk_end + 1):
                if from_node < chunk_end:
                    ahead = (from_node - chunk_start) & 1
                    counts[ahead, 0], counts[ahead, 1] = _resolve_source_samples(
                        from_node,
                        tail_embedding,
                        csr_indptr,
                        csr_indices,
                        firing_rates,
                        negatives_per_firing,
                        n,
                        to_node_order,
                        source_ranks,
                        negative_selection_range,
                        transform_mode,
                        exclude_graph_neighbors,
                        hash_negatives,
                        hash_key,
                        negative_positions,
                        use_window,
                        fired_edges[ahead],
                        positive_rows[ahead],
                        negative_rows[ahead],
                    )
                if from_node > chunk_start:
                    current = (from_node - 1 - chunk_start) & 1
                    _source_forces(
                        from_node - 1,
                        head_embedding,
                        tail_embedding,
                        a,
                        b,
                        gamma,
                        updates,
                        negative_sample_scaling,
                        radial_table,
                        attraction_table,
                        negative_positions,
                        counts[current, 0],
                        counts[current, 1],
                        positive_rows[current],
                        negative_rows[current],
                    )

    for from_node in numba.prange(n_from_vertices):
        for d in range(dim):
            if updates[from_node, d] != 0.0:
                adam_m[from_node, d] = (
                    beta1 * adam_m[from_node, d]
                    + (1.0 - beta1) * updates[from_node, d]
                )
                adam_v[from_node, d] = (
                    beta2 * adam_v[from_node, d]
                    + (1.0 - beta2) * updates[from_node, d] ** 2
                )
                m_est = adam_m[from_node, d] / (1.0 - pow(beta1, n + 1))
                v_est = adam_v[from_node, d] / (1.0 - pow(beta2, n + 1))
                head_embedding[from_node, d] += (
                    alpha * m_est / (np.sqrt(v_est) + ADAM_EPSILON)
                )


def _validate_repulsion_method(
    method,
    optimizer,
    dim,
    symmetric_euclidean,
    densmap,
    exclude_graph_neighbors,
    fft_interpolation,
    fft_grid_spacing,
):
    if method not in ("sampled", "weighted_fft"):
        raise ValueError("repulsion_method must be 'sampled' or 'weighted_fft'")
    if fft_interpolation not in ("auto", "linear", "quadratic"):
        raise ValueError("fft_interpolation must be 'auto', 'linear' or 'quadratic'")
    if fft_grid_spacing is not None and (
        isinstance(fft_grid_spacing, (bool, np.bool_))
        or not isinstance(fft_grid_spacing, numbers.Real)
        or not 0 < fft_grid_spacing < np.inf
    ):
        raise ValueError("fft_grid_spacing must be positive and finite")
    if method == "sampled":
        return
    prefix = "repulsion_method='weighted_fft' requires "
    if optimizer != "adam":
        raise ValueError(prefix + "optimizer='adam'")
    if dim not in (2, 3):
        raise ValueError(prefix + "2D or 3D output. Use 'sampled' for other dimensions.")
    if not symmetric_euclidean:
        raise ValueError(prefix + "a symmetric Euclidean layout")
    if densmap:
        raise ValueError(prefix + "densmap=False")
    if exclude_graph_neighbors:
        raise ValueError(prefix + "exclude_graph_neighbors=False")


def _new_fft_stats(dim, interpolation, spacing):
    """Resolve grid settings without loading the FFT module or allocating a mesh."""
    if interpolation == "auto":
        interpolation = "quadratic" if dim == 2 else "linear"
    if spacing is None:
        spacing = 0.1 if dim == 2 else 0.2
    return dict(
        interpolation=interpolation,
        grid_spacing=float(spacing),
        fft_epochs=0,
        fallback_epochs=0,
        fallback_reasons={},
        peak_cells=0,
        peak_bytes=0,
    )


def optimize_layout_euclidean(
    head_embedding,
    tail_embedding,
    head,
    tail,
    n_epochs,
    n_vertices,
    epochs_per_sample,
    a,
    b,
    rng_state,
    gamma=1.0,
    initial_alpha=1.0,
    negative_sample_rate=5.0,
    parallel=False,
    verbose=False,
    densmap_kwds=None,
    tqdm_kwds=None,
    move_other=False,
    csr_indptr=None,
    csr_indices=None,
    csr_data=None,
    optimizer="adam",
    good_initialization=False,
    random_state=None,
    negative_selection_range="auto",
    negative_sample_scale=None,
    exclude_graph_neighbors=False,
    negative_sample_scale_adaptation_samples=128,
    densmap=False,
    _enable_l9=True,
    vertex_step_scale=None,
    _enable_radial_tables=True,
    _vertex_order=None,
    _firing_rates=None,
    repulsion_method="sampled",
    fft_interpolation="auto",
    fft_grid_spacing=None,
    _fft_stats=None,
):
    """Improve an embedding using stochastic gradient descent to minimize the
    fuzzy set cross entropy between the 1-skeletons of the high dimensional
    and low dimensional fuzzy simplicial sets. In practice this is done by
    sampling edges based on their membership strength (with the (1-p) terms
    coming from negative sampling similar to word2vec).
    Parameters
    ----------
    head_embedding: array of shape (n_samples, n_components)
        The initial embedding to be improved by SGD.
    tail_embedding: array of shape (source_samples, n_components)
        The reference embedding of embedded points. If not embedding new
        previously unseen points with respect to an existing embedding this
        is simply the head_embedding (again); otherwise it provides the
        existing embedding to embed with respect to.
    head: array of shape (n_1_simplices)
        The indices of the heads of 1-simplices with non-zero membership.
    tail: array of shape (n_1_simplices)
        The indices of the tails of 1-simplices with non-zero membership.
    n_epochs: int, or list of int
        The number of training epochs to use in optimization, or a list of
        epochs at which to save the embedding. In case of a list, the optimization
        will use the maximum number of epochs in the list, and will return a list
        of embedding in the order of increasing epoch, regardless of the order in
        the epoch list.
    n_vertices: int
        The number of vertices (0-simplices) in the dataset.
    epochs_per_sample: array of shape (n_1_simplices)
        A float value of the number of epochs per 1-simplex. 1-simplices with
        weaker membership strength will have more epochs between being sampled.
    a: float
        Parameter of differentiable approximation of right adjoint functor
    b: float
        Parameter of differentiable approximation of right adjoint functor
    rng_state: array of int64, shape (3,)
        The internal state of the rng
    gamma: float (optional, default 1.0)
        Weight to apply to negative samples.
    initial_alpha: float (optional, default 1.0)
        Initial learning rate for the SGD.
    negative_sample_rate: int (optional, default 5)
        Number of negative samples to use per positive sample.
    parallel: bool (optional, default False)
        Whether to run the computation using numba parallel.
        Running in parallel is non-deterministic, and is not used
        if a random seed has been set, to ensure reproducibility.
    verbose: bool (optional, default False)
        Whether to report information on the current progress of the algorithm.
    densmap_kwds: dict (optional, default None)
        Auxiliary data for densMAP
    tqdm_kwds: dict (optional, default None)
        Keyword arguments for tqdm progress bar.
    move_other: bool (optional, default False)
        Whether to adjust tail_embedding alongside head_embedding
    csr_indptr: array of int (optional, default None)
        CSR indptr array for the graph of 1-simplices.
        Modern optimizers traverse this CSR graph directly instead of using
        separate COO head and tail arrays.
    csr_indices: array of int (optional, default None)
        CSR indices array for the graph of 1-simplices. Rows must be sorted when
        ``exclude_graph_neighbors`` is enabled.
    csr_data: array of float (optional, default None)
        CSR data array for the graph of 1-simplices.
    optimizer: str (optional, default "adam")
        The optimizer to use for the optimization. Can be one of "momentum", "adam",
        or "compatibility". DensMAP is selected independently with ``densmap``.
    good_initialization: bool (optional, default False)
        Whether the initial embedding is already a good representation of the data.
        If True, the optimization will use a different learning rate schedules etc.
        This is only used if optimizer is "momentum" or "adam".
    random_state: np.random.RandomState, optional (default None)
        A random number generator instance used by the modern optimizers. If
        None, one is derived deterministically from ``rng_state``.
    negative_selection_range: "auto", int or float, optional (default "auto")
        For the large-input Adam and momentum kernels, draw negative samples
        from a window of this many vertices in a random projection ordering
        of the embedding (hard negatives) when it is smaller than the number
        of vertices. "auto" sizes the window from the number of vertices
        (see ``resolve_negative_selection_range``), an int is an absolute
        count and a float in (0, 1] is a fraction of the vertices.
    negative_sample_scale: float, optional (default None)
        Explicit multiplier for repulsive negative-sample gradients in the
        large-input Adam and momentum kernels. If None, use the configured
        range correction.
        This is primarily useful for diagnosing the range correction separately
        from the locality of negative selection.
    exclude_graph_neighbors: bool, optional (default False)
        If True, do not apply negative updates to the source vertex itself or
        to vertices joined to it by an attractive fuzzy-graph edge in the
        large-input kernels. This protects against false negatives in localized
        candidate windows.
    negative_sample_scale_adaptation_samples: int, optional (default 128)
        When hard-negative mining is active (``negative_selection_range <
        n_vertices``), adapt the negative scale every ten epochs through the
        first half of optimization using a sampled, anchored, bounded
        global/local resultant-force ratio. Set to 0 to disable adaptation.
    densmap: bool, optional (default False)
        Whether to include the DensMAP objective terms. This is independent of
        the selected optimizer.
    vertex_step_scale: array of shape (n_samples,), optional (default None)
        Multiplier for the step each vertex of ``head_embedding`` takes in
        every epoch. It is applied after the optimizer computes the step, so
        optimizer state such as Adam moments is unaffected. UMATO uses it to
        move its hubs more slowly. None leaves every step unchanged.
    repulsion_method: {"sampled", "weighted_fft"}, optional (default "sampled")
        Use sampled negatives or approximate the window mean with an FFT
        grid for symmetric 2D or 3D Adam fits. The small-input kernel is unchanged.
    fft_interpolation: {"auto", "linear", "quadratic"}, optional (default "auto")
        Interpolation for deposition and force evaluation. The automatic
        choice is quadratic in 2D and linear in 3D.
    fft_grid_spacing: float or None, optional (default None)
        Grid spacing in layout units. None uses 0.1 in 2D and 0.2 in 3D.
    Returns
    -------
    embedding: array of shape (n_samples, n_components)
        The optimized embedding.
    """

    _validate_repulsion_method(
        repulsion_method,
        optimizer,
        head_embedding.shape[1],
        tail_embedding is head_embedding and len(head_embedding) == n_vertices,
        densmap,
        exclude_graph_neighbors,
        fft_interpolation,
        fft_grid_spacing,
    )

    if (
        _vertex_order is not None
        and optimizer in ("adam", "momentum")
        and not densmap
        and tail_embedding is head_embedding
        and head_embedding.shape[0] == n_vertices
        and csr_indptr is not None
        and csr_indices is not None
        and head_embedding.shape[0] >= VERTEX_ORDER_MIN_SIZE
    ):
        # Lay out a renumbered copy (see VERTEX_ORDER_MIN_SIZE) and map the
        # result back. Vertex ids feed the negative-sample streams, so the
        # result differs from the unpermuted run, but not in distribution.
        perm = np.asarray(_vertex_order, dtype=np.int64)
        if perm.shape[0] != n_vertices:
            raise ValueError("_vertex_order must be a permutation of the vertices")
        new_rates = None
        if optimizer == "adam" and _enable_radial_tables:
            # The radial-table kernel reads only targets and firing rates:
            # permute straight into those (no float64 epochs_per_sample or
            # edge-weight copies; 1.8 GB less at 7M points).
            new_indptr, new_indices, new_rates, inverse = _permute_layout_graph_to_rates(
                perm, csr_indptr, csr_indices, epochs_per_sample
            )
            new_eps = None
            new_data = None
        else:
            new_indptr, new_indices, new_eps, new_data, inverse = _permute_layout_graph(
                perm, csr_indptr, csr_indices, epochs_per_sample, csr_data
            )
        permuted = np.ascontiguousarray(head_embedding[perm])
        result = optimize_layout_euclidean(
            permuted,
            permuted,
            None,
            None,
            n_epochs,
            n_vertices,
            new_eps,
            a,
            b,
            rng_state,
            gamma=gamma,
            initial_alpha=initial_alpha,
            negative_sample_rate=negative_sample_rate,
            parallel=parallel,
            verbose=verbose,
            densmap_kwds=densmap_kwds,
            tqdm_kwds=tqdm_kwds,
            move_other=move_other,
            csr_indptr=new_indptr,
            csr_indices=new_indices,
            csr_data=new_data,
            optimizer=optimizer,
            good_initialization=good_initialization,
            random_state=random_state,
            negative_selection_range=negative_selection_range,
            negative_sample_scale=negative_sample_scale,
            exclude_graph_neighbors=exclude_graph_neighbors,
            negative_sample_scale_adaptation_samples=negative_sample_scale_adaptation_samples,
            densmap=densmap,
            _enable_radial_tables=_enable_radial_tables,
            _firing_rates=new_rates,
            repulsion_method=repulsion_method,
            fft_interpolation=fft_interpolation,
            fft_grid_spacing=fft_grid_spacing,
            _fft_stats=_fft_stats,
        )
        _scatter_rows(permuted, perm, head_embedding)
        if isinstance(result, list):
            # Snapshots are private copies: restore their order in place,
            # reusing one scratch buffer.
            scratch = np.empty_like(permuted)
            for snapshot in result:
                _unpermute_rows_inplace(snapshot, perm, scratch)
            return result
        return head_embedding

    dim = head_embedding.shape[1]
    negative_selection_range = resolve_negative_selection_range(
        n_vertices, negative_selection_range
    )
    if vertex_step_scale is not None:
        damped_vertices = np.flatnonzero(np.asarray(vertex_step_scale) != 1.0)
        damped_scale = np.asarray(vertex_step_scale, dtype=np.float32)[
            damped_vertices, np.newaxis
        ]
    if random_state is None:
        random_state = _random_state_from_rng_state(rng_state)
    resolved_negative_sample_scale = (
        -1.0 if negative_sample_scale is None else float(negative_sample_scale)
    )
    if negative_sample_scale_adaptation_samples > 0:
        if resolved_negative_sample_scale < 0.0:
            resolved_negative_sample_scale = pow(
                min(negative_selection_range, n_vertices) / n_vertices, 0.75
            )
        negative_scale_prior = resolved_negative_sample_scale
        negative_force_ratio_anchor = -1.0
        adaptation_random_state = np.random.RandomState(42)

    validate_optimizer(optimizer)

    if optimizer != "compatibility" and (csr_indptr is None or csr_indices is None):
        raise ValueError(
            "When using an optimizer other than 'compatibility', csr_indptr and csr_indices must be provided."
        )
    if (
        exclude_graph_neighbors
        and optimizer != "compatibility"
        and not _csr_rows_sorted(csr_indptr, csr_indices)
    ):
        raise ValueError(
            "exclude_graph_neighbors requires CSR rows with sorted column indices"
        )

    epochs_list = None
    embedding_list = []
    if isinstance(n_epochs, list):
        epochs_list = n_epochs
        n_epochs = max(epochs_list)

    # The radial-table Adam kernel keeps no per-edge state: its schedule is a
    # function of the epoch and read-only (to, rate) edge records.
    stateless_schedule = (
        optimizer == "adam"
        and not densmap
        and _enable_radial_tables
        and head_embedding.shape[0] > 1024
        and csr_indices is not None
    )
    weighted = None
    if repulsion_method == "weighted_fft":
        if _fft_stats is None:
            _fft_stats = _new_fft_stats(dim, fft_interpolation, fft_grid_spacing)
        if stateless_schedule and n_epochs > 1:
            from umap._fft_repulsion import WeightedRepulsion

            weighted = WeightedRepulsion(
                h=_fft_stats["grid_spacing"],
                order=2 if _fft_stats["interpolation"] == "linear" else 3,
                workers=numba.get_num_threads() if dim == 3 else 1,
            )
        elif n_epochs > 1:
            reason = (
                "weighted FFT requires more than 1,024 vertices"
                if n_vertices <= 1024
                else "the radial-table kernel is disabled"
            )
            warn(f"Using sampled Adam from epoch 1 because {reason}.", RuntimeWarning)
            _fft_stats["fallback_epochs"] = n_epochs - 1
            _fft_stats["fallback_reasons"][reason] = n_epochs - 1
    if _firing_rates is not None and epochs_per_sample is None:
        if not stateless_schedule:
            # Only the radial-table path runs on firing rates alone.
            epochs_per_sample = _epochs_per_sample_from_rates(_firing_rates)
    if stateless_schedule:
        edge_firing_rates = (
            _firing_rates
            if _firing_rates is not None
            else _edge_firing_rates(epochs_per_sample)
        )
        epochs_per_negative_sample = None
        epoch_of_next_negative_sample = None
        epoch_of_next_sample = None
    else:
        epochs_per_negative_sample = epochs_per_sample / negative_sample_rate
        epoch_of_next_negative_sample = epochs_per_negative_sample.copy()
        epoch_of_next_sample = epochs_per_sample.copy()
    updates = np.zeros((head_embedding.shape[0], dim), dtype=np.float32)
    node_order = np.arange(head_embedding.shape[0], dtype=np.int32)
    if tail_embedding.shape[0] != head_embedding.shape[0] or optimizer == "adam":
        to_node_order = np.arange(tail_embedding.shape[0], dtype=np.int32)
    else:
        to_node_order = node_order
    source_ranks = np.arange(head_embedding.shape[0], dtype=np.int32)
    block_size = 4096

    # Create learning schedules
    alpha_schedule = _create_alpha_schedule(
        optimizer, n_epochs, initial_alpha, good_initialization
    )
    momentum_schedule = _create_momentum_schedule(
        optimizer, n_epochs, good_initialization
    )

    # Adam-specific schedules
    (
        beta1_schedule,
        beta2_schedule,
        gamma_schedule,
        negative_selection_range_schedule,
    ) = _create_adam_schedules(
        optimizer,
        n_epochs,
        gamma,
        negative_selection_range,
    )
    b_schedule = np.full(n_epochs, b)

    # Adjust negative sampling rates for non-compatibility optimizers
    if optimizer != "compatibility" and not stateless_schedule:
        epochs_per_negative_sample *= 1.5
        epoch_of_next_negative_sample *= 1.5

    # Initialize optimizer-specific variables
    if optimizer == "compatibility":
        compatibility_state = _initialize_euclidean_compatibility(
            head_embedding, rng_state, densmap, densmap_kwds, n_vertices, parallel
        )
        dens_init_fn = compatibility_state["dens_init_fn"]
        dens_mu_tot = compatibility_state["dens_mu_tot"]
        dens_lambda = compatibility_state["dens_lambda"]
        dens_R = compatibility_state["dens_R"]
        dens_mu = compatibility_state["dens_mu"]
        dens_phi_sum = compatibility_state["dens_phi_sum"]
        dens_re_sum = compatibility_state["dens_re_sum"]
        dens_var_shift = compatibility_state["dens_var_shift"]

    elif densmap:
        # DensMAP setup
        dens_init_fn = _optimize_layout_euclidean_densmap_epoch_init_csr
        dens_mu_tot = np.sum(densmap_kwds["mu_sum"]) / 2
        dens_lambda = densmap_kwds["lambda"]
        dens_R = densmap_kwds["R"]
        dens_mu = densmap_kwds["mu"]
        dens_phi_sum = np.zeros(n_vertices, dtype=np.float32)
        dens_re_sum = np.zeros(n_vertices, dtype=np.float32)
        dens_var_shift = densmap_kwds["var_shift"]
        densmap = True

        if optimizer == "adam":
            adam_m = np.zeros_like(updates)
            adam_v = np.zeros_like(updates)

    elif optimizer in ["adam", "momentum"]:
        densmap = False
        if optimizer == "adam":
            adam_m = np.zeros_like(updates)
            adam_v = np.zeros_like(updates)

    if densmap:
        # Isolated vertices have no radius. Exclude them from the density
        # statistics while retaining vertex IDs for the edge kernels.
        connected = densmap_kwds["mu_sum"] > 0
        density_rows = slice(None) if connected.all() else connected
        connected_R = dens_R[density_rows]

    if densmap_kwds is None:
        densmap_kwds = {}
    if tqdm_kwds is None:
        tqdm_kwds = {}

    if "disable" not in tqdm_kwds:
        tqdm_kwds["disable"] = not verbose

    if (
        not densmap
        and head_embedding.shape[0] > 1024
        and optimizer in ("adam", "momentum")
        and negative_selection_range < n_vertices
    ):
        if weighted is None:
            to_node_order, source_ranks = _projection_order_and_source_ranks(
                head_embedding, tail_embedding, random_state
            )
        else:
            # Epoch zero is idle. Consume its direction before the hash key
            # to retain the sampled path's RNG stream without sorting.
            random_state.randn(dim)

    _table_key = None
    _repulsion_table = None
    _new_key = None
    # Whether the stateful schedule arrays reflect the current epoch (always
    # true unless stateless_schedule; the radial-table path does not update them).
    stateful_schedule_current = not stateless_schedule
    window_positions = np.zeros((0, dim), dtype=np.float32)
    negative_hash_key = (
        random_state.randint(np.iinfo(np.int64).max, dtype=np.int64)
        if optimizer == "adam"
        else -1
    )
    for n in tqdm(range(n_epochs), **tqdm_kwds):
        if vertex_step_scale is not None:
            damped_start = head_embedding[damped_vertices]
        if (
            densmap
            and connected_R.size > 1
            and (densmap_kwds["lambda"] > 0)
            and (((n + 1) / float(n_epochs)) > (1 - densmap_kwds["frac"]))
        ):
            if csr_indptr is not None and csr_indices is not None:
                dens_init_fn(
                    head_embedding,
                    tail_embedding,
                    csr_indptr,
                    csr_indices,
                    a,
                    b,
                    dens_re_sum,
                    dens_phi_sum,
                )
            else:
                dens_init_fn(
                    head_embedding,
                    tail_embedding,
                    head,
                    tail,
                    a,
                    b,
                    dens_re_sum,
                    dens_phi_sum,
                )

            # dens_var_shift is always set when densmap is enabled (both the
            # compatibility and modern setup branches assign it).
            radii = dens_re_sum[density_rows]
            dens_re_std = np.sqrt(np.var(radii) + dens_var_shift)
            dens_re_mean = np.mean(radii)
            dens_re_cov = np.dot(radii, connected_R) / (radii.size - 1)
            densmap_flag = dens_re_std > 0
        else:
            dens_re_std = 0
            dens_re_mean = 0
            dens_re_cov = 0
            densmap_flag = False

        if densmap and optimizer == "momentum":
            optimize_layout_euclidean_single_epoch_momentum_densmap(
                head_embedding,
                tail_embedding,
                csr_indptr,
                csr_indices,
                n_vertices,
                epochs_per_sample,
                a,
                b,
                gamma,
                dim,
                alpha_schedule[n],
                epochs_per_negative_sample,
                epoch_of_next_negative_sample,
                epoch_of_next_sample,
                n,
                dens_phi_sum,
                dens_re_sum,
                dens_re_cov,
                dens_re_std,
                dens_re_mean,
                dens_lambda,
                dens_R,
                dens_mu,
                dens_mu_tot,
                updates,
                node_order,
                block_size,
                densmap_flag=densmap_flag,
            )
            _finalize_update_buffer(updates, "momentum", momentum_schedule[n])
            random_state.shuffle(node_order)
        elif densmap and optimizer == "adam":
            optimize_layout_euclidean_single_epoch_adam_densmap(
                head_embedding,
                tail_embedding,
                csr_indptr,
                csr_indices,
                n_vertices,
                epochs_per_sample,
                a,
                b,
                gamma_schedule[n],
                dim,
                alpha_schedule[n],
                epochs_per_negative_sample,
                epoch_of_next_negative_sample,
                epoch_of_next_sample,
                n,
                dens_phi_sum,
                dens_re_sum,
                dens_re_cov,
                dens_re_std,
                dens_re_mean,
                dens_lambda,
                dens_R,
                dens_mu,
                dens_mu_tot,
                updates,
                adam_m,
                adam_v,
                beta1_schedule[n],
                beta2_schedule[n],
                node_order,
                block_size=block_size,
                densmap_flag=densmap_flag,
            )
            _finalize_update_buffer(updates, "adam")
            random_state.shuffle(node_order)
        elif optimizer == "momentum":
            if head_embedding.shape[0] <= 1024:
                optimize_small_layout_euclidean_single_epoch_momentum(
                    head_embedding,
                    tail_embedding,
                    csr_indptr,
                    csr_indices,
                    csr_data,
                    n_vertices,
                    epochs_per_sample,
                    a,
                    b,
                    gamma_schedule[n],
                    dim,
                    alpha_schedule[n],
                    epochs_per_negative_sample,
                    epoch_of_next_negative_sample,
                    epoch_of_next_sample,
                    n,
                    updates,
                    node_order,
                    to_node_order,
                    exclude_graph_neighbors=exclude_graph_neighbors,
                )
            else:
                _new_key = (
                    _repulsion_table_key(
                        a,
                        b,
                        gamma_schedule[n],
                        resolved_negative_sample_scale,
                        negative_selection_range_schedule[n],
                        n_vertices,
                    )
                    if _enable_radial_tables
                    else None
                )
                if _new_key is not None and _table_key != _new_key:
                    _repulsion_table = _make_repulsion_table(*_new_key, 9)
                    _table_key = _new_key
                optimize_layout_euclidean_single_epoch_momentum(
                    head_embedding,
                    tail_embedding,
                    csr_indptr,
                    csr_indices,
                    n_vertices,
                    epochs_per_sample,
                    a,
                    b,
                    gamma_schedule[n],
                    dim,
                    alpha_schedule[n],
                    epochs_per_negative_sample,
                    epoch_of_next_negative_sample,
                    epoch_of_next_sample,
                    n,
                    updates,
                    node_order,
                    to_node_order,
                    source_ranks,
                    block_size=max(1, head_embedding.shape[0] // 2),
                    negative_selection_range=negative_selection_range_schedule[n],
                    negative_sample_scale=resolved_negative_sample_scale,
                    exclude_graph_neighbors=exclude_graph_neighbors,
                    radial_table=_repulsion_table if _new_key is not None else _NO_REPULSION_TABLE,
                )
            _finalize_update_buffer(updates, "momentum", momentum_schedule[n])
            random_state.shuffle(node_order)
            if tail_embedding.shape[0] != head_embedding.shape[0]:
                if negative_selection_range_schedule[n] < n_vertices:
                    to_node_order, source_ranks = _projection_order_and_source_ranks(
                        head_embedding, tail_embedding, random_state
                    )
                else:
                    random_state.shuffle(to_node_order)
            elif negative_selection_range_schedule[n] < n_vertices:
                to_node_order, source_ranks = _projection_order_and_source_ranks(
                    head_embedding, tail_embedding, random_state
                )
        elif optimizer == "adam":
            scheduled_range = int(negative_selection_range_schedule[n])
            # Retain the sampled RNG stream. Most FFT epochs need neither
            # the projection sort nor the projection-ordered position copy.
            direction = None
            if weighted is not None and n > 0 and scheduled_range < n_vertices:
                direction = random_state.randn(dim)
            if (
                negative_sample_scale_adaptation_samples > 0
                and head_embedding.shape[0] == tail_embedding.shape[0]
                and negative_selection_range_schedule[n] < n_vertices
                and 10 <= n <= n_epochs // 2
                and n % 10 == 0
            ):
                if direction is not None:
                    to_node_order, source_ranks = _projection_order_for_direction(
                        head_embedding, tail_embedding, direction
                    )
                    direction = None
                force_ratio = _sample_negative_force_ratio(
                    head_embedding,
                    to_node_order,
                    csr_indptr,
                    csr_indices,
                    negative_selection_range_schedule[n],
                    a,
                    b_schedule[n],
                    gamma_schedule[n],
                    adaptation_random_state,
                    negative_sample_scale_adaptation_samples,
                    5,
                    exclude_graph_neighbors,
                )
                if negative_force_ratio_anchor < 0.0:
                    negative_force_ratio_anchor = (
                        resolved_negative_sample_scale / force_ratio
                    )
                else:
                    raw_scale = negative_force_ratio_anchor * force_ratio
                    raw_scale = np.clip(
                        raw_scale,
                        0.5 * negative_scale_prior,
                        2.0 * negative_scale_prior,
                    )
                    log_change = np.clip(
                        np.log(raw_scale / resolved_negative_sample_scale),
                        np.log(0.9),
                        np.log(1.1),
                    )
                    resolved_negative_sample_scale *= np.exp(0.1 * log_change)
            if head_embedding.shape[0] <= 1024:
                optimize_small_layout_euclidean_single_epoch_adam(
                    head_embedding,
                    tail_embedding,
                    csr_indptr,
                    csr_indices,
                    csr_data,
                    n_vertices,
                    epochs_per_sample,
                    a,
                    b,
                    gamma_schedule[n],
                    dim,
                    alpha_schedule[n],
                    epochs_per_negative_sample,
                    epoch_of_next_negative_sample,
                    epoch_of_next_sample,
                    n,
                    updates,
                    adam_m,
                    adam_v,
                    beta1_schedule[n],
                    beta2_schedule[n],
                    node_order,
                    to_node_order,
                    exclude_graph_neighbors=exclude_graph_neighbors,
                )
            else:
                _new_key = (
                    _repulsion_table_key(
                        a,
                        b_schedule[n],
                        gamma_schedule[n],
                        resolved_negative_sample_scale,
                        negative_selection_range_schedule[n],
                        n_vertices,
                    )
                    if _enable_radial_tables
                    else None
                )
                # The radial-table key includes the effective force scale
                # even when adaptation is off and the input scale is -1.
                draws = negative_sample_rate / 1.5
                if weighted is not None:
                    width = _effective_negative_selection_range(
                        n_vertices, scheduled_range
                    )
                    if weighted.accumulate(
                        head_embedding,
                        n,
                        width,
                        _new_key,
                        updates,
                        csr_indptr,
                        edge_firing_rates,
                        draws,
                    ):
                        # The mean times the scheduled count is already in
                        # updates. Keep the stock attraction and Adam step.
                        draws = 0.0
                    elif direction is not None:
                        to_node_order, source_ranks = _projection_order_for_direction(
                            head_embedding, tail_embedding, direction
                        )
                if _new_key is not None:
                    if _table_key != _new_key:
                        _repulsion_table = _make_repulsion_table(*_new_key, 9)
                        _attraction_table = _make_attraction_table(
                            float(a), float(b_schedule[n])
                        )
                        _table_key = _new_key
                    if scheduled_range < n_vertices and draws:
                        if window_positions.shape[0] != tail_embedding.shape[0]:
                            window_positions = np.empty_like(tail_embedding)
                        _gather_rows(tail_embedding, to_node_order, window_positions)
                    elif window_positions.shape[0] != 0:
                        window_positions = np.zeros((0, dim), dtype=np.float32)
                    _radial_table_adam_epoch(
                        head_embedding,
                        tail_embedding,
                        np.asarray(csr_indptr, dtype=np.int32),
                        np.ascontiguousarray(csr_indices, dtype=np.int32),
                        edge_firing_rates,
                        n_vertices,
                        float(a),
                        float(b_schedule[n]),
                        float(gamma_schedule[n]),
                        dim,
                        float(alpha_schedule[n]),
                        draws,
                        n,
                        updates,
                        adam_m,
                        adam_v,
                        float(beta1_schedule[n]),
                        float(beta2_schedule[n]),
                        to_node_order,
                        source_ranks,
                        scheduled_range,
                        float(resolved_negative_sample_scale),
                        bool(exclude_graph_neighbors),
                        _repulsion_table,
                        _attraction_table,
                        numba.get_num_threads(),
                        int(negative_hash_key),
                        window_positions,
                    )
                    stateful_schedule_current = False
                else:
                    if not stateful_schedule_current:
                        # Table ineligible after table epochs (or from the
                        # start): hand the general kernel the equivalent
                        # stateful schedule once, then let it carry that
                        # schedule forward. Rebuilding every epoch would
                        # redraw negatives already drawn at late firings.
                        if epochs_per_sample is None:
                            epochs_per_sample = _epochs_per_sample_from_rates(
                                edge_firing_rates
                            )
                        (
                            epochs_per_negative_sample,
                            epoch_of_next_negative_sample,
                            epoch_of_next_sample,
                        ) = _stateful_schedule_at(
                            epochs_per_sample, negative_sample_rate, n
                        )
                        stateful_schedule_current = True
                    optimize_layout_euclidean_single_epoch_adam(
                        head_embedding,
                        tail_embedding,
                        csr_indptr,
                        csr_indices,
                        n_vertices,
                        epochs_per_sample,
                        a,
                        b_schedule[n],
                        gamma_schedule[n],
                        dim,
                        alpha_schedule[n],
                        epochs_per_negative_sample,
                        epoch_of_next_negative_sample,
                        epoch_of_next_sample,
                        n,
                        updates,
                        adam_m,
                        adam_v,
                        beta1_schedule[n],
                        beta2_schedule[n],
                        node_order,
                        to_node_order,
                        source_ranks,
                        block_size=max(1, head_embedding.shape[0]),
                        negative_selection_range=negative_selection_range_schedule[n],
                        negative_sample_scale=resolved_negative_sample_scale,
                        exclude_graph_neighbors=exclude_graph_neighbors,
                    )
            _finalize_update_buffer(updates, "adam")
            if head_embedding.shape[0] <= 1024:
                random_state.shuffle(node_order)
            # The large Adam kernels run the whole epoch as one block, so the
            # order sources are visited in cannot matter; only the small
            # kernel needs node_order shuffled.
            if scheduled_range < n_vertices:
                if weighted is None:
                    to_node_order, source_ranks = _projection_order_and_source_ranks(
                        head_embedding, tail_embedding, random_state
                    )
                elif n == n_epochs - 1:
                    # FFT draws directions at the start of the next epoch.
                    # Match the final unused draw on the caller's RNG too.
                    random_state.randn(dim)
            elif _new_key is not None and head_embedding.shape[0] > 1024:
                # The radial-table kernel hashes full-range negatives; a new
                # key gives the next epoch fresh negatives.
                negative_hash_key = random_state.randint(
                    np.iinfo(np.int64).max, dtype=np.int64
                )
            elif to_node_order.shape[0] >= PARALLEL_ARGSORT_MIN_SIZE:
                to_node_order = _parallel_random_permutation(
                    random_state.randint(np.iinfo(np.int64).max, dtype=np.int64),
                    to_node_order.shape[0],
                    numba.get_num_threads(),
                )
            else:
                random_state.shuffle(to_node_order)
        elif optimizer == "compatibility":
            _run_euclidean_compatibility_epoch(
                compatibility_state,
                head_embedding,
                tail_embedding,
                head,
                tail,
                n_vertices,
                epochs_per_sample,
                a,
                b,
                gamma,
                dim,
                move_other,
                alpha_schedule[n],
                epochs_per_negative_sample,
                epoch_of_next_negative_sample,
                epoch_of_next_sample,
                n,
                densmap_flag,
                dens_re_cov,
                dens_re_std,
                dens_re_mean,
            )

        if vertex_step_scale is not None:
            head_embedding[damped_vertices] = damped_start + damped_scale * (
                head_embedding[damped_vertices] - damped_start
            )

        if epochs_list is not None and n in epochs_list:
            embedding_list.append(head_embedding.copy())

    if weighted is not None:
        _fft_stats.update(
            fft_epochs=weighted.uses,
            fallback_epochs=weighted.fallbacks,
            fallback_reasons=weighted.reasons,
            peak_cells=weighted.mesh.peak_cells,
            peak_bytes=weighted.mesh.peak_bytes,
        )

    # Add the last embedding to the list as well
    if epochs_list is not None:
        embedding_list.append(head_embedding.copy())

    return head_embedding if epochs_list is None else embedding_list


@numba.njit(cache=True)
def _fused_projection_order(
    embedding, direction, to_node_order, source_ranks, n_threads
):
    """In-place form of _projection_order_and_source_ranks for a symmetric fit
    with a precomputed direction. ``n_threads`` is passed in because calling
    numba.get_num_threads() in jitted code prevents caching."""
    if embedding.shape[0] >= PARALLEL_PROJECTION_SORT_MIN_SIZE and n_threads > 1:
        projection = _project_parallel(embedding, direction)
        order, ranks, largest_bucket = _parallel_bucket_projection_order(
            projection, projection[:0], True, n_threads,
            _PROJECTION_FINE_PER_COARSE_SHIFT,
        )
    else:
        projection = _project(embedding, direction)
        order, ranks, largest_bucket = _bucket_projection_order(
            projection, projection[:0], True
        )
    if largest_bucket > PROJECTION_MAX_BUCKET:
        all_distinct = False
        if projection.shape[0] >= PARALLEL_ARGSORT_MIN_SIZE and n_threads > 1:
            order, all_distinct = _parallel_argsort_if_distinct(projection, n_threads)
        if not all_distinct:
            order = np.argsort(projection).astype(np.int32)
        for i in range(order.shape[0]):
            ranks[order[i]] = i
    to_node_order[:] = order
    source_ranks[:] = ranks


@numba.njit(cache=True)
def _fused_negative_force_ratio(
    embedding,
    to_node_order,
    source_ranks,
    local_offsets,
    global_ranks,
    selection_range,
    a,
    b,
    gamma,
):
    """Numba form of _sample_negative_force_ratio (without graph-neighbour
    exclusion) for precomputed random ranks."""
    n_vertices = embedding.shape[0]
    n_sources, n_negatives = global_ranks.shape
    dim = embedding.shape[1]
    coefficient_base = 2.0 * gamma * b
    log_ratios = np.empty(n_sources, dtype=np.float64)
    n_valid = 0
    resultant = np.zeros(dim, dtype=np.float64)
    for s in range(n_sources):
        source = to_node_order[source_ranks[s]]
        start = min(
            max(source_ranks[s] - selection_range // 2, 0),
            n_vertices - selection_range,
        )
        norms = np.zeros(2, dtype=np.float64)
        for kind in range(2):
            resultant[:] = 0.0
            for p in range(n_negatives):
                if kind == 0:
                    candidate = to_node_order[global_ranks[s, p]]
                else:
                    candidate = to_node_order[start + local_offsets[s, p]]
                distance_squared = np.float32(0.0)
                for d in range(dim):
                    delta = embedding[source, d] - embedding[candidate, d]
                    distance_squared += delta * delta
                coefficient = coefficient_base / (
                    np.float64(np.float32(0.001) + distance_squared)
                    * (a * np.float64(distance_squared) ** b + 1.0)
                )
                gradient_norm = coefficient * np.float64(np.sqrt(distance_squared))
                clipping = 1.0
                if gradient_norm > 0.0:
                    clipping = gamma * np.tanh(gradient_norm / gamma) / gradient_norm
                for d in range(dim):
                    delta = embedding[source, d] - embedding[candidate, d]
                    resultant[d] += coefficient * np.float64(delta) * clipping
            norm = 0.0
            for d in range(dim):
                norm += resultant[d] * resultant[d]
            norms[kind] = np.sqrt(norm)
        if norms[0] > 0.0 and norms[1] > 0.0:
            log_ratios[n_valid] = np.log(norms[0]) - np.log(norms[1])
            n_valid += 1
    if n_valid == 0:
        return 1.0
    log_ratios = log_ratios[:n_valid]
    lower = np.quantile(log_ratios, 0.1)
    upper = np.quantile(log_ratios, 0.9)
    total = 0.0
    for i in range(n_valid):
        total += min(max(log_ratios[i], lower), upper)
    return np.exp(total / n_valid)


@numba.njit(parallel=True, cache=True)
def _coarse_edge_schedules(epochs_per_sample, negative_sample_rate):
    """Per-edge sampling schedules of optimize_layout_euclidean's Adam path,
    built in one parallel pass (first touch of the new arrays is spread over
    threads)."""
    n_edges = epochs_per_sample.shape[0]
    epochs_per_negative_sample = np.empty(n_edges, dtype=np.float64)
    epoch_of_next_negative_sample = np.empty(n_edges, dtype=np.float64)
    epoch_of_next_sample = np.empty(n_edges, dtype=np.float64)
    for i in numba.prange(n_edges):
        value = epochs_per_sample[i] / negative_sample_rate * 1.5
        epochs_per_negative_sample[i] = value
        epoch_of_next_negative_sample[i] = value
        epoch_of_next_sample[i] = epochs_per_sample[i]
    return (
        epochs_per_negative_sample,
        epoch_of_next_negative_sample,
        epoch_of_next_sample,
    )


@numba.njit(cache=True)
def _fused_coarse_adam(
    head_embedding,
    csr_indptr,
    csr_indices,
    csr_data,
    n_vertices,
    epochs_per_sample,
    negative_sample_rate,
    a,
    b,
    gamma,
    alpha_schedule,
    beta1,
    beta2,
    node_orders,
    initial_direction,
    directions,
    negative_selection_range,
    negative_sample_scale,
    adaptation_epochs,
    adaptation_sources,
    adaptation_local,
    adaptation_global,
    negative_hash_key,
    n_workers,
):
    """Every epoch of a symmetric hard-negative Adam layout in one call.

    Equivalent to the Adam branch of optimize_layout_euclidean for that
    configuration, with its random draws (``node_orders`` for the small
    kernel, projection ``directions``, adaptation ranks) precomputed in the
    same order. Keeping the epoch loop in numba avoids per-epoch Python work
    between parallel regions. Small graphs (the small kernel) keep stateful
    edge schedules; larger ones run the radial-table kernel on firing rates,
    a projection-ordered window copy and both radial tables, as
    optimize_layout_euclidean does.
    """
    n_epochs = alpha_schedule.shape[0]
    n_nodes = head_embedding.shape[0]
    dim = head_embedding.shape[1]
    small = n_nodes <= 1024
    if small:
        (
            epochs_per_negative_sample,
            epoch_of_next_negative_sample,
            epoch_of_next_sample,
        ) = _coarse_edge_schedules(epochs_per_sample, negative_sample_rate)
        firing_rates = np.zeros(0, dtype=np.uint32)
    else:
        epochs_per_negative_sample = np.zeros(0, dtype=np.float64)
        epoch_of_next_negative_sample = np.zeros(0, dtype=np.float64)
        epoch_of_next_sample = np.zeros(0, dtype=np.float64)
        firing_rates = np.empty(epochs_per_sample.shape[0], dtype=np.uint32)
        _fill_firing_rates(epochs_per_sample, firing_rates)
    attraction_table = np.zeros(0, dtype=np.float32)
    window_positions = np.zeros((0, dim), dtype=np.float32)
    if not small:
        attraction_table = _make_attraction_table(a, b)
        window_positions = np.empty_like(head_embedding)
    updates = np.zeros((n_nodes, dim), dtype=np.float32)
    adam_m = np.zeros((n_nodes, dim), dtype=np.float32)
    adam_v = np.zeros((n_nodes, dim), dtype=np.float32)
    to_node_order = np.arange(n_nodes).astype(np.int32)
    source_ranks = np.arange(n_nodes).astype(np.int32)
    if not small:
        _fused_projection_order(
            head_embedding, initial_direction, to_node_order, source_ranks, n_workers
        )

    scale_prior = negative_sample_scale
    force_ratio_anchor = -1.0
    table_scale = -1.0
    radial_table = np.zeros(0, dtype=np.float64)
    next_adaptation = 0
    for n in range(n_epochs):
        if (
            next_adaptation < adaptation_epochs.shape[0]
            and adaptation_epochs[next_adaptation] == n
        ):
            force_ratio = _fused_negative_force_ratio(
                head_embedding,
                to_node_order,
                adaptation_sources[next_adaptation],
                adaptation_local[next_adaptation],
                adaptation_global[next_adaptation],
                negative_selection_range,
                a,
                b,
                gamma,
            )
            next_adaptation += 1
            if force_ratio_anchor < 0.0:
                force_ratio_anchor = negative_sample_scale / force_ratio
            else:
                raw_scale = min(
                    max(force_ratio_anchor * force_ratio, 0.5 * scale_prior),
                    2.0 * scale_prior,
                )
                log_change = min(
                    max(np.log(raw_scale / negative_sample_scale), np.log(0.9)),
                    np.log(1.1),
                )
                negative_sample_scale *= np.exp(0.1 * log_change)

        if small:
            optimize_small_layout_euclidean_single_epoch_adam(
                head_embedding,
                head_embedding,
                csr_indptr,
                csr_indices,
                csr_data,
                n_vertices,
                epochs_per_sample,
                a,
                b,
                gamma,
                dim,
                alpha_schedule[n],
                epochs_per_negative_sample,
                epoch_of_next_negative_sample,
                epoch_of_next_sample,
                n,
                updates,
                adam_m,
                adam_v,
                beta1,
                beta2,
                node_orders[n],
                to_node_order,
                False,
            )
        else:
            if negative_sample_scale != table_scale:
                radial_table = _make_repulsion_table(
                    a, b, gamma, negative_sample_scale, 9
                )
                table_scale = negative_sample_scale
            _gather_rows(head_embedding, to_node_order, window_positions)
            _radial_table_adam_epoch(
                head_embedding,
                head_embedding,
                csr_indptr,
                csr_indices,
                firing_rates,
                n_vertices,
                a,
                b,
                gamma,
                dim,
                alpha_schedule[n],
                negative_sample_rate / 1.5,
                n,
                updates,
                adam_m,
                adam_v,
                beta1,
                beta2,
                to_node_order,
                source_ranks,
                negative_selection_range,
                negative_sample_scale,
                False,
                radial_table,
                attraction_table,
                n_workers,
                negative_hash_key,
                window_positions,
            )
        updates[:] = 0.0
        _fused_projection_order(
            head_embedding, directions[n], to_node_order, source_ranks, n_workers
        )
    return head_embedding


def optimize_layout_euclidean_coarse(
    head_embedding,
    csr_indptr,
    csr_indices,
    csr_data,
    n_epochs,
    n_vertices,
    epochs_per_sample,
    a,
    b,
    gamma,
    initial_alpha,
    negative_sample_rate,
    random_state,
    good_initialization,
    negative_selection_range,
    negative_sample_scale_adaptation_samples=128,
):
    """Adam layout of a symmetric graph with hard-negative windows, as
    optimize_layout_euclidean(optimizer="adam", head == tail) computes it, but
    with the epoch loop in numba and no progress bar.

    Used for recursive initialization's coarse layouts, which run many short
    epochs. Falls back to optimize_layout_euclidean for configurations the
    fused loop does not cover (full-range negatives, radial table ineligible).
    """
    dim = head_embedding.shape[1]
    n_nodes = head_embedding.shape[0]
    small = n_nodes <= 1024
    scale = pow(min(negative_selection_range, n_vertices) / n_vertices, 0.75)
    if negative_sample_scale_adaptation_samples <= 0:
        # Without adaptation the kernels use the plain range correction.
        scale = _effective_negative_selection_range(
            n_vertices, negative_selection_range
        ) / n_vertices
    gamma32 = np.float32(gamma)
    if negative_selection_range >= n_vertices or (
        not small
        and _repulsion_table_key(a, b, gamma32, scale, negative_selection_range, n_vertices)
        is None
    ):
        return optimize_layout_euclidean(
            head_embedding,
            head_embedding,
            None,
            None,
            n_epochs,
            n_vertices,
            epochs_per_sample,
            a,
            b,
            None,
            gamma,
            initial_alpha,
            negative_sample_rate,
            csr_indptr=csr_indptr,
            csr_indices=csr_indices,
            csr_data=csr_data,
            random_state=random_state,
            optimizer="adam",
            good_initialization=good_initialization,
            negative_selection_range=negative_selection_range,
            negative_sample_scale_adaptation_samples=(
                negative_sample_scale_adaptation_samples
            ),
        )

    alpha_schedule = _create_alpha_schedule(
        "adam", n_epochs, initial_alpha, good_initialization
    ).astype(np.float64)

    # Draw from random_state in the order optimize_layout_euclidean does, so
    # the caller's random stream continues identically.
    initial_direction = np.zeros(dim)
    if not small:
        initial_direction = random_state.randn(dim)
        initial_direction /= np.linalg.norm(initial_direction)
    negative_hash_key = random_state.randint(np.iinfo(np.int64).max, dtype=np.int64)
    if small:
        # The small kernel's node order is shuffled between projections.
        node_order = np.arange(n_nodes, dtype=np.int32)
        node_orders = np.empty((n_epochs, n_nodes), dtype=np.int32)
        directions = np.empty((n_epochs, dim))
        for n in range(n_epochs):
            node_orders[n] = node_order
            random_state.shuffle(node_order)
            directions[n] = random_state.randn(dim)
    else:
        # One batched draw gives the same values as one draw per epoch.
        node_orders = np.empty((0, n_nodes), dtype=np.int32)
        directions = random_state.randn(n_epochs * dim).reshape(n_epochs, dim)
    # vecdot rounds like the per-vector np.linalg.norm of the epoch loop.
    directions /= np.sqrt(np.vecdot(directions, directions))[:, None]

    # The small kernel ignores the negative scale, so only large layouts adapt.
    n_sources = min(negative_sample_scale_adaptation_samples, n_vertices)
    adaptation_epochs = np.array(
        [
            n
            for n in range(10, n_epochs // 2 + 1, 10)
            if n_sources > 0 and not small
        ],
        dtype=np.int64,
    )
    n_adapt = adaptation_epochs.shape[0]
    adaptation_sources = np.zeros((n_adapt, max(n_sources, 0)), dtype=np.int64)
    adaptation_local = np.zeros((n_adapt, max(n_sources, 0), 5), dtype=np.int64)
    adaptation_global = np.zeros((n_adapt, max(n_sources, 0), 5), dtype=np.int64)
    if n_adapt > 0:
        adaptation_random_state = np.random.RandomState(42)
    for k in range(n_adapt):
        adaptation_sources[k] = adaptation_random_state.randint(
            0, n_vertices, size=n_sources
        )
        adaptation_local[k] = adaptation_random_state.randint(
            0, negative_selection_range, size=(n_sources, 5)
        )
        adaptation_global[k] = adaptation_random_state.randint(
            0, n_vertices, size=(n_sources, 5)
        )

    return _fused_coarse_adam(
        head_embedding,
        csr_indptr.astype(np.int32, copy=False),
        csr_indices.astype(np.int32, copy=False),
        csr_data.astype(np.float32, copy=False),
        int(n_vertices),
        epochs_per_sample.astype(np.float64, copy=False),
        float(negative_sample_rate),
        float(a),
        float(b),
        float(gamma32),
        alpha_schedule,
        float(np.float32(0.9)),
        float(np.float32(0.99)),
        node_orders,
        initial_direction,
        directions,
        int(negative_selection_range),
        float(scale),
        adaptation_epochs,
        adaptation_sources,
        adaptation_local,
        adaptation_global,
        int(negative_hash_key),
        numba.get_num_threads(),
    )


def _optimize_layout_generic_single_epoch(
    epochs_per_sample,
    epoch_of_next_sample,
    head,
    tail,
    head_embedding,
    tail_embedding,
    output_metric,
    output_metric_kwds,
    dim,
    alpha,
    move_other,
    n,
    epoch_of_next_negative_sample,
    epochs_per_negative_sample,
    rng_state_per_sample,
    n_vertices,
    a,
    b,
    gamma,
):
    for i in range(epochs_per_sample.shape[0]):
        if epoch_of_next_sample[i] <= n:
            j = head[i]
            k = tail[i]

            current = head_embedding[j]
            other = tail_embedding[k]

            dist_output, grad_dist_output = output_metric(
                current, other, *output_metric_kwds
            )
            _, rev_grad_dist_output = output_metric(other, current, *output_metric_kwds)

            if dist_output > 0.0:
                w_l = pow((1 + a * pow(dist_output, 2 * b)), -1)
            else:
                w_l = 1.0
            grad_coeff = 2 * b * (w_l - 1) / (dist_output + 1e-6)

            for d in range(dim):
                grad_d = clip(grad_coeff * grad_dist_output[d])

                current[d] += grad_d * alpha
                if move_other:
                    grad_d = clip(grad_coeff * rev_grad_dist_output[d])
                    other[d] += grad_d * alpha

            epoch_of_next_sample[i] += epochs_per_sample[i]

            n_neg_samples = int(
                (n - epoch_of_next_negative_sample[i]) / epochs_per_negative_sample[i]
            )

            for p in range(n_neg_samples):
                k = tau_rand_int(rng_state_per_sample[j]) % n_vertices

                other = tail_embedding[k]

                dist_output, grad_dist_output = output_metric(
                    current, other, *output_metric_kwds
                )

                if dist_output > 0.0:
                    w_l = pow((1 + a * pow(dist_output, 2 * b)), -1)
                elif j == k:
                    continue
                else:
                    w_l = 1.0

                grad_coeff = gamma * 2 * b * w_l / (dist_output + 1e-6)

                for d in range(dim):
                    grad_d = clip(grad_coeff * grad_dist_output[d])
                    current[d] += grad_d * alpha

            epoch_of_next_negative_sample[i] += (
                n_neg_samples * epochs_per_negative_sample[i]
            )
    return epoch_of_next_sample, epoch_of_next_negative_sample


@numba.njit(
    fastmath=FASTMATH_FLAGS,
    parallel=True,
    locals={
        "grad_d": numba.types.float32,
        "dist_output": numba.types.float32,
        "grad_dist_output": numba.types.float64[::1],
        "grad_coeff": numba.types.float32,
        "w_l": numba.types.float32,
        "from_node": numba.types.intp,
        "to_node": numba.types.intp,
        "raw_index": numba.types.intp,
        "n_neg_samples": numba.types.intp,
        "p": numba.types.intp,
        "block_start": numba.types.intp,
        "block_end": numba.types.intp,
        "node_idx": numba.types.intp,
        "current": numba.types.float32[:],
        "other": numba.types.float32[:],
        "updates": numba.types.float32[:, ::1],
    },
)
def _optimize_layout_generic_single_epoch_momentum(
    epochs_per_sample,
    epoch_of_next_sample,
    csr_indptr,
    csr_indices,
    head_embedding,
    tail_embedding,
    output_metric,
    output_metric_kwds,
    dim,
    alpha,
    n,
    epoch_of_next_negative_sample,
    epochs_per_negative_sample,
    n_vertices,
    a,
    b,
    gamma,
    updates,
    from_node_order,
    to_node_order,
    negative_search_candidates,
    block_size=4096,
):
    n_from_vertices = csr_indptr.shape[0] - 1
    for block_start in range(0, n_from_vertices, block_size):
        block_end = min(block_start + block_size, n_from_vertices)
        for node_idx in numba.prange(block_start, block_end):
            from_node = from_node_order[node_idx]
            current = head_embedding[from_node]
            best_force = np.empty(dim, dtype=np.float32)

            for raw_index in range(csr_indptr[from_node], csr_indptr[from_node + 1]):
                if epoch_of_next_sample[raw_index] <= n:
                    to_node = csr_indices[raw_index]
                    other = tail_embedding[to_node]

                    dist_output, grad_dist_output = output_metric(
                        current, other, *output_metric_kwds
                    )
                    if dist_output > 0.0:
                        w_l = pow((1 + a * pow(dist_output, 2 * b)), -1)
                        grad_coeff = 2 * b * (w_l - 1) / (dist_output + 1e-6)

                        for d in range(dim):
                            grad_d = clip(grad_coeff * grad_dist_output[d])
                            updates[from_node, d] += grad_d * alpha

                    epoch_of_next_sample[raw_index] += epochs_per_sample[raw_index]

                    n_neg_samples = int(
                        (n - epoch_of_next_negative_sample[raw_index])
                        / epochs_per_negative_sample[raw_index]
                    )

                    for p in range(n_neg_samples):
                        best_force_squared = -1.0
                        for candidate in range(negative_search_candidates):
                            to_node = to_node_order[
                                (raw_index * (n + p + 1) + candidate) % n_vertices
                            ]
                            other = tail_embedding[to_node]

                            dist_output, grad_dist_output = output_metric(
                                current, other, *output_metric_kwds
                            )

                            force_squared = 0.0
                            if dist_output > 0.0:
                                w_l = pow((1 + a * pow(dist_output, 2 * b)), -1)
                                grad_coeff = gamma * 2 * b * w_l / (dist_output + 1e-6)
                                for d in range(dim):
                                    grad_d = clip(grad_coeff * grad_dist_output[d])
                                    force_squared += grad_d * grad_d

                            if force_squared > best_force_squared:
                                best_force_squared = force_squared
                                for d in range(dim):
                                    if dist_output > 0.0:
                                        best_force[d] = clip(
                                            grad_coeff * grad_dist_output[d]
                                        )
                                    else:
                                        best_force[d] = 0.0

                        for d in range(dim):
                            updates[from_node, d] += best_force[d] * alpha

                    epoch_of_next_negative_sample[raw_index] += (
                        n_neg_samples * epochs_per_negative_sample[raw_index]
                    )

        for node_idx in numba.prange(block_start, block_end):
            from_node = from_node_order[node_idx]
            for d in range(dim):
                head_embedding[from_node, d] += updates[from_node, d]

    return epoch_of_next_sample, epoch_of_next_negative_sample


@numba.njit(
    fastmath=FASTMATH_FLAGS,
    parallel=True,
    locals={
        "grad_d": numba.types.float32,
        "dist_output": numba.types.float32,
        "grad_dist_output": numba.types.float64[::1],
        "grad_coeff": numba.types.float32,
        "w_l": numba.types.float32,
        "from_node": numba.types.intp,
        "to_node": numba.types.intp,
        "raw_index": numba.types.intp,
        "n_neg_samples": numba.types.intp,
        "p": numba.types.intp,
        "block_start": numba.types.intp,
        "block_end": numba.types.intp,
        "node_idx": numba.types.intp,
        "current": numba.types.float32[:],
        "other": numba.types.float32[:],
        "updates": numba.types.float32[:, ::1],
    },
)
def _optimize_layout_generic_single_epoch_adam(
    epochs_per_sample,
    epoch_of_next_sample,
    csr_indptr,
    csr_indices,
    head_embedding,
    tail_embedding,
    output_metric,
    output_metric_kwds,
    dim,
    alpha,
    n,
    epoch_of_next_negative_sample,
    epochs_per_negative_sample,
    n_vertices,
    a,
    b,
    gamma,
    updates,
    adam_m,
    adam_v,
    beta1,
    beta2,
    from_node_order,
    to_node_order,
    negative_search_candidates,
    block_size=4096,
):
    n_from_vertices = csr_indptr.shape[0] - 1
    for block_start in range(0, n_from_vertices, block_size):
        block_end = min(block_start + block_size, n_from_vertices)
        for node_idx in numba.prange(block_start, block_end):
            from_node = from_node_order[node_idx]
            current = head_embedding[from_node]
            best_force = np.empty(dim, dtype=np.float32)

            for raw_index in range(csr_indptr[from_node], csr_indptr[from_node + 1]):
                if epoch_of_next_sample[raw_index] <= n:
                    to_node = csr_indices[raw_index]
                    other = tail_embedding[to_node]

                    dist_output, grad_dist_output = output_metric(
                        current, other, *output_metric_kwds
                    )
                    if dist_output > 0.0:
                        w_l = pow((1 + a * pow(dist_output, 2 * b)), -1)
                        grad_coeff = 2 * b * (w_l - 1) / (dist_output + 1e-6)

                        for d in range(dim):
                            grad_d = clip(grad_coeff * grad_dist_output[d])
                            updates[from_node, d] += grad_d

                    epoch_of_next_sample[raw_index] += epochs_per_sample[raw_index]

                    n_neg_samples = int(
                        (n - epoch_of_next_negative_sample[raw_index])
                        / epochs_per_negative_sample[raw_index]
                    )

                    for p in range(n_neg_samples):
                        best_force_squared = -1.0
                        for candidate in range(negative_search_candidates):
                            to_node = to_node_order[
                                (raw_index * (n + p + 1) + candidate) % n_vertices
                            ]
                            other = tail_embedding[to_node]

                            dist_output, grad_dist_output = output_metric(
                                current, other, *output_metric_kwds
                            )

                            force_squared = 0.0
                            if dist_output > 0.0:
                                w_l = pow((1 + a * pow(dist_output, 2 * b)), -1)
                                grad_coeff = gamma * 2 * b * w_l / (dist_output + 1e-6)
                                for d in range(dim):
                                    grad_d = clip(grad_coeff * grad_dist_output[d])
                                    force_squared += grad_d * grad_d

                            if force_squared > best_force_squared:
                                best_force_squared = force_squared
                                for d in range(dim):
                                    if dist_output > 0.0:
                                        best_force[d] = clip(
                                            grad_coeff * grad_dist_output[d]
                                        )
                                    else:
                                        best_force[d] = 0.0

                        for d in range(dim):
                            updates[from_node, d] += best_force[d]

                    epoch_of_next_negative_sample[raw_index] += (
                        n_neg_samples * epochs_per_negative_sample[raw_index]
                    )

        for node_idx in numba.prange(block_start, block_end):
            from_node = from_node_order[node_idx]
            for d in range(dim):
                if updates[from_node, d] != 0.0:
                    adam_m[from_node, d] = (
                        beta1 * adam_m[from_node, d]
                        + (1.0 - beta1) * updates[from_node, d]
                    )
                    adam_v[from_node, d] = (
                        beta2 * adam_v[from_node, d]
                        + (1.0 - beta2) * updates[from_node, d] ** 2
                    )
                    m_est = adam_m[from_node, d] / (1.0 - pow(beta1, n + 1))
                    v_est = adam_v[from_node, d] / (1.0 - pow(beta2, n + 1))
                    head_embedding[from_node, d] += (
                        alpha * m_est / (np.sqrt(v_est) + ADAM_EPSILON)
                    )

    return epoch_of_next_sample, epoch_of_next_negative_sample


def _initialize_generic_compatibility(head_embedding, rng_state):
    global _nb_optimize_layout_generic_single_epoch
    if _nb_optimize_layout_generic_single_epoch is None:
        # Compiled lazily, once, rather than on every call.
        _nb_optimize_layout_generic_single_epoch = numba.njit(
            _optimize_layout_generic_single_epoch, fastmath=COMPATIBILITY_FASTMATH_FLAGS
        )
    optimize_fn = _nb_optimize_layout_generic_single_epoch
    rng_state_per_sample = np.full(
        (head_embedding.shape[0], len(rng_state)), rng_state, dtype=np.int64
    ) + head_embedding[:, 0].astype(np.float64).view(np.int64).reshape(-1, 1)
    return optimize_fn, rng_state_per_sample


def _run_generic_compatibility_epoch(
    optimize_fn,
    rng_state_per_sample,
    epochs_per_sample,
    epoch_of_next_sample,
    head,
    tail,
    head_embedding,
    tail_embedding,
    output_metric,
    output_metric_kwds,
    dim,
    alpha,
    move_other,
    n,
    epoch_of_next_negative_sample,
    epochs_per_negative_sample,
    n_vertices,
    a,
    b,
    gamma,
):
    optimize_fn(
        epochs_per_sample,
        epoch_of_next_sample,
        head,
        tail,
        head_embedding,
        tail_embedding,
        output_metric,
        output_metric_kwds,
        dim,
        alpha,
        move_other,
        n,
        epoch_of_next_negative_sample,
        epochs_per_negative_sample,
        rng_state_per_sample,
        n_vertices,
        a,
        b,
        gamma,
    )


def optimize_layout_generic(
    head_embedding,
    tail_embedding,
    head,
    tail,
    n_epochs,
    n_vertices,
    epochs_per_sample,
    a,
    b,
    rng_state,
    gamma=1.0,
    initial_alpha=1.0,
    negative_sample_rate=5.0,
    output_metric=dist.euclidean,
    output_metric_kwds=(),
    verbose=False,
    tqdm_kwds=None,
    move_other=False,
    optimizer="adam",
    csr_indptr=None,
    csr_indices=None,
    good_initialization=False,
    random_state=None,
    negative_selection_range="auto",
):
    """Improve an embedding using stochastic gradient descent to minimize the
    fuzzy set cross entropy between the 1-skeletons of the high dimensional
    and low dimensional fuzzy simplicial sets. In practice this is done by
    sampling edges based on their membership strength (with the (1-p) terms
    coming from negative sampling similar to word2vec).

    Parameters
    ----------
    head_embedding: array of shape (n_samples, n_components)
        The initial embedding to be improved by SGD.

    tail_embedding: array of shape (source_samples, n_components)
        The reference embedding of embedded points. If not embedding new
        previously unseen points with respect to an existing embedding this
        is simply the head_embedding (again); otherwise it provides the
        existing embedding to embed with respect to.

    head: array of shape (n_1_simplices)
        The indices of the heads of 1-simplices with non-zero membership.

    tail: array of shape (n_1_simplices)
        The indices of the tails of 1-simplices with non-zero membership.

    n_epochs: int
        The number of training epochs to use in optimization.

    n_vertices: int
        The number of vertices (0-simplices) in the dataset.

    epochs_per_sample: array of shape (n_1_simplices)
        A float value of the number of epochs per 1-simplex. 1-simplices with
        weaker membership strength will have more epochs between being sampled.

    a: float
        Parameter of differentiable approximation of right adjoint functor

    b: float
        Parameter of differentiable approximation of right adjoint functor

    rng_state: array of int64, shape (3,)
        The internal state of the rng

    gamma: float (optional, default 1.0)
        Weight to apply to negative samples.

    initial_alpha: float (optional, default 1.0)
        Initial learning rate for the SGD.

    negative_sample_rate: int (optional, default 5)
        Number of negative samples to use per positive sample.

    verbose: bool (optional, default False)
        Whether to report information on the current progress of the algorithm.

    tqdm_kwds: dict (optional, default None)
        Keyword arguments for tqdm progress bar.

    move_other: bool (optional, default False)
        Whether to adjust tail_embedding alongside head_embedding

    optimizer: str (optional, default "adam")
        The optimizer to use for the optimization. Can be one of "momentum", "adam",
        or "compatibility".

    csr_indptr: array of int (optional, default None)
        CSR indptr array for the graph of 1-simplices.
        Modern optimizers traverse this CSR graph directly instead of using
        separate COO head and tail arrays.

    csr_indices: array of int (optional, default None)
        CSR indices array for the graph of 1-simplices.

    good_initialization: bool (optional, default False)
        Whether the initial embedding is already a good representation of the data.
        If True, the optimization will use different learning rate schedules etc.
        This is only used if optimizer is "momentum" or "adam".

    random_state: np.random.RandomState (optional, default None)
        Random state to use for the optimization. If None, a new random state will be created
        using np.random.RandomState.

    negative_selection_range: "auto", int or float (optional, default "auto")
        Effective reference set size used to derive the number of force-ranked
        candidates for each negative sample, resolved as in
        ``resolve_negative_selection_range``. The tournament size is
        ``min(4, max(1, n_vertices // negative_selection_range))``.

    output_metric: callable (optional, default dist.euclidean)
        The metric to use for the optimization. Should be a callable that takes two
        arrays of shape (n_components,) and returns a float distance and an array of
        gradients of the distance with respect to the two arrays.

    output_metric_kwds: tuple (optional, default ())
        Additional keyword arguments to pass to the output_metric function.

    Returns
    -------
    embedding: array of shape (n_samples, n_components)
        The optimized embedding.
    """

    dim = head_embedding.shape[1]
    negative_selection_range = resolve_negative_selection_range(
        n_vertices, negative_selection_range
    )

    if random_state is None:
        random_state = _random_state_from_rng_state(rng_state)

    validate_optimizer(optimizer)

    if optimizer != "compatibility" and (csr_indptr is None or csr_indices is None):
        raise ValueError(
            "When using an optimizer other than 'compatibility', csr_indptr and csr_indices must be provided."
        )

    epochs_list = None
    embedding_list = []
    if isinstance(n_epochs, list):
        epochs_list = n_epochs
        n_epochs = max(epochs_list)

    epochs_per_negative_sample = epochs_per_sample / negative_sample_rate
    epoch_of_next_negative_sample = epochs_per_negative_sample.copy()
    epoch_of_next_sample = epochs_per_sample.copy()
    updates = np.zeros((head_embedding.shape[0], dim), dtype=np.float32)
    # In transform mode CSR rows index new/source points while negative samples
    # index the existing reference embedding, so the two permutations differ.
    from_node_order = np.arange(head_embedding.shape[0], dtype=np.int32)
    if head_embedding.shape[0] == n_vertices:
        to_node_order = from_node_order
    else:
        to_node_order = np.arange(n_vertices, dtype=np.int32)
    negative_search_candidates = _generic_negative_search_candidates(
        n_vertices, negative_selection_range
    )
    if optimizer != "compatibility":
        random_state.shuffle(from_node_order)
        if to_node_order is not from_node_order:
            random_state.shuffle(to_node_order)
    block_size = 4096

    # Create learning schedules using the shared helper functions
    alpha_schedule = _create_alpha_schedule(
        optimizer, n_epochs, initial_alpha, good_initialization
    )
    momentum_schedule = _create_momentum_schedule(
        optimizer, n_epochs, good_initialization
    )

    # Adam-specific schedules
    beta1_schedule, beta2_schedule, gamma_schedule, _ = _create_adam_schedules(
        optimizer,
        n_epochs,
        gamma,
        negative_selection_range=n_vertices,
    )

    # Adjust negative sampling rates for non-compatibility optimizers
    if optimizer != "compatibility":
        epochs_per_negative_sample *= 1.5
        epoch_of_next_negative_sample *= 1.5

    # Initialize optimizer-specific variables
    if optimizer == "compatibility":
        optimize_fn, rng_state_per_sample = _initialize_generic_compatibility(
            head_embedding, rng_state
        )

    elif optimizer == "adam":
        adam_m = np.zeros_like(updates)
        adam_v = np.zeros_like(updates)

    if tqdm_kwds is None:
        tqdm_kwds = {}

    if "disable" not in tqdm_kwds:
        tqdm_kwds["disable"] = not verbose

    for n in tqdm(range(n_epochs), **tqdm_kwds):
        if optimizer == "compatibility":
            _run_generic_compatibility_epoch(
                optimize_fn,
                rng_state_per_sample,
                epochs_per_sample,
                epoch_of_next_sample,
                head,
                tail,
                head_embedding,
                tail_embedding,
                output_metric,
                output_metric_kwds,
                dim,
                alpha_schedule[n],
                move_other,
                n,
                epoch_of_next_negative_sample,
                epochs_per_negative_sample,
                n_vertices,
                a,
                b,
                gamma,
            )
        elif optimizer == "momentum":
            _optimize_layout_generic_single_epoch_momentum(
                epochs_per_sample,
                epoch_of_next_sample,
                csr_indptr,
                csr_indices,
                head_embedding,
                tail_embedding,
                output_metric,
                output_metric_kwds,
                dim,
                alpha_schedule[n],
                n,
                epoch_of_next_negative_sample,
                epochs_per_negative_sample,
                n_vertices,
                a,
                b,
                gamma,
                updates,
                from_node_order,
                to_node_order,
                negative_search_candidates,
                block_size=block_size,
            )
            _finalize_update_buffer(updates, "momentum", momentum_schedule[n])
            random_state.shuffle(from_node_order)
            if to_node_order is not from_node_order:
                random_state.shuffle(to_node_order)
        elif optimizer == "adam":
            _optimize_layout_generic_single_epoch_adam(
                epochs_per_sample,
                epoch_of_next_sample,
                csr_indptr,
                csr_indices,
                head_embedding,
                tail_embedding,
                output_metric,
                output_metric_kwds,
                dim,
                alpha_schedule[n],
                n,
                epoch_of_next_negative_sample,
                epochs_per_negative_sample,
                n_vertices,
                a,
                b,
                gamma_schedule[n],
                updates,
                adam_m,
                adam_v,
                beta1_schedule[n],
                beta2_schedule[n],
                from_node_order,
                to_node_order,
                negative_search_candidates,
                block_size=block_size,
            )
            _finalize_update_buffer(updates, "adam")
            random_state.shuffle(from_node_order)
            if to_node_order is not from_node_order:
                random_state.shuffle(to_node_order)
        else:
            validate_optimizer(optimizer)

        if epochs_list is not None and n in epochs_list:
            embedding_list.append(head_embedding.copy())

    if epochs_list is not None:
        embedding_list.append(head_embedding.copy())

    return head_embedding if epochs_list is None else embedding_list


def _optimize_layout_inverse_single_epoch(
    epochs_per_sample,
    epoch_of_next_sample,
    head,
    tail,
    head_embedding,
    tail_embedding,
    output_metric,
    output_metric_kwds,
    weight,
    sigmas,
    dim,
    alpha,
    move_other,
    n,
    epoch_of_next_negative_sample,
    epochs_per_negative_sample,
    rng_state,
    n_vertices,
    rhos,
    gamma,
):
    for i in range(epochs_per_sample.shape[0]):
        if epoch_of_next_sample[i] <= n:
            j = head[i]
            k = tail[i]

            current = head_embedding[j]
            other = tail_embedding[k]

            dist_output, grad_dist_output = output_metric(
                current, other, *output_metric_kwds
            )

            w_l = weight[i]
            grad_coeff = -(1 / (w_l * sigmas[k] + 1e-6))

            for d in range(dim):
                grad_d = clip(grad_coeff * grad_dist_output[d])

                current[d] += grad_d * alpha
                if move_other:
                    other[d] += -grad_d * alpha

            epoch_of_next_sample[i] += epochs_per_sample[i]

            n_neg_samples = int(
                (n - epoch_of_next_negative_sample[i]) / epochs_per_negative_sample[i]
            )

            for p in range(n_neg_samples):
                k = tau_rand_int(rng_state) % n_vertices

                if not np.isfinite(sigmas[k]):
                    continue

                other = tail_embedding[k]

                dist_output, grad_dist_output = output_metric(
                    current, other, *output_metric_kwds
                )

                # w_l = 0.0 # for negative samples, the edge does not exist
                w_h = np.exp(-max(dist_output - rhos[k], 1e-6) / (sigmas[k] + 1e-6))
                grad_coeff = -gamma * ((0 - w_h) / ((1 - w_h) * sigmas[k] + 1e-6))

                for d in range(dim):
                    grad_d = clip(grad_coeff * grad_dist_output[d])
                    current[d] += grad_d * alpha

            epoch_of_next_negative_sample[i] += (
                n_neg_samples * epochs_per_negative_sample[i]
            )


_nb_optimize_layout_inverse_single_epoch = numba.njit(
    _optimize_layout_inverse_single_epoch
)


def optimize_layout_inverse(
    head_embedding,
    tail_embedding,
    head,
    tail,
    weight,
    sigmas,
    rhos,
    n_epochs,
    n_vertices,
    epochs_per_sample,
    a,
    b,
    rng_state,
    gamma=1.0,
    initial_alpha=1.0,
    negative_sample_rate=5.0,
    output_metric=dist.euclidean,
    output_metric_kwds=(),
    verbose=False,
    tqdm_kwds=None,
    move_other=False,
):
    """Improve an embedding using stochastic gradient descent to minimize the
    fuzzy set cross entropy between the 1-skeletons of the high dimensional
    and low dimensional fuzzy simplicial sets. In practice this is done by
    sampling edges based on their membership strength (with the (1-p) terms
    coming from negative sampling similar to word2vec).

    This is the dedicated inverse-transform objective: its attraction and
    repulsion depend on the fitted input-space ``sigmas`` and ``rhos``. It is
    intentionally kept on its compatibility-style immediate-update optimizer
    rather than sharing the Euclidean or generic embedding optimizers.

    Parameters
    ----------
    head_embedding: array of shape (n_samples, n_components)
        The initial embedding to be improved by SGD.

    tail_embedding: array of shape (source_samples, n_components)
        The reference embedding of embedded points. If not embedding new
        previously unseen points with respect to an existing embedding this
        is simply the head_embedding (again); otherwise it provides the
        existing embedding to embed with respect to.

    head: array of shape (n_1_simplices)
        The indices of the heads of 1-simplices with non-zero membership.

    tail: array of shape (n_1_simplices)
        The indices of the tails of 1-simplices with non-zero membership.

    weight: array of shape (n_1_simplices)
        The membership weights of the 1-simplices.

    sigmas:

    rhos:

    n_epochs: int
        The number of training epochs to use in optimization.

    n_vertices: int
        The number of vertices (0-simplices) in the dataset.

    epochs_per_sample: array of shape (n_1_simplices)
        A float value of the number of epochs per 1-simplex. 1-simplices with
        weaker membership strength will have more epochs between being sampled.

    a: float
        Parameter of differentiable approximation of right adjoint functor

    b: float
        Parameter of differentiable approximation of right adjoint functor

    rng_state: array of int64, shape (3,)
        The internal state of the rng

    gamma: float (optional, default 1.0)
        Weight to apply to negative samples.

    initial_alpha: float (optional, default 1.0)
        Initial learning rate for the SGD.

    negative_sample_rate: int (optional, default 5)
        Number of negative samples to use per positive sample.

    verbose: bool (optional, default False)
        Whether to report information on the current progress of the algorithm.

    tqdm_kwds: dict (optional, default None)
        Keyword arguments for tqdm progress bar.

    move_other: bool (optional, default False)
        Whether to adjust tail_embedding alongside head_embedding

    Returns
    -------
    embedding: array of shape (n_samples, n_components)
        The optimized embedding.
    """

    dim = head_embedding.shape[1]
    alpha = initial_alpha

    epochs_per_negative_sample = epochs_per_sample / negative_sample_rate
    epoch_of_next_negative_sample = epochs_per_negative_sample.copy()
    epoch_of_next_sample = epochs_per_sample.copy()

    optimize_fn = _nb_optimize_layout_inverse_single_epoch

    if tqdm_kwds is None:
        tqdm_kwds = {}

    if "disable" not in tqdm_kwds:
        tqdm_kwds["disable"] = not verbose

    for n in tqdm(range(n_epochs), **tqdm_kwds):
        optimize_fn(
            epochs_per_sample,
            epoch_of_next_sample,
            head,
            tail,
            head_embedding,
            tail_embedding,
            output_metric,
            output_metric_kwds,
            weight,
            sigmas,
            dim,
            alpha,
            move_other,
            n,
            epoch_of_next_negative_sample,
            epochs_per_negative_sample,
            rng_state,
            n_vertices,
            rhos,
            gamma,
        )
        alpha = initial_alpha * (1.0 - (float(n) / float(n_epochs)))

    return head_embedding


def _optimize_layout_aligned_euclidean_single_epoch(
    head_embeddings,
    tail_embeddings,
    heads,
    tails,
    epochs_per_sample,
    a,
    b,
    regularisation_weights,
    relations,
    rng_state,
    gamma,
    lambda_,
    dim,
    move_other,
    alpha,
    epochs_per_negative_sample,
    epoch_of_next_negative_sample,
    epoch_of_next_sample,
    n,
):
    n_embeddings = len(heads)
    window_size = (relations.shape[1] - 1) // 2

    max_n_edges = 0
    for e_p_s in epochs_per_sample:
        if e_p_s.shape[0] >= max_n_edges:
            max_n_edges = e_p_s.shape[0]

    embedding_order = np.arange(n_embeddings).astype(np.int32)
    np.random.seed(abs(rng_state[0]))
    np.random.shuffle(embedding_order)

    for i in range(max_n_edges):
        for m in embedding_order:
            if i < epoch_of_next_sample[m].shape[0] and epoch_of_next_sample[m][i] <= n:
                j = heads[m][i]
                k = tails[m][i]

                current = head_embeddings[m][j]
                other = tail_embeddings[m][k]

                dist_squared = rdist(current, other)

                if dist_squared > 0.0:
                    grad_coeff = -2.0 * a * b * pow(dist_squared, b - 1.0)
                    grad_coeff /= a * pow(dist_squared, b) + 1.0
                else:
                    grad_coeff = 0.0

                for d in range(dim):
                    grad_d = clip(grad_coeff * (current[d] - other[d]))

                    for offset in range(-window_size, window_size):
                        neighbor_m = m + offset
                        if n_embeddings > neighbor_m >= 0 != offset:
                            identified_index = relations[m, offset + window_size, j]
                            if identified_index >= 0:
                                grad_d -= clip(
                                    (lambda_ * np.exp(-(np.abs(offset) - 1)))
                                    * regularisation_weights[m, offset + window_size, j]
                                    * (
                                        current[d]
                                        - head_embeddings[neighbor_m][
                                            identified_index, d
                                        ]
                                    )
                                )

                    current[d] += clip(grad_d) * alpha
                    if move_other:
                        other_grad_d = clip(grad_coeff * (other[d] - current[d]))

                        for offset in range(-window_size, window_size):
                            neighbor_m = m + offset
                            if n_embeddings > neighbor_m >= 0 != offset:
                                identified_index = relations[m, offset + window_size, k]
                                if identified_index >= 0:
                                    other_grad_d -= clip(
                                        (lambda_ * np.exp(-(np.abs(offset) - 1)))
                                        * regularisation_weights[
                                            m, offset + window_size, k
                                        ]
                                        * (
                                            other[d]
                                            - head_embeddings[neighbor_m][
                                                identified_index, d
                                            ]
                                        )
                                    )

                        other[d] += clip(other_grad_d) * alpha

                epoch_of_next_sample[m][i] += epochs_per_sample[m][i]

                if epochs_per_negative_sample[m][i] > 0:
                    n_neg_samples = int(
                        (n - epoch_of_next_negative_sample[m][i])
                        / epochs_per_negative_sample[m][i]
                    )
                else:
                    n_neg_samples = 0

                for p in range(n_neg_samples):
                    k = tau_rand_int(rng_state) % tail_embeddings[m].shape[0]

                    other = tail_embeddings[m][k]

                    dist_squared = rdist(current, other)

                    if dist_squared > 0.0:
                        grad_coeff = 2.0 * gamma * b
                        grad_coeff /= (0.001 + dist_squared) * (
                            a * pow(dist_squared, b) + 1
                        )
                    elif j == k:
                        continue
                    else:
                        grad_coeff = 0.0

                    for d in range(dim):
                        if grad_coeff > 0.0:
                            grad_d = clip(grad_coeff * (current[d] - other[d]))
                        else:
                            grad_d = 0.0

                        for offset in range(-window_size, window_size):
                            neighbor_m = m + offset
                            if n_embeddings > neighbor_m >= 0 != offset:
                                identified_index = relations[m, offset + window_size, j]
                                if identified_index >= 0:
                                    grad_d -= clip(
                                        (lambda_ * np.exp(-(np.abs(offset) - 1)))
                                        * regularisation_weights[
                                            m, offset + window_size, j
                                        ]
                                        * (
                                            current[d]
                                            - head_embeddings[neighbor_m][
                                                identified_index, d
                                            ]
                                        )
                                    )

                        current[d] += clip(grad_d) * alpha

                epoch_of_next_negative_sample[m][i] += (
                    n_neg_samples * epochs_per_negative_sample[m][i]
                )


# Experimental modern aligned kernels. They have no production call sites;
# ``optimize_layout_aligned_euclidean`` deliberately retains the established
# immediate-update aligned objective until these variants have behavior parity.
@numba.njit(
    fastmath=FASTMATH_FLAGS,
    parallel=True,
    locals={
        "from_node": numba.types.intp,
        "to_node": numba.types.intp,
        "raw_index": numba.types.intp,
        "dist_squared": numba.types.float32,
        "grad_coeff": numba.types.float32,
        "grad_d": numba.types.float32,
        "other_grad_d": numba.types.float32,
        "offset": numba.types.intp,
        "neighbor_m": numba.types.intp,
        "identified_index": numba.types.intp,
        "m": numba.types.intp,
        "i": numba.types.intp,
        "n_neg_samples": numba.types.intp,
        "p": numba.types.intp,
        "d": numba.types.intp,
        "embedding_idx": numba.types.intp,
    },
)
def _optimize_layout_aligned_euclidean_single_epoch_momentum_experimental(
    head_embeddings,
    tail_embeddings,
    csr_indptrs,
    csr_indices,
    epochs_per_sample,
    a,
    b,
    regularisation_weights,
    relations,
    rng_state,
    gamma,
    lambda_,
    dim,
    alpha,
    epochs_per_negative_sample,
    epoch_of_next_negative_sample,
    epoch_of_next_sample,
    n,
    updates,
    node_orders,
    block_size=256,
):
    n_embeddings = len(head_embeddings)
    window_size = (relations.shape[1] - 1) // 2

    max_n_edges = 0
    for e_p_s in epochs_per_sample:
        if e_p_s.shape[0] >= max_n_edges:
            max_n_edges = e_p_s.shape[0]

    embedding_order = np.arange(n_embeddings).astype(np.int32)
    np.random.seed(abs(rng_state[0]))
    np.random.shuffle(embedding_order)

    # Process edges for each embedding
    for m in embedding_order:
        n_vertices = head_embeddings[m].shape[0]
        for block_start in range(0, n_vertices, block_size):
            block_end = min(block_start + block_size, n_vertices)

            for node_idx in numba.prange(block_start, block_end):
                from_node = node_orders[m][node_idx]
                current = head_embeddings[m][from_node]

                for raw_index in range(
                    csr_indptrs[m][from_node], csr_indptrs[m][from_node + 1]
                ):
                    if (
                        raw_index < epoch_of_next_sample[m].shape[0]
                        and epoch_of_next_sample[m][raw_index] <= n
                    ):
                        to_node = csr_indices[m][raw_index]
                        other = tail_embeddings[m][to_node]

                        dist_squared = rdist(current, other)

                        if dist_squared > 0.0:
                            grad_coeff = -2.0 * a * b * pow(dist_squared, b - 1.0)
                            grad_coeff /= a * pow(dist_squared, b) + 1.0

                            for d in range(dim):
                                grad_d = grad_coeff * (current[d] - other[d])

                                for offset in range(-window_size, window_size):
                                    neighbor_m = m + offset
                                    if n_embeddings > neighbor_m >= 0 != offset:
                                        identified_index = relations[
                                            m, offset + window_size, from_node
                                        ]
                                        if identified_index >= 0:
                                            grad_d -= (
                                                (
                                                    lambda_
                                                    * np.exp(-(np.abs(offset) - 1))
                                                )
                                                * regularisation_weights[
                                                    m,
                                                    offset + window_size,
                                                    from_node,
                                                ]
                                                * (
                                                    current[d]
                                                    - head_embeddings[neighbor_m][
                                                        identified_index, d
                                                    ]
                                                )
                                            )

                                updates[m][from_node, d] += grad_d * alpha

                        epoch_of_next_sample[m][node_idx] += epochs_per_sample[m][
                            node_idx
                        ]

                        if epochs_per_negative_sample[m][node_idx] > 0:
                            n_neg_samples = int(
                                (n - epoch_of_next_negative_sample[m][node_idx])
                                / epochs_per_negative_sample[m][node_idx]
                            )
                        else:
                            n_neg_samples = 0

                        for p in range(n_neg_samples):
                            to_node = node_orders[m][
                                (raw_index * (n + p + 1)) % n_vertices
                            ]
                            other = tail_embeddings[m][to_node]
                            dist_squared = rdist(current, other)

                            if dist_squared > 0.0:
                                grad_coeff = 2.0 * gamma * b
                                grad_coeff /= (0.001 + dist_squared) * (
                                    a * pow(dist_squared, b) + 1
                                )

                                for d in range(dim):
                                    if grad_coeff > 0.0:
                                        grad_d = grad_coeff * (current[d] - other[d])
                                    else:
                                        grad_d = 0.0

                                    for offset in range(-window_size, window_size):
                                        neighbor_m = m + offset
                                        if n_embeddings > neighbor_m >= 0 != offset:
                                            identified_index = relations[
                                                m, offset + window_size, from_node
                                            ]
                                            if identified_index >= 0:
                                                grad_d -= (
                                                    (
                                                        lambda_
                                                        * np.exp(-(np.abs(offset) - 1))
                                                    )
                                                    * regularisation_weights[
                                                        m,
                                                        offset + window_size,
                                                        from_node,
                                                    ]
                                                    * (
                                                        current[d]
                                                        - head_embeddings[neighbor_m][
                                                            identified_index, d
                                                        ]
                                                    )
                                                )

                                    updates[m][from_node, d] += grad_d * alpha

                        epoch_of_next_negative_sample[m][node_idx] += (
                            n_neg_samples * epochs_per_negative_sample[m][node_idx]
                        )

            # Apply updates
            for node_idx in numba.prange(block_start, block_end):
                from_node = node_orders[m][node_idx]
                for d in range(dim):
                    head_embeddings[m][from_node, d] += updates[m][from_node, d]

    return epoch_of_next_sample, epoch_of_next_negative_sample


@numba.njit(
    fastmath=FASTMATH_FLAGS,
    parallel=True,
    locals={
        "from_node": numba.types.intp,
        "to_node": numba.types.intp,
        "raw_index": numba.types.intp,
        "dist_squared": numba.types.float32,
        "grad_coeff": numba.types.float32,
        "grad_d": numba.types.float32,
        "other_grad_d": numba.types.float32,
        "offset": numba.types.intp,
        "neighbor_m": numba.types.intp,
        "identified_index": numba.types.intp,
        "m": numba.types.intp,
        "i": numba.types.intp,
        "n_neg_samples": numba.types.intp,
        "p": numba.types.intp,
        "d": numba.types.intp,
        "embedding_idx": numba.types.intp,
        "m_est": numba.types.float32,
        "v_est": numba.types.float32,
    },
)
def _optimize_layout_aligned_euclidean_single_epoch_adam_experimental(
    head_embeddings,
    tail_embeddings,
    heads,
    tails,
    epochs_per_sample,
    a,
    b,
    regularisation_weights,
    relations,
    rng_state,
    gamma,
    lambda_,
    dim,
    alpha,
    epochs_per_negative_sample,
    epoch_of_next_negative_sample,
    epoch_of_next_sample,
    n,
    updates,
    adam_m,
    adam_v,
    beta1,
    beta2,
    node_orders,
    block_size=256,
):
    n_embeddings = len(heads)
    window_size = (relations.shape[1] - 1) // 2

    max_n_edges = 0
    for e_p_s in epochs_per_sample:
        if e_p_s.shape[0] >= max_n_edges:
            max_n_edges = e_p_s.shape[0]

    embedding_order = np.arange(n_embeddings).astype(np.int32)
    np.random.seed(abs(rng_state[0]))
    np.random.shuffle(embedding_order)

    # Process edges for each embedding
    for m in embedding_order:
        n_vertices = head_embeddings[m].shape[0]
        for block_start in range(0, max_n_edges, block_size):
            block_end = min(block_start + block_size, max_n_edges)

            for i in numba.prange(block_start, block_end):
                if (
                    i < epoch_of_next_sample[m].shape[0]
                    and epoch_of_next_sample[m][i] <= n
                ):
                    j = heads[m][i]
                    k = tails[m][i]

                    current = head_embeddings[m][j]
                    other = tail_embeddings[m][k]

                    dist_squared = (
                        rdist(current, other) / 2
                    )  # Adam uses scaled distance

                    if dist_squared > 0.0:
                        grad_coeff = -2.0 * a * b * pow(dist_squared, b - 1.0)
                        grad_coeff /= a * pow(dist_squared, b) + 1.0
                    else:
                        grad_coeff = 0.0

                    for d in range(dim):
                        grad_d = grad_coeff * (current[d] - other[d])

                        for offset in range(-window_size, window_size):
                            neighbor_m = m + offset
                            if n_embeddings > neighbor_m >= 0 != offset:
                                identified_index = relations[m, offset + window_size, j]
                                if identified_index >= 0:
                                    grad_d -= (
                                        (lambda_ * np.exp(-(np.abs(offset) - 1)))
                                        * regularisation_weights[
                                            m, offset + window_size, j
                                        ]
                                        * (
                                            current[d]
                                            - head_embeddings[neighbor_m][
                                                identified_index, d
                                            ]
                                        )
                                    )

                        updates[m][j, d] += grad_d

                        other_grad_d = grad_coeff * (other[d] - current[d])

                        for offset in range(-window_size, window_size):
                            neighbor_m = m + offset
                            if n_embeddings > neighbor_m >= 0 != offset:
                                identified_index = relations[m, offset + window_size, k]
                                if identified_index >= 0:
                                    other_grad_d -= (
                                        (lambda_ * np.exp(-(np.abs(offset) - 1)))
                                        * regularisation_weights[
                                            m, offset + window_size, k
                                        ]
                                        * (
                                            other[d]
                                            - head_embeddings[neighbor_m][
                                                identified_index, d
                                            ]
                                        )
                                    )

                        updates[m][k, d] += other_grad_d

                    epoch_of_next_sample[m][i] += epochs_per_sample[m][i]

                    if epochs_per_negative_sample[m][i] > 0:
                        n_neg_samples = int(
                            (n - epoch_of_next_negative_sample[m][i])
                            / epochs_per_negative_sample[m][i]
                        )
                    else:
                        n_neg_samples = 0

                    for p in range(n_neg_samples):
                        k = tau_rand_int(rng_state) % tail_embeddings[m].shape[0]
                        other = tail_embeddings[m][k]
                        dist_squared = (
                            rdist(current, other) / 4
                        )  # Adam uses scaled distance for negative samples

                        if dist_squared > 0.0:
                            grad_coeff = 2.0 * gamma * b
                            grad_coeff /= (0.001 + dist_squared) * (
                                a * pow(dist_squared, b) + 1
                            )
                        elif j == k:
                            continue
                        else:
                            grad_coeff = 0.0

                        for d in range(dim):
                            if grad_coeff > 0.0:
                                grad_d = grad_coeff * (current[d] - other[d])
                            else:
                                grad_d = 0.0

                            for offset in range(-window_size, window_size):
                                neighbor_m = m + offset
                                if n_embeddings > neighbor_m >= 0 != offset:
                                    identified_index = relations[
                                        m, offset + window_size, j
                                    ]
                                    if identified_index >= 0:
                                        grad_d -= (
                                            (lambda_ * np.exp(-(np.abs(offset) - 1)))
                                            * regularisation_weights[
                                                m, offset + window_size, j
                                            ]
                                            * (
                                                current[d]
                                                - head_embeddings[neighbor_m][
                                                    identified_index, d
                                                ]
                                            )
                                        )

                            updates[m][j, d] += clip(grad_d)

                    epoch_of_next_negative_sample[m][i] += (
                        n_neg_samples * epochs_per_negative_sample[m][i]
                    )

    # Apply Adam updates
    for m in range(n_embeddings):
        for j in numba.prange(head_embeddings[m].shape[0]):
            for d in range(dim):
                if updates[m][j, d] != 0.0:
                    adam_m[m][j, d] = (
                        beta1 * adam_m[m][j, d] + (1.0 - beta1) * updates[m][j, d]
                    )
                    adam_v[m][j, d] = (
                        beta2 * adam_v[m][j, d] + (1.0 - beta2) * updates[m][j, d] ** 2
                    )
                    m_est = adam_m[m][j, d] / (1.0 - pow(beta1, n))
                    v_est = adam_v[m][j, d] / (1.0 - pow(beta2, n))
                    head_embeddings[m][j, d] += (
                        alpha * m_est / (np.sqrt(v_est) + ADAM_EPSILON)
                    )

                updates[m][j, d] = 0.0  # Reset for next iteration


_ALIGNED_EPOCH_FNS = {}


def _get_aligned_epoch_fn(parallel):
    """Compile the aligned epoch kernel once per ``parallel`` setting.

    This is the established 0.5.x kernel, so it uses the compatibility
    fastmath flags to keep seeded AlignedUMAP results unchanged.
    """
    parallel = bool(parallel)
    if parallel not in _ALIGNED_EPOCH_FNS:
        _ALIGNED_EPOCH_FNS[parallel] = numba.njit(
            _optimize_layout_aligned_euclidean_single_epoch,
            fastmath=COMPATIBILITY_FASTMATH_FLAGS,
            parallel=parallel,
        )
    return _ALIGNED_EPOCH_FNS[parallel]


def optimize_layout_aligned_euclidean(
    head_embeddings,
    tail_embeddings,
    heads,
    tails,
    n_epochs,
    epochs_per_sample,
    regularisation_weights,
    relations,
    rng_state,
    a=1.576943460405378,
    b=0.8950608781227859,
    gamma=1.0,
    lambda_=5e-3,
    initial_alpha=1.0,
    negative_sample_rate=5.0,
    parallel=True,
    verbose=False,
    tqdm_kwds=None,
    move_other=False,
):
    """Optimize aligned embeddings with the established immediate-update path.

    The modern aligned momentum and Adam epoch kernels above are experimental
    and intentionally undispatched. In particular, their accumulation and
    regularization behavior has not established parity with this objective.
    """
    dim = head_embeddings[0].shape[1]
    alpha = initial_alpha

    epochs_per_negative_sample = numba.typed.List.empty_list(numba.types.float32[::1])
    epoch_of_next_negative_sample = numba.typed.List.empty_list(
        numba.types.float32[::1]
    )
    epoch_of_next_sample = numba.typed.List.empty_list(numba.types.float32[::1])

    for m in range(len(heads)):
        epochs_per_negative_sample.append(
            epochs_per_sample[m].astype(np.float32) / negative_sample_rate
        )
        epoch_of_next_negative_sample.append(
            epochs_per_negative_sample[m].astype(np.float32)
        )
        epoch_of_next_sample.append(epochs_per_sample[m].astype(np.float32))

    optimize_fn = _get_aligned_epoch_fn(parallel)

    if tqdm_kwds is None:
        tqdm_kwds = {}

    if "disable" not in tqdm_kwds:
        tqdm_kwds["disable"] = not verbose

    for n in tqdm(range(n_epochs), **tqdm_kwds):
        optimize_fn(
            head_embeddings,
            tail_embeddings,
            heads,
            tails,
            epochs_per_sample,
            a,
            b,
            regularisation_weights,
            relations,
            rng_state,
            gamma,
            lambda_,
            dim,
            move_other,
            alpha,
            epochs_per_negative_sample,
            epoch_of_next_negative_sample,
            epoch_of_next_sample,
            n,
        )

        alpha = initial_alpha * (1.0 - (float(n) / float(n_epochs)))

    return head_embeddings
