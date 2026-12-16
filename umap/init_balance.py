"""Force-balance scale of a layout.

The modern pipeline centres and rescales every initialization before the layout
is optimized. ``init_rescale="balance"`` takes that scale from the forces the
layout is about to apply, using the calculation in this module.

For a layout ``X`` the expected forces of one epoch are known in closed form, so
the work they do when ``X`` is rescaled to ``s * X`` can be evaluated for any
``s``::

    edge tension    T(s) = mean over graph edges, by sampling rate, of 1 - q(s d)
                    q(d) = 1 / (1 + a d^2b)
    crowd pressure  R(s) = (negative_sample_rate / 1.5)
                           * mean over negative samples of d F(s d) / 2b
                    F(d) = min(gamma, 16)
                           * tanh(s_neg 2b d / ((0.001 + d^2) (1 + a d^2b)))

``T`` says how unsatisfied the edges are: 0 when they are well inside the
kernel's range and 1 far beyond it. ``R`` is the work done by repulsion: away
from the clip it is ``gamma * negative_sample_rate / 1.5`` times the share of
the sampled negatives that lie within the kernel's range of their source. The
balance scale is the smallest ``s`` at which ``T(s) = R(s)``. Below it the layout
is under net pressure and expands; above it it is under net tension.

Nothing is fitted. ``a``, ``b``, ``gamma``, the negative sample rate, the
hard-negative window and its repulsion scale enter as the Adam and momentum
layouts apply them: negatives are drawn from the same kind of projection-order
window, with the layout's starting ``negative_sample_scale``. Layouts of at
most 1,024 points use the small-input kernels, which halve the attraction and
draw negatives from every point at full strength.

What it is, and is not:

* It is a static calculation on the layout it is given, so it depends on the
  initialization. Step normalisation, the learning-rate schedule, the number of
  epochs and the adaptation of ``negative_sample_scale`` during a run are not
  in it.
* It is one number for the whole layout. At balance the totals agree, while
  individual regions can still be under pressure or under tension.
* It is sampled, with a fixed seed, so a given layout always gets the same
  answer. Different seeds move it by about half a percent.
* DensMAP's density terms are not included.

Cost: a few milliseconds up to 100,000 points and tens of milliseconds at
several million, after a one-off compilation of four small numba kernels.

To measure a layout directly::

    from umap.init_balance import balance_scale, pressure_over_tension

    found = balance_scale(embedding, reducer.graph_, reducer._a, reducer._b)
    found["multiplier"]    # rescale that puts the embedding at balance
    pressure_over_tension(embedding, reducer.graph_, reducer._a, reducer._b)

Both take the same optional settings as UMAP. Pass ``n_epochs`` so the graph is
pruned as the layout prunes it.
"""

import time

import numba
import numpy as np

from umap.layouts import (
    SMALL_LAYOUT_ATTRACTION_SCALE,
    resolve_negative_selection_range,
)

# Sample sizes and constants of the calculation. A ``params`` argument overrides
# individual entries.
#
# The samples are placed evenly rather than drawn independently, and random
# numbers only set where each even spacing starts. Measured on recursive
# initializations of 1,000 to 7 million points, the defaults repeat to about
# 0.5% (standard deviation over sampling seeds). The noise falls as the square
# root of the number of edges and of negative pairs; 8 directions and a pool of
# 4,000 are nearly as quiet as the defaults.
BALANCE_PARAMS = {
    # Directed graph edges sampled for the tension term (every edge, if the
    # graph has fewer).
    "edge_samples": 64_000,
    # Points whose negatives are sampled for the pressure term, over all the
    # directions together.
    "source_samples": 8_000,
    # Negatives per source, spread evenly through the source's window.
    "negatives_per_source": 4,
    # Projection orders used for the hard-negative windows.
    "projections": 16,
    # Points ordered along each projection (an evenly spaced subset of the
    # layout above this size).
    "window_pool": 8_000,
    # Above ``grow_above`` points the edge and source samples grow in proportion
    # to the number of points, up to ``grow_limit`` times: large layouts are
    # noisier to sample.
    "grow_above": 100_000,
    "grow_limit": 4.0,
    # Bins of ln(distance) the two sums are reduced to before the solve.
    "bins": 512,
    # Rows the reported spans are measured on (every row below this many).
    "span_samples": 200_000,
    # Seed of the sampling: the result is deterministic for a given layout.
    "seed": 0,
    # Searched range of the rescaled 5th-95th percentile span.
    "span_range": (0.02, 5000.0),
    # The layout's attraction scale for small inputs, and its repulsion cap.
    "small_attraction": SMALL_LAYOUT_ATTRACTION_SCALE,
    "repulsion_cap": 16.0,
}

# The kernels never use a hard-negative window of fewer points than this.
_MIN_WINDOW = 200
# At or below this many points the layout uses its small-input kernels.
_SMALL_LAYOUT = 1024


def _prune_graph(graph, n_epochs=None, densmap=False):
    """The layout graph as ``simplicial_set_embedding`` prunes it (a CSR copy)."""
    g = graph.tocsr(copy=True)
    g.sum_duplicates()
    n = g.shape[0]
    default_epochs = (500 if n <= 10000 else 200) + (200 if densmap else 0)
    if n_epochs is None:
        n_epochs = default_epochs
    n_max = max(n_epochs) if isinstance(n_epochs, (list, tuple)) else n_epochs
    if g.nnz:
        epochs = n_max if n_max > 10 else default_epochs
        g.data[g.data < g.data.max() / float(epochs)] = 0.0
        g.eliminate_zeros()
    return g


def _layout_settings(
    n_vertices,
    graph,
    negative_selection_range,
    negative_sample_scale,
    negative_sample_scale_adaptation_samples,
    n_epochs,
    densmap,
    prune,
):
    """Graph, hard-negative window and repulsion scale the layout would start with.

    A window of ``n_vertices`` means that hard negatives are off.
    """
    n = max(int(n_vertices), 1)
    if prune:
        graph = _prune_graph(graph, n_epochs, densmap)
    resolved = int(resolve_negative_selection_range(n, negative_selection_range))
    if n <= _SMALL_LAYOUT:
        # The small-input kernels draw negatives from every point at full
        # strength, whatever the window and scale settings.
        return graph, n, 1.0
    window = int(min(n, max(_MIN_WINDOW, resolved)))
    if negative_sample_scale is not None and negative_sample_scale >= 0.0:
        scale = float(negative_sample_scale)
    elif negative_sample_scale_adaptation_samples > 0:
        scale = (min(resolved, n) / n) ** 0.75
    else:  # without adaptation the kernels use the plain range correction
        scale = window / n
    return graph, window, scale


def _span(embedding, samples=None, seed=0):
    """Geometric mean over the axes of the 5th-95th percentile range.

    Measured on a random sample of rows if there are more than ``samples``.
    """
    if samples and embedding.shape[0] > samples:
        rows = np.random.default_rng([int(seed), 1]).integers(
            0, embedding.shape[0], int(samples)
        )
        embedding = embedding[rows]
    q = np.quantile(embedding, [0.05, 0.95], axis=0)
    return float(np.exp(np.mean(np.log(np.maximum(q[1] - q[0], 1e-300)))))


@numba.njit(cache=True)
def _edge_lengths(embedding, indptr, indices, data, selected, lengths, weights):
    """Length and weight of each stored edge in ``selected``.

    ``selected`` holds ascending positions in the CSR arrays.
    """
    row = 0
    for k in range(selected.shape[0]):
        e = selected[k]
        while indptr[row + 1] <= e:  # walk on to the row that holds this entry
            row += 1
        j = indices[e]
        d2 = 0.0
        for c in range(embedding.shape[1]):
            d2 += (np.float64(embedding[row, c]) - np.float64(embedding[j, c])) ** 2
        lengths[k] = np.sqrt(d2)
        weights[k] = data[e]


def _edge_sample(embedding, graph, count, rng):
    """Lengths and weights of a sample of the stored (directed) edges."""
    nnz = graph.nnz
    if count >= nnz:
        selected = np.arange(nnz)
    else:
        # One entry from each of ``count`` equal stretches of the CSR arrays: in
        # order, and spread evenly over the graph.
        selected = ((np.arange(count) + rng.random(count)) * (nnz / count)).astype(
            np.int64
        )
    lengths, weights = np.empty(len(selected)), np.empty(len(selected))
    _edge_lengths(
        embedding, graph.indptr, graph.indices, graph.data, selected, lengths, weights
    )
    return lengths, weights


@numba.njit(cache=True)
def _row_sums(indptr, data, rows):
    out = np.zeros(rows.shape[0])
    for i in range(rows.shape[0]):
        for e in range(indptr[rows[i]], indptr[rows[i] + 1]):
            out[i] += data[e]
    return out


def _directions(dim, count, rng):
    """Unit vectors for the projection orders, spread evenly."""
    if dim == 2:
        # Equal steps of angle over a half turn: a direction and its opposite
        # give the same order.
        angle = (np.arange(count) + rng.random()) * (np.pi / count)
        return np.stack([np.cos(angle), np.sin(angle)], axis=1)
    # Other dimensions: random orthonormal frames, so that the directions of a
    # frame do not repeat each other.
    frames = [
        np.linalg.qr(rng.normal(size=(dim, dim)))[0].T for _ in range(-(-count // dim))
    ]
    return np.ascontiguousarray(np.concatenate(frames)[:count])


@numba.njit(cache=True)
def _window_distances(embedding, directions, starts, m, w_pool, sources, out):
    """Distances from sources to negatives drawn from their windows.

    One projection order at a time. For each direction the pool is ``m`` points
    taken at equal steps through the data, ordered along the direction by a
    counting sort on its projections (one bucket per point on average). That
    leaves points that share a bucket in arbitrary order: exact to within a few
    ranks, against a window of hundreds or thousands. If outliers crowd the
    buckets, an exact sort is used instead. The sources are the pool points at
    equal steps of rank, and a source's negatives sit at equal steps through its
    window. ``starts[p]`` holds the three random offsets of those steps.
    """
    n, dim = embedding.shape
    s, k = out.shape[1], out.shape[2]
    proj = np.empty(m)
    pool = np.empty(m, np.int64)
    bucket = np.empty(m, np.int32)
    start_of = np.empty(m + 1, np.int32)
    cursor = np.empty(m, np.int32)
    order = np.empty(m, np.int32)
    for p in range(directions.shape[0]):
        lo, hi = np.inf, -np.inf
        for i in range(m):
            t = min(int((i + starts[p, 0]) * n / m), n - 1)
            pool[i] = t
            v = 0.0
            for c in range(dim):
                v += embedding[t, c] * directions[p, c]
            proj[i] = v
            lo, hi = min(lo, v), max(hi, v)
        per_unit = m / (hi - lo) if hi > lo else 0.0
        start_of[:] = 0
        for i in range(m):
            q = min(int((proj[i] - lo) * per_unit), m - 1)
            bucket[i] = q
            start_of[q + 1] += 1
        fullest = 0
        for q in range(m):
            fullest = max(fullest, start_of[q + 1])
            cursor[q] = start_of[q]
            start_of[q + 1] += start_of[q]
        if fullest > max(8, w_pool // 16):
            order[:] = np.argsort(proj)
        else:
            for i in range(m):
                order[cursor[bucket[i]]] = i
                cursor[bucket[i]] += 1
        for j in range(s):
            rank = min(int((j + starts[p, 1]) * m / s), m - 1)
            i = pool[order[rank]]
            sources[p, j] = i
            first = min(max(rank - w_pool // 2, 0), m - w_pool)
            # A different offset for every source: the fractional parts of
            # multiples of the golden ratio fill the interval evenly.
            shift = (starts[p, 2] + j * 0.6180339887498949) % 1.0
            for q in range(k):
                at = first + min(int((q + shift) * w_pool / k), w_pool - 1)
                if at == rank:  # never the source itself: _Terms allows for it
                    at = rank + 1 if rank + 1 < first + w_pool else rank - 1
                t = pool[order[at]]
                d2 = 0.0
                for c in range(dim):
                    d2 += (
                        np.float64(embedding[i, c]) - np.float64(embedding[t, c])
                    ) ** 2
                out[p, j, q] = np.sqrt(d2)


def _negative_sample(embedding, graph, window, sources, params, rng):
    """Distances from sampled sources to negatives, and the sources' weights.

    The negatives are drawn as the layout draws them.
    """
    n, dim = embedding.shape
    # The layout orders all points along a random direction and draws a source's
    # negatives from the ``window`` points around it (every point, with the
    # window off). Above ``window_pool`` points a subset stands in for the full
    # order, and the window shrinks in proportion.
    m = min(n, int(params["window_pool"]))
    w_pool = int(min(m, max(2, round(window * m / n))))
    directions = _directions(dim, max(1, int(params["projections"])), rng)
    per_direction = max(1, min(sources // len(directions), m))
    negatives = max(1, min(int(params["negatives_per_source"]), w_pool - 1))
    distances = np.empty((len(directions), per_direction, negatives))
    source_rows = np.empty((len(directions), per_direction), np.int64)
    _window_distances(
        embedding,
        directions,
        rng.random((len(directions), 3)),
        m,
        w_pool,
        source_rows,
        distances,
    )
    # A source's weight: its positive samples per epoch, up to a constant.
    return (
        distances.reshape(len(directions) * per_direction, -1),
        _row_sums(graph.indptr, graph.data, source_rows.ravel()),
    )


@numba.njit(cache=True)
def _log_histogram(distances, weights, per, bottom, width, bins):
    """Weight in each of ``bins`` equal bins of ln(distance) from ``bottom`` up.

    ``weights[i]`` goes with ``per`` consecutive distances.
    """
    out = np.zeros(bins)
    for i in range(distances.shape[0]):
        if distances[i] > 0.0:  # coincident pairs do no work, at any scale
            q = int((np.log(distances[i]) - bottom) / width)
            out[min(max(q, 0), bins - 1)] += weights[i // per]
    return out


class _Terms:
    """Sampled edges and negatives of a layout: tension and pressure at any scale."""

    def __init__(
        self,
        embedding,
        graph,
        a,
        b,
        gamma,
        negative_sample_rate,
        window,
        negative_sample_scale,
        params=None,
    ):
        P = dict(BALANCE_PARAMS, **(params or {}))
        E = np.asarray(embedding)
        g = graph if getattr(graph, "format", None) == "csr" else graph.tocsr()
        n = E.shape[0]
        if g.shape[0] != n:
            raise ValueError("graph and embedding disagree on the number of points")
        rng = np.random.default_rng(P["seed"])
        self.n, self.a, self.b = n, float(a), float(b)
        self.window = int(min(max(window, 1), n))  # n: hard negatives off
        self.s_neg = float(negative_sample_scale)
        self.rate = (float(negative_sample_rate) / 1.5) * min(
            float(gamma), P["repulsion_cap"]
        )
        self.att_scale = P["small_attraction"] if n <= _SMALL_LAYOUT else 1.0

        grow = min(max(n / P["grow_above"], 1.0), P["grow_limit"])
        # Edges: stored (directed) entries, weighted by their sampling rate.
        self.edge_d, self.edge_w = _edge_sample(
            E, g, int(grow * P["edge_samples"]), rng
        )
        # Negatives: from each source's window in a projection order.
        self.neg_d, self.neg_w = _negative_sample(
            E, g, self.window, int(grow * P["source_samples"]), P, rng
        )
        # The layout can draw the source itself, which does no work.
        self.not_self = 1.0 - 1.0 / self.window
        self.ok = (
            g.nnz > 0
            and self.edge_w.sum() > 0
            and self.neg_w.sum() > 0
            and self.rate > 0
            and self.s_neg > 0
            and bool(np.any(self.edge_d > 0))
        )

        # Both sums see the samples only through their distances, so each is
        # reduced to the weight it puts on every narrow bin of ln(distance); a
        # sum at scale s is then a dot product.
        bins = self.bins = int(P["bins"])
        top = np.log(
            max(self.edge_d.max(initial=0.0), self.neg_d.max(initial=0.0), 1e-300)
        )
        floor = min(
            self.edge_d.min(initial=np.inf, where=self.edge_d > 0),
            self.neg_d.min(initial=np.inf, where=self.neg_d > 0),
        )
        # At most ten decades of distance.
        bottom = max(np.log(floor), top - 23.0) if np.isfinite(floor) else top - 23.0
        self.bin_bottom, self.bin_width = bottom, max(top - bottom, 1.0) / bins
        self.bin_d = np.exp(bottom + (np.arange(bins) + 0.5) * self.bin_width)
        self.edge_hist = _log_histogram(
            self.edge_d, self.edge_w, 1, bottom, self.bin_width, bins
        ) / max(self.edge_w.sum(), 1e-300)
        k = self.neg_d.shape[1]  # a source's weight is shared among its k negatives
        self.neg_hist = (
            _log_histogram(
                self.neg_d.ravel(), self.neg_w, k, bottom, self.bin_width, bins
            )
            * self.not_self
            / max(k * self.neg_w.sum(), 1e-300)
        )

    def _pull(self, d):
        """Work per positive sample of an edge of length d: 1 - q(d)."""
        t = self.a * np.power(d, 2.0 * self.b)
        return self.att_scale * t / (1.0 + t)

    def _push(self, d):
        """Work per positive sample of the negatives it brings, at distance d."""
        h = (
            self.s_neg
            * 2.0
            * self.b
            * d
            / ((0.001 + d * d) * (1.0 + self.a * np.power(d, 2.0 * self.b)))
        )
        return self.rate * np.tanh(h) * d / (2.0 * self.b)

    def tension(self, s, exact=False):
        """Edge tension at scale s, from the bins.

        With ``exact``, from every sampled edge instead.
        """
        if exact:
            return float(
                np.dot(self.edge_w, self._pull(s * self.edge_d)) / self.edge_w.sum()
            )
        return float(np.dot(self.edge_hist, self._pull(s * self.bin_d)))

    def pressure(self, s, exact=False):
        """Crowd pressure at scale s, from the bins.

        With ``exact``, from every sampled negative instead.
        """
        if exact:
            per_source = self._push(s * self.neg_d).mean(axis=1)
            return self.not_self * float(
                np.dot(self.neg_w, per_source) / self.neg_w.sum()
            )
        return float(np.dot(self.neg_hist, self._push(s * self.bin_d)))

    def log_ratio(self, s, exact=False):
        """ln(tension / pressure) at scale s.

        Negative under net pressure, positive under net tension.
        """
        t, r = self.tension(s, exact), self.pressure(s, exact)
        if t <= 0.0:
            return -np.inf
        if r <= 0.0:
            return np.inf
        return float(np.log(t) - np.log(r))

    def root(self, s_lo, s_hi):
        """Smallest s in [s_lo, s_hi] where tension overtakes pressure, or None.

        The bins are equal steps of ln(distance), so a rescale by
        ``exp(m * bin_width)`` moves every bin ``m`` places along. One table of
        each kernel therefore serves every such scale, and the sums at all of
        them together are the correlation of a histogram with its table.
        """
        w = self.bin_width
        m_lo, m_hi = int(np.floor(np.log(s_lo) / w)), int(np.ceil(np.log(s_hi) / w))
        d = np.exp(
            self.bin_bottom + (np.arange(self.bins + m_hi - m_lo) + 0.5 + m_lo) * w
        )
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            # ln(tension / pressure) at each shift m
            f = np.log(np.correlate(self._pull(d), self.edge_hist, "valid")) - np.log(
                np.correlate(self._push(d), self.neg_hist, "valid")
            )
        up = np.where((f[:-1] < 0) & (f[1:] >= 0))[0]
        if len(up) == 0:
            return None
        # The crossing lies between two neighbouring scales: interpolate.
        m = up[0]
        if np.isfinite(f[m]) and np.isfinite(f[m + 1]):
            part = f[m] / (f[m] - f[m + 1])
        else:
            part = 0.5
        return float(np.exp((m_lo + m + part) * w))


def balance_scale(
    embedding,
    graph,
    a,
    b,
    gamma=1.0,
    negative_sample_rate=5,
    negative_selection_range="auto",
    negative_sample_scale=None,
    negative_sample_scale_adaptation_samples=128,
    n_epochs=None,
    densmap=False,
    prune=True,
    params=None,
):
    """Rescale at which a layout's edge tension and crowd pressure balance.

    Parameters
    ----------
    embedding: array of shape (n_samples, n_components)
        The layout to measure.

    graph: sparse matrix of shape (n_samples, n_samples)
        The fuzzy graph being laid out (for example ``UMAP.graph_``).

    a, b: float
        Parameters of the embedding's membership kernel.

    gamma: float (optional, default 1.0)
        Repulsion strength (``repulsion_strength``).

    negative_sample_rate: float (optional, default 5)
        Negative samples per positive sample, as given to UMAP.

    negative_selection_range: "auto", int or float (optional, default "auto")
        Hard-negative window setting, as given to UMAP. Layouts of at most
        1,024 points draw negatives from every point at full strength, so
        this and the next two settings have no effect on them.

    negative_sample_scale: float or None (optional, default None)
        Repulsion scale of hard negatives; ``None`` is the layout's own
        starting value.

    negative_sample_scale_adaptation_samples: int (optional, default 128)
        As given to UMAP. Only whether it is positive matters here: that
        decides the layout's starting ``negative_sample_scale``.

    n_epochs: int, list of int or None (optional, default None)
        Epochs the layout will run, which sets how the graph is pruned.

    densmap: bool (optional, default False)
        Whether the layout is a DensMAP one. Only the default number of epochs
        depends on it.

    prune: bool (optional, default True)
        Whether to prune ``graph`` as the layout does. ``False`` takes it as
        already pruned.

    params: dict or None (optional, default None)
        Overrides of ``BALANCE_PARAMS``.

    Returns
    -------
    dict
        ``multiplier`` is the factor to apply to the embedding, or ``None`` if
        no balance scale exists (no edges, no repulsion, or a layout with no
        extent). ``span`` is the geometric mean over the axes of the 5th-95th
        percentile range at balance and ``init_span`` the same as given;
        ``tension`` is the edge tension at balance. ``window`` and
        ``negative_sample_scale`` are the values used, and ``seconds`` the time
        taken. Above ``span_samples`` points the spans are measured on a sample
        of rows; the multiplier does not depend on them.
    """
    t0 = time.time()
    P = dict(BALANCE_PARAMS, **(params or {}))
    E = np.asarray(embedding)
    if E.ndim != 2:
        raise ValueError("embedding must be a 2-dimensional array")
    graph, window, scale = _layout_settings(
        E.shape[0],
        graph,
        negative_selection_range,
        negative_sample_scale,
        negative_sample_scale_adaptation_samples,
        n_epochs,
        densmap,
        prune,
    )
    out = dict(
        n=E.shape[0],
        n_components=E.shape[1],
        multiplier=None,
        span=None,
        tension=None,
        window=window,
        negative_sample_scale=scale,
        init_span=None,
    )
    if E.shape[0] >= 2 and E.shape[1] >= 1:
        terms = _Terms(E, graph, a, b, gamma, negative_sample_rate, window, scale, P)
        span = out["init_span"] = _span(E, P["span_samples"], P["seed"])
        if terms.ok and span > 0 and np.isfinite(span):
            lo, hi = P["span_range"]
            s = terms.root(lo / span, hi / span)
            if s is not None:
                out.update(multiplier=s, span=s * span, tension=terms.tension(s))
    out["seconds"] = time.time() - t0
    return out


def pressure_over_tension(
    embedding,
    graph,
    a,
    b,
    gamma=1.0,
    negative_sample_rate=5,
    negative_selection_range="auto",
    negative_sample_scale=None,
    negative_sample_scale_adaptation_samples=128,
    n_epochs=None,
    densmap=False,
    prune=True,
    params=None,
):
    """Crowd pressure over edge tension of a layout as it stands.

    Above 1 the layout is under net pressure and expands; below 1 it is under
    net tension. The parameters are those of :func:`balance_scale`.

    ``negative_sample_scale`` adapts during a run with hard negatives. The value
    used here is the layout's starting one unless another is passed.

    Returns
    -------
    ratio: float
        Pressure divided by tension (infinite if there is no tension).

    tension: float
        The edge tension.
    """
    E = np.asarray(embedding)
    if E.ndim != 2:
        raise ValueError("embedding must be a 2-dimensional array")
    graph, window, scale = _layout_settings(
        E.shape[0],
        graph,
        negative_selection_range,
        negative_sample_scale,
        negative_sample_scale_adaptation_samples,
        n_epochs,
        densmap,
        prune,
    )
    if E.shape[0] < 2 or E.shape[1] < 1:
        return np.inf, 0.0
    terms = _Terms(E, graph, a, b, gamma, negative_sample_rate, window, scale, params)
    t = terms.tension(1.0)
    return (terms.pressure(1.0) / t if t > 0 else np.inf), t
