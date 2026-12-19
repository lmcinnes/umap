"""Weighted repulsion for 2D and 3D Euclidean Adam on a zero-padded FFT grid."""

from math import prod
from warnings import warn

import numba
import numpy as np
from scipy import fft

from umap import layouts


_MAX_CELLS = 4_194_304
_MAX_BYTES = 640 << 20
_PRIVATE_BYTES = 32 << 20


class GridLimit(Exception):
    """No reliable field fits the configured grid budget."""


@numba.njit(inline="always")
def _axis(x, quadratic):
    i = int(np.floor(x + 0.5)) if quadratic else int(np.floor(x))
    f = x - i
    if quadratic:
        return i - 1, f * (f - 1) / 2, 1 - f * f, f * (f + 1) / 2
    return i, 1 - f, f, 0.0


@numba.njit(cache=True)
def _bounds(y):
    low0 = low1 = np.inf
    high0 = high1 = -np.inf
    for i in range(len(y)):
        x, v = y[i, 0], y[i, 1]
        if not np.isfinite(x) or not np.isfinite(v):
            raise ValueError("non-finite position")
        low0, low1 = min(low0, x), min(low1, v)
        high0, high1 = max(high0, x), max(high1, v)
    return low0, low1, high0, high1


@numba.njit(cache=True)
def _deposit(y, h, left, bottom, quadratic, mass, index, weights):
    # One fixed accumulation order. Reference masses do not depend on degree.
    mass.fill(0.0)
    for i in range(len(y)):
        ix, u, v, w = _axis((np.float64(y[i, 0]) - left) / h, quadratic)
        iy, a, b, c = _axis((np.float64(y[i, 1]) - bottom) / h, quadratic)
        index[i, 0], index[i, 1] = ix, iy
        weights[i, 0], weights[i, 1], weights[i, 2] = u, v, w
        weights[i, 3], weights[i, 4], weights[i, 5] = a, b, c
        for j in range(3 if quadratic else 2):
            z = weights[i, j]
            mass[ix + j, iy] += z * a
            mass[ix + j, iy + 1] += z * b
            if quadratic:
                mass[ix + j, iy + 2] += z * c


@numba.njit(cache=True, parallel=True)
def _gather(index, weights, quadratic, fx, fy, out):
    invalid = 0
    for i in numba.prange(len(index)):
        x, y = index[i, 0], index[i, 1]
        a, b, c = weights[i, 3], weights[i, 4], weights[i, 5]
        u, v = 0.0, 0.0
        for j in range(3 if quadratic else 2):
            z = weights[i, j]
            u += z * (a * fx[x + j, y] + b * fx[x + j, y + 1])
            v += z * (a * fy[x + j, y] + b * fy[x + j, y + 1])
            if quadratic:
                u += z * c * fx[x + j, y + 2]
                v += z * c * fy[x + j, y + 2]
        out[i, 0], out[i, 1] = u / len(index), v / len(index)
        if not (np.isfinite(out[i, 0]) and np.isfinite(out[i, 1])):
            invalid += 1
    return invalid


@numba.njit(cache=True, parallel=True)
def _deposit_parallel(y, h, left, bottom, quadratic, mass, index, weights, partial):
    # One contiguous block per lane. No conflicting writes, even in dense cells.
    lanes = len(partial)
    for lane in numba.prange(lanes):
        lo = lane * len(y) // lanes
        hi = (lane + 1) * len(y) // lanes
        _deposit(
            y[lo:hi],
            h,
            left,
            bottom,
            quadratic,
            partial[lane],
            index[lo:hi],
            weights[lo:hi],
        )
    for i in numba.prange(mass.shape[0]):
        for j in range(mass.shape[1]):
            value = 0.0
            for lane in range(lanes):
                value += partial[lane, i, j]
            mass[i, j] = value


@numba.njit(cache=True, parallel=True)
def _normalize(index, weights, quadratic, mass, out):
    """Divide the interpolated numerator by interpolated local mass."""
    invalid = 0
    for i in numba.prange(len(index)):
        x, y = index[i, 0], index[i, 1]
        a, b, c = weights[i, 3], weights[i, 4], weights[i, 5]
        total = 0.0
        for j in range(3 if quadratic else 2):
            z = a * mass[x + j, y] + b * mass[x + j, y + 1]
            if quadratic:
                z += c * mass[x + j, y + 2]
            total += weights[i, j] * z
        if total > 0 and np.isfinite(total):
            # _gather has already divided both vector channels by N.
            out[i, 0] *= len(index) / total
            out[i, 1] *= len(index) / total
            if not (np.isfinite(out[i, 0]) and np.isfinite(out[i, 1])):
                invalid += 1
        else:
            invalid += 1
    return invalid


@numba.njit(cache=True)
def _bounds3(points):
    lo0 = lo1 = lo2 = np.inf
    hi0 = hi1 = hi2 = -np.inf
    for i in range(len(points)):
        x, y, z = points[i, 0], points[i, 1], points[i, 2]
        if not np.isfinite(x) or not np.isfinite(y) or not np.isfinite(z):
            raise ValueError("non-finite position")
        lo0, lo1, lo2 = min(lo0, x), min(lo1, y), min(lo2, z)
        hi0, hi1, hi2 = max(hi0, x), max(hi1, y), max(hi2, z)
    return lo0, lo1, lo2, hi0, hi1, hi2


@numba.njit(cache=True)
def _deposit3(points, h, origin, quadratic, mass, index, weights):
    mass.fill(0.0)
    count = 3 if quadratic else 2
    for i in range(len(points)):
        for d in range(3):
            offset = (np.float64(points[i, d]) - origin[d]) / h
            base, a, b, c = _axis(offset, quadratic)
            index[i, d] = base
            weights[i, 3 * d] = a
            weights[i, 3 * d + 1] = b
            weights[i, 3 * d + 2] = c
        x, y, z = index[i, 0], index[i, 1], index[i, 2]
        for j in range(count):
            for k in range(count):
                w = weights[i, j] * weights[i, 3 + k]
                mass[x + j, y + k, z] += w * weights[i, 6]
                mass[x + j, y + k, z + 1] += w * weights[i, 7]
                if quadratic:
                    mass[x + j, y + k, z + 2] += w * weights[i, 8]


@numba.njit(cache=True, parallel=True)
def _deposit3_parallel(points, h, origin, quadratic, mass, index, weights, partial):
    # Only the low octant can contain points, including stencil margins.
    lanes = len(partial)
    for lane in numba.prange(lanes):
        lo = lane * len(points) // lanes
        hi = (lane + 1) * len(points) // lanes
        _deposit3(
            points[lo:hi],
            h,
            origin,
            quadratic,
            partial[lane],
            index[lo:hi],
            weights[lo:hi],
        )
    for x in numba.prange(partial.shape[1]):
        for y in range(partial.shape[2]):
            for z in range(partial.shape[3]):
                value = 0.0
                for lane in range(lanes):
                    value += partial[lane, x, y, z]
                mass[x, y, z] = value


@numba.njit(cache=True, parallel=True)
def _gather3(index, weights, quadratic, fx, fy, fz, local, out):
    """Interpolate three signed channels and the optional mass together."""
    invalid = 0
    count = 3 if quadratic else 2
    for i in numba.prange(len(index)):
        x, y, z = index[i, 0], index[i, 1], index[i, 2]
        u, v, w, total = 0.0, 0.0, 0.0, 0.0
        for j in range(count):
            for k in range(count):
                xy = weights[i, j] * weights[i, 3 + k]
                for l in range(count):
                    weight = xy * weights[i, 6 + l]
                    u += weight * fx[x + j, y + k, z + l]
                    v += weight * fy[x + j, y + k, z + l]
                    w += weight * fz[x + j, y + k, z + l]
                    if local is not None:
                        total += weight * local[x + j, y + k, z + l]
        if local is None:
            total = len(index)
        if total > 0 and np.isfinite(total):
            out[i, 0] = u / total
            out[i, 1] = v / total
            out[i, 2] = w / total
            if not (
                np.isfinite(out[i, 0])
                and np.isfinite(out[i, 1])
                and np.isfinite(out[i, 2])
            ):
                invalid += 1
        else:
            invalid += 1
    return invalid


def strip_probability(r, band, dim=2):
    """Probability of falling within a projected half-width at a random angle."""
    ratio = band / np.maximum(r, band)
    if dim == 3:
        # The cosine with a uniform direction on the sphere is uniform on [-1, 1].
        return ratio
    if dim != 2:
        raise ValueError("expected 2D or 3D distances")
    return (2 / np.pi) * np.arcsin(ratio)


class Mesh:
    """Mean force per attempt. Returned array is reused next epoch.

    Spacing is in layout units. Caps apply to the padded grid including
    stencil margins. A single instance is reused for one layout.
    """

    def __init__(
        self, h=0.1, order=3, workers=1, max_cells=_MAX_CELLS, max_bytes=_MAX_BYTES
    ):
        if order not in (2, 3) or not 0 < h < np.inf or workers < 1:
            raise ValueError(
                "invalid grid spacing, interpolation order or worker count"
            )
        self.h = h
        self.quadratic = order == 3
        self.workers = workers
        self.max_cells = max_cells
        self.max_bytes = max_bytes
        self.shape = (0, 0)
        self.key = None
        self.out = np.empty((0, 2), np.float32)
        self.rebuilds = 0
        self.peak_cells = 0
        self.peak_bytes = 0
        self._grid_bytes = 0

    def _lanes(self, block):
        # Partition by geometry alone. Worker scheduling must never change
        # the float32 sums. Six blocks preserve the reference benchmark order.
        return min(6, _PRIVATE_BYTES // (4 * prod(block)))

    def _check_budget(self, shape, lanes, block, n, local, rebuild):
        """Conservatively estimate peak incremental bytes, including a rebuild."""
        dim = len(shape)
        real = 4 * prod(shape)
        spectrum = 8 * prod(shape[:-1]) * (shape[-1] // 2 + 1)
        channels = dim + int(local)
        private = lanes * 4 * prod(block) if lanes > 1 else 0
        grid = real + private + channels * spectrum
        points = 20 * dim * n  # output, int32 indices and three weights per axis
        if self.out.shape != (n, dim):
            points += 5 * self.out.nbytes
        # Allow two real/complex pairs for FFT workspace. Kernel construction
        # uses float64 radii, coefficients, weights and temporary expressions.
        scratch = 2 * (real + spectrum)
        compute = channels * real + 2 * spectrum
        build = self._grid_bytes + 8 * (2 * real) if rebuild else 0
        peak = points + grid + scratch + max(build, compute)
        if peak > self.max_bytes:
            raise GridLimit("the grid budget in bytes was exceeded")
        self.peak_bytes = max(self.peak_bytes, peak)
        return grid

    def _prepare(self, bounds, n, a, b, gamma, scale, band):
        dim = len(bounds) // 2
        # Keep one zero-padded circulant embedding. Only grow as needed.
        # Reserve a full stencil margin at both ends of each axis.
        if not 1e-8 <= self.h <= 1e8:
            raise GridLimit("the grid spacing is outside the supported numerical range")
        spans = [bounds[d + dim] - bounds[d] for d in range(dim)]
        required = tuple(2 * (int(np.ceil(s / self.h)) + 5) for s in spans)
        if prod(required) > self.max_cells:
            raise GridLimit("the padded grid budget was exceeded")
        old_shape = self.shape if len(self.shape) == dim else (0,) * dim
        growth = 1.1 if dim == 2 else 1.04
        shape = tuple(
            old if old >= size else fft.next_fast_len(int(size * growth), real=True)
            for old, size in zip(old_shape, required)
        )
        if prod(shape) > self.max_cells:
            shape = tuple(fft.next_fast_len(size, real=True) for size in required)
        if prod(shape) > self.max_cells:
            raise GridLimit("the padded grid budget was exceeded")
        key = shape, self.h, a, b, gamma, scale, band
        # The 3D private grids only need the occupied half of each axis.
        block = shape if dim == 2 else tuple(size // 2 for size in shape)
        lanes = self._lanes(block)
        grid_bytes = self._check_budget(
            shape, lanes, block, n, band is not None, key != self.key
        )
        if key == self.key:
            return
        # Positive offsets are target minus source. Wrap negative lags
        # into the high indices. Even-length Nyquist slots never contribute.
        def axis(n):
            offsets = np.arange(n, dtype=np.float64)
            offsets[offsets > n // 2] -= n
            if n % 2 == 0:
                offsets[n // 2] = 0.0
            return offsets * self.h

        offsets = [
            axis(size).reshape((1,) * d + (size,) + (1,) * (dim - 1 - d))
            for d, size in enumerate(shape)
        ]
        t = sum(delta * delta for delta in offsets)
        r = np.sqrt(t)
        z = 2 * b * scale * r / ((0.001 + t) * (1 + a * t**b))
        coef = min(gamma, 16.0) * np.tanh(z) / np.where(r > 0, r, 1.0)
        self.normalizer = None
        if band is not None:
            weight = strip_probability(r, band, dim)
            self.normalizer = fft.rfftn(weight.astype(np.float32), workers=self.workers)
            coef *= weight
        self.spectra = tuple(
            fft.rfftn((coef * delta).astype(np.float32), workers=self.workers)
            for delta in offsets
        )
        if shape != self.shape:
            self.mass = np.zeros(shape, np.float32)
            self.partial = np.empty((lanes, *block), np.float32) if lanes > 1 else None
        self._grid_bytes = grid_bytes
        self.shape, self.key = shape, key
        self.rebuilds += 1
        self.peak_cells = max(self.peak_cells, prod(shape))

    def _scatter(self, y, origin):
        dim = y.shape[1]
        args = (self.quadratic, self.mass, self.index, self.weights)
        if dim == 2:
            if self.partial is None:
                _deposit(y, self.h, *origin, *args)
            else:
                _deposit_parallel(y, self.h, *origin, *args, self.partial)
        elif self.partial is None:
            _deposit3(y, self.h, origin, *args)
        else:
            _deposit3_parallel(y, self.h, origin, *args, self.partial)

    def _convolve(self):
        density = fft.rfftn(self.mass, workers=self.workers)

        def convolve(kernel):
            return fft.irfftn(
                density * kernel, s=self.shape, workers=self.workers, overwrite_x=True
            )

        forces = tuple(convolve(k) for k in self.spectra)
        local = None if self.normalizer is None else convolve(self.normalizer)
        return forces, local

    def _interpolate(self, forces, local):
        dim = len(forces)
        interp = (self.index, self.weights, self.quadratic)
        if dim == 3:
            invalid = _gather3(*interp, *forces, local, self.out)
        else:
            invalid = _gather(*interp, *forces, self.out)
            if not invalid and local is not None:
                invalid = _normalize(*interp, local, self.out)
        if invalid:
            raise GridLimit("the interpolated mass or force was invalid")

    def field(self, y, a, b, gamma, *, scale=1.0, band=None):
        if y.ndim != 2 or y.shape[1] not in (2, 3) or not len(y):
            raise ValueError("expected a nonempty 2D or 3D embedding")
        dim = y.shape[1]
        bounds = _bounds(y) if dim == 2 else _bounds3(y)
        if bounds[:dim] == bounds[dim:] or gamma == 0:
            if y.nbytes > self.max_bytes:
                raise GridLimit("the grid budget in bytes was exceeded")
            return np.zeros(y.shape, np.float32)
        self._prepare(bounds, len(y), a, b, gamma, scale, band)
        origin = tuple(low - 2 * self.h for low in bounds[:dim])
        # Avoid unchecked Numba indexing if a large offset swallows the
        # stencil margin at the requested spacing.
        for d, low in enumerate(origin):
            first = (bounds[d] - low) / self.h
            last = (bounds[d + dim] - low) / self.h
            if first < 1 or last > self.shape[d] // 2 - 2:
                raise GridLimit("the interpolation stencil exceeds the grid")
        if self.out.shape != y.shape:
            self.out = np.empty(y.shape, np.float32)
            self.index = np.empty(y.shape, np.int32)
            self.weights = np.empty((len(y), 3 * dim), np.float32)
        self._scatter(y, origin)
        self._interpolate(*self._convolve())
        return self.out


def fit_band(y, width, pairs):
    """Match the average pair inclusion probability on fixed uniform pairs."""
    delta = y[pairs[0]].astype(np.float64) - y[pairs[1]]
    r = np.sqrt(np.sum(delta * delta, axis=1))
    lo, hi = 0.0, max(1e-12, r.max())
    for _ in range(18):
        mid = (lo + hi) / 2
        if strip_probability(r, mid, y.shape[1]).mean() < width / len(y):
            lo = mid
        else:
            hi = mid
    return hi


@numba.njit(cache=True, parallel=True)
def _charge_lookup(updates, field, ptr, rates, epoch, ratio):
    # An edge can fire at most once per epoch. Its contribution on firing k
    # is common to every edge, so the inner loop needs only a table lookup.
    by_firing = np.empty(epoch + 1, np.int64)
    by_firing[0] = 0
    for k in range(1, epoch + 1):
        by_firing[k] = layouts._negatives_for_firing(k, ratio)
    for i in numba.prange(len(updates)):
        count = 0
        for e in range(ptr[i], ptr[i + 1]):
            rate = rates[e]
            k = layouts._edge_fired_count(rate, epoch)
            count += by_firing[k] * int(layouts._edge_fires(rate, epoch))
        updates[i, 0] = count * field[i, 0]
        updates[i, 1] = count * field[i, 1]
        if updates.shape[1] == 3:
            updates[i, 2] = count * field[i, 2]


class WeightedRepulsion:
    """One fit's negative field and its calibration to the Adam window.

    Averaging over directions gives the inclusion probability of a pair
    in a fixed-width strip. Match its mean to the fraction of candidates
    in the current rank window. The physical width depends on the layout.
    """

    def __init__(
        self, h=0.1, order=3, workers=1, max_cells=_MAX_CELLS, max_bytes=_MAX_BYTES
    ):
        self.mesh = Mesh(h, order, workers, max_cells, max_bytes)
        self.uses = self.fallbacks = 0
        self.reasons = {}
        self.size = self.width = self.band = None

    def epoch_field(self, y, epoch, width, scale, a, b, gamma):
        """Compute the per-attempt mean at Adam's effective width and scale."""
        n = len(y)
        if width == n:
            self.width, self.band = width, None
        else:
            if self.size != n:
                self.size = n
                self.pairs = np.random.default_rng(1729).integers(n, size=(2, 8192))
                self.band = None
            if self.band is None or self.width != width or (epoch - 1) % 20 == 0:
                self.band = fit_band(y, width, self.pairs)
                self.width = width
        return self.mesh.field(y, a, b, gamma, scale=scale, band=self.band)

    def accumulate(self, y, epoch, width, table_key, updates, ptr, rates, ratio):
        """Seed the raw update buffer. Return False to use ordinary sampling."""
        if epoch == 0:
            return True  # no edges can fire
        if table_key is not None:
            a, b, gamma, scale = table_key
            try:
                mean = self.epoch_field(y, epoch, width, scale, a, b, gamma)
            except GridLimit as exc:
                reason = str(exc) or "the grid budget was exceeded"
            else:
                _charge_lookup(updates, mean, ptr, rates, epoch, ratio)
                self.uses += 1
                return True
        else:
            reason = "the force parameters do not support radial tables"
        if not self.fallbacks:
            warn(
                f"Using sampled Adam at epoch {epoch} because {reason}.", RuntimeWarning
            )
        self.reasons[reason] = self.reasons.get(reason, 0) + 1
        self.fallbacks += 1
        return False
