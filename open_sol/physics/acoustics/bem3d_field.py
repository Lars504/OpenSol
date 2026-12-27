"""The scattered field of a bem3d boundary solution at many points in float32 (element_field: the display field of
pressure_acoustics_bem_3d on the gpu): one kernel launch sums the far panels of every point and lists its near pairs,
which bem3d evaluates in float64. field_values of bem3d is the float64 form of the same sums."""
# p_s(x) = sum_j sum_q W_jq / r [p_j t (1 + j k r) - q_j] exp(-j k r), W_jq = area_j w_q / (4 pi), t = (R.n_j) / r^2,
# R = x - y_jq (bem3d header: D and S of the far rule). Precision, eps = 2^-24, for a panel of longest edge h about its
# centroid c, y_jq = c + b_q (b_q.n = 0, so R.n = d.n with d = x - c for every point of the panel):
# - d in double-float: x and c are float32 pairs (high + low, ~48 bits), subtracted by TwoDiff;
# - r_c = |d| = root + rest: rest = (|d|^2 - root^2) / (2 root), |d|^2 and root^2 expanded by exact products and sums,
#   relative error ~1e-14;
# - phase in turns, r_c k / (2 pi) with k / (2 pi) a float32 pair: the integer part of the leading product is removed
#   exactly, so the rounding error does not grow with k r (while k r < 2 pi 2^23);
# - r_q - r_c = b.(b - 2 d) / (r_q + r_c): no difference of nearly equal numbers;
# - sincospif of twice the turns.
# The phase error stays below 1e-6 (1 + k h) rad at any distance (a few rounding errors of a number <= 1 turn and of
# k (r_q - r_c) <= k h); float32 on k r alone would lose 3e-8 k r. Amplitudes carry some 1e-7 relative, the panel sums
# are added in a float32 pair, so the field error is ~1e-6 of the summed magnitudes. Needs a compiler that neither
# contracts nor reorders: RawKernel option --fmad=false, the fused operations written as fmaf.
# Near pairs (|d| < NEAR_FACTOR h, tested once, in the kernel, on float32 values: either form is valid for a
# pair at it) go to an int32 (point, panel) list through an atomic counter; a launch that finds more than the list holds
# is repeated with a list of that length (its outputs are assigned, not added to).
import math

import numpy as np

from ...core.backend import cp, to_host
from ...core.kernels import raw_twin
from .bem3d import NEAR_FACTOR, _map_points, _near_parts, _rules, panel_arrays

LAUNCH_PAIRS = 1 << 28        # (point, panel) pairs per launch: well below the Windows watchdog's 2 s
NEAR_PAIRS = 100_000          # near pairs per float64 batch (_laplace_parts: ~60 float64 temporaries per pair)
NEAR_CAPACITY_PER_PANEL = 64  # first length of the near list per panel of the launch (grown when a launch needs more)
PANEL_COLUMNS = 14            # float32 per panel: centroid high, low, normal, squared near distance, p, q
_BLOCK = 128                  # threads (points) per block
_HOST_TERMS = 1 << 20         # pair-point values per chunk of the numpy twin

_FIELD_SOURCE = r"""
__device__ __forceinline__ void two_sum(float a, float b, float& sum, float& error)
{
    sum = a + b;
    const float other = sum - a;
    error = (a - (sum - other)) + (b - other);
}

extern "C" __global__
void bem3d_element_field(
    const float* __restrict__ targets, const float* __restrict__ panels, const float* __restrict__ rule_points,
    double2* __restrict__ values, int* __restrict__ near_row, int* __restrict__ near_column,
    int* __restrict__ near_count,
    float turns_high, float turns_low, float wavenumber, int n_targets, int n_panels, int n_points, int capacity)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_targets) return;
    const float* x = targets + 6 * (size_t)i;
    float re = 0.0f, re_low = 0.0f, im = 0.0f, im_low = 0.0f;
    for (int j = 0; j < n_panels; ++j) {
        const float* c = panels + 14 * (size_t)j;
        float d[3], low[3], square[3], square_low[3];
        for (int a = 0; a < 3; ++a) {
            float sum, error;
            two_sum(x[a], -c[a], sum, error);
            error += x[3 + a] - c[3 + a];
            d[a] = sum + error;
            low[a] = error - (d[a] - sum);
            square[a] = d[a] * d[a];
            square_low[a] = fmaf(d[a], d[a], -square[a]);
        }
        float partial, first_error, rho, second_error;
        two_sum(square[0], square[1], partial, first_error);
        two_sum(partial, square[2], rho, second_error);
        if (rho < c[9]) {
            const int slot = atomicAdd(near_count, 1);
            if (slot < capacity) { near_row[slot] = i; near_column[slot] = j; }
            continue;
        }
        const float root = sqrtf(rho);
        const float root_square = root * root;
        const float rest = ((rho - root_square)
                            + ((first_error + second_error) + (square_low[0] + square_low[1] + square_low[2])
                               - fmaf(root, root, -root_square)
                               + 2.0f * (d[0] * low[0] + d[1] * low[1] + d[2] * low[2]))) / (2.0f * root);
        const float leading = turns_high * root;
        const float centre = (leading - rintf(leading))
                             + (fmaf(turns_high, root, -leading) + (turns_high * rest + turns_low * root));
        const float rn = d[0] * c[6] + d[1] * c[7] + d[2] * c[8];
        const float p_re = c[10], p_im = c[11], q_re = c[12], q_im = c[13];
        float sum_re = 0.0f, sum_im = 0.0f;
        for (int q = 0; q < n_points; ++q) {
            const float* b = rule_points + 4 * ((size_t)n_points * j + q);
            const float gap = b[0] * (b[0] - 2.0f * d[0]) + b[1] * (b[1] - 2.0f * d[1]) + b[2] * (b[2] - 2.0f * d[2]);
            const float r = sqrtf(rho + gap);
            const float inverse = 1.0f / r;
            const float turns = centre + turns_high * (gap / (r + root));
            float sine, cosine;
            sincospif(2.0f * turns, &sine, &cosine);
            const float t = rn * inverse * inverse;
            const float kr = wavenumber * r;
            const float a_re = t * (p_re - kr * p_im) - q_re;    // p t (1 + j k r) - q
            const float a_im = t * (p_im + kr * p_re) - q_im;
            const float weight = b[3] * inverse;
            sum_re += weight * (a_re * cosine + a_im * sine);
            sum_im += weight * (a_im * cosine - a_re * sine);
        }
        float sum, error;
        two_sum(re, sum_re, sum, error);
        re = sum;
        re_low += error;
        two_sum(im, sum_im, sum, error);
        im = sum;
        im_low += error;
    }
    values[i].x = (double)re + (double)re_low;
    values[i].y = (double)im + (double)im_low;
}
"""


def _two_sum(a, b) -> tuple:
    total = a + b
    other = total - a
    return total, (a - (total - other)) + (b - other)


def _product_error(a, b, product):
    """a b - product exactly (fmaf of the kernel): a float32 product has at most 48 bits."""
    return (a.astype(np.float64) * np.float64(b) - product).astype(np.float32)


def _element_field_host(targets, panels, rule_points, values, near_row, near_column, near_count, turns_high, turns_low,
                        wavenumber, n_targets, n_panels, n_points, capacity):
    """numpy twin: the same float32 operations over point chunks (sincospi and the sum over the panels in float64)."""
    centroid, centroid_low, normal, near2 = panels[:, :3], panels[:, 3:6], panels[:, 6:9], panels[:, 9]
    p_re, p_im, q_re, q_im = (panels[:, column, None] for column in range(10, 14))
    points = rule_points.reshape(int(n_panels), int(n_points), 4)
    rows = max(1, _HOST_TERMS // max(int(n_panels) * int(n_points), 1))
    two = np.float32(2.0)
    for start in range(0, int(n_targets), rows):
        x = targets[start:start + rows]
        total, error = _two_sum(x[:, None, :3], -centroid[None])
        error = error + (x[:, None, 3:] - centroid_low[None])
        d = total + error
        low = error - (d - total)
        square = d * d
        square_low = (d.astype(np.float64) ** 2 - square).astype(np.float32)
        partial, first_error = _two_sum(square[..., 0], square[..., 1])
        rho, second_error = _two_sum(partial, square[..., 2])
        near = rho < near2[None]
        row, column = np.nonzero(near)
        slot, room = int(near_count[0]), max(int(capacity) - int(near_count[0]), 0)
        kept = min(room, row.size)
        near_row[slot:slot + kept], near_column[slot:slot + kept] = row[:kept] + start, column[:kept]
        near_count[0] += row.size
        root = np.sqrt(np.where(near, np.float32(1.0), rho))
        root_square = root * root
        tail = two * (d[..., 0] * low[..., 0] + d[..., 1] * low[..., 1] + d[..., 2] * low[..., 2])
        rest = ((rho - root_square)
                + ((first_error + second_error) + (square_low[..., 0] + square_low[..., 1] + square_low[..., 2])
                   - _product_error(root, root, root_square)
                   + tail)) / (two * root)
        leading = turns_high * root
        centre = ((leading - np.rint(leading))
                  + (_product_error(root, turns_high, leading) + (turns_high * rest + turns_low * root)))
        rn = (d[..., 0] * normal[:, 0] + d[..., 1] * normal[:, 1] + d[..., 2] * normal[:, 2])[..., None]
        gap = sum(points[None, ..., axis] * (points[None, ..., axis] - two * d[..., axis, None]) for axis in range(3))
        r = np.sqrt(np.where(near[..., None], np.float32(1.0), rho[..., None] + gap))
        inverse = np.float32(1.0) / r
        turns = centre[..., None] + turns_high * (gap / (r + root[..., None]))
        angle = 2.0 * math.pi * turns.astype(np.float64)
        sine, cosine = np.sin(angle).astype(np.float32), np.cos(angle).astype(np.float32)
        t = rn * inverse * inverse
        kr = wavenumber * r
        a_re = t * (p_re - kr * p_im) - q_re
        a_im = t * (p_im + kr * p_re) - q_im
        weight = points[None, ..., 3] * inverse
        sum_re = np.sum(weight * (a_re * cosine + a_im * sine), axis=-1)
        sum_im = np.sum(weight * (a_im * cosine - a_re * sine), axis=-1)
        far = ~near
        values[start:start + rows] = (np.sum(sum_re, axis=1, where=far, dtype=np.float64)
                                      + 1j * np.sum(sum_im, axis=1, where=far, dtype=np.float64))


element_field_kernel = raw_twin('acoustics.bem3d_element_field',
                                cp.RawKernel(_FIELD_SOURCE, 'bem3d_element_field', options=('--fmad=false',)),
                                _element_field_host)


def _float_pair(xp, values) -> tuple:
    """(high, low) float32 of float64 values: high + low to ~48 bits."""
    high = values.astype(xp.float32)
    return high, (values - high).astype(xp.float32)


def _kernel_arrays(xp, geometry, far_rule, pressure, flux) -> tuple:
    """(panels (n, PANEL_COLUMNS), rule points (n, q, 4): offset from the centroid, area x weight / (4 pi)) float32."""
    bary, weights = far_rule
    n = int(geometry.area.size)
    panels = xp.empty((n, PANEL_COLUMNS), dtype=xp.float32)
    panels[:, :3], panels[:, 3:6] = _float_pair(xp, geometry.centroid)
    panels[:, 6:9] = geometry.normal
    panels[:, 9] = (NEAR_FACTOR * geometry.diameter) ** 2
    panels[:, 10], panels[:, 11], panels[:, 12], panels[:, 13] = pressure.real, pressure.imag, flux.real, flux.imag
    rule_points = xp.empty((n, int(weights.size), 4), dtype=xp.float32)
    rule_points[..., :3] = _map_points(bary, geometry.corners) - geometry.centroid[:, None, :]
    rule_points[..., 3] = geometry.area[:, None] * weights[None, :] / (4.0 * math.pi)
    return panels, rule_points


def _add_at_points(xp, values, row, contribution) -> None:
    """values[row] += contribution (complex128, repeated rows summed)."""
    if xp is np:
        from ...fem.fixed_pattern import scatter_add
        scatter_add(values, row, contribution)
        return
    import cupyx   # scatter_add refuses complex values: real and imaginary part as two columns
    cupyx.scatter_add(values.view(xp.float64).reshape(-1, 2), row, contribution.view(xp.float64).reshape(-1, 2))


def element_field(xp, panels, k, points, pressure, flux):
    """bem3d.field_values(...) complex128 (m,) at points (m, 3) to ~1e-6 of its peak: far panels in float32, near pairs
    in float64 (module header). One host read (the near count) per launch."""
    rules = _rules(xp)
    geometry = panel_arrays(xp, panels)
    n = panels.count
    points = xp.asarray(np.ascontiguousarray(to_host(points), dtype=np.float64).reshape(-1, 3))
    targets = xp.concatenate(_float_pair(xp, points), axis=1)
    kernel_panels, rule_points = _kernel_arrays(xp, geometry, rules[:2], pressure, flux)
    turns = float(k) / (2.0 * math.pi)
    turns_high = np.float32(turns)
    turns_low = np.float32(turns - float(turns_high))
    n_targets = int(points.shape[0])
    values = xp.empty(n_targets, dtype=xp.complex128)
    rows = max(1, LAUNCH_PAIRS // n)
    capacity = NEAR_CAPACITY_PER_PANEL * n
    near_row, near_column = (xp.empty(capacity, dtype=xp.int32) for _ in range(2))
    for low in range(0, n_targets, rows):
        part = slice(low, min(n_targets, low + rows))
        count = part.stop - part.start
        while True:
            near_count = xp.zeros(1, dtype=xp.int32)
            element_field_kernel(((count + _BLOCK - 1) // _BLOCK,), (_BLOCK,), (
                targets[part], kernel_panels, rule_points, values[part], near_row, near_column, near_count, turns_high,
                turns_low, np.float32(k), np.int32(count), np.int32(n), np.int32(rule_points.shape[1]),
                np.int32(capacity)))
            found = int(near_count[0])
            if found <= capacity:
                break
            capacity = found
            near_row, near_column = (xp.empty(capacity, dtype=xp.int32) for _ in range(2))
        for start in range(0, found, NEAR_PAIRS):
            pairs = slice(start, min(found, start + NEAR_PAIRS))
            row, column = near_row[pairs].astype(xp.int64), near_column[pairs].astype(xp.int64)
            double, single = _near_parts(xp, k, points[part], None, geometry, rules, 0.0, 1.0, row, column)
            _add_at_points(xp, values[part], row, double * pressure[column] - single * flux[column])
    return values
