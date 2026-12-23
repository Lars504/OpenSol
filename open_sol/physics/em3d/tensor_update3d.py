"""Off-diagonal permittivity of the 3D Yee engine (em_fdtd_3d): crystals at any angle (real symmetric eps_xy / eps_xz /
eps_yz) as a correction to the diagonal E update on the bounding box of their cells, its kernels, its stability bound,
its point-source weights and the rules of what a tensor medium may touch."""
# Layout: E_i sits on the hi face normal to i of cell c (engine3d header), so a cell is surrounded by six E faces, two
# per component, and holds one tensor. That makes the cell centre the natural node of the symmetric averaging scheme of
# Werner & Cary (JCP 226, 1085 (2007)) and Werner, Bauer & Cary (JCP 255, 436 (2013)).
# F_i(f) = (dt / eps0) x total curl H (curl spacings with the CPML kappa, plus the CPML psi terms) = the increment of
# D / eps0 on a face. The diagonal update adds F / eps_f. For tensor cells the engine adds, right after it,
#   E_i(f) += wl g_i(a) + wu g_i(b) + d_f F_i(f),        a, b = lower / upper cell of f, wl, wu = V_a, V_b / (2 V_f)
#   g(c)    = T'_c m(c),   m_i(c) = (F_i(hi face) + F_i(lo face)) / 2,   T'_c = eps_c^-1 - diag(1 / eps_c,ii)
#   d_f     = wl / eps_a,ii + wu / eps_b,ii - 1 / eps_f   (0 inside one medium and beside a perfect conductor)
# (wl, wu = the engine's face shares; T' = 0 in a cell without off-diagonal entries). d_f replaces the arithmetic face
# mean (or subpixel value) of a face that touches a tensor cell by the mean of 1 / eps: D normal to an interface is
# continuous and lives on that face, D along it is averaged over the crystal's own faces only, so interfaces along the
# grid are second-order accurate. Without a tensor cell nothing here exists: no array, no launch.
# Symmetry and definiteness: with V_f the dual volumes of the faces and Xi the whole map F -> E increment,
#   <D, V Xi D> = sum over cells c of V_c [ m^T eps_c^-1 m + sum_i ((D_i(hi) - D_i(lo)) / 2)^2 / eps_c,ii ]
# (expand D_i(hi / lo) = m_i +- half the difference in the diagonal part). So V Xi is symmetric, and positive definite
# exactly when every eps_c is. A conductor cell of a face hands its half to the other cell's 1 / eps, a positive term.
# Time step: e_i^T eps^-1 e_i >= 1 / eps_ii (Cauchy-Schwarz) and <= 1 / lambda_min(eps), so each bracket is at most
# sum_i (D_i(hi)^2 + D_i(lo)^2) / 2 / lambda_min(eps_c) and the largest eigenvalue of Xi is at most max_c 1 /
# lambda_min(eps_c). Leap-frog is then stable for (C0 dt)^2 sum 1 / d^2 <= min_c lambda_min(eps_c) mu_c: the diagonal
# rule of engine3d.stability_issue with the smallest principal permittivity in place of the smallest diagonal entry. The
# step of the grid meets it whenever all principal values are >= 1; otherwise the build names the courant_factor to set.
# Energy <E, V Xi^-1 E> eps0 / 2 + the leap-frog magnetic term is then conserved in a closed lossless box.
# Boundaries: a non-periodic grid edge is a PMC wall (tangential H = 0, so F = 0 on that face): its F counts as 0 and it
# gets no correction. Periodic axes wrap, a Bloch phase mixes the two field sets as in kernels3d.
# Absorbing layers: F contains the stretched curl, i.e. the layer keeps the crystal's own tensor and stretches the
# coordinate (perfectly matched before discretisation). Becache, Fauqueux & Joly (JCP 188, 399 (2003)): a layer
# amplifies waves whose phase and group velocity along its normal n have opposite signs. Here they are the
# extraordinary waves with |k_n| < r k near grazing, r = |eps_nt| / sqrt(eps_nn eps_tt), from the shift k_n -> k_n -
# (eps_nt / eps_nn) k_t of the dispersion ellipse. In a layer closed by a wall the shift cancels between the way in and
# the way back, so the round trip decays and nothing grows without bound; one way such a wave gains at most about
# exp(r ln(1 / R0) / 2) with R0 the normal-incidence reflection of the layer (x 1.3 for lithium niobate, r = 0.03, and
# R0 = 1e-7). PML_TILT_LIMIT refuses crystals beyond that estimate (one layer; corners are covered by a self-test run).
# Not combined (refused, reasons in the messages): conductivity and dispersion poles in or beside a tensor cell, design
# regions, conformal conductors, half_storage fields, cylindrical sectors, mirror planes the tensor does not keep;
# sources, port planes and far-field surfaces of diagonal media (overridable).
import math

import numpy as np

from ...core.backend import cp, to_host
from ...core.constants import DTYPE, EPS0
from ...core.half_storage import storage_preamble
from ...core.kernels import raw_twin, twin
from ...core.model_check import model_check_of
from .boundaries3d import AXES, along, mirror_planes
from .fem_tensor3d import SHEAR_ARRAYS, broken_mirrors, face_types_of, mirror_refusal
from .kernels3d import (_CPML_E_ROWS, _PREAMBLE, _WRAP_LOAD, _box_of, _cached_face_coefficients, _cpml_axes,
                        _host_cached, _row_shape, launch)
from .material_index3d import build_material_index

ROUND_OFF_SHEAR = 1e-6      # |eps_ij| up to this is round-off of a turn by 90 degrees (float32 resolves ~1e-7 eps)
PML_TILT_LIMIT = 0.15       # r of the header up to which an absorbing layer may hold the crystal (uncalibrated)
TENSOR_BYTES_PER_CELL = 24  # float32 F and g (three components each) per box cell and field set, + the uint16 row
TENSOR_LAUNCHES = 3         # kernels per step and field set
_MAX_ROWS = 65534           # distinct tensors of the uint16 row index (row 0: no off-diagonal entry)
_CHUNK_CELLS = 1 << 22      # x-slab size of the scans
_PAIRS = ((0, 1), (0, 2), (1, 2))   # SHEAR_ARRAYS order
_TENSOR_FACE_CONSEQUENCE = (
    'its waves are those of the diagonal of the permittivity tensor, so part of every wave (about the ratio of the '
    'off-diagonal entries to the diagonal) is reflected, converted or miscounted there')
_FACE_ADVICE = ('keep a section of the same diagonal permittivity without off-diagonal entries around it (it reflects '
                'about the square of that ratio in power), or turn the crystal so that its axes follow x, y, z')

_TENSOR_PREAMBLE = _PREAMBLE + storage_preamble('single', 'field_t', 'FLOAD', 'FSTORE') + _WRAP_LOAD

# F = scale x total curl H on the box (update_e_3d's curl with its freshly stepped psi; scale = dt / eps0)
_CURL_SOURCE = _TENSOR_PREAMBLE + r"""
extern "C" __global__
void tensor_curl_3d(
    float* __restrict__ cx, float* __restrict__ cy, float* __restrict__ cz,
    const field_t* __restrict__ hx, const field_t* __restrict__ hy, const field_t* __restrict__ hz,
    const field_t* __restrict__ phx, const field_t* __restrict__ phy, const field_t* __restrict__ phz,
    const float* __restrict__ iex, const float* __restrict__ iey, const float* __restrict__ iez,
    int i0, int j0, int k0, int bx, int by, int bz, int nx, int ny, int nz, int px, int py, int pz, float scale,
    float wcx, float wsx, float wcy, float wsy, float wcz, float wsz,
    CPML_AXIS_PARAMS(x), CPML_AXIS_PARAMS(y), CPML_AXIS_PARAMS(z))
{
    int bk = blockIdx.x * blockDim.x + threadIdx.x;
    int bj = blockIdx.y * blockDim.y + threadIdx.y;
    int bi = blockIdx.z * blockDim.z + threadIdx.z;
    if (bi >= bx || bj >= by || bk >= bz) return;
    int i = i0 + bi, j = j0 + bj, k = k0 + bk;
    idx_t sy = nz, sx = (idx_t)ny * nz;
    idx_t idx = (idx_t)i * sx + (idx_t)j * sy + k;
    idx_t b = ((idx_t)bi * by + bj) * bz + bk;
    bool wx = i == 0, wy = j == 0, wz = k == 0;
    idx_t dxm = wx ? (idx_t)(nx - 1) * sx : -sx;
    idx_t dym = wy ? (idx_t)(ny - 1) * sy : -sy;
    idx_t dzm = wz ? (idx_t)(nz - 1) : -(idx_t)1;
    float lx = (i > 0 || px) ? 1.0f : 0.0f;
    float ly = (j > 0 || py) ? 1.0f : 0.0f;
    float lz = (k > 0 || pz) ? 1.0f : 0.0f;
    float hx0 = FLOAD(hx[idx]), hy0 = FLOAD(hy[idx]), hz0 = FLOAD(hz[idx]);
    float dhz_y = hz0 - ly * wrap_load(hz, phz, idx + dym, wy, wcy, wsy);
    float dhy_z = hy0 - lz * wrap_load(hy, phy, idx + dzm, wz, wcz, wsz);
    float dhx_z = hx0 - lz * wrap_load(hx, phx, idx + dzm, wz, wcz, wsz);
    float dhz_x = hz0 - lx * wrap_load(hz, phz, idx + dxm, wx, wcx, wsx);
    float dhy_x = hy0 - lx * wrap_load(hy, phy, idx + dxm, wx, wcx, wsx);
    float dhx_y = hx0 - ly * wrap_load(hx, phx, idx + dym, wy, wcy, wsy);
    float vx = dhz_y * iey[j] - dhy_z * iez[k];
    float vy = dhx_z * iez[k] - dhz_x * iex[i];
    float vz = dhy_x * iex[i] - dhx_y * iey[j];
    int r;
    if (nr_x && (r = rm_x[i]) >= 0) {
        idx_t p = ((idx_t)r * ny + j) * nz + k;
        vy -= pf_x[p];
        vz += ps_x[p];
    }
    if (nr_y && (r = rm_y[j]) >= 0) {
        idx_t p = ((idx_t)i * nr_y + r) * nz + k;
        vx += pf_y[p];
        vz -= ps_y[p];
    }
    if (nr_z && (r = rm_z[k]) >= 0) {
        idx_t p = ((idx_t)i * ny + j) * nr_z + r;
        vx -= pf_z[p];
        vy += ps_z[p];
    }
    cx[b] = (i + 1 == nx && !px) ? 0.0f : scale * vx;   // the PMC grid edge: F = 0 on its face
    cy[b] = (j + 1 == ny && !py) ? 0.0f : scale * vy;
    cz[b] = (k + 1 == nz && !pz) ? 0.0f : scale * vz;
}
"""

# g = T' m per box cell; m averages F over the cell's two faces of each component. ex / ey / ez_wrap: the box spans a
# periodic axis (cell 0's lower face is the last one); row 0 = no off-diagonal entry
_INCREMENT_SOURCE = _PREAMBLE + r"""
extern "C" __global__
void tensor_increment_3d(
    float* __restrict__ gx, float* __restrict__ gy, float* __restrict__ gz,
    const float* __restrict__ cx, const float* __restrict__ cy, const float* __restrict__ cz,
    const float* __restrict__ pcx, const float* __restrict__ pcy, const float* __restrict__ pcz,
    const mat_t* __restrict__ row, const float* __restrict__ t_tensor, int bx, int by, int bz,
    int wrap_x, int wrap_y, int wrap_z, float wcx, float wsx, float wcy, float wsy, float wcz, float wsz)
{
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int i = blockIdx.z * blockDim.z + threadIdx.z;
    if (i >= bx || j >= by || k >= bz) return;
    idx_t sy = bz, sx = (idx_t)by * bz;
    idx_t b = (idx_t)i * sx + (idx_t)j * sy + k;
    mat_t id = row[b];
    if (!id) { gx[b] = 0.0f; gy[b] = 0.0f; gz[b] = 0.0f; return; }
    float lower_x = 0.0f, lower_y = 0.0f, lower_z = 0.0f;
    if (i > 0) lower_x = cx[b - sx];
    else if (wrap_x) { idx_t o = b + (idx_t)(bx - 1) * sx; lower_x = wcx * cx[o] + wsx * pcx[o]; }
    if (j > 0) lower_y = cy[b - sy];
    else if (wrap_y) { idx_t o = b + (idx_t)(by - 1) * sy; lower_y = wcy * cy[o] + wsy * pcy[o]; }
    if (k > 0) lower_z = cz[b - 1];
    else if (wrap_z) { idx_t o = b + (idx_t)(bz - 1); lower_z = wcz * cz[o] + wsz * pcz[o]; }
    float mx = 0.5f * (cx[b] + lower_x), my = 0.5f * (cy[b] + lower_y), mz = 0.5f * (cz[b] + lower_z);
    const float* t = t_tensor + 6 * (idx_t)id;   // xx, yy, zz, xy, xz, yz
    gx[b] = t[0] * mx + t[3] * my + t[4] * mz;
    gy[b] = t[3] * mx + t[1] * my + t[5] * mz;
    gz[b] = t[4] * mx + t[5] * my + t[2] * mz;
}
"""

# E += wl g(lower cell) + wu g(upper cell) + d_f F on the box faces touching a tensor cell (dt, scale = dt / eps0)
_SPREAD_SOURCE = _PREAMBLE + r"""
extern "C" __global__
void tensor_spread_3d(
    float* __restrict__ ex, float* __restrict__ ey, float* __restrict__ ez,
    const float* __restrict__ gx, const float* __restrict__ gy, const float* __restrict__ gz,
    const float* __restrict__ pgx, const float* __restrict__ pgy, const float* __restrict__ pgz,
    const float* __restrict__ cx, const float* __restrict__ cy, const float* __restrict__ cz,
    const mat_t* __restrict__ row, const mat_t* __restrict__ mat,
    const float* __restrict__ t_ex, const float* __restrict__ t_ey, const float* __restrict__ t_ez,
    const float* __restrict__ t_sig, FACE_PARAMS,
    const float* __restrict__ wlx, const float* __restrict__ wux,
    const float* __restrict__ wly, const float* __restrict__ wuy,
    const float* __restrict__ wlz, const float* __restrict__ wuz,
    int i0, int j0, int k0, int bx, int by, int bz, int nx, int ny, int nz, int px, int py, int pz,
    int wrap_x, int wrap_y, int wrap_z, float dt, float scale,
    float wcx, float wsx, float wcy, float wsy, float wcz, float wsz)
{
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int i = blockIdx.z * blockDim.z + threadIdx.z;
    if (i >= bx || j >= by || k >= bz) return;
    idx_t b = ((idx_t)i * by + j) * bz + k;
    int cell[3] = {i, j, k}, extent[3] = {bx, by, bz}, wrap[3] = {wrap_x, wrap_y, wrap_z};
    int at[3] = {i0 + i, j0 + j, k0 + k}, n[3] = {nx, ny, nz}, periodic[3] = {px, py, pz};
    idx_t box_stride[3] = {(idx_t)by * bz, bz, 1}, stride[3] = {(idx_t)ny * nz, nz, 1};
    idx_t idx = (idx_t)at[0] * stride[0] + (idx_t)at[1] * stride[1] + at[2];
    float* e[3] = {ex, ey, ez};
    const float* g[3] = {gx, gy, gz};
    const float* pg[3] = {pgx, pgy, pgz};
    const float* f[3] = {cx, cy, cz};
    const float* t_eps[3] = {t_ex, t_ey, t_ez};
    const float* wl[3] = {wlx, wly, wlz};
    const float* wu[3] = {wux, wuy, wuz};
    float wc[3] = {wcx, wcy, wcz}, ws[3] = {wsx, wsy, wsz};
    for (int c = 0; c < 3; ++c) {
        if (at[c] + 1 == n[c] && !periodic[c]) continue;   // PMC grid edge
        mat_t lower = row[b], upper = 0;
        float g_upper = 0.0f;
        if (cell[c] + 1 < extent[c]) {
            upper = row[b + box_stride[c]];
            g_upper = g[c][b + box_stride[c]];
        } else if (wrap[c]) {
            idx_t o = b - (idx_t)(extent[c] - 1) * box_stride[c];
            upper = row[o];
            g_upper = wc[c] * g[c][o] + ws[c] * pg[c][o];
        }
        if (!lower && !upper) continue;
        float share_l = wl[c][at[c]], share_u = wu[c][at[c]];
        float value = share_l * g[c][b] + share_u * g_upper;
        idx_t partner = idx + hi_offset(at[c], n[c], periodic[c], stride[c]);
        float eps_a = t_eps[c][mat[idx]], eps_b = t_eps[c][mat[partner]];
        if (eps_a > 0.0f && eps_b > 0.0f && (eps_a != eps_b || (use_face && fid[idx]))) {
            float ca, cb;
            face_coefficients(mat, t_eps[c], t_sig, FACE_ARGS, c, idx, partner, share_l, share_u, dt, &ca, &cb);
            value += (share_l / eps_a + share_u / eps_b - cb / scale) * f[c][b];
        }
        e[c][idx] += value;
    }
}
"""


def _box_lo_difference(field, partner, axis, box, periodic, cosine, sine):
    """F - F[lower neighbour] along axis on the box of a full-grid field (kernels3d _lo_difference on a box)."""
    out = field[box].copy()
    start, stop = box[axis].start, box[axis].stop
    own = list(box)
    inner = max(start, 1)
    own[axis] = slice(inner - 1, stop - 1)
    out[along(axis, slice(inner - start, None))] -= field[tuple(own)]
    if start == 0 and periodic:
        own[axis] = slice(field.shape[axis] - 1, field.shape[axis])
        out[along(axis, slice(0, 1))] -= cosine * field[tuple(own)] + sine * partner[tuple(own)]
    return out


def _tensor_curl_host(cx, cy, cz, hx, hy, hz, phx, phy, phz, iex, iey, iez, i0, j0, k0, bx, by, bz, nx, ny, nz, px, py,
                      pz, scale, wcx, wsx, wcy, wsy, wcz, wsz, *cpml):
    box = _box_of((i0, j0, k0), (bx, by, bz))
    periodic, wraps = (px, py, pz), ((wcx, wsx), (wcy, wsy), (wcz, wsz))
    inverse = [values[cells].reshape(_row_shape(axis))
               for axis, (values, cells) in enumerate(zip((iex, iey, iez), box))]
    targets = (cx, cy, cz)

    def difference(field, partner, axis):
        return _box_lo_difference(field, partner, axis, box, periodic[axis], *wraps[axis]) * inverse[axis]
    cx[...] = difference(hz, phz, 1) - difference(hy, phy, 2)
    cy[...] = difference(hx, phx, 2) - difference(hz, phz, 0)
    cz[...] = difference(hy, phy, 0) - difference(hx, phx, 1)
    for axis, row_map, _, _, psi_first, psi_second in _cpml_axes(cpml):
        rows = row_map[box[axis]]
        inside = np.flatnonzero(rows >= 0)
        if not inside.size:
            continue
        psi_rows = list(box)
        psi_rows[axis] = rows[inside]
        for (target, _, sign), psi in zip(_CPML_E_ROWS[axis], (psi_first, psi_second)):
            targets[target][along(axis, inside)] += sign * psi[tuple(psi_rows)]
    for axis, (values, cells, count) in enumerate(zip(targets, box, (nx, ny, nz))):
        values *= scale
        if cells.stop == count and not periodic[axis]:
            values[along(axis, slice(-1, None))] = 0.0


def _tensor_increment_host(gx, gy, gz, cx, cy, cz, pcx, pcy, pcz, row, t_tensor, bx, by, bz, wrap_x, wrap_y, wrap_z,
                           wcx, wsx, wcy, wsy, wcz, wsz):
    entries = _host_cached((row, t_tensor), ('tensor entries',),
                           lambda: [t_tensor.reshape(-1, 6)[:, column][row] for column in range(6)])
    means = []
    for axis, (own, partner, wrap, cosine, sine) in enumerate(((cx, pcx, wrap_x, wcx, wsx), (cy, pcy, wrap_y, wcy, wsy),
                                                               (cz, pcz, wrap_z, wcz, wsz))):
        mean = own.copy()
        mean[along(axis, slice(1, None))] += own[along(axis, slice(0, -1))]
        if wrap:
            last = along(axis, slice(-1, None))
            mean[along(axis, slice(0, 1))] += cosine * own[last] + sine * partner[last]
        mean *= np.float32(0.5)
        means.append(mean)
    xx, yy, zz, xy, xz, yz = entries
    mx, my, mz = means
    gx[...] = xx * mx + xy * my + xz * mz
    gy[...] = xy * mx + yy * my + yz * mz
    gz[...] = xz * mx + yz * my + zz * mz


def _tensor_spread_host(ex, ey, ez, gx, gy, gz, pgx, pgy, pgz, cx, cy, cz, row, mat, t_ex, t_ey, t_ez, t_sig, fid,
                        t_face, use_face, wlx, wux, wly, wuy, wlz, wuz, i0, j0, k0, bx, by, bz, nx, ny, nz, px, py, pz,
                        wrap_x, wrap_y, wrap_z, dt, scale, wcx, wsx, wcy, wsy, wcz, wsz):
    origin, extents = (int(i0), int(j0), int(k0)), (int(bx), int(by), int(bz))
    box = _box_of(origin, extents)
    shares, periodic, tables = ((wlx, wux), (wly, wuy), (wlz, wuz)), (px, py, pz), (t_ex, t_ey, t_ez)
    wraps = (wrap_x, wrap_y, wrap_z)

    def weights():   # per component (share of the lower cell, of the upper cell, d_f or None), 0 at a PMC grid edge
        result = []
        for comp in range(3):
            cells, n = box[comp], mat.shape[comp]
            lower, upper = (share[cells].reshape(_row_shape(comp)).copy() for share in shares[comp])
            partners = np.arange(cells.start, cells.stop) + 1
            if partners[-1] == n:
                partners[-1] = 0 if periodic[comp] else n - 1
            partner_box = list(box)
            partner_box[comp] = partners
            eps_a, eps_b = tables[comp][mat[box]], tables[comp][mat[tuple(partner_box)]]
            touched = row != 0
            upper_rows = np.zeros(row.shape, dtype=bool)
            upper_rows[along(comp, slice(0, -1))] = touched[along(comp, slice(1, None))]
            if wraps[comp]:
                upper_rows[along(comp, slice(-1, None))] = touched[along(comp, slice(0, 1))]
            mixed = eps_a != eps_b
            if int(use_face):
                mixed = mixed | (fid[box] != 0)
            changed = (touched | upper_rows) & mixed & (eps_a > 0) & (eps_b > 0)
            if cells.stop == n and not periodic[comp]:
                for values in (lower, upper, changed):
                    values[along(comp, slice(-1, None))] = 0
            difference = None
            if changed.any():
                _, cb = _cached_face_coefficients(mat, tables[comp], t_sig, fid, t_face, use_face, comp, origin,
                                                  extents, *shares[comp], periodic[comp], dt)
                difference = np.zeros(row.shape, dtype=np.float32)
                exact = lower / np.where(changed, eps_a, 1) + upper / np.where(changed, eps_b, 1) - cb / scale
                difference[changed] = exact[changed]
            result.append((lower, upper, difference))
        return result
    cached = _host_cached((row, mat, t_ex, t_ey, t_ez, t_sig, fid, t_face, wlx, wux, wly, wuy, wlz, wuz),
                          ('tensor weights', origin, extents, int(use_face), float(dt)), weights)
    for comp, (field, own, partner, increment, wrap, cosine, sine) in enumerate((
            (ex, gx, pgx, cx, wrap_x, wcx, wsx), (ey, gy, pgy, cy, wrap_y, wcy, wsy),
            (ez, gz, pgz, cz, wrap_z, wcz, wsz))):
        lower, upper, difference = cached[comp]
        value = lower * own
        last = along(comp, slice(-1, None))
        value[along(comp, slice(0, -1))] += upper[along(comp, slice(0, -1))] * own[along(comp, slice(1, None))]
        if wrap:
            first = along(comp, slice(0, 1))
            value[last] += upper[last] * (cosine * own[first] + sine * partner[first])
        if difference is not None:
            value += difference * increment
        field[box] += value


tensor_curl_3d = raw_twin('em3d.tensor_curl', cp.RawKernel(_CURL_SOURCE, 'tensor_curl_3d'), _tensor_curl_host)
tensor_increment_3d = raw_twin('em3d.tensor_increment', cp.RawKernel(_INCREMENT_SOURCE, 'tensor_increment_3d'),
                               _tensor_increment_host)
tensor_spread_3d = raw_twin('em3d.tensor_spread', cp.RawKernel(_SPREAD_SOURCE, 'tensor_spread_3d'),
                            _tensor_spread_host)


# field[point] += weight * value on a few faces (the spread weights of a point current, DipoleSource3D)
def _add_points_host(point, weight, value, field):
    np.add.at(field, point, weight * value)


add_points = twin('em3d.tensor_add_points', cp.ElementwiseKernel(
    'int64 point, float32 weight, float32 value', 'raw float32 field', 'field[point] += weight * value',
    'em3d_tensor_add_points'), _add_points_host)


def tensor_values(diagonal, shear) -> np.ndarray:
    """float64 (n, 3, 3) symmetric tensors of (n, 3) diagonals and (n, 3) entries (xy, xz, yz)."""
    diagonal, shear = np.asarray(diagonal, dtype=np.float64), np.asarray(shear, dtype=np.float64)
    tensors = np.zeros((len(diagonal), 3, 3))
    axis = np.arange(3)
    tensors[:, axis, axis] = diagonal
    for column, (i, j) in enumerate(_PAIRS):
        tensors[:, i, j] = tensors[:, j, i] = shear[:, column]
    return tensors


def normal_tilts(tensors) -> np.ndarray:
    """(n, 3) largest |eps_nt| / sqrt(eps_nn eps_tt) of each axis n over the two other axes t (header: r)."""
    axis = np.arange(3)
    diagonal = tensors[:, axis, axis]
    ratios = np.abs(tensors) / np.sqrt(diagonal[:, :, None] * diagonal[:, None, :])
    ratios[:, axis, axis] = 0.0
    return ratios.max(axis=2)


class _BoxReader:
    """A MaterialGrid array on a grid box, read as array[(x slice,)] on the device (a parked array: that part only)."""

    def __init__(self, materials, name, box):
        self.materials, self.name, self.box = materials, name, box

    def __getitem__(self, chunk):
        start = self.box[0].start
        rows = slice(start + chunk[0].start, start + chunk[0].stop)
        return self.materials.device_array(self.name, (rows, *self.box[1:]))


def _chunks(shape):
    per_chunk = max(1, _CHUNK_CELLS // max(shape[1] * shape[2], 1))
    return [(slice(start, min(start + per_chunk, shape[0])),) for start in range(0, shape[0], per_chunk)]


def _tensor_rows_per_axis(engine, names):
    """Per axis a host bool array: which grid rows hold a cell (no conductor) with an off-diagonal entry."""
    xp, materials = engine.xp, engine.domain.materials
    found = [xp.zeros(count, dtype=bool) for count in engine.shape]
    for chunk in _chunks(engine.shape):
        flags = None
        for name in names:
            part = xp.abs(materials.device_array(name, chunk)) > ROUND_OFF_SHEAR
            flags = part if flags is None else flags | part
        flags &= engine.material_id[chunk] != engine.pec_id
        found[0][chunk] = flags.any(axis=(1, 2))
        found[1] |= flags.any(axis=(0, 2))
        found[2] |= flags.any(axis=(0, 1))
    return [np.asarray(to_host(flags)) for flags in found]


class TensorUpdate3D:
    """Off-diagonal E update of one FDTDEngine3D on `box` (the bounding box of the tensor cells and one cell below it
    per axis; the whole axis when it wraps): `row` (uint16 per box cell, 0 = no off-diagonal entry) into `table`
    (float32 T' xx, yy, zz, xy, xz, yz per row) and the scratch F and g per field set (no state from step to step). Made
    by build at every engine.rebuild_materials."""

    def __init__(self, engine, box, row, tensors, smallest, scratch):
        xp = engine.xp
        self.box = box
        self.shape = tuple(cells.stop - cells.start for cells in box)
        self.origin = tuple(cells.start for cells in box)
        self.row = row
        self.tensors = tensors                          # host float64 (rows, 3, 3), row 0 unused (identity)
        self.smallest = smallest                        # host smallest principal permittivity per row
        axis = np.arange(3)
        self.corrections = np.linalg.inv(tensors)       # T' = eps^-1 - diag(1 / eps_ii)
        self.corrections[:, axis, axis] -= 1.0 / tensors[:, axis, axis]
        self.corrections[0] = 0.0
        self.table = xp.asarray(np.stack([self.corrections[:, i, j] for i, j in ((0, 0), (1, 1), (2, 2), *_PAIRS)],
                                         axis=1).ravel().astype(np.float32))
        self.scratch = scratch                          # per field set (three F, three g) float32 box arrays
        self.wraps = tuple(periodic and count == whole for periodic, count, whole
                           in zip(engine.periodic, self.shape, engine.shape))
        self._launch = launch(self.shape)
        self._box_ints = tuple(np.int32(value) for value in (*self.origin, *self.shape))
        self._wrap_ints = tuple(np.int32(flag) for flag in self.wraps)
        self._scale = DTYPE(engine.dt / EPS0)

    # ---- build ----
    @classmethod
    def build(cls, engine, previous=None):
        """The update of the engine's current materials (its index and tables built), None when no cell has an
        off-diagonal entry; `previous`: the last one, whose arrays are used again on a box of its shape. ValueError for
        a model it cannot step (header)."""
        materials = engine.domain.materials
        names = [name for name in SHEAR_ARRAYS if name in materials.property_names()]
        if not names:
            return None
        found = _tensor_rows_per_axis(engine, names)
        if not found[0].any():
            return None
        cls._check_engine(engine)
        cells = tuple(slice(int(np.flatnonzero(rows)[0]), int(np.flatnonzero(rows)[-1]) + 1) for rows in found)
        box = tuple(slice(0, count) if periodic and part.start == 0 else slice(max(part.start - 1, 0), part.stop)
                    for part, count, periodic in zip(cells, engine.shape, engine.periodic))
        shape = tuple(part.stop - part.start for part in box)
        xp = engine.xp
        if previous is not None and previous.shape == shape:
            row, scratch = previous.row, previous.scratch
        else:
            row = xp.zeros(shape, dtype=np.uint16)
            scratch = [tuple([xp.zeros(shape, dtype=DTYPE) for _ in range(3)] for _ in range(2))
                       for _ in range(1 if engine.fields.imag is None else 2)]
        tensors, used = cls._write_rows(engine, names, box, row)
        smallest = np.linalg.eigvalsh(tensors)[:, 0]
        if not np.all(smallest > 0.0):
            worst = int(np.argmin(smallest))
            raise ValueError(f'em_fdtd_3d: a permittivity tensor has a principal value {smallest[worst]:.4g} <= 0 '
                             f'(eps = {tensors[worst].tolist()}): the time domain needs a positive definite tensor; '
                             'check eps_xy, eps_xz, eps_yz against the diagonal')
        update = cls(engine, box, row, tensors, smallest, scratch)
        update._check_neighbours(engine)
        update._check_mirrors(engine, used, found)
        update._check_layers(engine)
        return update

    @staticmethod
    def _check_engine(engine):
        """ValueError for engine modes without a tensor update."""
        what = 'em_fdtd_3d: off-diagonal permittivity (eps_xy, eps_xz, eps_yz)'
        if engine.precision != 'single':
            raise ValueError(f'{what} needs single precision fields, the stepper stores {engine.precision}')
        if engine.polar:
            raise ValueError(f'{what} is not available on a cylindrical (r, phi, z) sector')
        if engine.design_index is not None:
            raise ValueError(f'{what} cannot be combined with a design region: the design rewrites an isotropic '
                             'permittivity and its gradient reads diagonal faces; use em_fdfd_3d on a tetrahedra mesh')

    @staticmethod
    def _write_rows(engine, names, box, row):
        """Fill `row` and return (host (rows, 3, 3) tensors, names with an entry that counts)."""
        xp, materials = engine.xp, engine.domain.materials
        allocated = materials.property_names()
        diagonal = [name if name in allocated else 'eps_r' for name in ('eps_xx', 'eps_yy', 'eps_r')]
        readers = {name: _BoxReader(materials, name, box) for name in dict.fromkeys((*diagonal, *names))}
        chunks = _chunks(row.shape)
        tables, errors, _ = build_material_index(readers, chunks, row, _MAX_ROWS, {})
        for name, error in errors.items():
            if name in names:
                engine.quantisation_errors[name] = error
        host = {name: np.asarray(to_host(values), dtype=np.float64) for name, values in tables.items()}
        zeros = np.zeros(host['eps_r'].size)
        shear = np.stack([host.get(name, zeros) for name in SHEAR_ARRAYS], axis=1)
        turned = np.flatnonzero(np.any(np.abs(shear) > ROUND_OFF_SHEAR, axis=1))
        renumber = np.zeros(zeros.size, dtype=np.uint16)
        renumber[turned] = np.arange(1, turned.size + 1, dtype=np.uint16)
        renumber = xp.asarray(renumber)
        for chunk in chunks:
            grid_rows = slice(box[0].start + chunk[0].start, box[0].start + chunk[0].stop)
            conductor = engine.material_id[(grid_rows, *box[1:])] == engine.pec_id
            row[chunk] = xp.where(conductor, np.uint16(0), renumber[row[chunk]])
        values = tensor_values(np.stack([host[name] for name in diagonal], axis=1)[turned], shear[turned])
        used = tuple(name for column, name in enumerate(SHEAR_ARRAYS)
                     if np.any(np.abs(shear[turned, column]) > ROUND_OFF_SHEAR))
        return np.concatenate((np.eye(3)[None], values)), used

    def _neighbourhood(self, engine):
        """(grid box, bool array on it: tensor cells and the cells sharing a face with one)."""
        xp = engine.xp
        cells = self.row != 0
        grown, inner, rolled = [], [], []
        for part, count, periodic in zip(self.box, engine.shape, engine.periodic):
            wraps = periodic and (part.start == 0 or part.stop == count)
            whole = slice(0, count) if wraps else slice(max(part.start - 1, 0), min(part.stop + 1, count))
            grown.append(whole)
            inner.append(slice(part.start - whole.start, part.stop - whole.start))
            rolled.append(wraps)
        own = xp.zeros(tuple(part.stop - part.start for part in grown), dtype=bool)
        own[tuple(inner)] = cells
        near = own.copy()
        for axis, wraps in enumerate(rolled):
            first, last = along(axis, slice(0, 1)), along(axis, slice(-1, None))
            ahead, behind = along(axis, slice(1, None)), along(axis, slice(0, -1))
            near[ahead] |= own[behind]
            near[behind] |= own[ahead]
            if wraps:
                near[first] |= own[last]
                near[last] |= own[first]
        return tuple(grown), near

    def _check_neighbours(self, engine):
        """ValueError for conductivity or a dispersion pole in a tensor cell or a cell sharing a face with one."""
        advice = ('; em_fdtd_3d steps a turned crystal without loss only: keep one cell of a lossless material with a '
                  'diagonal permittivity between them, make a metal a pec_domain, or use em_fdfd_3d on a tetrahedra '
                  'mesh')
        grid_box, near = self._neighbourhood(engine)
        if bool((near & (engine.table_sigma[engine.material_id[grid_box]] > 0)).any()):
            raise ValueError('em_fdtd_3d: a conducting material (sigma_e) lies in or touches cells with off-diagonal '
                             f'permittivity{advice}')
        if any(self._overlaps(grid_box, near, region.window, region.mask) for region in engine.pole_regions):
            raise ValueError('em_fdtd_3d: a dispersive material (Drude / Lorentz poles) lies in or touches cells '
                             f'with off-diagonal permittivity{advice}')

    def touches(self, engine, window, mask) -> bool:
        """Whether a cell of the bool mask cropped to window is a tensor cell or shares a face with one (host sync)."""
        return self._overlaps(*self._neighbourhood(engine), window, mask)

    @staticmethod
    def _overlaps(grid_box, near, window, mask) -> bool:
        overlap = [slice(max(part.start, cells.start), min(part.stop, cells.stop))
                   for part, cells in zip(grid_box, window)]
        if any(part.stop <= part.start for part in overlap):
            return False
        own, other = (values[tuple(slice(part.start - cells.start, part.stop - cells.start)
                                   for part, cells in zip(overlap, box))]
                      for values, box in ((near, grid_box), (mask, window)))
        return bool((own & other).any())

    @staticmethod
    def _check_mirrors(engine, used, found):
        """A mirror face the tensor does not keep: ValueError when the crystal reaches it (the ghost cells hold the
        drawn crystal, not its image), else the overridable refusal of the tetrahedral solve."""
        faces = face_types_of(engine.config)
        refusal = mirror_refusal(used, faces)
        if refusal is None:
            return
        broken = broken_mirrors(used, faces)
        window = engine.domain.physical_window()
        for axis, _, ghost, inner, _ in mirror_planes(engine.config, window):
            face = f"{AXES[axis]}_{'lo' if ghost < inner else 'hi'}"
            if face in broken and (found[axis][ghost] or found[axis][inner]):
                raise ValueError(f'em_fdtd_3d: {refusal[0]}')
        model_check_of(engine.domain).refuse(f'em_fdtd_3d: {refusal[0]}', refusal[1], key='tensor mirror')

    def _check_layers(self, engine):
        """model_check refusal of a crystal in an absorbing layer beyond PML_TILT_LIMIT (header)."""
        tilts = normal_tilts(self.tensors)
        for layer in engine.cpml:
            steep = tilts[:, layer.axis] > PML_TILT_LIMIT
            if layer.kind != 'e' or not steep.any():
                continue
            rows = np.asarray(to_host(layer.row_map))[self.box[layer.axis]] >= 0
            if not rows.any():
                continue
            xp = engine.xp
            if bool(xp.asarray(steep)[self.row[along(layer.axis, xp.asarray(np.flatnonzero(rows)))]].any()):
                axis = AXES[layer.axis]
                model_check_of(engine.domain).refuse(
                    f'em_fdtd_3d: a strongly birefringent crystal reaches the absorbing layer normal to {axis} at an '
                    f'angle (|eps_{axis}t| / sqrt(eps_{axis}{axis} eps_tt) = {tilts[:, layer.axis].max():.3g} > '
                    f'{PML_TILT_LIMIT}): waves leaving near grazing gain amplitude in such a layer; end the crystal '
                    'before the layer, or turn it so that a principal axis is normal to the layer',
                    'waves that enter the layer near grazing are amplified on the way in and may come back at the '
                    'edges and corners of the layer; check that the field decays after the pulse',
                    key=('tensor layer', axis))

    # ---- stepping ----
    def step(self, engine, sets, face_args):
        """Add the off-diagonal part to the E of every field set right after its Yee + CPML update (engine3d
        _e_updates: sets = (fields, partner, CPML arguments, (h wrap, e wrap))): fixed arguments only."""
        grid, block = self._launch
        for (fields, partner, cpml_args, (_, e_wrap)), (curls, _) in zip(sets, self.scratch):
            tensor_curl_3d(grid, block, (
                *curls, fields.hx, fields.hy, fields.hz, partner.hx, partner.hy, partner.hz, *engine.inv_e,
                *self._box_ints, *engine._ints, *engine._periodic_ints, self._scale, *e_wrap, *cpml_args['e']))
        self.spread(engine, [(fields.ex, fields.ey, fields.ez) for fields, _, _, _ in sets],
                    [wraps for _, _, _, wraps in sets], face_args)

    def spread(self, engine, targets, wraps, face_args):
        """targets (per field set three full-grid E arrays) += (Xi - diag(1 / eps_f)) F of the F in scratch; wraps =
        engine._wrap_args per set."""
        grid, block = self._launch
        for index, (_, e_wrap) in enumerate(wraps):
            curls, increments = self.scratch[index]
            partner = self.scratch[len(wraps) - 1 - index][0]
            tensor_increment_3d(grid, block, (*increments, *curls, *partner, self.row, self.table, *self._box_ints[3:],
                                              *self._wrap_ints, *e_wrap))
        for index, ((h_wrap, _), target) in enumerate(zip(wraps, targets)):
            curls, increments = self.scratch[index]
            partner = self.scratch[len(wraps) - 1 - index][1]
            tensor_spread_3d(grid, block, (
                *target, *increments, *partner, *curls, self.row, engine.material_id, engine.table_eps_x,
                engine.table_eps_y, engine.table_eps_z, engine.table_sigma, *face_args, *engine.shares[0],
                *engine.shares[1], *engine.shares[2], *self._box_ints, *engine._ints, *engine._periodic_ints,
                *self._wrap_ints, engine._dt32, self._scale, *h_wrap))

    # ---- readers ----
    def stability_margin(self, engine) -> float:
        """min over the tensor cells of (smallest principal permittivity) x mu_r (one device pass, a host sync)."""
        xp = engine.xp
        smallest = xp.asarray(self.smallest.astype(np.float32))[self.row]
        return float(xp.where(self.row != 0, smallest * engine.table_mu[engine.material_id[self.box]], np.inf).min())

    def reaches(self, grid_box) -> bool:
        """Whether a tensor cell lies in grid_box (per axis (start, stop) cells or None = all; a host sync)."""
        parts = []
        for part, limits in zip(self.box, grid_box):
            start, stop = (part.start, part.stop) if limits is None else limits
            start, stop = max(int(start), part.start), min(int(stop), part.stop)
            if start >= stop:
                return False
            parts.append(slice(start - part.start, stop - part.start))
        return bool((self.row[tuple(parts)] != 0).any())

    def _correction_at(self, cell):
        """T' (3, 3) of a grid cell, None without off-diagonal entries (a host sync)."""
        local = tuple(index - start for index, start in zip(cell, self.origin))
        if any(not 0 <= index < count for index, count in zip(local, self.shape)):
            return None
        row = int(self.row[local])
        return self.corrections[row] if row else None

    def column(self, engine, axis, cell) -> dict:
        """{(component axis, cell): complex weight} of (Xi - diag(1 / eps_f)) F for F = 1 on the one E face of component
        `axis` at `cell` in the real field set: the real part adds to the real set, the imaginary part to the imaginary
        one (Bloch phase). Up to 11 faces; {} away from tensor cells."""
        counts, periodic = engine.shape, engine.periodic
        phases = [complex(np.exp(1j * float(angle))) for angle in engine.bloch_angles]   # lower wrap e^{+j k L}
        shares = [[np.asarray(to_host(share), dtype=np.float64) for share in pair] for pair in engine.shares]
        if cell[axis] + 1 == counts[axis] and not periodic[axis]:
            return {}
        cell = tuple(int(index) for index in cell)
        upper = list(cell)
        wrapped = cell[axis] + 1 == counts[axis]
        upper[axis] = 0 if wrapped else cell[axis] + 1
        weights, touched = {}, False

        def add(component, at, value):
            weights[component, at] = weights.get((component, at), 0.0) + value
        for owner, factor in ((cell, 1.0), (tuple(upper), phases[axis] if wrapped else 1.0)):
            correction = self._correction_at(owner)
            if correction is None:
                continue
            touched = True
            for component in range(3):
                value = 0.5 * factor * correction[component, axis]
                index, count = owner[component], counts[component]
                if index + 1 < count or periodic[component]:   # the owner's hi face
                    add(component, owner, value * shares[component][0][index])
                if index > 0 or periodic[component]:           # its lo face = the hi face of the cell below
                    below = list(owner)
                    below[component] = index - 1 if index > 0 else count - 1
                    phase = 1.0 if index > 0 else np.conj(phases[component])
                    add(component, tuple(below), value * phase * shares[component][1][below[component]])
        if touched:
            add(axis, cell, self._face_change(engine, axis, cell, tuple(upper), shares[axis]))
        return weights

    def _face_change(self, engine, axis, lower, upper, shares) -> float:
        """d_f of the header of the face between two cells (host syncs)."""
        table = (engine.table_eps_x, engine.table_eps_y, engine.table_eps_z)[axis]
        eps_a, eps_b = (float(table[int(engine.material_id[at])]) for at in (lower, upper))
        if min(eps_a, eps_b) <= 0.0:
            return 0.0
        cb = engine.xp.zeros(1, dtype=DTYPE)
        engine.face_cb_into(cb, axis, lower, (1, 1, 1))
        index = lower[axis]
        return shares[0][index] / eps_a + shares[1][index] / eps_b - float(cb[0]) * EPS0 / engine.dt


def refuse_tensor_faces(physics) -> None:
    """model_check refusals of the sources and monitors of an EMPhysics3D whose waves know diagonal media only and whose
    planes touch a tensor cell: plane-wave boxes, mode / beam sources, mode monitors, far-field surfaces (and what lies
    outside them)."""
    engine = physics.engine
    tensor = engine.tensor_update
    if tensor is None:
        return
    check = model_check_of(physics.domain)

    def refuse(what):
        check.refuse(f'{what} touches a material with off-diagonal permittivity (a crystal turned against the axes), '
                     f'but it knows diagonal media only; {_FACE_ADVICE}', _TENSOR_FACE_CONSEQUENCE,
                     key=('tensor face', what))

    def layer_box(axis, first, stop, others=None):
        box = [None, None, None] if others is None else list(others)
        box[axis] = (first, stop)
        return box

    for source in physics.sources:
        bounds = getattr(source, 'bounds', None)
        if bounds is not None:   # tfsf3d.PlaneWaveSource3D: total-field cells [lo, hi) per axis
            spans = [None if None in pair else (pair[0] - 1, pair[1] + 1) for pair in bounds]
            if any(tensor.reaches(layer_box(axis, edge - 1, edge + 1, spans))
                   for axis, pair in enumerate(bounds) for edge in pair if edge is not None):
                refuse('the box of a plane wave source')
        elif hasattr(source, 'h_layer'):   # mode_ports3d.ModeSource3D, gaussian_beam3d.BeamSource3D
            first = min(source.cell, source.h_layer)
            if tensor.reaches(_port_box(source, first, first + 2)):
                refuse(f'the plane of the {source.label}')
    for monitor in physics.monitors:
        if hasattr(monitor, 'mode_number'):   # mode_ports3d.ModeMonitor3D
            if tensor.reaches(_port_box(monitor, monitor.edge - 1, monitor.edge + 1)):
                refuse(f'the plane of the {monitor.label}')
    for box, mirrors in physics.far_field_surfaces:   # everything from one cell inside its faces outward
        for outward, plane in box.faces:
            axis, edge = plane.normal_axis, plane.edge
            first, stop = (edge - 1, engine.shape[axis]) if outward > 0 else (0, edge + 1)
            if (axis, edge) not in mirrors and tensor.reaches(layer_box(axis, first, stop)):
                refuse('the surface of a far field or the medium outside it')
                break


def _port_box(port, first, stop):
    """reaches() box of the cell layers [first, stop) of a port plane, on its transverse span where it has one."""
    box = [None, None, None]
    box[port.normal_axis] = (first, stop)
    span = getattr(port, 'span', None)
    if span is not None:
        for local, (start, end, _, _) in enumerate(span):
            box[(port.normal_axis + 1 + local) % 3] = (start, end)
    return box


def tensor_box_cells(bounds, shape, periodic) -> int:
    """Cells of the TensorUpdate3D box of materials with inclusive cell bounds [((first, last) per axis), ...] (memory
    estimate); the whole grid when a bound is unknown."""
    if any(len(box) != 3 for box in bounds):
        return math.prod(shape)
    cells = 1
    for axis, (count, wraps) in enumerate(zip(shape, periodic)):
        first, last = min(box[axis][0] for box in bounds), max(box[axis][1] for box in bounds)
        cells *= count if wraps and first == 0 else last - max(first - 1, 0) + 1
    return cells
