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
# Coupled entries (FDTDEngine3D.coupled_shear: the shear part of solid_em_strain_optic_3d) are small changes d eps_ij
# of a medium drawn with a diagonal permittivity, |d eps_ij| / sqrt(eps_ii eps_jj) = r ~ 1e-4 .. 1e-3. They differ from
# a drawn crystal in five points:
# - r <= COUPLED_ROUND_OFF counts as 0 (two degenerate polarisations then exchange less than ~k0 n r L / 2 of their
#   amplitude: 1 % over 100 um at n = 3.5 and 1.55 um); no cell above it: no update, the diagonal run bit for bit.
# - d_f stays 0 on the faces only they touch: the face average (or subpixel value) of the diagonal update is kept, else
#   the smallest strain would change every interface of the solid by the difference of two averages, a grid error far
#   above the strain effect. Xi stays symmetric. With r' = the largest |eigenvalue| of sqrt(eps_ii) T'_ij sqrt(eps_jj),
#   |<D, V (Xi - diag(1 / eps_f)) D>| <= max r' x sum_f V_f D_f^2 (wl / eps_a + wu / eps_b), so the largest eigenvalue
#   is at most max_c (1 + r'_c) / eps_c (smallest diagonal entry eps_c), and Xi is positive definite while r' <
#   (harmonic / arithmetic mean of eps at every face), 0.22 at a contrast of 16: COUPLED_SHEAR_LIMIT refuses above.
# - T' is built from the reference n0^2 of the index slots, not from the strained diagonal (error: shear x diagonal
#   change, second order), so the uint16 rows are spent on the three shear arrays alone (material_index3d re-quantises
#   them; the largest deviation is in quantisation_errors).
# - in conducting, dispersive, nonlinear and gain cells and in the cells sharing a face with one they count as 0
#   (uncoupled_cells; the coupling judges how much of the change that leaves out).
# - at a mirror plane the strain is mirrored with the structure: d eps_ij with one index along the normal n changes
#   sign, so g_n is even across an antisymmetric plane and the plane's face takes the inner cell's g_n for both halves
#   (its E_n is 0 on a symmetric plane). Ghost cells hold none. A drawn crystal is judged by _check_mirrors as before.
# Not combined (refused, reasons in the messages): conductivity (one that the single-precision update keeps:
# engine.table_conducts) and dispersion poles in or beside a tensor cell, design
# regions, conformal conductors, half_storage fields, cylindrical sectors, mirror planes the tensor does not keep;
# sources, port planes and far-field surfaces of diagonal media (overridable).
import math

import numpy as np

from ...core.backend import cp, to_host
from ...core.constants import DTYPE, EPS0
from ...core.half_storage import storage_preamble
from ...core.kernels import raw_twin, twin
from ...core.model_check import model_check_of
from ..em.index_reference import REFERENCE_INDEX_ARRAYS
from .boundaries3d import AXES, along, mirror_planes
from .fem_tensor3d import COUPLED_FACE_LIMIT, SHEAR_ARRAYS, broken_mirrors, face_types_of, mirror_refusal
from .kernels3d import (_CPML_E_ROWS, _PREAMBLE, _WRAP_LOAD, _box_of, _cached_face_coefficients, _cpml_axes,
                        _host_cached, _row_shape, launch)
from .material_index3d import build_material_index

ROUND_OFF_SHEAR = 1e-6      # |eps_ij| up to this is round-off of a turn by 90 degrees (float32 resolves ~1e-7 eps)
COUPLED_ROUND_OFF = 1e-5    # |d eps_ij| / sqrt(eps_ii eps_jj) of a coupled change up to which it counts as 0 (header)
COUPLED_SHEAR_LIMIT = 0.1   # the same ratio above which a coupled change is refused (header: definiteness)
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

# E += wl g(lower cell) + wu g(upper cell) + d_f F on the box faces touching a tensor cell (dt, scale = dt / eps0); d_f
# only beside rows 1 .. n_drawn (the drawn crystals); im l / h x, y, z: face index of the antisymmetric mirror planes
# (-1 without)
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
    int wrap_x, int wrap_y, int wrap_z, int n_drawn, int imlx, int imhx, int imly, int imhy, int imlz, int imhz,
    float dt, float scale, float wcx, float wsx, float wcy, float wsy, float wcz, float wsz)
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
    int image_lo[3] = {imlx, imly, imlz}, image_hi[3] = {imhx, imhy, imhz};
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
        float share_l = wl[c][at[c]], share_u = wu[c][at[c]], g_lower = g[c][b];
        if (at[c] == image_lo[c]) g_lower = g_upper;        // antisymmetric plane: the ghost cell is the image
        else if (at[c] == image_hi[c]) g_upper = g_lower;
        float value = share_l * g_lower + share_u * g_upper;
        bool drawn = (lower && lower <= n_drawn) || (upper && upper <= n_drawn);
        idx_t partner = idx + hi_offset(at[c], n[c], periodic[c], stride[c]);
        float eps_a = t_eps[c][mat[idx]], eps_b = t_eps[c][mat[partner]];
        if (drawn && eps_a > 0.0f && eps_b > 0.0f && (eps_a != eps_b || (use_face && fid[idx]))) {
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
                        wrap_x, wrap_y, wrap_z, n_drawn, imlx, imhx, imly, imhy, imlz, imhz, dt, scale, wcx, wsx, wcy,
                        wsy, wcz, wsz):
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
            touched = (row != 0) & (row <= n_drawn)   # d_f: the drawn crystals only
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
                          ('tensor weights', origin, extents, int(use_face), float(dt), int(n_drawn)), weights)
    images = ((int(imlx), int(imhx)), (int(imly), int(imhy)), (int(imlz), int(imhz)))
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
        for image, inner_offset in zip(images[comp], (1, 0)):   # antisymmetric planes: both halves from the inner cell
            plane, inner = image - origin[comp], image - origin[comp] + inner_offset
            if image >= 0 and 0 <= plane < extents[comp] and 0 <= inner < extents[comp]:
                face = along(comp, slice(plane, plane + 1))
                value[face] = (lower[face] + upper[face]) * own[along(comp, slice(inner, inner + 1))]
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
    if not names:
        return [np.zeros(count, dtype=bool) for count in engine.shape]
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


def uncoupled_cells(engine):
    """Full-grid bool array of the cells whose coupled shear counts as 0 (header): conducting, dispersive, nonlinear or
    gain cells and every cell sharing a face with one; None without any (a host sync)."""
    xp = engine.xp
    held = xp.zeros(engine.shape, dtype=bool)
    if bool(engine.table_conducts.any()):
        for chunk in _chunks(engine.shape):
            held[chunk] = engine.table_conducts[engine.material_id[chunk]]
    regions = [(region.window, region.mask) for region in engine.pole_regions]
    if engine.nonlinear is not None:
        regions += [(window, mask) for window, mask, _ in engine.nonlinear.regions]
    regions += [(medium.region.window, medium.region.mask) for medium in engine.gain_media]
    for window, mask in regions:
        held[window] |= mask
    if not bool(held.any()):
        return None
    near = held.copy()
    for axis, periodic in enumerate(engine.periodic):
        ahead, behind = along(axis, slice(1, None)), along(axis, slice(0, -1))
        near[ahead] |= held[behind]
        near[behind] |= held[ahead]
        if periodic:
            first, last = along(axis, slice(0, 1)), along(axis, slice(-1, None))
            near[first] |= held[last]
            near[last] |= held[first]
    return near


def _coupled_cells(engine):
    """Full-grid bool array of the cells whose coupled shear counts (header), None without any; ValueError above
    COUPLED_SHEAR_LIMIT."""
    xp, materials = engine.xp, engine.domain.materials
    cells = xp.zeros(engine.shape, dtype=bool)
    diagonal = _diagonal_names(materials)
    largest = 0.0
    for chunk in _chunks(engine.shape):
        squared = None
        for name, (i, j) in zip(SHEAR_ARRAYS, _PAIRS):
            if name not in engine.coupled_shear:
                continue
            ratio = xp.square(engine.coupled_shear[name][chunk])
            ratio /= materials.device_array(diagonal[i], chunk) * materials.device_array(diagonal[j], chunk)
            squared = ratio if squared is None else xp.maximum(squared, ratio)
        cells[chunk] = (squared > COUPLED_ROUND_OFF ** 2) & (engine.material_id[chunk] != engine.pec_id)
        largest = max(largest, float(squared.max()))
    if not largest <= COUPLED_SHEAR_LIMIT ** 2:   # NaN too
        raise ValueError('em_fdtd_3d: a coupled change of the off-diagonal permittivity reaches '
                         f'{math.sqrt(largest):.3g} of the diagonal (limit {COUPLED_SHEAR_LIMIT:g}): '
                         'the strain-optic law is a small change of the index; check the load, '
                         'the stiffness and the photoelastic coefficients')
    for axis, _, ghost, _, _ in mirror_planes(engine.config, engine.domain.physical_window()):
        cells[along(axis, slice(ghost, ghost + 1))] = False
    if not bool(cells.any()):
        return None
    apart = uncoupled_cells(engine)
    if apart is not None:
        cells &= ~apart
        if not bool(cells.any()):
            return None
    return cells


def _diagonal_names(materials):
    """The arrays of eps_xx, eps_yy, eps_zz of a MaterialGrid."""
    allocated = materials.property_names()
    return [name if name in allocated else 'eps_r' for name in ('eps_xx', 'eps_yy', 'eps_r')]


class _CellReader:
    """An array read as array[(x slice,)] through a function of that chunk (material_index3d inputs)."""

    def __init__(self, read):
        self.read = read

    def __getitem__(self, chunk):
        return self.read(chunk)


class TensorUpdate3D:
    """Off-diagonal E update of one FDTDEngine3D on `box` (the bounding box of the tensor cells and one cell below it
    per axis; the whole axis when it wraps): `row` (uint16 per box cell, 0 = no off-diagonal entry) into `table`
    (float32 T' xx, yy, zz, xy, xz, yz per row) and the scratch F and g per field set (no state from step to step). Made
    by build at every engine.rebuild_materials. Rows 1 .. n_drawn are the materials' own tensors, the later ones coupled
    changes (header)."""

    def __init__(self, engine, box, row, tensors, smallest, scratch, n_drawn):
        xp = engine.xp
        self.n_drawn = int(n_drawn)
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
        images = [-1] * 6   # per axis (lo, hi) the face index of an antisymmetric mirror plane
        for axis, kind, ghost, inner, plane_face in mirror_planes(engine.config, engine.domain.physical_window()):
            if kind == 'antisymmetric':
                images[2 * axis + (0 if ghost < inner else 1)] = plane_face
        self._images = tuple(images)
        self._kind_ints = tuple(np.int32(value) for value in (self.n_drawn, *images))

    # ---- build ----
    @classmethod
    def build(cls, engine, previous=None):
        """The update of the engine's current materials (its index and tables built), None when no cell has an
        off-diagonal entry; `previous`: the last one, whose arrays are used again on a box of its shape. ValueError for
        a model it cannot step (header)."""
        materials = engine.domain.materials
        names = [name for name in SHEAR_ARRAYS if name in materials.property_names()]
        shifted = _coupled_cells(engine) if engine.coupled_shear else None
        found = _tensor_rows_per_axis(engine, names)
        if not found[0].any() and shifted is None:
            return None
        cls._check_engine(engine)
        extent = found
        if shifted is not None:
            extent = [rows | np.asarray(to_host(shifted.any(axis=tuple(other for other in range(3) if other != axis))))
                      for axis, rows in enumerate(found)]
        cells = tuple(slice(int(np.flatnonzero(rows)[0]), int(np.flatnonzero(rows)[-1]) + 1) for rows in extent)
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
        if shifted is None:
            tensors, used = cls._write_rows(engine, names, box, row)
            n_drawn = len(tensors) - 1
        else:
            tensors, used, n_drawn = cls._write_coupled_rows(engine, names, box, row, shifted)
        smallest = np.linalg.eigvalsh(tensors)[:, 0]
        if not np.all(smallest > 0.0):
            worst = int(np.argmin(smallest))
            raise ValueError(f'em_fdtd_3d: a permittivity tensor has a principal value {smallest[worst]:.4g} <= 0 '
                             f'(eps = {tensors[worst].tolist()}): the time domain needs a positive definite tensor; '
                             'check eps_xy, eps_xz, eps_yz against the diagonal')
        update = cls(engine, box, row, tensors, smallest, scratch, n_drawn)
        if n_drawn < len(tensors) - 1:   # header: 1 / smallest bounds the operator of a coupled cell
            axis = np.arange(3)
            root = np.sqrt(tensors[n_drawn + 1:, axis, axis])
            scaled = root[:, :, None] * update.corrections[n_drawn + 1:] * root[:, None, :]
            spread = np.abs(np.linalg.eigvalsh(scaled)).max(axis=1)
            smallest[n_drawn + 1:] = root.min(axis=1) ** 2 / (1.0 + spread)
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

    @staticmethod
    def _write_coupled_rows(engine, names, box, row, shifted):
        """_write_rows of a model with coupled changes in the cells `shifted` (full-grid bool): (tensors, names the
        drawn crystals use, number of drawn rows); the drawn crystals' rows come first."""
        xp, materials = engine.xp, engine.domain.materials
        allocated = materials.property_names()
        coupled = engine.coupled_shear

        def grid(chunk):
            return (slice(box[0].start + chunk[0].start, box[0].start + chunk[0].stop), *box[1:])
        chunks = _chunks(row.shape)
        kinds = xp.zeros(row.shape, dtype=np.uint8)   # 0 diagonal, 1 a drawn crystal, 2 a coupled change alone
        for chunk in chunks:
            cells = grid(chunk)
            kinds[chunk] = shifted[cells].astype(np.uint8) * np.uint8(2)
            if names:
                drawn = xp.zeros(kinds[chunk].shape, dtype=bool)
                for name in names:
                    drawn |= xp.abs(materials.device_array(name, cells)) > ROUND_OFF_SHEAR
                drawn &= engine.material_id[cells] != engine.pec_id
                kinds[chunk] = xp.where(drawn, np.uint8(1), kinds[chunk])

        def diagonal(name):   # n0^2 where a coupled change comes in: its error is second order (header)
            reference = REFERENCE_INDEX_ARRAYS[name]

            def read(chunk):
                cells = grid(chunk)
                values = materials.device_array(name, cells)
                if reference in allocated:
                    values = xp.where(shifted[cells], xp.square(getattr(materials, reference)[cells]), values)
                return xp.where(kinds[chunk] != 0, values, DTYPE(1.0))
            return read

        def shear(name):
            def read(chunk):
                cells = grid(chunk)
                values = xp.zeros(kinds[chunk].shape, dtype=DTYPE)
                if name in names:
                    values += materials.device_array(name, cells)
                if name in coupled:
                    values += xp.where(shifted[cells], coupled[name][cells], DTYPE(0.0))
                return xp.where(kinds[chunk] != 0, values, DTYPE(0.0))
            return read
        diagonals = _diagonal_names(materials)
        entries = [name for name in SHEAR_ARRAYS if name in names or name in coupled]
        readers = {'kind': _CellReader(lambda chunk: kinds[chunk].astype(DTYPE)),
                   **{name: _CellReader(diagonal(name)) for name in dict.fromkeys(diagonals)},
                   **{name: _CellReader(shear(name)) for name in entries}}
        tables, errors, _ = build_material_index(readers, chunks, row, _MAX_ROWS, {})
        engine.quantisation_errors.update({f'{name} (with the strain-optic change)': error
                                           for name, error in errors.items() if name in entries})
        host = {name: np.asarray(to_host(values), dtype=np.float64) for name, values in tables.items()}
        kind = np.rint(host['kind']).astype(np.int64)
        order = np.concatenate((np.flatnonzero(kind == 1), np.flatnonzero(kind == 2)))
        n_drawn = int(np.count_nonzero(kind == 1))
        renumber = np.zeros(kind.size, dtype=np.uint16)
        renumber[order] = np.arange(1, order.size + 1, dtype=np.uint16)
        renumber = xp.asarray(renumber)
        for chunk in chunks:
            row[chunk] = renumber[row[chunk]]
        zeros = np.zeros(kind.size)
        shears = np.stack([host.get(name, zeros) for name in SHEAR_ARRAYS], axis=1)[order]
        values = tensor_values(np.stack([host[name] for name in diagonals], axis=1)[order], shears)
        used = tuple(name for column, name in enumerate(SHEAR_ARRAYS)
                     if name in names and np.any(np.abs(shears[:n_drawn, column]) > ROUND_OFF_SHEAR))
        return np.concatenate((np.eye(3)[None], values)), used, n_drawn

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
        if bool((near & engine.table_conducts[engine.material_id[grid_box]]).any()):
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
                *self._wrap_ints, *self._kind_ints, engine._dt32, self._scale, *h_wrap))

    # ---- readers ----
    def stability_margin(self, engine) -> float:
        """min over the tensor cells of (smallest principal permittivity) x mu_r (one device pass, a host sync)."""
        xp = engine.xp
        smallest = xp.asarray(self.smallest.astype(np.float32))[self.row]
        return float(xp.where(self.row != 0, smallest * engine.table_mu[engine.material_id[self.box]], np.inf).min())

    def reached_rows(self, grid_box) -> np.ndarray:
        """Host rows (ascending, without 0) of the tensor cells in grid_box (per axis (start, stop) cells or None = all;
        a host sync)."""
        parts = []
        for part, limits in zip(self.box, grid_box):
            start, stop = (part.start, part.stop) if limits is None else limits
            start, stop = max(int(start), part.start), min(int(stop), part.stop)
            if start >= stop:
                return np.zeros(0, dtype=np.int64)
            parts.append(slice(start - part.start, stop - part.start))
        rows = np.unique(np.asarray(to_host(self.row[tuple(parts)])))
        return rows[rows != 0].astype(np.int64)

    def reaches(self, grid_box) -> bool:
        """Whether a cell of a drawn crystal lies in grid_box (reached_rows)."""
        return bool((self.reached_rows(grid_box) <= self.n_drawn).any())

    def turned_in_plane(self, rows, axis) -> bool:
        """Whether the tensors of `rows` have no off-diagonal entry between `axis` and another axis (a crystal turned in
        the plane normal to it: one principal axis along `axis`)."""
        others = [other for other in range(3) if other != axis]
        return bool(np.all(np.abs(self.tensors[rows][:, others, axis]) <= ROUND_OFF_SHEAR))

    def layer_coupling(self, engine, normal_axis, layer, span=None, reverse_bloch=False):
        """(N, largest principal permittivity) of the drawn crystals in cell layer `layer`, None without any there: host
        scipy CSR over the E faces [u; v] of the layer (flat cells in port order (u, v) = the axes after normal_axis) of
        Xi - diag(1 / eps_f) (relative, without dt / eps0): the same shares, half sums, d_f, grid edges and wraps as the
        kernels, so a port mode solved with it is an eigenmode of the stepped grid. Exact for crystals with a principal
        axis along the normal (turned_in_plane): then nothing couples to E_normal or to the next layer. span
        (mode_ports3d.port_span): those cells alone, a cut axis not periodic; reverse_bloch: at the opposite transverse
        Bloch k. Coupled changes are left out (refuse_tensor_faces warns)."""
        import scipy.sparse
        axes = ((normal_axis + 1) % 3, (normal_axis + 2) % 3)
        local = int(layer) - self.origin[normal_axis]
        if not 0 <= local < self.shape[normal_axis]:
            return None
        starts, counts, periodic = [], [], []
        for number, axis in enumerate(axes):
            start, stop, cut_lo, cut_hi = (0, engine.shape[axis], False, False) if span is None else span[number]
            starts.append(int(start))
            counts.append(int(stop) - int(start))
            periodic.append(bool(engine.periodic[axis]) and not (cut_lo or cut_hi))
        plane = np.asarray(to_host(self.row[along(normal_axis, local)])).astype(np.int64)
        plane = plane.T if normal_axis == 1 else plane
        rows = np.zeros(tuple(engine.shape[axis] for axis in axes), dtype=np.int64)
        rows[tuple(self.box[axis] for axis in axes)] = np.where(plane <= self.n_drawn, plane, 0)
        rows = rows[tuple(slice(start, start + count) for start, count in zip(starts, counts))]
        cells = np.stack(np.nonzero(rows))
        if not cells.size:
            return None
        used = rows[tuple(cells)]
        size = counts[0] * counts[1]
        sides = []   # (component, face numbers, face exists, share of the cell at the face, phase of the face value)
        for number, axis in enumerate(axes):
            angle = float(engine.bloch_angles[axis]) * (-1.0 if reverse_bloch else 1.0) if periodic[number] else 0.0
            for lower in (False, True):   # the hi face of the cell, its lo face (the hi face of the cell below)
                index = cells[number] - int(lower)
                wraps = index < 0
                exists = (~wraps if lower else index + 1 < counts[number]) | periodic[number]
                index = np.where(wraps, counts[number] - 1, index)
                face = [cells[0], cells[1]]
                face[number] = index
                share = np.asarray(to_host(engine.shares[axis][int(lower)]), dtype=np.float64)[starts[number] + index]
                sides.append((number, number * size + face[0] * counts[1] + face[1], exists, share,
                              np.where(wraps, np.exp(1j * angle), 1.0)))
        entries, targets, sources = [], [], []
        for target, target_face, target_exists, share, target_phase in sides:
            for source, source_face, source_exists, _, source_phase in sides:
                kept = target_exists & source_exists
                values = 0.5 * share * self.corrections[used, axes[target], axes[source]]
                entries.append((values * np.conj(target_phase) * source_phase)[kept])
                targets.append(target_face[kept])
                sources.append(source_face[kept])
        for number, axis in enumerate(axes):
            change = self._layer_face_change(engine, axis, normal_axis, layer, rows, starts, counts, periodic[number])
            faces = np.flatnonzero(change)
            entries.append(change.ravel()[faces].astype(np.complex128))
            targets.append(number * size + faces)
            sources.append(number * size + faces)
        entries = np.concatenate(entries)
        if not np.any(entries.imag):
            entries = entries.real
        coupling = scipy.sparse.csr_matrix((entries, (np.concatenate(targets), np.concatenate(sources))),
                                           shape=(2 * size, 2 * size))   # equal places add up
        coupling.eliminate_zeros()
        return coupling, float(np.linalg.eigvalsh(self.tensors[np.unique(used)]).max())

    def _layer_face_change(self, engine, axis, normal_axis, layer, rows, starts, counts, periodic):
        """Host float64 d_f of the header on the hi faces normal to `axis` (a transverse one) of a cell layer: (n_u,
        n_v) in port order for the `rows` of layer_coupling (0 away from the crystals)."""
        xp = engine.xp
        axes = ((normal_axis + 1) % 3, (normal_axis + 2) % 3)
        number = axes.index(axis)
        origin, extents = [0, 0, 0], [1, 1, 1]
        origin[normal_axis] = int(layer)
        for transverse, start, count in zip(axes, starts, counts):
            origin[transverse], extents[transverse] = start, count
        cb = xp.empty(extents, dtype=DTYPE)
        engine.face_cb_into(cb, axis, origin, extents)
        ids = engine.material_id[tuple(slice(start, start + count) for start, count in zip(origin, extents))]
        eps = (engine.table_eps_x, engine.table_eps_y, engine.table_eps_z)[axis][ids]
        cb, eps = (np.asarray(to_host(values), dtype=np.float64).squeeze(normal_axis) for values in (cb, eps))
        if normal_axis == 1:
            cb, eps = cb.T, eps.T
        upper = np.minimum(np.arange(counts[number]) + 1, counts[number] - 1)
        if periodic:
            upper[-1] = 0
        eps_b, rows_b = np.take(eps, upper, axis=number), np.take(rows, upper, axis=number)
        lower_share, upper_share = (
            np.asarray(to_host(share), dtype=np.float64)[starts[number]:starts[number] + counts[number]]
            .reshape((-1, 1) if number == 0 else (1, -1)) for share in engine.shares[axis])
        touched = ((rows != 0) | (rows_b != 0)) & (eps > 0.0) & (eps_b > 0.0)
        if not periodic:
            touched[along(number, slice(-1, None))[:2]] = False
        change = np.zeros(rows.shape)
        exact = lower_share / np.where(touched, eps, 1.0) + upper_share / np.where(touched, eps_b, 1.0)
        mixed = eps != eps_b
        smoothing = engine.subpixel_smoothing
        if smoothing is not None and smoothing.face_id is not None:
            mixed = np.ones_like(mixed)   # a face override counts between equal cells too (the change is ~0 without)
        kept = touched & mixed
        change[kept] = (exact - cb * EPS0 / engine.dt)[kept]
        return change

    def _row_at(self, cell):
        """Table row of a grid cell, 0 without off-diagonal entries (a host sync)."""
        local = tuple(index - start for index, start in zip(cell, self.origin))
        if any(not 0 <= index < count for index, count in zip(local, self.shape)):
            return 0
        return int(self.row[local])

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

        def share(component, side, face):   # an antisymmetric plane's face takes the inner cell for both halves
            image_lo, image_hi = self._images[2 * component:2 * component + 2]
            if face in (image_lo, image_hi):
                inner = (side == 1) == (face == image_lo)
                return shares[component][0][face] + shares[component][1][face] if inner else 0.0
            return shares[component][side][face]
        for owner, factor in ((cell, 1.0), (tuple(upper), phases[axis] if wrapped else 1.0)):
            row = self._row_at(owner)
            if not row:
                continue
            correction = self.corrections[row]
            touched = touched or row <= self.n_drawn   # d_f: beside the drawn crystals only
            for component in range(3):
                value = 0.5 * factor * correction[component, axis]
                index, count = owner[component], counts[component]
                if index + 1 < count or periodic[component]:   # the owner's hi face
                    add(component, owner, value * share(component, 0, index))
                if index > 0 or periodic[component]:           # its lo face = the hi face of the cell below
                    below = list(owner)
                    below[component] = index - 1 if index > 0 else count - 1
                    phase = 1.0 if index > 0 else np.conj(phases[component])
                    add(component, tuple(below), value * phase * share(component, 1, below[component]))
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
    """model_check refusals of the sources and monitors of an EMPhysics3D whose waves do not know a tensor their planes
    touch. Plane-wave boxes, beam sources and far-field surfaces (and what lies outside them) know diagonal media only;
    mode sources and mode monitors also a crystal turned in their plane (mode_ports3d). A small coupled change (up to
    COUPLED_FACE_LIMIT) is a warning everywhere."""
    engine = physics.engine
    tensor = engine.tensor_update
    if tensor is None:
        return
    check = model_check_of(physics.domain)

    def judge(what, boxes, port_axis=None):
        rows = np.unique(np.concatenate([tensor.reached_rows(box) for box in boxes]))
        drawn, coupled = rows[rows <= tensor.n_drawn], rows[rows > tensor.n_drawn]
        if port_axis is not None and drawn.size:
            if not tensor.turned_in_plane(drawn, port_axis):
                normal = AXES[port_axis]
                tilt = float(normal_tilts(tensor.tensors[drawn])[:, port_axis].max())
                small = bool(engine.coupled_shear) and tilt <= COUPLED_FACE_LIMIT   # a strained crystal: like coupled
                (check.warn if small else check.refuse)(
                    f'{what} touches a crystal tilted out of that plane (off-diagonal permittivity between {normal} '
                    f'and another axis): its waves along +{normal} and -{normal} are two different sets of modes, and '
                    'the port knows one set for both; turn the crystal so that one of its principal axes points along '
                    f'{normal} (any angle in the plane works), or {_FACE_ADVICE}',
                    f'its modes leave the tilt out, so up to about {tilt:.2g} of an amplitude (the ratio of those '
                    'entries to the diagonal) is reflected, converted or miscounted there',
                    key=('tensor face', what))
        elif drawn.size:
            check.refuse(f'{what} touches a material with off-diagonal permittivity (a crystal turned against the '
                         f'axes), but it knows diagonal media only; {_FACE_ADVICE}', _TENSOR_FACE_CONSEQUENCE,
                         key=('tensor face', what))
        if not coupled.size:
            return
        ratio = float(normal_tilts(tensor.tensors[coupled]).max())
        message = (f'{what} lies in a strained solid whose off-diagonal permittivity changes reach {ratio:.2g} of the '
                   'diagonal')
        consequence = ('its waves are those of the diagonal permittivity, so up to about that share of an amplitude is '
                       'reflected or converted there')
        if ratio > COUPLED_FACE_LIMIT:
            check.refuse(f'{message}; move it away from the stressed region', consequence,
                         key=('coupled tensor face', what))
        else:
            check.warn(message, consequence, key=('coupled tensor face', what))

    def layer_box(axis, first, stop, others=None):
        box = [None, None, None] if others is None else list(others)
        box[axis] = (first, stop)
        return box

    for source in physics.sources:
        bounds = getattr(source, 'bounds', None)
        if bounds is not None:   # tfsf3d.PlaneWaveSource3D: total-field cells [lo, hi) per axis
            spans = [None if None in pair else (pair[0] - 1, pair[1] + 1) for pair in bounds]
            boxes = [layer_box(axis, edge - 1, edge + 1, spans) for axis, pair in enumerate(bounds) for edge in pair
                     if edge is not None]
            if boxes:
                judge('the box of a plane wave source', boxes)
        elif hasattr(source, 'h_layer'):   # mode_ports3d.ModeSource3D, gaussian_beam3d.BeamSource3D
            first = min(source.cell, source.h_layer)
            judge(f'the plane of the {source.label}', [_port_box(source, first, first + 2)],
                  source.normal_axis if hasattr(source, 'mode_number') else None)
    for monitor in physics.monitors:
        if hasattr(monitor, 'mode_number'):   # mode_ports3d.ModeMonitor3D
            judge(f'the plane of the {monitor.label}', [_port_box(monitor, monitor.edge - 1, monitor.edge + 1)],
                  monitor.normal_axis)
    outside = []
    for box, mirrors in physics.far_field_surfaces:   # everything from one cell inside its faces outward
        for outward, plane in box.faces:
            axis, edge = plane.normal_axis, plane.edge
            first, stop = (edge - 1, engine.shape[axis]) if outward > 0 else (0, edge + 1)
            if (axis, edge) not in mirrors:
                outside.append(layer_box(axis, first, stop))
    if outside:
        judge('the surface of a far field or the medium outside it', outside)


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
