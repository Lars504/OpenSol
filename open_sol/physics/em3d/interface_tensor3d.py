"""Averaged permittivity tensor of the interface cells of em_fdtd_3d: cells that two materials share at an angle to the
grid get the full Kottke tensor of their fill and normal as a sparse correction to the diagonal E update, with its
kernels, the rules of which cells take part, its stability bound and its memory."""
# An active cell c holds two scalar lossless materials a, b (fill f of a, unit normal n of their interface). D_n and E_t
# are continuous across it, so (Kottke, Farjadpour & Johnson, PRE 77, 036611 (2008))
#   eps_c^-1 = P <1/eps> + (1 - P) / <eps>,   P = n n^T,   <u> = f u_a + (1 - f) u_b.
# Its eigenvalues are <1/eps> (along n) and 1 / <eps> (twice), 0 < 1 / <eps> <= <1/eps> <= 1 / min(eps_a, eps_b).
# The faces' own smoothing (subpixel_smoothing3d) has only the diagonal of this tensor, one entry per face, and stays
# first order where the interface is oblique; here the off-diagonal entries join it.
# Scheme (that of tensor_update3d: Werner & Cary, JCP 226, 1085 (2007), on cell centres), F_i(f) = (dt / eps0) x total
# curl H = the increment of D / eps0 on face f, a / b = lower / upper cell of f, wl, wu = V_a, V_b / (2 V_f): the
# diagonal update adds F / eps_f, and right after it every face that touches an active cell gets
#   E_i(f) += wl g_i(a) + wu g_i(b) + d_f F_i(f)
#   g(c)    = T'_c m(c),   m_i(c) = (F_i(hi face) + F_i(lo face)) / 2,   T'_c = eps_c^-1 - diag(delta_c), 0 if inactive
#   delta_c,i = (eps_c^-1)_ii of every interface cell of two scalar dielectrics, active or not (else a face between an
#             active cell and one along the grid would read the staircase, worse than the face smoothing it replaces),
#             1 / (its own eps_ii) of any other cell
#   d_f     = wl delta_a,i + wu delta_b,i - 1 / eps_f,   1 / eps_f = the coefficient the diagonal update really applies
#             (the arithmetic face mean or the subpixel override), so that the two add up to wl delta_a + wu delta_b.
# T'_c has off-diagonal entries only (tensor_update3d keeps 1 / eps_c,ii as delta, which leaves a diagonal in T').
# Symmetry, definiteness, bound: let Xi be the whole map F -> E increment, V_f the dual volumes, V_f wl = V_a / 2. The
# sum over the faces touching an active cell, ordered by cells, gives each active cell its two faces per component, with
# (D_hi^2 + D_lo^2) / 2 = m_i^2 + ((D_hi - D_lo) / 2)^2:
#   <D, V Xi D> = sum over active c of V_c [ m^T T'_c m + sum_i delta_c,i (m_i^2 + ((D_hi - D_lo) / 2)^2) ] + diagonal
#               = sum over active c of V_c [ m^T eps_c^-1 m + sum_i delta_c,i ((D_hi - D_lo) / 2)^2 ] + diagonal rest,
# rest = the halves V_c delta_c,i D_f^2 / 2 of inactive neighbours and V_f D_f^2 / eps_f of the untouched faces (the
# first has the same form with a diagonal eps_c). T'_c is symmetric, so V Xi is; every term is positive, so it is
# positive definite. With L_c = <1/eps>_c the largest eigenvalue of eps_c^-1, 0 < delta_c,i <= L_c, also for the
# inactive interface cells, and the bracket is at most L_c sum_i (D_hi^2 + D_lo^2) / 2; an untouched face has
# 1 / eps_f <= 1 / the smaller of its materials. So the largest eigenvalue of Xi is at most the largest of L_c (active),
# delta_c,i (inactive neighbours) and 1 / eps_f, hence <= 1 / (the smallest permittivity present): the time step of the
# diagonal update stays stable, and the energy eps0 <E, V Xi^-1 E> / 2 + the leap-frog magnetic term is conserved in a
# closed box.
# Edges of the grid: a non-periodic edge is a PMC wall, F = 0 on its face: no list entry, read as 0. Periodic axes wrap,
# a Bloch phase mixes the two field sets (kernels3d): an entry reached across a wrap carries the bit WRAPPED.
# Mirror planes are exact (a mirrored model steps as the unfolded one). The image of a cell flips the entries of T' with
# one index along the plane normal n. Symmetric plane (E_t even, F_n odd): F_n = 0 on the plane, its face is a missing
# one like a PMC edge. Antisymmetric plane (E_t odd, F_n even): the image has the same g_n and delta_n as the inner
# cell, so the plane's face reads the inner cell for both halves. Ghost cells are never active: the mirror rows write
# their E_t.
# Inactive cells have no T', and faces that touch no active cell keep the present update; build counts them by reason
# (InterfaceAveraging3D.counts):
# - |T'_ij| <= ALIGNED_SHEAR <1/eps>: interface along the grid (round-off of the normal), or equal permittivities;
# - in or beside an absorbing layer (F has no psi terms here), a conductor (its faces take one side only), conducting,
#   dispersive, nonlinear or gain cells (their currents must pass through the same operator as the curl), a crystal of
#   tensor_update3d (the two corrections never share a face); materials of different eps_xx, eps_yy, eps_zz;
# - the boxes the caller names: planes and points whose injected amplitude or mode belongs to the diagonal update
#   (calibrated_boxes for an EMPhysics3D).
# A corner or edge of an axis-parallel box that ends inside a cell has an oblique normal: that cell is active.
# Everything follows the current tables, so a material change needs a rebuild_materials only.
# Refused: half_storage fields, cylindrical sectors, design regions.
import itertools
import math

import numpy as np

from ...core.backend import cp, to_host
from ...core.constants import DTYPE, EPS0
from ...core.interface_geometry import InterfaceCells3D
from ...core.kernels import raw_twin
from ..em.solvers.fdtd_conformal_kernels import sparse_launch
from .boundaries3d import AXES, mirror_planes
from .conformal_pec3d import STABILITY_BAND_CELLS
from .kernels3d import _PREAMBLE, _host_cached
from .tensor_update3d import _port_box

ALIGNED_SHEAR = 1e-4        # |T'_ij| / <1/eps> up to which a cell is inactive (the sampled normals resolve ~1e-5)
ISOTROPY_LIMIT = 1e-6       # relative difference of eps_xx, eps_yy, eps_zz up to which a material is a scalar
INTERFACE_LAUNCHES = 3      # kernels per step and field set
# A smooth surface cuts the grid into polygons, one per cell, of four sides on average (Euler: cells - cut faces + cut
# grid edges = 0, and as many grid edges as cells are cut): two faces per cell inside the sheet, two of its rim
FACES_PER_CELL = 4
_CELL_BYTES, _CELL_SET_BYTES = 6 * 4 + 3 * 4, 3 * 4      # six int32 face positions, three T'; g per field set
_FACE_BYTES, _FACE_SET_BYTES = 4 + 2 * 4 + 3 * 4, 4      # uint32 cell, two int32 cell positions, wl, wu, d; F per set
# build, per interface cell: uploaded location, two cells, fill, normal (40), kept rows and grid rows (32), float64
# fill, normal, two eps, three averages, three delta and three T' (120), the delta and cells kept (32), operands (40)
_BUILD_BYTES_PER_CELL = 264
_SLAB_CELLS = 1 << 22       # x slabs in which the face coefficients are read
_WRAPPED = 1 << 30          # bit of a list position reached across a periodic wrap
_PAIRS = ((0, 1), (0, 2), (1, 2))   # order of the off-diagonal entries
_CELL_FIELDS = ('location', 'cell_a', 'cell_b', 'fill', 'normal')
_LABEL = 'em_fdtd_3d: the averaged tensor of interface cells'

_LIST_PREAMBLE = _PREAMBLE + f'#define WRAPPED {_WRAPPED}\n' + r"""
// list value at position `at`: < 0 none (0), bit WRAPPED: across a periodic wrap (c x own + s x the partner set's)
__device__ __forceinline__ float listed(const float* __restrict__ own, const float* __restrict__ partner, int at,
                                        float c, float s)
{
    if (at < 0) return 0.0f;
    if (at & WRAPPED) {
        int o = at ^ WRAPPED;
        return c * own[o] + s * partner[o];
    }
    return own[at];
}
"""

# F = scale x curl H of the listed faces (scale = dt / eps0; the lists hold the E_x faces up to n_x, the E_y faces up to
# n_xy, then the E_z faces; no layer rows, so no psi)
_CURL_SOURCE = _LIST_PREAMBLE + r"""
__device__ __forceinline__ float lo_difference(const float* __restrict__ h, const float* __restrict__ ph, idx_t idx,
                                               int row, int count, idx_t stride, int periodic, float c, float s)
{
    float own = h[idx];
    if (row > 0) return own - h[idx - stride];
    if (!periodic) return own;
    idx_t o = idx + (idx_t)(count - 1) * stride;
    return own - (c * h[o] + s * ph[o]);
}

extern "C" __global__
void interface_curl_3d(
    float* __restrict__ f, const float* __restrict__ hx, const float* __restrict__ hy, const float* __restrict__ hz,
    const float* __restrict__ phx, const float* __restrict__ phy, const float* __restrict__ phz,
    const unsigned int* __restrict__ face, const float* __restrict__ iex, const float* __restrict__ iey,
    const float* __restrict__ iez, int n_faces, int n_x, int n_xy, int nx, int ny, int nz, int px, int py, int pz,
    float scale, float wcx, float wsx, float wcy, float wsy, float wcz, float wsz)
{
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= n_faces) return;
    idx_t idx = face[n];
    idx_t sy = nz, sx = (idx_t)ny * nz;
    int i = (int)(idx / sx);
    int j = (int)((idx - (idx_t)i * sx) / sy);
    int k = (int)(idx - (idx_t)i * sx - (idx_t)j * sy);
    float curl;
    if (n < n_x)
        curl = lo_difference(hz, phz, idx, j, ny, sy, py, wcy, wsy) * iey[j]
             - lo_difference(hy, phy, idx, k, nz, (idx_t)1, pz, wcz, wsz) * iez[k];
    else if (n < n_xy)
        curl = lo_difference(hx, phx, idx, k, nz, (idx_t)1, pz, wcz, wsz) * iez[k]
             - lo_difference(hz, phz, idx, i, nx, sx, px, wcx, wsx) * iex[i];
    else
        curl = lo_difference(hy, phy, idx, i, nx, sx, px, wcx, wsx) * iex[i]
             - lo_difference(hx, phx, idx, j, ny, sy, py, wcy, wsy) * iey[j];
    f[n] = scale * curl;
}
"""

# g = T' m of the active cells: cell_faces = 6 x n_cells positions (x hi, x lo, y hi, .., z lo), shear = 3 x n_cells
# (xy, xz, yz), g = 3 x n_cells
_INCREMENT_SOURCE = _LIST_PREAMBLE + r"""
extern "C" __global__
void interface_increment_3d(
    float* __restrict__ g, const float* __restrict__ f, const float* __restrict__ pf,
    const int* __restrict__ cell_faces, const float* __restrict__ shear, int n_cells,
    float wcx, float wsx, float wcy, float wsy, float wcz, float wsz)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= n_cells) return;
    idx_t n = n_cells;
    const int* at = cell_faces + c;
    float mx = 0.5f * (listed(f, pf, at[0], 1.0f, 0.0f) + listed(f, pf, at[n], wcx, wsx));
    float my = 0.5f * (listed(f, pf, at[2 * n], 1.0f, 0.0f) + listed(f, pf, at[3 * n], wcy, wsy));
    float mz = 0.5f * (listed(f, pf, at[4 * n], 1.0f, 0.0f) + listed(f, pf, at[5 * n], wcz, wsz));
    float xy = shear[c], xz = shear[n + c], yz = shear[2 * n + c];
    g[c] = xy * my + xz * mz;
    g[n + c] = xy * mx + yz * mz;
    g[2 * n + c] = xz * mx + yz * my;
}
"""

# E += wl g(lower cell) + wu g(upper cell) + d F: every face stands once in the list, so each thread writes its own;
# face_cells = 2 x n_faces positions (lower, upper), weights = 3 x n_faces (wl, wu, d)
_SPREAD_SOURCE = _LIST_PREAMBLE + r"""
extern "C" __global__
void interface_spread_3d(
    float* __restrict__ ex, float* __restrict__ ey, float* __restrict__ ez,
    const float* __restrict__ g, const float* __restrict__ pg, const float* __restrict__ f,
    const unsigned int* __restrict__ face, const int* __restrict__ face_cells, const float* __restrict__ weights,
    int n_faces, int n_x, int n_xy, int n_cells, float wcx, float wsx, float wcy, float wsy, float wcz, float wsz)
{
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= n_faces) return;
    int component = n < n_x ? 0 : (n < n_xy ? 1 : 2);
    float* e = component == 0 ? ex : (component == 1 ? ey : ez);
    float c = component == 0 ? wcx : (component == 1 ? wcy : wcz);
    float s = component == 0 ? wsx : (component == 1 ? wsy : wsz);
    idx_t start = (idx_t)component * n_cells, m = n_faces;
    float lower = listed(g + start, pg + start, face_cells[n], 1.0f, 0.0f);
    float upper = listed(g + start, pg + start, face_cells[m + n], c, s);
    e[face[n]] += weights[n] * lower + weights[m + n] * upper + weights[2 * m + n] * f[n];
}
"""


# ---- host twins (numpy; index work cached under the identity of the lists: every cpu rebuild makes new ones) ----
def _list_layout(at):
    """(positions, entries across a wrap, entries without a value) of an int32 row of list positions."""
    missing = at < 0
    positions = np.where(missing, 0, at & (_WRAPPED - 1)).astype(np.intp)
    return positions, np.flatnonzero(~missing & ((at & _WRAPPED) != 0)), np.flatnonzero(missing)


def _listed_host(own, partner, layout, cosine, sine):
    positions, wrapped, missing = layout
    values = own[positions]
    if wrapped.size:
        values[wrapped] = cosine * values[wrapped] + sine * partner[positions[wrapped]]
    if missing.size:
        values[missing] = 0.0
    return values


def _interface_curl_host(f, hx, hy, hz, phx, phy, phz, face, iex, iey, iez, n_faces, n_x, n_xy, nx, ny, nz, px, py, pz,
                         scale, wcx, wsx, wcy, wsy, wcz, wsz):
    counts, periodic = (int(nx), int(ny), int(nz)), (int(px), int(py), int(pz))
    bounds = (0, int(n_x), int(n_xy), int(n_faces))

    def layout():   # per component its cells and, per curl term, (axis, H component, lower cells, wraps, none, 1 / d)
        strides, inverse = (counts[1] * counts[2], counts[2], 1), (iex, iey, iez)
        components = []
        for component in range(3):
            cells = face[bounds[component]:bounds[component + 1]].astype(np.intp)
            terms = []
            a, b = (component + 1) % 3, (component + 2) % 3
            for axis, source in ((a, b), (b, a)):   # d_a H_b - d_b H_a
                rows = cells // strides[axis] % counts[axis]
                first = rows == 0
                lower = np.where(first, cells + (counts[axis] - 1) * strides[axis], cells - strides[axis])
                edge = np.flatnonzero(first)
                none = edge[:0]
                if not periodic[axis]:
                    edge, none = none, edge
                terms.append((axis, source, lower, edge, none, inverse[axis][rows]))
            components.append((cells, terms))
        return components
    components = _host_cached((face, iex, iey, iez), ('interface curl', counts, periodic, bounds), layout)
    fields, partners = [[field.reshape(-1) for field in group] for group in ((hx, hy, hz), (phx, phy, phz))]
    wraps = ((wcx, wsx), (wcy, wsy), (wcz, wsz))
    for component, (cells, terms) in enumerate(components):
        parts = []
        for axis, source, lower, edge, none, inverse in terms:
            below = _listed_host(fields[source], partners[source], (lower, edge, none), *wraps[axis])
            parts.append((fields[source][cells] - below) * inverse)
        f[bounds[component]:bounds[component + 1]] = scale * (parts[0] - parts[1])


def _interface_increment_host(g, f, pf, cell_faces, shear, n_cells, wcx, wsx, wcy, wsy, wcz, wsz):
    count = int(n_cells)
    layouts = _host_cached((cell_faces,), ('interface cell faces',),
                           lambda: [_list_layout(row) for row in cell_faces.reshape(6, count)])
    means = []
    for axis, wrap in enumerate(((wcx, wsx), (wcy, wsy), (wcz, wsz))):
        upper = _listed_host(f, pf, layouts[2 * axis], np.float32(1.0), np.float32(0.0))
        means.append(np.float32(0.5) * (upper + _listed_host(f, pf, layouts[2 * axis + 1], *wrap)))
    mx, my, mz = means
    xy, xz, yz = shear.reshape(3, count)
    out = g.reshape(3, count)
    out[0] = xy * my + xz * mz
    out[1] = xy * mx + yz * mz
    out[2] = xz * mx + yz * my


def _interface_spread_host(ex, ey, ez, g, pg, f, face, face_cells, weights, n_faces, n_x, n_xy, n_cells, wcx, wsx, wcy,
                           wsy, wcz, wsz):
    bounds, count = (0, int(n_x), int(n_xy), int(n_faces)), int(n_faces)

    def layout():
        lower, upper = face_cells.reshape(2, count)
        return [(face[start:stop].astype(np.intp), _list_layout(lower[start:stop]), _list_layout(upper[start:stop]))
                for start, stop in zip(bounds[:-1], bounds[1:])]
    components = _host_cached((face, face_cells), ('interface faces', bounds), layout)
    own, partner = (values.reshape(3, int(n_cells)) for values in (g, pg))
    shares = weights.reshape(3, count)
    for component, (field, wrap, (cells, lower, upper)) in enumerate(zip(
            (ex, ey, ez), ((wcx, wsx), (wcy, wsy), (wcz, wsz)), components)):
        rows = slice(bounds[component], bounds[component + 1])
        values = own[component], partner[component]
        field.reshape(-1)[cells] += (shares[0, rows] * _listed_host(*values, lower, np.float32(1.0), np.float32(0.0))
                                     + shares[1, rows] * _listed_host(*values, upper, *wrap)
                                     + shares[2, rows] * f[rows])   # unique faces: no add.at


interface_curl_3d = raw_twin('em3d.interface_curl', cp.RawKernel(_CURL_SOURCE, 'interface_curl_3d'),
                             _interface_curl_host)
interface_increment_3d = raw_twin('em3d.interface_increment', cp.RawKernel(_INCREMENT_SOURCE, 'interface_increment_3d'),
                                  _interface_increment_host)
interface_spread_3d = raw_twin('em3d.interface_spread', cp.RawKernel(_SPREAD_SOURCE, 'interface_spread_3d'),
                               _interface_spread_host)


# ---- grid helpers ----
def _strides(shape):
    return shape[1] * shape[2], shape[2], 1


def _grid_rows(cells, shape):
    """(i, j, k) of int64 flat cells."""
    plane = shape[1] * shape[2]
    i = cells // plane
    rest = cells - i * plane
    j = rest // shape[2]
    return i, j, rest - j * shape[2]


def _touching(xp, cells, rows, shape, periodic):
    """Generator of the cells themselves and their six face neighbours (the cell itself beyond a grid edge)."""
    yield cells
    for row, count, stride, wraps in zip(rows, shape, _strides(shape), periodic):
        around = (count - 1) * stride if wraps else 0
        yield xp.where(row + 1 < count, cells + stride, cells - around)
        yield xp.where(row > 0, cells - stride, cells + around)


def _in_region(xp, rows, window, mask):
    """bool per cell (i, j, k rows): inside the bool mask cropped to the window slices."""
    inside, local = True, []
    for row, cells, count in zip(rows, window, mask.shape):
        start = cells.start or 0
        inside = inside & (row >= start) & (row < start + count)
        local.append(xp.clip(row - start, 0, count - 1))
    return inside & mask[tuple(local)]


def _in_box(xp, rows, box, shape, periodic):
    """bool per cell: inside box = per axis (start, stop) cells or None (all); a periodic axis counts past its wrap."""
    inside = xp.ones(rows[0].shape, dtype=bool)
    for row, limits, count, wraps in zip(rows, box, shape, periodic):
        if limits is None:
            continue
        start, stop = (int(limit) for limit in limits)
        if not wraps:
            inside &= (row >= start) & (row < stop)
        elif stop - start < count:
            inside &= (row - start) % count < stop - start
    return inside


def _layer_rows(engine, axis):
    """Host bool per grid row of `axis`: in an absorbing layer (its psi rows of E or H, its padding) or next to one."""
    layer = np.zeros(engine.shape[axis], dtype=bool)
    for part in engine.cpml:
        if part.axis == axis:
            layer |= np.asarray(to_host(part.row_map)) >= 0
    window, sides = engine.domain.physical_window()[axis], engine.config.cpml_sides
    if sides[f'{AXES[axis]}_lo']:
        layer[:window.start] = True
    if sides[f'{AXES[axis]}_hi']:
        layer[window.stop:] = True
    near = layer.copy()
    near[1:] |= layer[:-1]
    near[:-1] |= layer[1:]
    return near


def _applied_coefficients(engine, axis, faces):
    """float64 1 / eps_f the diagonal update applies on the E faces (sorted flat cells) of component `axis`: the live cb
    of box_face_cb_3d, slab by slab."""
    xp, (_, ny, nz) = engine.xp, engine.shape
    out = xp.empty(faces.size, dtype=DTYPE)
    if faces.size:
        plane = ny * nz
        first, last = int(faces[0]) // plane, int(faces[-1]) // plane
        per_slab = max(1, _SLAB_CELLS // plane)
        starts = [*range(first, last + 1, per_slab), last + 1]
        ends = to_host(xp.searchsorted(faces, xp.asarray(np.array(starts, dtype=np.int64) * plane))).tolist()
        for start, stop, begin, end in zip(starts[:-1], starts[1:], ends[:-1], ends[1:]):
            if begin == end:
                continue
            slab = xp.empty((stop - start, ny, nz), dtype=DTYPE)
            engine.face_cb_into(slab, axis, (start, 0, 0), slab.shape)
            out[begin:end] = slab.ravel()[faces[begin:end] - start * plane]
    return out.astype(np.float64) * (EPS0 / float(engine.dt))


def _check_engine(engine):
    """ValueError for engine modes without this update."""
    if engine.precision != 'single':
        raise ValueError(f'{_LABEL} needs single precision fields, the stepper stores {engine.precision}')
    if engine.polar:
        raise ValueError(f'{_LABEL} is not available on a cylindrical (r, phi, z) sector')
    if engine.design_index is not None:
        raise ValueError(f'{_LABEL} cannot be combined with a design region: its gradient reads diagonal faces')
    if math.prod(engine.shape) >= 1 << 32:
        raise ValueError(f'{_LABEL} numbers cells by 32 bits: {math.prod(engine.shape)} cells are too many')


class InterfaceAveraging3D:
    """The interface cells of one FDTDEngine3D (host copy of an InterfaceCells3D) and the choice of the active ones at
    every rebuild_materials (header); source_boxes() -> [(reason, box)]: cells to leave on the diagonal update, box =
    per axis (start, stop) cells or None (the whole axis). After a rebuild: n_cells (without mirror ghosts), n_active
    and counts {reason: inactive cells} (a cell counts once, under its first reason)."""

    def __init__(self, engine, cells, source_boxes):
        _check_engine(engine)
        if not isinstance(cells, InterfaceCells3D):
            raise TypeError(f'{_LABEL} takes an InterfaceCells3D, got {type(cells).__name__}')
        if not callable(source_boxes):
            raise TypeError(f'{_LABEL}: source_boxes must be a function () -> [(reason, box)], got '
                            f'{type(source_boxes).__name__}')
        self.cells = InterfaceCells3D(**{name: np.asarray(to_host(getattr(cells, name))) for name in _CELL_FIELDS})
        location = self.cells.location
        if location.size and (np.any(np.diff(location) <= 0) or location[0] < 0
                              or location[-1] >= math.prod(engine.shape)):
            raise ValueError(f'{_LABEL} needs ascending cells of the grid, each once')
        self.source_boxes = source_boxes
        self.n_cells, self.n_active, self.counts = int(location.size), 0, {}

    def summary(self) -> str:
        """One line for the log: active cells, and why the others keep the average of their faces."""
        text = f'interface averaging with the full normal: {self.n_active} of {self.n_cells} interface cells'
        if self.counts:
            text += '; the others keep the average per face: ' + ', '.join(f'{count} {reason}'
                                                                           for reason, count in self.counts.items())
        return text

    def _leave_out(self, active, reason, flags):
        """active without the flagged cells, counted under reason."""
        count = int((active & flags).sum())
        if count:
            self.counts[reason] = self.counts.get(reason, 0) + count
        return active & ~flags

    def build_update(self, engine, previous=None):
        """InterfaceTensorUpdate3D of the engine's current materials (index, tables, face overrides and tensor_update
        built), None without an active cell; previous: the last one, whose arrays are used again where they fit."""
        _check_engine(engine)
        xp, shape = engine.xp, engine.shape
        images = mirror_planes(engine.config, engine.domain.physical_window())
        location, cell_a, cell_b, fill, normal = (xp.asarray(getattr(self.cells, name)) for name in _CELL_FIELDS)
        real = xp.ones(location.shape, dtype=bool)
        for axis, _, ghost, _, _ in images:
            real &= _grid_rows(location, shape)[axis] != ghost
        kept = xp.flatnonzero(real)
        location, cell_a, cell_b, fill, normal = (values[kept] for values in (location, cell_a, cell_b, fill, normal))
        self.n_cells, self.n_active, self.counts = int(location.size), 0, {}
        if not self.n_cells:
            return None

        ids, table = engine.material_id.ravel(), engine.table_eps_z.astype(np.float64)
        eps_a, eps_b = table[ids[cell_a]], table[ids[cell_b]]
        conductor = (eps_a <= 0.0) | (eps_b <= 0.0)
        eps_a, eps_b = xp.where(conductor, 1.0, eps_a), xp.where(conductor, 1.0, eps_b)   # left out below
        fill, normal = fill.astype(np.float64), normal.astype(np.float64)
        normal /= xp.sqrt((normal ** 2).sum(axis=1))[:, None]
        largest = fill / eps_a + (1.0 - fill) / eps_b               # <1/eps>: the largest eigenvalue of eps_c^-1
        smallest = 1.0 / (fill * eps_a + (1.0 - fill) * eps_b)      # 1 / <eps>
        contrast = largest - smallest
        shear = xp.stack([normal[:, i] * normal[:, j] * contrast for i, j in _PAIRS])
        diagonal = smallest + normal.T ** 2 * contrast              # (eps_c^-1)_ii: delta of the scalar dielectrics
        averaged = xp.flatnonzero(~conductor & ~self._uneven(engine, cell_a, cell_b))
        averages = location[averaged], diagonal[:, averaged]
        aligned = ~conductor & (xp.abs(shear).max(axis=0) <= ALIGNED_SHEAR * largest)
        self._leave_out(xp.ones(aligned.shape, dtype=bool), 'with the interface along the grid axes', aligned)
        rest = xp.flatnonzero(~aligned)
        if not rest.size:
            return None
        location, cell_a, cell_b, largest, shear = (location[rest], cell_a[rest], cell_b[rest], largest[rest],
                                                    shear[:, rest])
        rows = _grid_rows(location, shape)
        active = xp.ones(location.shape, dtype=bool)
        for reason, flags in self._exclusions(engine, location, rows, cell_a, cell_b):
            active = self._leave_out(active, reason, flags)
        chosen = xp.flatnonzero(active)
        self.n_active = int(chosen.size)
        if not self.n_active:
            return None
        location, largest, shear = location[chosen], largest[chosen], shear[:, chosen]
        rows = tuple(row[chosen] for row in rows)
        lists, margin = _face_lists(engine, location, rows, averages, images)
        margin = min(margin, float((engine.table_mu[ids[location]] / largest).min()))
        if not lists[0].size:   # a grid one cell across between walls: no face carries a curl
            self.counts['without a free face'], self.n_active = self.n_active, 0
            return None
        return InterfaceTensorUpdate3D(engine, *lists, shear, margin, previous)

    @staticmethod
    def _uneven(engine, cell_a, cell_b):
        """bool per cell: one of its two materials has different eps_xx, eps_yy, eps_zz."""
        xp, ids = engine.xp, engine.material_id.ravel()
        uneven = xp.zeros(engine.table_eps_z.shape, dtype=bool)
        for table in (engine.table_eps_x, engine.table_eps_y):
            uneven |= xp.abs(table - engine.table_eps_z) > ISOTROPY_LIMIT * xp.abs(engine.table_eps_z)
        return uneven[ids[cell_a]] | uneven[ids[cell_b]]

    def _exclusions(self, engine, location, rows, cell_a, cell_b):
        """Generator of (reason, bool flag per cell) of the header."""
        xp, shape, periodic, ids = engine.xp, engine.shape, engine.periodic, engine.material_id.ravel()
        near_layer = xp.zeros(location.shape, dtype=bool)
        for axis, row in enumerate(rows):
            near_layer |= xp.asarray(_layer_rows(engine, axis))[row]
        yield 'in or beside an absorbing layer', near_layer
        media = [('dispersive material', region.window, region.mask) for region in engine.pole_regions]
        if engine.nonlinear is not None:
            media += [('nonlinear medium', window, mask) for window, mask, _ in engine.nonlinear.regions]
        media += [('gain medium', medium.region.window, medium.region.mask) for medium in engine.gain_media]
        tensor = engine.tensor_update
        if tensor is not None:
            media.append(('crystal with off-diagonal permittivity', tensor.box, tensor.row != 0))
        flags = {name: xp.zeros(location.shape, dtype=bool)
                 for name in ('conductor', 'conducting material', *(name for name, _, _ in media))}
        for cells in itertools.chain(_touching(xp, location, rows, shape, periodic), (cell_a, cell_b)):
            material = ids[cells]
            flags['conductor'] |= material == engine.pec_id
            flags['conducting material'] |= engine.table_sigma[material] > 0
            if media:
                cell_rows = _grid_rows(cells, shape)
                for name, window, mask in media:
                    flags[name] |= _in_region(xp, cell_rows, window, mask)
        for name, held in flags.items():
            yield f'in or beside a {name}', held
        yield 'of materials with different eps_xx, eps_yy, eps_zz', self._uneven(engine, cell_a, cell_b)
        for reason, box in self.source_boxes():
            yield reason, _in_box(xp, rows, box, shape, periodic)


def _find(xp, ordered, cells):
    """(positions in the ascending non-empty `ordered`, whether each cell stands there)."""
    position = xp.minimum(xp.searchsorted(ordered, cells), ordered.size - 1)
    return position, ordered[position] == cells


def _face_lists(engine, location, rows, averages, images):
    """((faces uint32, (E_x faces, E_x + E_y faces), face_cells (2, n_faces) int32, weights (3, n_faces) float32,
    cell_faces (6, n_cells) int32), least mu_r / delta of the listed faces' cells) of the active cells `location`
    (ascending) with grid rows; averages = (ascending cells, float64 (3, n) delta) of the interface cells of two scalar
    dielectrics, the active ones included; the faces by component, then by cell."""
    xp, shape, ids = engine.xp, engine.shape, engine.material_id.ravel()
    averaged, deltas = averages
    margin = math.inf
    faces, face_cells, weights, cell_faces, n_faces = [], [], [], [], 0
    bounds = []
    for axis, (row, count, stride, periodic) in enumerate(zip(rows, shape, _strides(shape), engine.periodic)):
        planes = [(kind, ghost < inner, plane) for own, kind, ghost, inner, plane in images if own == axis]
        first = row == 0
        lower = xp.where(first, location + (count - 1) * stride, location - stride)
        sides = []   # the hi and the lo face of every cell: (flat face, whether it carries a curl)
        for face, face_row, inside in ((location, row, row + 1 < count),
                                       (lower, xp.where(first, count - 1, row - 1), ~first)):
            exists = xp.ones(face.shape, dtype=bool) if periodic else inside
            for kind, _, plane in planes:
                if kind == 'symmetric':
                    exists = exists & (face_row != plane)
            sides.append((face, exists))
        listed = xp.concatenate([face[exists] for face, exists in sides])
        if listed.size:   # (cupy sorts no empty array)
            listed = xp.unique(listed)
        for is_lower, (face, exists) in enumerate(sides):
            position = xp.searchsorted(listed, face) + n_faces
            if is_lower and periodic:
                position = xp.where(first, position | _WRAPPED, position)
            cell_faces.append(xp.where(exists, position, -1).astype(np.int32))
        # the two cells of every listed face
        face_row = listed // stride % count
        wraps = face_row + 1 == count
        cells = [listed, xp.where(wraps, listed - (count - 1) * stride, listed + stride)]
        for kind, low_side, plane in planes:
            if kind == 'antisymmetric':   # both halves from the inner cell (header)
                ghost, inner = (0, 1) if low_side else (1, 0)
                cells[ghost] = xp.where(face_row == plane, cells[inner], cells[ghost])
        table = (engine.table_eps_x, engine.table_eps_y, engine.table_eps_z)[axis].astype(np.float64)
        total = -_applied_coefficients(engine, axis, listed)
        shares = [share[face_row] for share in engine.shares[axis]]
        for is_upper, (cell, share) in enumerate(zip(cells, shares)):
            material = ids[cell]
            eps = table[material]
            if bool((eps <= 0.0).any()):
                raise RuntimeError(f'{_LABEL}: an active cell touches a conductor (the exclusion rules missed it)')
            position, found = _find(xp, averaged, cell)
            delta = xp.where(found, deltas[axis][position], 1.0 / eps)
            total += share * delta
            if delta.size:
                margin = min(margin, float((engine.table_mu[material] / delta).min()))
            position, found = _find(xp, location, cell)
            if is_upper and periodic:
                position = xp.where(wraps, position | _WRAPPED, position)
            face_cells.append(xp.where(found, position, -1).astype(np.int32))
        faces.append(listed.astype(np.uint32))
        weights.append(xp.stack([*shares, total.astype(DTYPE)]))
        n_faces += int(listed.size)
        bounds.append(n_faces)
    if n_faces >= _WRAPPED:
        raise ValueError(f'{_LABEL}: {n_faces} faces are too many for its 30-bit list positions')
    lists = (xp.concatenate(faces), tuple(bounds[:2]),
             xp.stack([xp.concatenate(face_cells[side::2]) for side in (0, 1)]), xp.concatenate(weights, axis=1),
             xp.stack(cell_faces))
    return lists, margin


class InterfaceTensorUpdate3D:
    """Off-diagonal E update of the active interface cells of one FDTDEngine3D (header): flat device lists `face`,
    `face_cells`, `weights` per face and `cell_faces`, `shear` per cell (kernel comments) and the scratch (F, g) per
    field set (no state from step to step). bounds = the list ranges of the E_x, E_y, E_z faces; margin = the least
    mu_r / <1/eps> of the active cells and mu_r / delta of the cells beside them. Made by
    InterfaceAveraging3D.build_update."""

    def __init__(self, engine, face, bounds, face_cells, weights, cell_faces, shear, margin, previous=None):
        xp = engine.xp
        self.n_faces, self.n_cells, self.margin = int(face.size), int(shear.shape[1]), float(margin)
        self.bounds = (0, *bounds, self.n_faces)
        lists = {'face': face, 'face_cells': face_cells, 'weights': weights, 'cell_faces': cell_faces,
                 'shear': shear.astype(DTYPE)}
        # gpu: written in place where they fit; cpu: new arrays (the host twins cache by identity)
        reuse = (previous is not None and xp is not np
                 and (previous.n_faces, previous.n_cells) == (self.n_faces, self.n_cells))
        for name, values in lists.items():
            values = xp.ascontiguousarray(values).ravel()
            if reuse:
                kept = getattr(previous, name)
                kept[...] = values
                values = kept
            setattr(self, name, values)
        self.scratch = previous.scratch if reuse else [
            (xp.zeros(self.n_faces, dtype=DTYPE), xp.zeros(3 * self.n_cells, dtype=DTYPE))
            for _ in range(1 if engine.fields.imag is None else 2)]
        self._face_launch, self._cell_launch = sparse_launch(self.n_faces), sparse_launch(self.n_cells)
        self._bounds = tuple(np.int32(value) for value in bounds)
        self._scale = DTYPE(float(engine.dt) / EPS0)

    def step(self, engine, sets):
        """Add the off-diagonal part to the E of every field set right after its Yee + CPML update (engine3d _e_updates:
        sets = (fields, partner, CPML arguments, (h wrap, e wrap))): fixed arguments only."""
        grid, block, count = self._face_launch
        for (fields, partner, _, (_, e_wrap)), (curl, _) in zip(sets, self.scratch):
            interface_curl_3d(grid, block, (
                curl, fields.hx, fields.hy, fields.hz, partner.hx, partner.hy, partner.hz, self.face, *engine.inv_e,
                count, *self._bounds, *engine._ints, *engine._periodic_ints, self._scale, *e_wrap))
        self.spread([(fields.ex, fields.ey, fields.ez) for fields, _, _, _ in sets], [wraps for _, _, _, wraps in sets])

    def spread(self, targets, wraps):
        """targets (per field set three full-grid E arrays) += (Xi - diag(1 / eps_f)) F of the F in scratch; wraps =
        engine._wrap_args per set."""
        grid, block, count = self._cell_launch
        partners = self.scratch[::-1]   # one set: itself
        for (_, e_wrap), (curl, increment), (partner, _) in zip(wraps, self.scratch, partners):
            interface_increment_3d(grid, block, (increment, curl, partner, self.cell_faces, self.shear, count, *e_wrap))
        grid, block, count = self._face_launch
        for (h_wrap, _), target, (curl, increment), (_, partner) in zip(wraps, targets, self.scratch, partners):
            interface_spread_3d(grid, block, (
                *target, increment, partner, curl, self.face, self.face_cells, self.weights, count, *self._bounds,
                self._cell_launch[2], *h_wrap))


# ---- what stays on the diagonal update in an EMPhysics3D ----
def calibrated_boxes(physics) -> list:
    """[(reason, box)] of the cells whose faces an EMPhysics3D calibrates on the diagonal permittivity (the source_boxes
    of InterfaceAveraging3D): the layers of plane wave boxes, mode and beam sources and mode monitors with one cell
    around them, the two cells of every dipole, and the band in which the stability floor of conformal conductors knows
    diagonal media only. TypeError for a source of another kind: its cells must be named here."""
    from .gaussian_beam3d import BeamSource3D
    from .mode_ports3d import ModeMonitor3D, ModeSource3D
    from .sources3d import DipoleSource3D
    from .tfsf3d import PlaneWaveSource3D
    boxes = []

    def add(reason, box, margin=1):
        boxes.append((reason, [None if limits is None else (limits[0] - margin, limits[1] + margin) for limits in box]))
    sources = list(physics.sources)
    if physics.port_sweep is not None:   # one of its sources is in physics.sources at a time
        sources += [source for source in physics.port_sweep.port_sources
                    if not any(source is other for other in sources)]
    for source in sources:
        if isinstance(source, PlaneWaveSource3D):
            spans = [None if None in pair else pair for pair in source.bounds]
            for axis, pair in enumerate(source.bounds):
                for edge in pair:
                    if edge is not None:
                        box = list(spans)
                        box[axis] = (edge - 1, edge + 1)
                        add('at the box of a plane wave source', box)
        elif isinstance(source, (ModeSource3D, BeamSource3D)):
            first = min(source.cell, source.h_layer)
            add(f'at the {source.label}', _port_box(source, first, first + 2))
        elif isinstance(source, DipoleSource3D):
            axis = AXES.index(source.component[1])
            add('beside a dipole source', [(cell, cell + (2 if other == axis else 1))
                                           for other, cell in enumerate(source.cell)], margin=0)
        else:
            raise TypeError(f'{_LABEL} does not know which cells a {type(source).__name__} drives')
    for monitor in physics.monitors:
        if isinstance(monitor, ModeMonitor3D):
            add(f'at the {monitor.label}', _port_box(monitor, monitor.edge - 1, monitor.edge + 1))
    for window, _, _ in physics._conformal_regions:
        add('near a conformal conductor', [(cells.start, cells.stop) for cells in window],
            margin=STABILITY_BAND_CELLS + 2)
    return boxes


# ---- estimates ----
def interface_tensor_bytes(n_cells, n_sets=1, faces_per_cell=FACES_PER_CELL) -> float:
    """Device bytes of an InterfaceTensorUpdate3D of n_cells active cells with n_sets field sets (2 under a Bloch
    phase): its lists and its F and g."""
    return n_cells * (_CELL_BYTES + n_sets * _CELL_SET_BYTES
                      + faces_per_cell * (_FACE_BYTES + n_sets * _FACE_SET_BYTES))


def interface_tensor_build_bytes(n_cells, plane_cells) -> float:
    """Device bytes a rebuild holds beside the update for n_cells interface cells: the uploaded geometry, its float64
    tensors, and one slab of face coefficients (plane_cells = ny nz)."""
    return _BUILD_BYTES_PER_CELL * n_cells + 4 * max(_SLAB_CELLS, plane_cells)
