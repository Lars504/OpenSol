"""Fused gpu half-step kernels of the body-of-revolution FDTD: the CSR curl parts of fdtd_bor as 1D coefficient tables,
read off the assembled matrices and checked against them entry by entry, and one H and one E launch per half step."""
# Structured form (component layouts, S, CPML and layer formulas: fdtd_bor module header; edges k, l, cells i, j):
# every entry of the d_z parts depends on the z index of its row only, every entry of the d_r and m / r parts on the r
# index only (ring volumes and dual lengths are products of an r and a z factor, which cancel):
#   H_r(i, l)   = Z0(l) u(i, l) + Z1(l) u(i, l-1)                                       + O(i) E_z(i, l)
#   H_z(k, j)   =                                    R0(k) u(k, j) + R1(k) u(k-1, j)     + O(k) E_r(k, j)
#   H_phi(k, l) = Z2(l) E_r(k, l) + Z3(l) E_r(k, l-1) + R2(k) E_z(k, l) + R3(k) E_z(k-1, l)
#   E_r(k, j)   = Z0(j) H_phi(k, j) + Z1(j) H_phi(k, j+1)                               + O(k) H_z(k, j)
#   u(i, j)     = Z2(j) H_r(i, j) + Z3(j) H_r(i, j+1) + R0(i) H_z(i, j) + R1(i) H_z(i+1, j)
#   E_z(i, l)   =                             R2(i) H_phi(i, l) + R3(i) H_phi(i+1, l)    + O(i) H_r(i, l)
# (values before gain / decay). PEC cells, walls and the axis need no mask: an inactive row has gain 0 and an inactive
# point holds 0, except the |m| = 1 axis E_r / H_phi (slaved to cell 0), which no active row reads with a non-zero
# coefficient (_check_reads).
# One launch covers the points (member, k, l), k <= nr, l <= nz: up to three components each, neighbours read once. The
# source field is read only and the own field written per point, so the update is in place without a curl buffer.
# z CPML: d_z part / kappa + psi on the rows with a != 0 (z_slots: z index -> psi row). r_hi layer: k >= layer_start,
# the poles of fdtd_bor._RADIAL_POLES that a component has (the others have rate 0).
# Radius time integral (r_hi): I += dt x source sample after the half step that used the sample. The points of that
# launch read I of two r rows, so it cannot be added there; the next half step (the source's own update) adds the old
# value just before overwriting it: nothing writes u between the H and the E launch of a step, nor H_phi between the E
# launch and the next step's H launch (a restored state apart, which leaves the CPML memory as it is anyway). A new
# per-step term that writes there breaks the layer.
from dataclasses import dataclass

import numpy as np

from ...core.backend import cp
from ...core.constants import DTYPE

_ENTRY_TOLERANCE = 1e-12   # relative float64 spread of the CSR entries of one table value (rounding of the products)
_BLOCK = 256               # threads per block, one (member, k, l) point each


@dataclass(frozen=True)
class _Entries:
    """One allowed kind of CSR entry: matrix part ('z' | 'r' | 'order'), row and column component, column minus row
    index along r and z, table row ('z' part: z table, else r table)."""
    part: str
    row: int
    column: int
    dk: int
    dl: int
    table_row: int


# table rows as the kernels read them (Z_TABLE / R_TABLE; the m / r coefficients O are r table rows 4, 5)
_KINDS = {
    'h': (_Entries('z', 0, 1, 0, 0, 0), _Entries('z', 0, 1, 0, -1, 1),
          _Entries('z', 2, 0, 0, 0, 2), _Entries('z', 2, 0, 0, -1, 3),
          _Entries('r', 1, 1, 0, 0, 0), _Entries('r', 1, 1, -1, 0, 1),
          _Entries('r', 2, 2, 0, 0, 2), _Entries('r', 2, 2, -1, 0, 3),
          _Entries('order', 0, 2, 0, 0, 4), _Entries('order', 1, 0, 0, 0, 5)),
    'e': (_Entries('z', 0, 2, 0, 0, 0), _Entries('z', 0, 2, 0, 1, 1),
          _Entries('z', 1, 0, 0, 0, 2), _Entries('z', 1, 0, 0, 1, 3),
          _Entries('r', 1, 1, 0, 0, 0), _Entries('r', 1, 1, 1, 0, 1),
          _Entries('r', 2, 2, 0, 0, 2), _Entries('r', 2, 2, 1, 0, 3),
          _Entries('order', 0, 1, 0, 0, 4), _Entries('order', 2, 0, 0, 0, 5)),
}
_Z_ROWS, _R_ROWS = 4, 6
_DZ_COMPONENTS = {'h': (0, 2), 'e': (0, 1)}   # row components with a d_z term
# r_hi layer poles in psi order: (inner | outer, row component); the d_r terms have inner poles, rows with an m / r term
# outer ones
_LAYER_POLES = {'h': (('outer', 0), ('inner', 1), ('outer', 1), ('inner', 2)),
                'e': (('outer', 0), ('inner', 1), ('inner', 2), ('outer', 2))}
# (source component, row component) of the radius time integral
_INTEGRAL_COMPONENTS = {'h': (1, 1), 'e': (2, 2)}
_R_LINES = 2 * len(_LAYER_POLES['h']) + 2   # per pole (a, b), then per source row the integral weight w, 1 + dt / 2 w


def component_shapes(shape):
    """{'e': shapes of (E_r, u, E_z), 'h': shapes of (H_r, H_z, H_phi)} of the full layouts of an (nr, nz) grid."""
    nr, nz = shape
    return {'e': ((nr + 1, nz), (nr, nz), (nr, nz + 1)), 'h': ((nr, nz + 1), (nr + 1, nz), (nr + 1, nz + 1))}


class SideCoefficients:
    """Update coefficients of one half step of every batch member, whatever computes its curl: float32 gain (n_rows,)
    rewritten in place, and decay (n_rows,), None while it is 1 everywhere (set_decay)."""

    def __init__(self, n_rows, xp):
        self.xp = xp
        self.decay = None
        self.gain = xp.zeros(n_rows, dtype=DTYPE)

    def set_decay(self, decay):
        """Host decay of every member row (float64): stored float32, or dropped (None) when its float32 values are all
        1 (lossless side, 4 B less per point)."""
        values = np.asarray(decay, dtype=DTYPE)
        if values.shape != self.gain.shape:
            raise ValueError(f'BOR FDTD decay of shape {values.shape} differs from the side rows {self.gain.shape}')
        if bool(np.all(values == 1.0)):
            self.decay = None
            return
        if self.decay is None:
            self.decay = self.xp.empty(values.size, dtype=DTYPE)
        self.decay[...] = self.xp.asarray(values)


@dataclass(frozen=True, eq=False)
class SideOperator:
    """Host float64 operator of one half step (E or H) of one stepper, before its device form is chosen: CSR parts d_z,
    d_r, m / r (rows x source points) and what acts on their rows."""
    parts: dict                    # {'z' | 'r' | 'order': scipy sparse, inactive rows and columns empty}
    row_active: np.ndarray         # bool per row / source point: the order's active sets
    source_active: np.ndarray
    slaved_sources: np.ndarray     # int64 inactive source points holding values (|m| = 1 axis; empty without)
    kappa: np.ndarray              # per row: z CPML kappa and psi recursion a, b (1, 0, 1 outside the layers)
    z_a: np.ndarray
    z_b: np.ndarray
    radial_rates: tuple            # None, or [1/s] (inner, outer pole rates per row, integral weights per source point)

    @property
    def size(self) -> int:
        return int(self.row_active.size)

    @property
    def source_size(self) -> int:
        return int(self.source_active.size)


# ---- structured form of the CSR parts ----
def _component_blocks(values, shapes):
    """The 2D component views of a flat full-layout vector."""
    ends = np.cumsum([n_r * n_z for n_r, n_z in shapes])
    return [values[end - n_r * n_z:end].reshape(n_r, n_z) for end, (n_r, n_z) in zip(ends, shapes)]


def _split_index(index, shapes):
    """(component, r index, z index) int64 arrays of flat full-layout positions."""
    sizes = np.array([n_r * n_z for n_r, n_z in shapes], dtype=np.int64)
    ends = np.cumsum(sizes)
    component = np.searchsorted(ends, index, side='right')
    along_r, along_z = np.divmod(index - (ends - sizes)[component], np.array([n_z for _, n_z in shapes])[component])
    return component, along_r, along_z


def _shifted(mask, dk, dl, shape):
    """bool `shape` array: mask at (k + dk, l + dl), False outside it."""
    shifted = np.zeros(shape, dtype=bool)
    k0, k1 = max(0, -dk), min(shape[0], mask.shape[0] - dk)
    l0, l1 = max(0, -dl), min(shape[1], mask.shape[1] - dl)
    shifted[k0:k1, l0:l1] = mask[k0 + dk:k1 + dk, l0 + dl:l1 + dl]
    return shifted


def _check_reads(kind, table, n_entries, operator, row_shapes, source_shapes):
    """The dense stencil of `kind` reads an active source point from an active row exactly where the matrix has an
    entry, and no slaved point: ValueError else."""
    row_active = _component_blocks(operator.row_active, row_shapes)[kind.row]
    source_active = _component_blocks(operator.source_active, source_shapes)[kind.column]
    slaved = np.zeros(operator.source_size, dtype=bool)
    slaved[operator.slaved_sources] = True
    used = table[None, :] != 0.0 if kind.part == 'z' else table[:, None] != 0.0
    readers = row_active & (used[:, :row_active.shape[1]] if kind.part == 'z' else used[:row_active.shape[0]])
    reads = readers & _shifted(source_active, kind.dk, kind.dl, row_active.shape)
    if int(np.count_nonzero(reads)) != n_entries:
        raise ValueError(f'BOR FDTD stencil: {kind} covers {int(np.count_nonzero(reads))} active point pairs, the curl '
                         f'matrix has {n_entries} entries')
    slaved_block = _component_blocks(slaved, source_shapes)[kind.column]
    if np.any(readers & _shifted(slaved_block, kind.dk, kind.dl, row_active.shape)):
        raise ValueError(f'BOR FDTD stencil: {kind} reads an axis point slaved to cell 0, which the curl matrix leaves '
                         'out')


def coefficient_tables(side, operator, shape):
    """(z table (4, nz + 1), r table (6, nr + 1)) float64 of the CSR parts of a SideOperator ('h' | 'e' side); raises
    ValueError unless the stencil of these tables reproduces every matrix entry (_ENTRY_TOLERANCE) and adds none."""
    nr, nz = shape
    shapes = component_shapes(shape)
    row_shapes, source_shapes = shapes[side], shapes['e' if side == 'h' else 'h']
    tables = {'z': np.zeros((_Z_ROWS, nz + 1)), 'r': np.zeros((_R_ROWS, nr + 1))}
    for part, matrix in operator.parts.items():
        entries = matrix.tocoo()
        stored = entries.data != 0.0
        values = np.asarray(entries.data[stored], dtype=np.float64)
        row, row_k, row_l = _split_index(entries.row[stored].astype(np.int64), row_shapes)
        column, column_k, column_l = _split_index(entries.col[stored].astype(np.int64), source_shapes)
        n_covered = 0
        for kind in _KINDS[side]:
            if kind.part != part:
                continue
            chosen = ((row == kind.row) & (column == kind.column) & (column_k - row_k == kind.dk)
                      & (column_l - row_l == kind.dl))
            index = (row_l if part == 'z' else row_k)[chosen]
            table = tables['z' if part == 'z' else 'r'][kind.table_row]
            table[index] = values[chosen]
            deviation = np.abs(values[chosen] - table[index])
            if not np.all(deviation <= _ENTRY_TOLERANCE * np.abs(table[index])):   # NaN fails too
                raise ValueError(f'BOR FDTD stencil: the curl entries of {kind} vary along the other axis (largest '
                                 f'deviation {float(np.max(deviation)):.3g}): no 1D coefficient')
            _check_reads(kind, table, int(index.size), operator, row_shapes, source_shapes)
            n_covered += int(index.size)
        if n_covered != values.size:
            raise ValueError(f"BOR FDTD stencil: {values.size - n_covered} entries of the {side} side's {part!r} part "
                             'lie outside the stencil')
    return tables['z'], tables['r']


def _line(values, shapes, component, along_z, label):
    """1D values along z (r) of a per-row vector that depends on that index only in `component`; ValueError else."""
    block = _component_blocks(values, shapes)[component]
    line = block[0] if along_z else block[:, 0]
    if not np.array_equal(block, np.broadcast_to(line if along_z else line[:, None], block.shape)):
        raise ValueError(f'BOR FDTD stencil: {label} varies along the other axis')
    return line


def _z_lines(side, operator, shape):
    """float64 (3, nz + 1): 1 / kappa, psi a, psi b of the d_z terms per z index (neutral past the rows' end)."""
    lines = np.zeros((3, shape[1] + 1))
    lines[0] = lines[2] = 1.0
    for number, component in enumerate(_DZ_COMPONENTS[side]):
        profile = [_line(values, component_shapes(shape)[side], component, True, label)
                   for values, label in ((1.0 / operator.kappa, 'the z CPML kappa'), (operator.z_a, 'the z CPML a'),
                                         (operator.z_b, 'the z CPML b'))]
        n_rows = profile[0].size
        if number and not all(np.array_equal(line[:n_rows], values) for line, values in zip(lines, profile)):
            raise ValueError('BOR FDTD stencil: the two d_z components have different z CPML rows')
        for line, values in zip(lines, profile):
            line[:n_rows] = values
    return lines


def _layer_start(side, operator, shape):
    """First r index with a pole of the r_hi layer (nr + 1 without a layer)."""
    if operator.radial_rates is None:
        return shape[0] + 1
    inner, outer, _ = operator.radial_rates
    shapes = component_shapes(shape)[side]
    starts = []
    for component in range(3):
        rates = (_line(inner, shapes, component, False, 'an inner pole rate')
                 + _line(outer, shapes, component, False, 'an outer pole rate'))
        starts.append(int(np.argmax(rates > 0.0)) if np.any(rates > 0.0) else shape[0] + 1)
    return min(starts)


def _r_lines(side, operator, shape, layer_start, dt, pole_recursion):
    """float64 (_R_LINES, nr + 1) of the r_hi layer: per pole of _LAYER_POLES its (a, b), the integral weight w and
    1 + dt / 2 w of the source rows; neutral (a = 0, b = 1, w = 0) below layer_start and without a layer."""
    lines = np.zeros((_R_LINES, shape[0] + 1))
    lines[1:_R_LINES - 2:2] = 1.0
    lines[-1] = 1.0
    if operator.radial_rates is None:
        return lines
    inner, outer, weights = operator.radial_rates
    shapes = component_shapes(shape)
    row_shapes, source_shapes = shapes[side], shapes['e' if side == 'h' else 'h']
    rates = {'inner': inner, 'outer': outer}
    for pole in (('inner', 0), ('inner', 1), ('inner', 2), ('outer', 0), ('outer', 1), ('outer', 2)):
        values = _line(rates[pole[0]], row_shapes, pole[1], False, f'an {pole[0]} pole rate')
        if pole in _LAYER_POLES[side]:
            number = _LAYER_POLES[side].index(pole)
            lines[2 * number, :values.size], lines[2 * number + 1, :values.size] = pole_recursion(values, dt)
        elif np.any(values > 0.0):
            raise ValueError(f'BOR FDTD stencil: the {side} side has an {pole[0]} pole on component {pole[1]}, which '
                             'the kernel leaves out')
    source, reader = _INTEGRAL_COMPONENTS[side]
    for component in range(3):
        values = _line(weights, source_shapes, component, False, 'a radius integral weight')
        if component == source:
            lines[-2, :values.size] = values
            lines[-1, :values.size] = 1.0 + 0.5 * dt * values
        elif np.any(values != 0.0):
            raise ValueError(f'BOR FDTD stencil: a radius integral of source component {component} on the {side} side')
    # the CSR form integrates in the rows with a pole only: every reading row from layer_start on must be one, and no
    # weighted source row may lie below (it would never be integrated)
    reading = (_line(inner, row_shapes, reader, False, 'an inner pole rate')
               + _line(outer, row_shapes, reader, False, 'an outer pole rate'))
    if not np.all(reading[layer_start:] > 0.0) or np.any(lines[-2, :layer_start] != 0.0):
        raise ValueError(f'BOR FDTD stencil: the r_hi rows of the {side} side do not start at r row {layer_start}')
    return lines


# ---- kernels ----
_KERNEL_SOURCE = r'''
#define Z_TABLE(row) z_tables[(p * 4 + (row)) * row_size + l]
#define R_TABLE(row) r_tables[(p * 6 + (row)) * n_lines + k]
#define POLE(number) r_lines[2 * (number) * n_lines + k], r_lines[(2 * (number) + 1) * n_lines + k]
#define INTEGRATED(value, index, cell) \
    ((value) * r_lines[9 * n_lines + (index)] + r_lines[8 * n_lines + (index)] * source_integral[cell])

// P(rate) of value: value + psi of the single-pole recursion
__device__ static inline float pole(const float value, const float a, const float b, float* psi)
{
    const float next = b * psi[0] + a * value;
    psi[0] = next;
    return value + next;
}

// a d_z term: / kappa, + its CPML psi on a stretched row (slot >= 0)
__device__ static inline float stretched(const float term, const float* z_lines, const int l, const int row_size,
                                         const int slot, float* psi_line)
{
    const float curl = term * z_lines[l];
    if (slot < 0) return curl;
    const float next = z_lines[2 * row_size + l] * psi_line[slot] + z_lines[row_size + l] * term;
    psi_line[slot] = next;
    return curl + next;
}

__device__ static inline float updated(const float old, const float curl, const float* gain, const float* decay,
                                       const size_t point, const int lossy)
{
    return (lossy ? decay[point] * old : old) + gain[point] * curl;
}

extern "C" __global__ void bor_fdtd_half_step(
    const float* source, float* field, const float* gain, const float* decay, const float* z_tables,
    const float* r_tables, const float* z_lines, const int* z_slots, const float* r_lines, float* psi_z, float* psi_r,
    const float* source_integral, float* field_integral, const int n_members, const int nr, const int nz,
    const int n_z_rows, const int layer_start, const int lossy, const float dt)
{
    const int n_lines = nr + 1, row_size = nz + 1;
    const int thread = blockIdx.x * blockDim.x + threadIdx.x;
    if (thread >= n_members * n_lines * row_size) return;
    const int line = thread / row_size, l = thread - line * row_size;
    const int p = line / n_lines, k = line - p * n_lines;
    const bool cell_r = k < nr, cell_z = l < nz, layer = k >= layer_start;
    // component offsets: E_r (nr + 1, nz), u (nr, nz), E_z (nr, nz + 1); H_r (nr, nz + 1), H_z (nr + 1, nz), H_phi
    const int n_er = n_lines * nz, n_u = nr * nz, n_ez = nr * row_size;
    const int n_hr = nr * row_size, n_hz = n_lines * nz, n_hphi = n_lines * row_size;
    const int slot = z_slots[l];
    float* psi_line = psi_z + ((size_t)(2 * p) * n_lines + k) * n_z_rows;
    float* psi_line_2 = psi_line + (size_t)n_lines * n_z_rows;
    // layer arrays: per member (and pole) a box of the r rows from layer_start on x (nz + 1)
    const size_t box = (size_t)(n_lines - layer_start) * row_size;
    const size_t layer_cell = layer ? (size_t)(k - layer_start) * row_size + l : 0;
    float* psi_pole = psi_r + (size_t)(4 * p) * box + layer_cell;
    const size_t integral_cell = p * box + layer_cell;
#if H_SIDE
    const float* er = source + (size_t)p * (n_er + n_u + n_ez);
    const float* u = er + n_er;
    const float* ez = u + n_u;
    const size_t hr_base = (size_t)p * (n_hr + n_hz + n_hphi), hz_base = hr_base + n_hr, hphi_base = hz_base + n_hz;
    const float u_here = cell_r && cell_z ? u[k * nz + l] : 0.0f;
    const float u_below = cell_r && l > 0 ? u[k * nz + l - 1] : 0.0f;
    const float u_inside = k > 0 && cell_z ? u[(k - 1) * nz + l] : 0.0f;
    const float er_here = cell_z ? er[k * nz + l] : 0.0f;
    const float er_below = l > 0 ? er[k * nz + l - 1] : 0.0f;
    const float ez_here = cell_r ? ez[k * row_size + l] : 0.0f;
    const float ez_inside = k > 0 ? ez[(k - 1) * row_size + l] : 0.0f;
    if (cell_r) {   // H_r
        const size_t point = hr_base + k * row_size + l;
        float across = R_TABLE(4) * ez_here;
        if (layer) across = pole(across, POLE(0), psi_pole);
        const float along = stretched(Z_TABLE(0) * u_here + Z_TABLE(1) * u_below, z_lines, l, row_size, slot, psi_line);
        field[point] = updated(field[point], along + across, gain, decay, point, lossy);
    }
    if (cell_z) {   // H_z
        const size_t point = hz_base + k * nz + l;
        float across;
        if (layer) {
            const float here = INTEGRATED(u_here, k, integral_cell);
            const float inside = k > layer_start ? INTEGRATED(u_inside, k - 1, integral_cell - row_size) : u_inside;
            across = pole(R_TABLE(0) * here + R_TABLE(1) * inside, POLE(1), psi_pole + box);
            across = pole(across + R_TABLE(5) * er_here, POLE(2), psi_pole + 2 * box);
        } else {
            across = R_TABLE(0) * u_here + R_TABLE(1) * u_inside + R_TABLE(5) * er_here;
        }
        field[point] = updated(field[point], across, gain, decay, point, lossy);
    }
    {               // H_phi
        const size_t point = hphi_base + k * row_size + l;
        const float old = field[point];
        float across = R_TABLE(2) * ez_here + R_TABLE(3) * ez_inside;
        if (layer) {
            across = pole(across, POLE(3), psi_pole + 3 * box);
            field_integral[integral_cell] += dt * old;   // the sample the last E launch used
        }
        const float along = stretched(Z_TABLE(2) * er_here + Z_TABLE(3) * er_below, z_lines, l, row_size, slot,
                                      psi_line_2);
        field[point] = updated(old, along + across, gain, decay, point, lossy);
    }
#else
    const float* hr = source + (size_t)p * (n_hr + n_hz + n_hphi);
    const float* hz = hr + n_hr;
    const float* hphi = hz + n_hz;
    const size_t er_base = (size_t)p * (n_er + n_u + n_ez), u_base = er_base + n_er, ez_base = u_base + n_u;
    const float hphi_here = hphi[k * row_size + l];
    const float hphi_above = cell_z ? hphi[k * row_size + l + 1] : 0.0f;
    const float hphi_outside = cell_r ? hphi[(k + 1) * row_size + l] : 0.0f;
    const float hz_here = cell_z ? hz[k * nz + l] : 0.0f;
    const float hz_outside = cell_r && cell_z ? hz[(k + 1) * nz + l] : 0.0f;
    const float hr_here = cell_r ? hr[k * row_size + l] : 0.0f;
    const float hr_above = cell_r && cell_z ? hr[k * row_size + l + 1] : 0.0f;
    if (cell_z) {   // E_r
        const size_t point = er_base + k * nz + l;
        float across = R_TABLE(4) * hz_here;
        if (layer) across = pole(across, POLE(0), psi_pole);
        const float along = stretched(Z_TABLE(0) * hphi_here + Z_TABLE(1) * hphi_above, z_lines, l, row_size, slot,
                                      psi_line);
        field[point] = updated(field[point], along + across, gain, decay, point, lossy);
    }
    if (cell_r && cell_z) {   // u
        const size_t point = u_base + k * nz + l;
        const float old = field[point];
        float across = R_TABLE(0) * hz_here + R_TABLE(1) * hz_outside;
        if (layer) {
            across = pole(across, POLE(1), psi_pole + box);
            field_integral[integral_cell] += dt * old;   // the sample this step's H launch used
        }
        const float along = stretched(Z_TABLE(2) * hr_here + Z_TABLE(3) * hr_above, z_lines, l, row_size, slot,
                                      psi_line_2);
        field[point] = updated(old, along + across, gain, decay, point, lossy);
    }
    if (cell_r) {   // E_z
        const size_t point = ez_base + k * row_size + l;
        float across;
        if (layer) {
            const float here = INTEGRATED(hphi_here, k, integral_cell);
            const float outside = INTEGRATED(hphi_outside, k + 1, integral_cell + row_size);
            across = pole(R_TABLE(2) * here + R_TABLE(3) * outside, POLE(2), psi_pole + 2 * box);
            across = pole(across + R_TABLE(5) * hr_here, POLE(3), psi_pole + 3 * box);
        } else {
            across = R_TABLE(2) * hphi_here + R_TABLE(3) * hphi_outside + R_TABLE(5) * hr_here;
        }
        field[point] = updated(field[point], across, gain, decay, point, lossy);
    }
#endif
}
'''
_HALF_STEP = {side: cp.RawKernel(f'#define H_SIDE {int(side == "h")}\n' + _KERNEL_SOURCE, 'bor_fdtd_half_step')
              for side in ('h', 'e')}


class StencilSide(SideCoefficients):
    """One half step (E or H) of every batch member as one launch (module header), gpu only; the interface of
    fdtd_bor._BatchSide. Built in pairs by stencil_sides."""

    def __init__(self, side, operators, shape, layer_start, xp, dt, pole_recursion):
        super().__init__(sum(operator.size for operator in operators), xp)
        nr, nz = shape
        n_members, n_lines, row_size = len(operators), nr + 1, nz + 1
        z_lines = _z_lines(side, operators[0], shape)
        r_lines = _r_lines(side, operators[0], shape, layer_start, dt, pole_recursion)
        for operator in operators[1:]:   # one grid and boundary config: the layers do not depend on the order
            if not (np.array_equal(z_lines, _z_lines(side, operator, shape))
                    and np.array_equal(r_lines, _r_lines(side, operator, shape, layer_start, dt, pole_recursion))):
                raise ValueError('BOR FDTD lockstep batch members need the same CPML layers')
        tables = [coefficient_tables(side, operator, shape) for operator in operators]
        z_rows = np.flatnonzero(z_lines[1] != 0.0)
        z_slots = np.full(row_size, -1, dtype=np.int32)
        z_slots[z_rows] = np.arange(z_rows.size, dtype=np.int32)
        layer_box = (n_lines - min(layer_start, n_lines)) * row_size

        def device(values):
            return xp.asarray(np.ascontiguousarray(values, dtype=DTYPE))
        self._coefficients = (device(np.stack([z_table for z_table, _ in tables])),
                              device(np.stack([r_table for _, r_table in tables])), device(z_lines),
                              xp.asarray(z_slots), device(r_lines))
        # without a layer one unread entry each
        self._psi_z = xp.zeros(max(2 * n_members * n_lines * z_rows.size, 1), dtype=DTYPE)
        self._psi_r = xp.zeros(max(4 * n_members * layer_box, 1), dtype=DTYPE)
        self.integral = xp.zeros(max(n_members * layer_box, 1), dtype=DTYPE)   # int source dt over the layer rows
        self.partner = None   # the other half step's StencilSide, whose integral this launch advances
        self._scalars = tuple(np.int32(value) for value in (n_members, nr, nz, z_rows.size, layer_start))
        self._dt = np.float32(dt)
        self._kernel = _HALF_STEP[side]
        self._grid = ((n_members * n_lines * row_size + _BLOCK - 1) // _BLOCK,)

    def advance(self, source, field):
        """field = decay field + gain curl(source) on the flat stacked vectors, the CPML state with it."""
        lossless = self.decay is None
        self._kernel(self._grid, (_BLOCK,), (source, field, self.gain, self.gain if lossless else self.decay,
                                             *self._coefficients, self._psi_z, self._psi_r, self.integral,
                                             self.partner.integral, *self._scalars, np.int32(not lossless), self._dt))


def stencil_sides(h_operators, e_operators, shape, xp, dt, pole_recursion):
    """(H, E) StencilSide of the members' SideOperators; pole_recursion(rates, dt) -> (a, b) of the layer poles.
    ValueError where the matrices or layer rows do not have the structured form (coefficient_tables)."""
    n_points = len(h_operators) * max(h_operators[0].size, e_operators[0].size)
    if n_points >= 2 ** 31 - _BLOCK:
        raise ValueError(f'BOR FDTD: {n_points} stacked field entries exceed the int32 point index')
    layer_start = min([_layer_start('h', operator, shape) for operator in h_operators]
                      + [_layer_start('e', operator, shape) for operator in e_operators])
    h_side, e_side = (StencilSide(side, operators, shape, layer_start, xp, dt, pole_recursion)
                      for side, operators in (('h', h_operators), ('e', e_operators)))
    h_side.partner, e_side.partner = e_side, h_side
    return h_side, e_side


def stencil_side_bytes(shape, order_members, z_pml_rows, radial_rows):
    """Device bytes of the CPML state and tables of both StencilSides of order_members steppers (gain / decay apart):
    psi on z_pml_rows z layer rows and, per radial_rows = 6 per r_hi layer cell, 8 pole psi and 2 integrals."""
    nr, nz = shape
    tables = 2 * ((order_members * _Z_ROWS + 4) * (nz + 1) + (order_members * _R_ROWS + _R_LINES) * (nr + 1))
    return 4 * (tables + order_members * (z_pml_rows + radial_rows * 10 // 6))
